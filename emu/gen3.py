"""Gen3 pilot. A bounded, recurrent correction to the frozen Gen2 reflex."""

import jax
import jax.numpy as jnp
import optax

WIDTH = 32
CHUNK = 32
SIGMA = 0.22
LIMIT = 0.15


def init(key):
    a, b = jax.random.split(key)
    return {
        "inputs": jax.random.normal(a, (90, 3 * WIDTH)) / 90**0.5,
        "recurrent": jax.random.normal(b, (WIDTH, 3 * WIDTH)) / WIDTH**0.5,
        "bias": jnp.zeros(3 * WIDTH).at[:WIDTH].set(1.5),
        "head": jnp.zeros((WIDTH, 7)),
        "offset": jnp.zeros(7),
    }


def cell(p, h, x, remember):
    """The zero-history control still has the same four-frame Gen2 reflex."""
    h = h * remember
    z, r, u = jnp.split(x @ p["inputs"] + p["bias"], 3, axis=-1)
    hz, hr, hu = jnp.split(h @ p["recurrent"], 3, axis=-1)
    keep = jax.nn.sigmoid(z + hz)
    proposal = jnp.tanh(u + jax.nn.sigmoid(r + hr) * hu)
    h = keep * h + (1 - keep) * proposal
    y = h @ p["head"] + p["offset"]
    return h, (y[..., :6], y[..., 6])


def act(adapter, frame, normalized, reflex, hidden):
    params, remember, noise, key = adapter
    x = jnp.clip(normalized[:, -90:], -5.0, 5.0)
    h, (mean, value) = cell(params, hidden, x, remember)
    eps = jax.random.normal(jax.random.fold_in(key, frame), mean.shape)
    raw = mean + noise * SIGMA * eps
    action = jnp.clip(reflex + LIMIT * jnp.tanh(raw), -1.0, 1.0)
    # Score the sampled latent Gaussian. Clipping the physical command must
    # never change the action used to reconstruct the likelihood ratio.
    return action, h, {"x": x, "h": hidden, "raw": raw, "mean": mean, "value": value}


def reward(m, cmd, dx, alive):
    # 20 ms frames. Progress in world X cannot be earned by spinning.
    tracking = jnp.abs(m["vx"] - cmd[:, 0]) + 0.15 * jnp.abs(m["yaw_rate"] - cmd[:, 2])
    forward = jnp.clip(dx * 50, -0.6, cmd[:, 0])
    heading = jnp.cos(m["physical_heading_rad_after_step"])
    return jnp.where(
        alive,
        0.04 * (0.25 + forward + 0.25 * heading - tracking - m["bad_contact"]),
        -1.0,
    )


def targets(batch):
    """Finite route ends and falls both terminate. Never bootstrap a new life."""
    v, live = batch["value"], batch["live"]

    def step(carry, row):
        following, future = carry
        value, reward_t, valid = row
        delta = reward_t + 0.99 * following - value
        adv = jnp.where(valid, delta + 0.99 * 0.95 * future, 0.0)
        return (jnp.where(valid, value, 0.0), adv), adv

    zero = jnp.zeros_like(v[0])
    _, adv = jax.lax.scan(step, (zero, zero), (v, batch["reward"], live), reverse=True)
    count = jnp.maximum(live.sum(), 1)
    centered = jnp.where(live, adv - adv.sum() / count, 0.0)
    scale = jnp.sqrt((centered**2).sum() / count + 1e-8)
    return dict(batch, advantage=centered / scale, target=adv + v)


def objective(p, b, remember):
    _, (mean, value) = jax.lax.scan(
        lambda h, x: cell(p, h, x, remember), b["h"][0], b["x"]
    )
    log_ratio = 0.5 * jnp.sum(
        ((b["raw"] - b["mean"]) ** 2 - (b["raw"] - mean) ** 2) / SIGMA**2, axis=-1
    )
    ratio = jnp.exp(jnp.minimum(log_ratio, 10.0))
    adv = b["advantage"]
    policy = -jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.2) * adv)
    loss = policy + 0.5 * (value - b["target"]) ** 2
    return jnp.where(b["live"], loss, 0.0).sum() / jnp.maximum(b["live"].sum(), 1)


optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-4))


@jax.jit
def update(p, state, samples, remember, key):
    """Shuffle whole contiguous sequences. Carry the recorded state into each."""
    t, n = samples["live"].shape
    assert t % CHUNK == 0
    size = t * n // CHUNK
    batches = max(1, size // 256)
    assert size % batches == 0

    def pack(x):
        return (
            x.reshape(t // CHUNK, CHUNK, n, *x.shape[2:])
            .swapaxes(0, 1)
            .reshape(CHUNK, size, *x.shape[2:])
        )

    bank = jax.tree.map(pack, targets(samples))

    def learn(carry, ids):
        weights, opt = carry
        b = jax.tree.map(lambda x: x[:, ids], bank)
        loss, grad = jax.value_and_grad(objective)(weights, b, remember)
        delta, opt = optimizer.update(grad, opt, weights)
        return (optax.apply_updates(weights, delta), opt), loss

    order = jax.vmap(lambda k: jax.random.permutation(k, size))(
        jax.random.split(key, 3)
    )
    (p, state), losses = jax.lax.scan(learn, (p, state), order.reshape(3 * batches, -1))
    return p, state, losses.mean()
