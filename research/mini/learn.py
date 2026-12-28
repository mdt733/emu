"""Batched PPO, with deterministic first-life exams using the same MJX executable."""

import jax
import jax.numpy as j
import optax
from world import local, make_step, reset


def init(key, width=128):
    def net(k, out, scale):
        return [
            (jax.random.normal(a, (n, m)) * s / n**0.5, j.zeros(m))
            for a, n, m, s in zip(
                jax.random.split(k, 3),
                (width, 128, 128),
                (128, 128, out),
                (1.0, 1.0, scale),
            )
        ]

    a, b = jax.random.split(key)
    return net(a, 6, 0.02), net(b, 1, 1.0), j.full(6, -3.35)


def policy(p, x):
    def net(layers):
        y = x
        for w, b in layers[:-1]:
            y = j.tanh(y @ w + b)
        return y @ layers[-1][0] + layers[-1][1]

    return net(p[0]), net(p[1]).squeeze(-1), j.clip(p[2], -4.2, -1.8)


def logp(a, mu, ls):
    return (-0.5 * j.square((a - mu) * j.exp(-ls)) - ls).sum(-1)


def loss(p, b):
    obs, a, old, adv, ret = b
    mu, v, ls = policy(p, obs)
    ratio = j.exp(logp(a, mu, ls) - old)
    pi = -j.minimum(adv * ratio, adv * ratio.clip(0.8, 1.2)).mean()
    return pi + 0.25 * j.mean(((v - ret) / 10.0) ** 2) - 0.002 * ls.sum()


optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-4, eps=1e-5))


def engine(
    n,
    frames,
    shoes=False,
    birth=reset,
    trainer=optimizer,
    shaping=None,
    inputs=lambda r: r.history,
    transition=None,
    indexed=False,
):
    step = jax.vmap(
        transition if transition is not None else make_step(shoes), (0, 0, None)
    )
    births = jax.vmap(birth, (0, None, 0))
    reset_ids = -2 - j.arange(n) if indexed else j.full(n, -1)
    along = jax.vmap(lambda s: local(s.q[0], s.q[2], s.track)[0])

    @jax.jit
    def collect(p, state, key, level, testing, rhythm):
        def body(r, k):
            a, b = jax.random.split(k)
            obs = inputs(r)
            mu, val, ls = policy(p, obs)
            act = mu + j.where(testing, 0.0, j.exp(ls)) * jax.random.normal(a, mu.shape)
            nxt, reward, done, fall, load = step(r, act, rhythm)
            if shaping is not None:
                reward = shaping(r, nxt, reward, fall, load)
            fresh = births(jax.random.split(b, n), level, reset_ids)

            def choose(x, y):
                return j.where(done.reshape((n,) + (1,) * (x.ndim - 1)), y, x)

            live = jax.tree.map(choose, nxt, fresh)
            metric = (
                done,
                fall,
                along(nxt),
                nxt.visits.all(1),
                nxt.contacts,
                load,
                nxt.q[:, 1],
                nxt.frontier,
            )
            return live, ((obs, act, logp(act, mu, ls), val, reward), metric)

        return jax.lax.scan(body, state, jax.random.split(key, frames))

    @jax.jit
    def update(p, opt, key, state, data, done):
        obs, a, lp, v, reward = data

        def back(c, row):
            gae, next_v = c
            value, r, end = row
            adv = r + 0.99 * (1.0 - end) * (next_v + 0.95 * gae) - value
            return (adv, value), adv

        last = policy(p, inputs(state))[1]
        _, adv = jax.lax.scan(
            back, (j.zeros_like(last), last), (v, reward, done), reverse=True
        )
        batch = (obs, a, lp, (adv - adv.mean()) / (adv.std() + 1e-6), adv + v)

        def minibatch(c, idx):
            p, opt = c
            data = jax.tree.map(
                lambda x: x.reshape((frames * n,) + x.shape[2:])[idx], batch
            )
            value, g = jax.value_and_grad(loss)(p, data)
            delta, opt = trainer.update(g, opt, p)
            return (optax.apply_updates(p, delta), opt), value

        ids = jax.vmap(lambda k: jax.random.permutation(k, n * frames))(
            jax.random.split(key, 4)
        )
        (p, opt), values = jax.lax.scan(minibatch, (p, opt), ids.reshape(16, -1))
        return p, opt, j.array([values.mean(), reward.mean(), done.mean(), adv.mean()])

    return collect, update, jax.jit(births)
