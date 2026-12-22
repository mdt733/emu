"""Gen3 recurrent actor. No trained parameters, normalizers or demonstrations."""

import jax
import jax.numpy as jnp

WIDTH = 64


def init(key, hidden=256):
    a, b, c = jax.random.split(key, 3)
    return {
        "inputs": jax.random.normal(a, (90, 3 * WIDTH)) / 90**0.5,
        "recurrent": jax.random.normal(b, (WIDTH, 3 * WIDTH)) / WIDTH**0.5,
        "bias": jnp.zeros(3 * WIDTH).at[:WIDTH].set(1.5),
        "projection": jax.random.normal(c, (WIDTH, hidden)) * (0.3 / WIDTH**0.5),
    }


def actor(params, obs, h, remember):
    """Fuse the latest sensor frame's GRU features into the first policy layer."""
    p = params["gru"]
    h = h * (jnp.asarray(remember) > 0)
    x = jnp.clip(obs[..., -90:], -5.0, 5.0)
    z, r, u = jnp.split(x @ p["inputs"] + p["bias"], 3, axis=-1)
    hz, hr, hu = jnp.split(h @ p["recurrent"], 3, axis=-1)
    keep = jax.nn.sigmoid(z + hz)
    h = keep * h + (1 - keep) * jnp.tanh(u + jax.nn.sigmoid(r + hr) * hu)
    h = h * (jnp.asarray(remember) != 0)
    first, *rest = params["pi"]
    y = jnp.tanh(obs @ first["w"] + first["b"] + h @ p["projection"])
    for layer in rest[:-1]:
        y = jnp.tanh(y @ layer["w"] + layer["b"])
    return y @ rest[-1]["w"] + rest[-1]["b"], h


def clear(h, done):
    return jnp.where(done[..., None] > 0.5, 0.0, h)


def sequence(params, obs, initial, done, remember):
    """Replay whole world histories in time order from their rollout boundary."""

    def step(h, row):
        x, d = row
        action, h = actor(params, x, h, remember)
        return clear(h, d), action

    return jax.lax.scan(step, initial, (obs, done))


def memory_mask(arm, erase=False):
    """Zero disables a unit, negative keeps its current input but erases history."""
    width = 64 if arm == "dual" else 32
    return jnp.where(jnp.arange(WIDTH) < width, -1.0 if erase else 1.0, 0.0)


def start_teacher():
    return {"height": 8, "share": 0.15, "ready": False}


def advance(current, metrics):
    """One block of evidence. Avoid using raw survival as stair mastery."""
    height, share = current["height"], current["share"]
    ready = current["ready"] or (metrics["falls"] < 0.004 and metrics["gravity"] > 0.89)
    if not ready or not metrics["academy"]:
        return {"height": height, "share": share, "ready": ready}
    n = metrics["attempts"]
    if n >= 64:
        lead = metrics["lead"] / n
        both = metrics["both"] / n
        walk = metrics["walk"] / n
        if walk >= 0.38 and both >= 0.5:
            height = min(80, height + 4)
        elif lead < 0.20 or both < 0.12 or walk < 0.06:
            height = max(4, height - 4)
    # Increase the share for scarce or difficult examples, but protect gait.
    target = 0.24 if n < 128 or metrics["walk"] < 0.3 * n else 0.16
    if metrics["ordinary_falls"] > 0.005:
        target = 0.10
    share = max(
        0.10, min(0.26, share + max(-0.03, min(0.03, target - metrics["academy"])))
    )
    return {"height": height, "share": share, "ready": True}


def lessons(progress, teacher):
    level = progress
    terrain = min(1.0, max(0.0, (level - 0.15) / 0.65))
    active = teacher["ready"] and terrain > 0
    height = teacher["height"] * 0.001
    weights = (0.20, 0.15, 0.16, 0.15, 0.16, 0.18)
    return dict(
        steady_difficulty=level,
        posture_difficulty=level * 0.7,
        resilience_difficulty=level,
        transition_difficulty=level,
        regime_frac_steady=1.0 - 0.42 * level,
        regime_frac_transition=0.23 * level,
        regime_frac_resilience=0.19 * level,
        frontier_push_n=0.7 * level,
        specialist_mix=min(1.0, terrain * 2),
        athletic_rehearsal_frac=0.12 * level,
        terrain_exposure=0.75 * terrain,
        terrain_height_m=0.04 * terrain,
        slope_exposure=0.8 * terrain,
        slope_max_deg=10 * terrain,
        cross_stair_blend=0.5 * terrain,
        academy_episode_probability=teacher["share"] if active else 0.0,
        academy_height_up_m=height,
        academy_height_down_m=min(0.04, height),
        **{
            "focus_weight_" + k: v
            for k, v in zip(
                ("command", "resilience", "slope", "step", "transition", "control"),
                weights,
            )
        },
    )


def evidence(flags, m, height):
    """Count each milestone once per frontier life, including across PPO updates."""

    def visit(old, row):
        top, x, live, done, support = row
        left, right, seen, near, passed, walk = old.T
        left = left | top[:, 0]
        right = right | top[:, 1]
        both = left & right
        forward = both & (x >= 0.35) & support
        new = jnp.stack(
            (
                left,
                right,
                jnp.ones_like(seen),
                near | (x >= -0.10),
                passed | both,
                walk | forward,
            ),
            axis=1,
        )
        events = (
            jnp.stack(
                (
                    ~seen,
                    new[:, 3] & ~near,
                    (left | right) & ~(old[:, 0] | old[:, 1]),
                    both & ~passed,
                    forward & ~walk,
                ),
                axis=1,
            )
            & live[:, None]
        )
        return new & ~done[:, None], events.sum(0)

    active = m["academy_active"] > 0.5
    frontier = active & (jnp.abs(m["lesson_height"] - height) < 0.0005)
    flags, counts = jax.lax.scan(
        visit,
        flags,
        (
            m["lesson_top"],
            m["lesson_progress"],
            frontier,
            m["episode_done"] > 0.5,
            (m["support"] > 0.5)
            & (m["gravity_z"] > 0.85)
            & (m["bad_contact"] < 0.5)
            & (m["episode_fell"] < 0.5),
        ),
    )
    return flags, dict(
        zip(("attempts", "approach", "lead", "both", "walk"), counts.sum(0))
    )


def classroom(n):
    from .contracts import ROBOT_XML
    from .environment import EmuMJXEnv
    from .ppo import make_trainer, update_running_stats
    from .training_config import PPO_EPOCHS, PPO_LR, ppo_minibatches_for_envs

    env = EmuMJXEnv(
        str(ROBOT_XML),
        num_envs=n,
        seed=735,
        terrain_step_max_m=0.08,
        push_max_force_n=0.7,
        phase_speed_gain=1.25,
        pitch_command_max_deg=8.0,
        unified_capability_focus=True,
        terrain_carpet=True,
        terrain_carpet_prisms=True,
        academy_stream=True,
        academy_height_cap_m=0.08,
        ordinary_step_cap_m=0.045,
        terrain_lesson="coherent-careful",
        science_step_approach_m=0.22,
        science_step_goal_weight=0.12,
        science_step_velocity_relief=0.55,
        science_bilateral_support_bonus=6.0,
        science_followthrough_bonus=7.0,
    )
    env.reserved_steps = True
    trainer = make_trainer(
        env,
        seed=735,
        lr=PPO_LR,
        rollout=64,
        epochs=PPO_EPOCHS,
        minibatches=ppo_minibatches_for_envs(n),
        recurrent=True,
    )

    @jax.jit
    def update(state, packet, norm, lr, flags):
        from .contracts import P

        mean, var, count = norm
        state, m, aux, obs, _ = trainer["train_update"](
            state, packet, mean, jnp.sqrt(var), lr
        )
        norm = update_running_stats(mean, var, count, obs)
        result = {
            k: aux[k]
            for k in (
                "approx_kl_final",
                "rollout_reward_mean",
                "action_clip_frac",
                "exploration_std_mean",
            )
        }
        result.update(
            falls=jnp.mean(m["episode_fell"]),
            speed=jnp.mean(m["vx"]),
            error=jnp.mean(jnp.abs(m["vx"] - m["cmd_vx"])),
            support=jnp.mean(m["support"]),
            academy=jnp.mean(m["academy_active"]),
            gravity=jnp.mean(m["gravity_z"]),
        )
        flags, counts = evidence(flags, m, packet[P.academy_height_up_m])
        ordinary = 1 - m["academy_active"]
        result.update(
            counts,
            ordinary_falls=jnp.sum(ordinary * m["episode_fell"])
            / jnp.maximum(1.0, ordinary.sum()),
        )
        return state, norm, result, flags

    return env, trainer["fresh_weights"], update
