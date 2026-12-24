"""Gen3 recurrent actor. No trained parameters, normalizers or demonstrations."""

import jax
import jax.numpy as jnp

WIDTH = 32


def init(key, hidden=256):
    a, b, c = jax.random.split(key, 3)
    return {
        "inputs": jax.random.normal(a, (90, 3 * WIDTH)) / 90**0.5,
        "recurrent": jax.random.normal(b, (WIDTH, 3 * WIDTH)) / WIDTH**0.5,
        "bias": jnp.zeros(3 * WIDTH).at[:WIDTH].set(4.5),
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


def memory_mask(erase=False):
    return jnp.full(WIDTH, -1.0 if erase else 1.0)


def compass(obs, error, enabled=True):
    """Replace two derived shin-load proxies in the latest frame only.

    Each remains recoverable from the corresponding raw shin flexion.
    Angle is desired heading minus estimated heading since this birth.
    """
    from .contracts import BASE_OBS_FIELDS

    i = BASE_OBS_FIELDS.index("shin_load_r") - 90
    cue = jnp.stack([jnp.sin(error), jnp.cos(error)], axis=-1)
    return obs.at[..., i : i + 2].set(jnp.where(enabled, cue, obs[..., i : i + 2]))


def integrate(error, command_obs, next_obs, done):
    """Estimate ZYX yaw rate from the measured gyro and projected gravity."""
    from .contracts import BASE_OBS_FIELDS, CONTROL_DT

    frame = next_obs[..., -90:]
    gy, gz = frame[..., 1], frame[..., 2]
    yaw = -(gy * frame[..., 4] + gz * frame[..., 5]) / jnp.maximum(0.25, gy**2 + gz**2)
    cmd = command_obs[..., BASE_OBS_FIELDS.index("cmd_yaw") - 90]
    angle = error + CONTROL_DT * (cmd - yaw)
    return jnp.where(done > 0, 0.0, jnp.arctan2(jnp.sin(angle), jnp.cos(angle)))


def lessons(progress, treatment, up_mm=12, down_mm=12):
    level = progress
    terrain = min(1.0, max(0.0, (level - 0.15) / 0.65))
    share = min(0.30, 1.5 * terrain)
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
        academy_episode_probability=share,
        treatment=treatment,
        academy_height_up_m=up_mm / 1000,
        academy_height_down_m=down_mm / 1000,
        **{
            "focus_weight_" + k: v
            for k, v in zip(
                ("command", "resilience", "slope", "step", "transition", "control"),
                weights,
            )
        },
    )


def evidence(flags, m, height, down=None):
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
        events = jnp.stack(
            (
                ~seen,
                new[:, 3] & ~near,
                (left | right) & ~(old[:, 0] | old[:, 1]),
                both & ~passed,
                forward & ~walk,
            ),
            axis=1,
        )
        return new & ~done[:, None], (events[:, None, :] & live[:, :, None]).sum(0)

    active = m["academy_active"] > 0.5
    # A side shelf has a different lip. Do not advance the central lesson on it.
    active = active & (m.get("lesson_shoulder_start", 0) == 0)
    frontier = active & (jnp.abs(m["lesson_height"] - height) < 0.0005)
    descent = active & (
        jnp.abs(m["lesson_height"] + (height if down is None else down)) < 0.0005
    )
    flags, counts = jax.lax.scan(
        visit,
        flags,
        (
            m["lesson_top"],
            m["lesson_progress"],
            jnp.stack([frontier, descent], axis=-1),
            m["episode_done"] > 0.5,
            (m["support"] > 0.5)
            & (m["gravity_z"] > 0.85)
            & (m["bad_contact"] < 0.5)
            & (m["episode_fell"] < 0.5),
        ),
    )
    fields = ("attempts", "approach", "lead", "both", "walk")
    totals = counts.sum(0)
    return flags, {
        prefix + k: totals[d, i]
        for d, prefix in enumerate(("", "drop_"))
        for i, k in enumerate(fields)
    }


def classroom(n, *, textured=False, centered=False):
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
        academy_height_cap_m=0.190,
        ordinary_step_cap_m=0.045,
        terrain_lesson="coherent-careful",
        stair_survival_curriculum=True,
        science_bilateral_support_bonus=6.0,
        science_followthrough_bonus=7.0,
    )
    env.reserved_steps = True
    env.center_passages = centered
    env.natural_edges = centered
    if textured:
        from .relief import enable

        enable(env)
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
        flags, counts = evidence(
            flags, m, packet[P.academy_height_up_m], packet[P.academy_height_down_m]
        )
        lane = m["academy_active"] > 0.5
        before = lane & (m["lesson_progress"] < -0.10)
        settled = before & (m["lesson_age"] >= 50)
        dx = m["lesson_dx"]
        result.update(
            path_frames=lane.sum(),
            shoulder_start_frames=(lane & m["lesson_shoulder_start"]).sum(),
            outside_frames=(lane & m["lesson_outside"]).sum(),
            returned_frames=(
                lane & m["lesson_shoulder_start"] & ~m["lesson_outside"]
            ).sum(),
            facing_away_frames=(
                lane & (jnp.cos(m["physical_heading_rad_after_step"]) <= 0)
            ).sum(),
            path_metres=jnp.where(lane, dx, 0.0).sum(),
            before_frames=settled.sum(),
            slow_frames=(settled & (jnp.abs(dx) < 0.001)).sum(),
            backward_frames=(settled & (dx < -0.001)).sum(),
            before_falls=(before & (m["episode_fell"] > 0.5)).sum(),
            path_falls=(lane & (m["episode_fell"] > 0.5)).sum(),
            paid_falls=jnp.where(lane, m["reward_weighted_fall_penalty"], 0.0).sum(),
            up_crossings=m["lesson_up"].sum(),
            down_crossings=m["lesson_down"].sum(),
            later_crossings=m["lesson_later"].sum(),
        )
        ordinary = 1 - m["academy_active"]
        result.update(
            counts,
            ordinary_falls=jnp.sum(ordinary * m["episode_fell"])
            / jnp.maximum(1.0, ordinary.sum()),
        )
        return state, norm, result, flags

    return env, trainer["fresh_weights"], update
