"""Gen3 recurrent actor. No trained parameters, normalizers or demonstrations."""

import jax
import jax.numpy as jnp

WIDTH = 32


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
    h = h * remember
    x = jnp.clip(obs[..., -90:], -5.0, 5.0)
    z, r, u = jnp.split(x @ p["inputs"] + p["bias"], 3, axis=-1)
    hz, hr, hu = jnp.split(h @ p["recurrent"], 3, axis=-1)
    keep = jax.nn.sigmoid(z + hz)
    h = keep * h + (1 - keep) * jnp.tanh(u + jax.nn.sigmoid(r + hr) * hu)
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


def lessons(arm, progress, ability):
    """Progress and demonstrated balance jointly limit the lesson envelope."""
    level = min(progress, ability)
    terrain = min(1.0, max(0.0, (level - (0.34 if arm == "late" else 0.18)) / 0.62))
    grade = terrain * 10.0
    height = 0.08 * terrain**1.4
    path = arm in ("paths", "combined")
    mix = arm in ("mixed", "combined")
    weights = (
        (0.17, 0.15, 0.13, 0.22, 0.18, 0.15)
        if path
        else (0.2, 0.15, 0.14, 0.25, 0.12, 0.14)
    )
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
        steering_attention=float(path),
        athletic_rehearsal_frac=0.12 * level,
        terrain_exposure=0.75 * terrain,
        terrain_height_m=height,
        slope_exposure=0.8 * terrain,
        slope_max_deg=grade,
        cross_stair_blend=terrain if mix else 0.0,
        academy_episode_probability=0.22 * terrain,
        academy_height_up_m=max(0.003, height),
        academy_height_down_m=max(0.003, height * 0.8),
        **{
            "focus_weight_" + k: v
            for k, v in zip(
                ("command", "resilience", "slope", "step", "transition", "control"),
                weights,
            )
        },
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
    trainer = make_trainer(
        env,
        seed=735,
        lr=PPO_LR,
        rollout=32,
        epochs=PPO_EPOCHS,
        minibatches=ppo_minibatches_for_envs(n),
        recurrent=True,
    )

    @jax.jit
    def update(state, packet, norm, lr):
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
        return state, norm, result

    return env, trainer["fresh_weights"], update
