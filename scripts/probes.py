"""Unaided physical trials and trace checks for the Gen2 examination."""

import numpy as np
from emu.movement_search import BOUND

HORIZON = 350


def evaluator(
    params,
    norm,
    actor,
    heights,
    commands,
    grades=None,
    kicks=None,
    *,
    gen2_probe=None,
    trail_rows=None,
    return_matrix=False,
    textured=False,
    natural_edges=False,
):
    import jax, jax.numpy as jnp
    from emu.environment import EmuMJXEnv
    from emu.contracts import ROBOT_XML, OBS_SCHEMA_TERRAIN, sensor_observation_contract
    from emu.ppo import make_trainer
    from emu.training_config import PPO_LR

    heights = np.asarray(heights, dtype=np.float32)
    commands = np.asarray(commands, dtype=np.float32)
    worlds = len(heights)
    train = actor["training"]
    sensor = actor["sensor_settings"]
    control = actor["control"]
    vi = control.get("velocity_i") or {}
    env = EmuMJXEnv(
        str(ROBOT_XML),
        num_envs=worlds,
        seed=735,
        max_episode_steps=900 if trail_rows is not None else 700,
        push_max_force_n=0.7,
        observation_schema=OBS_SCHEMA_TERRAIN,
        terrain_step_max_m=0.08,
        unified_capability_focus=True,
        terrain_carpet=True,
        terrain_carpet_prisms=True,
        solver_iterations=train.get("solver_iterations"),
        solver_ls_iterations=train.get("solver_ls_iterations"),
        academy_stream=True,
        academy_height_cap_m=0.15,
        terrain_lesson="coherent-careful",
        attitude_profile=train["attitude_profile"],
        pitch_command_max_deg=float(train["pitch_command_max_deg"]),
        phase_speed_gain=float(control["phase_speed_gain"]),
        science_phase_lowcmd_scale=float(train.get("science_phase_lowcmd_scale", 1.0)),
        velocity_i_ramp_s=float(vi.get("ramp_s", 0.4)),
        velocity_i_multiplier=float(vi.get("multiplier", 1.0)),
        sensor_noise_scale=float(sensor.get("sensor_noise_scale", 0.0)),
        exam_fixture_steps_m=heights,
        exam_fixture_grades_deg=np.zeros(worlds, np.float32)
        if grades is None
        else grades,
        exam_fixture_kicks_mps=np.zeros(worlds, np.float32)
        if kicks is None
        else np.asarray(kicks, np.float32),
        movement_lab_fixture=True,
        gen2_probe=gen2_probe,
        **{k: v for k, v in sensor.items() if k != "sensor_noise_scale"},
    )
    expected = sensor_observation_contract(
        sensor, schema=OBS_SCHEMA_TERRAIN, array_only=True
    )
    if env.sensor_contract != expected:
        raise RuntimeError("Search sensor topology mismatch")
    if trail_rows is not None:
        from emu import trails

        env.trail = trails.fixture(jnp, trail_rows)
        env.exam_fixture_grades = None
    if textured:
        from emu.relief import enable

        env.natural_edges = natural_edges
        enable(env)
    trainer = make_trainer(
        env, seed=735, lr=PPO_LR, rollout=32, epochs=1, minibatches=1
    )
    teacher = dict(
        specialist_mix=0.0,
        athletic_rehearsal_frac=0.0,
        regime_frac_steady=1.0,
        regime_frac_transition=0.0,
        regime_frac_resilience=0.0,
        probe_cmd_vx=0.0,
        probe_cmd_vy=0.0,
        probe_cmd_yaw=0.0,
        probe_push_n=0.0,
        probe_tilt_rad=0.0,
        probe_linvel_mps=0.0,
        probe_angvel_rad_s=0.0,
        probe_joint_rad=0.0,
        terrain_exposure=0.0,
        slope_exposure=0.0,
        academy_episode_probability=0.0,
    )
    packet = env.params_array(teacher)
    if return_matrix:
        if trail_rows is None:
            raise ValueError("Dynamic courses require a trail environment")
        return trainer["evaluate_matrix"], (
            params,
            packet,
            jnp.asarray(norm["mean"]),
            jnp.asarray(norm["std"]),
        )
    if trail_rows is not None:
        return jax.device_get(
            trainer["evaluate_matrix"](
                params,
                packet,
                jnp.asarray(norm["mean"]),
                jnp.asarray(norm["std"]),
                jnp.asarray(commands),
                jnp.ones(worlds, dtype=bool),
                jax.random.PRNGKey(trails.SEED),
                trails.HORIZON,
            )
        )
    target = jnp.asarray(heights > 0)

    def run(
        knots,
        groups,
        lifts,
        seed,
        trace=False,
        *,
        birth_keys=None,
        actor_params=None,
        capture_frames=None,
    ):
        knots = np.asarray(knots, dtype=np.float32)
        groups = np.asarray(groups, dtype=np.int32)
        lifts = np.asarray(lifts, dtype=np.float32)
        if (
            knots.shape != (worlds, 9, 6)
            or not np.isfinite(knots).all()
            or np.max(np.abs(knots)) > BOUND + 1e-6
            or groups.shape != (worlds,)
            or np.min(groups) < 0
            or np.max(groups) >= worlds
            or lifts.shape != (worlds,)
            or np.min(lifts) < 0.012 - 1e-6
            or np.max(lifts) > 0.08 + 1e-6
        ):
            raise ValueError("Invalid search command packet")
        import faulthandler

        faulthandler.dump_traceback_later(900, exit=True)
        try:
            result = trainer["evaluate_matrix"](
                params if actor_params is None else actor_params,
                packet,
                jnp.asarray(norm["mean"]),
                jnp.asarray(norm["std"]),
                jnp.asarray(commands),
                target,
                jax.random.PRNGKey(seed),
                HORIZON,
                mechanical_trace=trace,
                lab_residuals=jnp.asarray(knots),
                lab_reset_groups=jnp.asarray(groups),
                lab_lifts=jnp.asarray(lifts),
                lab_trace=trace,
                lab_birth_keys=None
                if birth_keys is None
                else jnp.asarray(birth_keys, dtype=jnp.uint32),
                lab_capture_frames=None
                if capture_frames is None
                else jnp.asarray(capture_frames, dtype=jnp.int32),
            )
            if capture_frames is not None:
                # Keep the complete MJX state on-device for reverse learning.
                bank = result.pop("captured_state")
                jax.block_until_ready(bank)
                result = jax.device_get(result)
                result["captured_state"] = bank
            else:
                result = jax.device_get(result)
        finally:
            faulthandler.cancel_dump_traceback_later()
        if not np.allclose(result["actual_lip_m"], heights, atol=0.0005, rtol=0):
            raise RuntimeError("Search fixture measured incorrectly")
        expected_grade = np.zeros(worlds) if grades is None else grades
        if not np.allclose(
            result["actual_grade_deg"], expected_grade, atol=0.30, rtol=0
        ):
            raise RuntimeError("Search grade measured incorrectly")
        return result

    run.env = env
    run.packet = packet
    return run


GATES = (
    "survived",
    "lead_foot_top",
    "both_feet_top_five",
    "lab_near_traversal",
    "traversed_5frame",
    "completed_destination",
)


def outcome(result, i):
    return dict(
        **{k: int(result[k][i]) for k in GATES},
        best_forward_progress_m=float(result["best_forward_progress_m"][i]),
        speed_mae_mps=float(result["speed_mae_mps"][i]),
        first_both_frame=int(result["first_both_foot_frame"][i]),
    )


def trace_safe(tr, i):
    valid = np.asarray(tr["valid"][:, i], bool)
    if not valid.any() or not np.all(valid):
        return False
    torque = np.asarray(tr["torque_nm"][:, i])
    lim = np.asarray(tr["torque_limit_nm"][:, i])
    obs = tr["actor_obs"][:, i]
    action = tr["actor_action"][:, i]
    return (
        np.isfinite(obs).all()
        and np.isfinite(action).all()
        and np.isfinite(torque).all()
        and np.all(np.abs(torque) <= lim + 1e-4)
        and np.max(np.abs(action)) <= 1.00001
        and np.max(np.abs(tr["actual_wrench"][:, i])) <= 1e-6
    )


def approach_metrics(tr, i):
    valid = np.asarray(tr["valid"][:, i], bool)
    contact = np.flatnonzero(np.any(tr["target_contact"][:, i], axis=1) & valid)
    # Measure only live pre-contact frames on the approach side of the seam.
    before = np.arange(len(valid)) < (contact[0] if len(contact) else len(valid))
    before &= valid & (tr["root_xyz"][:, i, 0] < 1.0)
    vx = np.asarray(tr["root_vx"][:, i])[before]
    # No fake zero-speed observation if there were no eligible frames.
    return dict(
        approach_frames=len(vx),
        approach_peak_vx=float(vx.max()) if len(vx) else "",
        approach_tail_vx=float(vx[-10:].mean()) if len(vx) else "",
        first_contact_frame=int(contact[0]) if len(contact) else -1,
    )
