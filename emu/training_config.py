"""One source-pinned, 360-input prism training configuration.

The public CLI exposes experiment-level teaching choices. Trainer internals
receive one complete serialized TrainingConfig, and the modern cold foundation
is a 20M-step teaching stage rather than a separate older network/profile.
The current run recipe uses continuously updated observation normalization;
historical frozen-normalizer experiments remain in their original Git commits.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields as dataclass_fields, replace
from pathlib import Path

from .contracts import (COMBO_P, PHASE_RATE_MAX_HZ, RECOVERY_TILT_MAX_DEG, RECOVERY_POSITION_MAX_M,
                        RECOVERY_LINVEL_MAX_MPS, RECOVERY_ANGVEL_MAX_RAD_S, RECOVERY_JOINT_MAX_DEG)
from .ppo import PPO_DOCTRINE
from .contracts import (OBS_SCHEMA_TERRAIN, SENSOR_SETTINGS_DEFAULTS,
                        sensor_observation_contract)


# Current EMU doctrine. These are intentionally not experiment knobs: every
# supported training profile uses the same values. A future experiment should
# promote one back into TrainingConfig only when it genuinely needs to vary.
FOUNDATION_STEPS = 20_000_000
# Stable learner shape, with no age-specific source-handoff constants.
ROLLOUT_STEPS = 32
PPO_EPOCHS = 4
PPO_MINIBATCHES = 8


def ppo_minibatches_for_envs(envs: int) -> int:
    """4k research classroom: preserve the 2048-world minibatch size."""
    return 16 if envs == 4096 else PPO_MINIBATCHES
PPO_LR = 2e-4
PPO_ENTROPY_COST = 0.002
PPO_VALUE_COST = 0.5
LOG_EVERY_UPDATES = 10
CHECKPOINT_EVERY_UPDATES = 20
SNAPSHOT_EVERY_STEPS = 2_000_000
SNAPSHOT_KEEP = 10
# Shared signed ordinary terrain remains <=4cm during school, while
# independent uphill/downhill Academy can earn the aspirational 5.5cm.
SCHOOL_ORDINARY_STEP_CAP_M = 0.040
PROFILE_PERFORMANCE = True
MAX_EPISODE_STEPS = 700
FRONTIER_GROWTH_FRAC = 0.0015
FRONTIER_RETREAT_FRAC = 0.0040
FRONTIER_SENSOR_SAFETY = 4.0
OBS_NORM_MODE = "continuous"
PPO_TARGET_KL = 0.05
PPO_LR_SCALE_MIN = 0.01
PPO_LR_SCALE_INIT = 0.25
PPO_LR_SCALE_MAX = 4.0
PPO_LR_ADJUST = 1.5
EVAL_EVERY_STEPS = 60_000_000
EVAL_HORIZON = 350
EVAL_SEED = 1701
EVAL_COHORTS = 1
FINAL_EVAL_COHORTS = 2
FIELD_HALF_LIFE_STEPS = 20_000_000
SENSOR_NOISE_SCALE = 1.5


DOCTRINE = {
    # Fixed PPO algorithm/network doctrine owned by ppo.py.
    **PPO_DOCTRINE,
    # PPO / rollout shape.
    "FOUNDATION_STEPS": FOUNDATION_STEPS,
    "ROLLOUT_STEPS": ROLLOUT_STEPS,
    "PPO_EPOCHS": PPO_EPOCHS,
    "PPO_MINIBATCHES": PPO_MINIBATCHES,
    "PPO_LR": PPO_LR,
    "PPO_ENTROPY_COST": PPO_ENTROPY_COST,
    "PPO_VALUE_COST": PPO_VALUE_COST,
    "PPO_TARGET_KL": PPO_TARGET_KL,
    "PPO_LR_SCALE_MIN": PPO_LR_SCALE_MIN,
    "PPO_LR_SCALE_INIT": PPO_LR_SCALE_INIT,
    "PPO_LR_SCALE_MAX": PPO_LR_SCALE_MAX,
    "PPO_LR_ADJUST": PPO_LR_ADJUST,
    # Runtime / evaluation cadence.
    "LOG_EVERY_UPDATES": LOG_EVERY_UPDATES,
    "CHECKPOINT_EVERY_UPDATES": CHECKPOINT_EVERY_UPDATES,
    "SNAPSHOT_EVERY_STEPS": SNAPSHOT_EVERY_STEPS,
    "SNAPSHOT_KEEP": SNAPSHOT_KEEP,
    "SCHOOL_ORDINARY_STEP_CAP_M": SCHOOL_ORDINARY_STEP_CAP_M,
    "PROFILE_PERFORMANCE": PROFILE_PERFORMANCE,
    "MAX_EPISODE_STEPS": MAX_EPISODE_STEPS,
    "EVAL_EVERY_STEPS": EVAL_EVERY_STEPS,
    "EVAL_HORIZON": EVAL_HORIZON,
    "EVAL_SEED": EVAL_SEED,
    "EVAL_COHORTS": EVAL_COHORTS,
    "FINAL_EVAL_COHORTS": FINAL_EVAL_COHORTS,
    # Fixed curriculum / field doctrine.
    "FRONTIER_GROWTH_FRAC": FRONTIER_GROWTH_FRAC,
    "FRONTIER_RETREAT_FRAC": FRONTIER_RETREAT_FRAC,
    "FRONTIER_SENSOR_SAFETY": FRONTIER_SENSOR_SAFETY,
    "FIELD_HALF_LIFE_STEPS": FIELD_HALF_LIFE_STEPS,
    "SENSOR_NOISE_SCALE": SENSOR_NOISE_SCALE,
    "OBS_NORM_MODE": OBS_NORM_MODE,
    # Shared physical / geometric contracts recorded with every run.
    "COMBO_P": COMBO_P,
    "PHASE_RATE_MAX_HZ": PHASE_RATE_MAX_HZ,
    "RECOVERY_TILT_MAX_DEG": RECOVERY_TILT_MAX_DEG,
    "RECOVERY_POSITION_MAX_M": RECOVERY_POSITION_MAX_M,
    "RECOVERY_LINVEL_MAX_MPS": RECOVERY_LINVEL_MAX_MPS,
    "RECOVERY_ANGVEL_MAX_RAD_S": RECOVERY_ANGVEL_MAX_RAD_S,
    "RECOVERY_JOINT_MAX_DEG": RECOVERY_JOINT_MAX_DEG,
}


def training_sensor_contract(config) -> dict:
    """One source-pinned, array-only physical 360-input sensor identity."""
    if config.observation_schema != OBS_SCHEMA_TERRAIN:
        raise ValueError('Only physical terrain_360 training is supported')
    settings=dict(SENSOR_SETTINGS_DEFAULTS)
    settings['sensor_noise_scale']=SENSOR_NOISE_SCALE
    return sensor_observation_contract(settings)


def doctrine_dict() -> dict[str, object]:
    """Stable runtime constants recorded beside each run for provenance."""
    return dict(DOCTRINE)


@dataclass(frozen=True)
class TrainingConfig:
    # Runtime / PPO shape.
    steps: int = 30_000_000
    envs: int = 2048
    seed: int = 733
    device: str = "auto"
    run_dir: str = ""
    resume: str = ""
    observation_schema: str = OBS_SCHEMA_TERRAIN  # the only actor
    # Source-pinned experimental physics: None keeps robot.xml defaults.
    solver_iterations: int | None = None
    solver_ls_iterations: int | None = None
    physical_profile: str = "h40-spring-only"  # single current robot; XML hash pinned in checkpoint

    # Tunable PPO economics. Original doctrine values are the defaults;
    # only an explicitly versioned experiment changes them. Rollout length,
    # network structure and optimiser algorithm remain fixed contracts.
    ppo_lr: float = PPO_LR
    ppo_entropy_cost: float = PPO_ENTROPY_COST
    ppo_value_cost: float = PPO_VALUE_COST

    # Physical model / task distribution.
    push_max_force_n: float | None = None
    vx_hi_max: float = 0.45
    vx_lo_min: float = -0.15
    vy_max_mps: float = 0.18
    yaw_max_rad_s: float = 1.20
    phase_speed_gain: float = 0.0
    combo_mix_frac: float = 0.0
    combo_probe_frac: float = 0.08

    # Optional robot/hardware manufacturing variation. Real prisms, not a
    # tilted plane or synthesized gravity, always own terrain geometry.
    domain_randomization: bool = False
    domain_robot_radius: float = 0.0
    domain_hardware_radius: float = 0.0

    # v5016 opt-in motor-effort teaching hypothesis (NOT hardware truth).
    # Zero preserves the v5015 reward exactly. A small positive value pays
    # less for repeated nominal overload and gross shaft-motion effort.
    # Compare only against a matched no-guidance branch after physics exams.
    motor_guidance_weight: float = 0.0

    # Current H40 stores real-prism terrain difficulty in the same source-pinned
    # configuration: zero means flat exposure, not a retired finite platform.
    # The physical four-tile topology is always present.
    terrain_step_max_m: float = 0.0
    # v5023 overnight: off=historical sampling, speed=matched speed × ledge
    # coverage, foothold=same sampling plus first physical upper-foot touchdown.
    # Contract is saved with the checkpoint, never inferred from a run name.
    unified_capability_focus: bool = False  # single shared-policy six-cohort director
    foundation_steps: int = FOUNDATION_STEPS
    foundation_mix: str = 'main'  # main, command-heavy, curious
    fixed_eval_every_steps: int = EVAL_EVERY_STEPS
    teaching_schedule: str = 'balanced'  # balanced, staged, terrain-early
    velocity_i_ramp_s: float = 0.4
    velocity_i_multiplier: float = 1.0  # 1 means off
    growth_recipe: str = 'legacy'  # control or restored mature main-style learning
    retention_share: float = 0.0  # dynamic core rehearsal, NOT static survival
    terrain_lesson: str = 'mixed'  # coherent STEP/SLOPE tasks are an isolated treatment
    temporal_vx_reward_share: float = 0.0  # v5030 B, 0=bitwise original tracking
    # v5047 one isolated slow-balance teaching hypothesis; 0 keeps old sampler.
    stillness_birth_frac: float = 0.0
    # v5051 controlled *training* science: default preserves parent economics.
    # All are in checkpoint configuration identity, not deployment inputs.
    science_gate_mode: str = "legacy"  # legacy / zero-only / off
    science_phase_lowcmd_scale: float = 1.0  # clock at 0 request, 0..1
    science_phase_sync_strength: float = 1.0  # organic lift shaping, 0..1
    science_crouch_allowance_m: float = 0.0  # only STEP-focused worlds
    science_stride_efficiency_weight: float = 0.0  # bounded useful-distance proxy
    science_supported_cross_bonus: float = 0.0  # one-time authentic lip crossing
    science_foothold_bonus: float = 0.0  # authentic first upper foothold
    science_bilateral_support_bonus: float = 0.0  # 5-frame both-feet top support
    science_followthrough_bonus: float = 0.0  # 50cm post-transfer heading-controlled travel
    science_sensor_teacher_bonus: float = 0.0  # sensor-visible upper foothold
    # v5052 stair task: separate destination-style progress from velocity tracking.
    science_step_goal_weight: float = 0.0  # bounded real forward motion, Academy only
    science_step_velocity_relief: float = 0.0  # Academy-only speed-tracking relief [0,1]
    gen2: bool = False  # Reserved in schema 9. Coach-735 used the scaffold curriculum.
    science_step_approach_m: float = 0.0  # Academy birth metres before next physical 1m lip; 0=legacy
    science_step_finish_on_transfer: bool = False  # v5054: absorbing success + reset after real two-foot climb
    force_program: str = 'aggressive'  # matched gentle vs high-push experiments
    # Post-Pinnacle science switches: default values reproduce the released 260M source.
    science_step_promotion_mm: float = 0.0  # zero = max(1mm, 18%) rule
    science_step_retreat_mm: float = 0.0    # zero = 0.82 multiplier
    science_step_min_attempts: int = 4     # per direction / near or easy
    # Single from-birth teacher: finished first-life uphill survival AND
    # physically supported crossing must both authorise Academy expansion.
    # Persisted as run identity; never inferred from experiment folder name.
    stair_survival_curriculum: bool = False
    # Streaming three-platform teaching from scratch; share ramps through births.
    terrain_carpet: bool = False  # H40 requires true 2x2 one-metre tile terrain
    terrain_carpet_prisms: bool = False  # H40 requires eight physical convex prisms
    carpet_transition_cap_deg: float = 3.0  # degree-bound for smoothly changing local gradients
    academy_stream: bool = False  # streamed lessons on the shared 2x2 prism world
    academy_intro_steps: int = 60_000_000
    academy_intro_share: float = 0.10
    academy_start_steps: int = 80_000_000
    academy_ramp_steps: int = 20_000_000
    academy_max_share: float = 0.50
    academy_height_cap_m: float = 0.150
    academy_course_episode_frames: int = 1200  # 24s streaming lessons; other roles 14s
    # Next-school research, off by default; age changes episode dose ONLY.
    cross_specialty_stairs: bool = False
    cross_specialty_stairs_start_steps: int = 90_000_000
    cross_specialty_stairs_ramp_steps: int = 20_000_000
    mission_refreshers: bool = False  # one explicitly pinned programme per cold run
    live_skill_observer: bool = False  # read-only, no teacher feedback
    skill_reference_recovery_share: float = 0.0  # fraction of mature resilience births
    skill_practice_recovery_share: float = 0.0  # separate fixed-budget practice
    skill_adaptive_recovery: bool = False  # uniform practice unless enabled
    skill_uphill_reference_share: float = 0.
    skill_uphill_practice_share: float = 0.
    skill_uphill_stage: str = 'none'
    skill_adaptive_uphill: bool = False
    skill_uphill_profile: str = 'ladder'
    skill_novice_fall_relief: bool = False

    # One executable 360-input prism trainer. Old attitude profiles live in Git.
    attitude_profile: str = "v5015"
    pitch_command_max_deg: float = 8.0214

    # Curriculum / physical frontier.
    fall_target: float | None = None
    difficulty_base_step: float | None = None
    regime_command_frac: float | None = None
    athletic_rehearsal_frac: float = 0.0
    open_frontier: bool = False
    frontier_vx_hi_safety: float = 1.0
    frontier_vx_lo_safety: float = 0.45
    frontier_vy_safety: float = 0.45
    frontier_yaw_safety: float = 3.0
    frontier_combo_safety: float = 1.60
    frontier_push_safety_n: float = 3.0

    # Observation normalisation / PPO health.
    freeze_obs_norm_after_steps: int = 0
    allow_rollback: bool = True

    # Capability-field teaching.  These are the deliberately narrow experiment
    # surface for v5013: dose, family, evidence feedback, and schedule.  They
    # are config (not doctrine) because the tournament intentionally varies them.
    capability_field_mode: str = "off"
    field_max_influence: float = 0.65
    field_teach_nodes: bool = True
    field_teach_edges: bool = True
    field_teach_recovery: bool = True
    field_evidence_from_taught: bool = True
    field_influence_start_steps: int = 10_000_000
    field_influence_full_steps: int = 20_000_000
    field_influence_fade_start_steps: int = 0
    field_influence_zero_steps: int = 0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TrainingConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        expected = {f.name for f in dataclass_fields(cls)}
        missing, extra = expected - set(data), set(data) - expected
        # No source-pinned v5045 run can accept an incomplete historical
        # config: re-creating defaults would change teacher and sensor meaning.
        if missing or extra:
            raise ValueError(
                f"training config keys mismatch: missing={sorted(missing)} "
                f"extra={sorted(extra)}")
        return cls(**data)

    @classmethod
    def load_research_ancestor(cls, path: Path) -> "TrainingConfig":
        """Read an older, separately authenticated parent's complete recipe.

        The new survival-school flag did not exist in v1/V2/main research
        checkpoints. Its precise historical value was OFF; accept only
        this one known field omission for explicit external research forks.
        Same-run recovery still uses strict load() with no missing keys.
        """
        data=json.loads(path.read_text(encoding="utf-8"))
        expected={f.name for f in dataclass_fields(cls)}
        keys=set(data)
        old_development={'cross_specialty_stairs',
                         'cross_specialty_stairs_start_steps',
                         'cross_specialty_stairs_ramp_steps'}
        old_survival={'stair_survival_curriculum'}
        missing=expected-keys
        # Accept only identified historical absent OFF fields in an
        # explicitly authenticated external research ancestor; strict
        # same-run load() still requires every serialized setting.
        old_refresher={'mission_refreshers'}
        historical=(set(),old_survival,old_development,
                    old_development|old_survival)
        historical=(*historical,*(x|old_refresher for x in historical))
        old_observer={'live_skill_observer'}
        historical=(*historical,*(x|old_observer for x in historical))
        old_reference={'skill_reference_recovery_share'}
        historical=(*historical,*(x|old_reference for x in historical))
        old_practice={'skill_practice_recovery_share','skill_adaptive_recovery'}
        historical=(*historical,*(x|old_practice for x in historical))
        old_uphill={'skill_uphill_reference_share','skill_uphill_practice_share','skill_uphill_stage'}
        historical=(*historical,*(x|old_uphill for x in historical))
        old_uphill_adaptive={'skill_adaptive_uphill'}
        historical=(*historical,*(x|old_uphill_adaptive for x in historical))
        old_uphill_profile={'skill_uphill_profile'}
        historical=(*historical,*(x|old_uphill_profile for x in historical))
        # Explicit ancestor forks only. Strict same-run loading is unchanged.
        historical=(*historical,*(x|{'skill_novice_fall_relief'} for x in historical))
        historical=(*historical,*(x|{'gen2'} for x in historical))
        if not (keys-expected) and missing in historical:
            data={**data,**{k:getattr(cls,k) for k in missing}}
        elif keys != expected:
            raise ValueError(
                f"research ancestor config keys mismatch: "
                f"missing={sorted(expected-keys)} extra={sorted(keys-expected)}")
        return cls(**data)


# These are run identity / motor-contract parameters, not experiment knobs.
# Algorithm-independent aspects (physical commands, teaching, curriculum,
# normalisation) are otherwise modifiable via TrainingConfig fields.
def _runtime(*, run_dir: Path, steps: int, seed: int, device: str, envs: int, resume: Path | None) -> dict:
    return dict(
        run_dir=str(run_dir), steps=int(steps), seed=int(seed),
        device=str(device), envs=int(envs),
        resume=str(resume) if resume is not None else "",
    )


def prism_base_config(*, run_dir: Path, steps: int, seed: int, device: str, envs: int,
                      resume: Path | None) -> TrainingConfig:
    """Shared physical/curriculum defaults before the user's experiment knobs."""
    return replace(
        TrainingConfig(), **_runtime(run_dir=run_dir, steps=steps, seed=seed, device=device, envs=envs, resume=resume),
        freeze_obs_norm_after_steps=25_000_000,
        difficulty_base_step=0.0024,
        vx_hi_max=0.60, vx_lo_min=-0.20, vy_max_mps=0.22, yaw_max_rad_s=1.50,
        phase_speed_gain=1.25, regime_command_frac=0.85,
        push_max_force_n=3.2,
        open_frontier=True,
        athletic_rehearsal_frac=0.10, combo_mix_frac=0.88, combo_probe_frac=0.12,
        frontier_vx_hi_safety=1.20, frontier_vx_lo_safety=0.60,
        frontier_vy_safety=0.60, frontier_yaw_safety=4.50,
        frontier_combo_safety=2.00, frontier_push_safety_n=3.2,
        fall_target=0.34,
        capability_field_mode='shadow',
        field_influence_start_steps=FOUNDATION_STEPS, field_influence_full_steps=30_000_000,
    )

# Exact resumed-run configuration matching (also used by a standalone run).
def verify_existing_phase_config(
        run_dir: Path, expected, *, allow_target_extension: bool = False) -> None:
    """Refuse a same-path continuation with a different physical/learning contract.

    A perfectly valid schema-9 checkpoint can still be from a different seed,
    env count, field teacher or hidden physical distribution. Prevent accidental
    reuse before `resolve_target_checkpoint` decides that an old phase is done.
    Hardware choice, source checkout location and resume pathname are not
    learning-contract parameters and may legitimately differ on restart.
    """
    ck = run_dir / 'checkpoints'
    if not ck.is_dir() or not any(ck.glob('*.pkl')):
        return

    cfg_path = run_dir / 'training_config.json'
    if not cfg_path.is_file():
        raise RuntimeError(f'Found checkpoints in {run_dir} without training_config.json; refusing ambiguous lineage reuse')
    actual = asdict(TrainingConfig.load(cfg_path))
    wanted = asdict(expected)
    if allow_target_extension:
        if wanted['steps'] <= actual['steps']:
            raise RuntimeError('extended run target must strictly increase')
        actual.pop('steps',None)
        wanted.pop('steps',None)
    for ignored in ('resume', 'device', 'run_dir'):
        actual.pop(ignored, None)
        wanted.pop(ignored, None)
    differing = {key: (actual.get(key), wanted[key]) for key in wanted if actual.get(key) != wanted[key]}
    if differing:
        raise RuntimeError(f'Existing phase {run_dir.name} has a different training configuration: {differing}. '
                           'Use the original options, or choose a fresh --root; do not mix checkpoint lineages.')
