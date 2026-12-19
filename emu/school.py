"""Gen2 curriculum, stage boundaries and checkpoint lineage."""

from pathlib import Path
import hashlib
import json

BATCH = 4096 * 32
FOUNDATION = 916 * BATCH
REPLAY = 1236 * BATCH
FINAL = 1476 * BATCH
STAGES = {"base": FOUNDATION, "demo": REPLAY, "coach": FINAL}
HEIGHTS = (28, 40, 48, 56, 64, 80)
SPEEDS = (0.10, 0.16, 0.25, 0.40, 0.45)
DEMONSTRATIONS = Path(__file__).resolve().parents[1] / "school/targeted-climbs-v1.npz"
LIBRARY_CAP = 7944
HISTORICAL_DEMO = "6a2ef5bc3c5fa9ba99c512105500fcc6362eaaa1ec9dcf5c96f1ff6197718a86"
HISTORICAL_ROWS = 7944
RECIPE = (
    "--profile",
    "sim2real",
    "--envs",
    "4096",
    "--device",
    "cuda",
    "--pitch-deg",
    "8",
    "--terrain-actor",
    "--terrain-step-max-m",
    ".055",
    "--unified-capabilities",
    "--terrain-carpet",
    "--carpet-prisms",
    "--carpet-transition-cap-deg",
    "3",
    "--academy-stream",
    "--stair-survival-curriculum",
    "--terrain-lesson",
    "coherent-careful",
    "--foundation-steps",
    "20000000",
    "--foundation-mix",
    "main",
    "--growth-recipe",
    "main-mature",
    "--teaching-schedule",
    "terrain-early",
    "--force-program",
    "gentle",
    "--athletic-rehearsal-share",
    ".15",
    "--retention-share",
    ".30",
    "--academy-intro-steps",
    "60000000",
    "--academy-start-steps",
    "80000000",
    "--academy-ramp-steps",
    "20000000",
    "--academy-intro-share",
    ".10",
    "--academy-max-share",
    ".28",
    "--academy-height-cap-m",
    ".055",
    "--academy-course-episode-frames",
    "1200",
    "--fixed-eval-every-steps",
    "0",
    "--science-step-goal-weight",
    ".12",
    "--science-step-velocity-relief",
    ".55",
    "--science-step-approach-m",
    ".22",
    "--science-bilateral-support-bonus",
    "6",
    "--science-followthrough-bonus",
    "7",
    "--live-skill-observer",
    "--skill-reference-recovery-share",
    ".50",
    "--skill-practice-recovery-share",
    ".25",
    "--skill-uphill-reference-share",
    ".25",
    "--skill-uphill-practice-share",
    ".25",
    "--skill-uphill-profile",
    "scaffold-transfer",
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def load_memory(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        obs = np.asarray(z["obs"], np.float32)
        act = np.asarray(z["action"], np.float32)
    if (
        obs.ndim != 2
        or obs.shape[1] != 360
        or act.shape != (len(obs), 6)
        or len(obs) > LIBRARY_CAP
        or not np.isfinite(obs).all()
        or not np.isfinite(act).all()
        or np.max(np.abs(act), initial=0.0) > 1.00001
    ):
        raise RuntimeError("Invalid demonstration arrays")
    return obs, act


def examples():
    if sha(DEMONSTRATIONS) != HISTORICAL_DEMO:
        raise ValueError("Demonstration library changed")
    obs, actions = load_memory(DEMONSTRATIONS)
    if len(obs) != HISTORICAL_ROWS:
        raise ValueError("Incomplete demonstrations")
    return obs, actions


def plan(seed, revision):
    return dict(
        schema="emu-school-1",
        source=revision,
        seed=seed,
        recipe=list(RECIPE),
        examples=HISTORICAL_DEMO,
        stages=STAGES,
    )


def registered(config):
    run = Path(config.run_dir)
    return run.parent.name == "runs" and (run.parent.parent / "school.json").is_file()


def parent(stage, seed):
    prior = {"demo": "base", "coach": "demo"}.get(stage)
    return f"{prior}-{seed}" if prior else None


def validate(config, revision, resume):
    from dataclasses import asdict

    run = Path(config.run_dir).resolve()
    root = run.parent.parent
    stage = run.name.split("-")[0]
    if (
        json.loads((root / "school.json").read_text()) != plan(config.seed, revision)
        or stage not in STAGES
        or run.name != f"{stage}-{config.seed}"
        or config.steps != STAGES[stage]
        or config.physical_profile != "h40-spring-only"
    ):
        raise ValueError("School manifest, stage or physical profile mismatch")
    recipe = asdict(config)
    for k in ("steps", "run_dir", "resume", "device", "seed"):
        recipe.pop(k)
    digest = hashlib.sha256(
        json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != "e91161332e90a18f123ee5aeef6a4350748c60a7fc04d245a98e4ffa906eb58d":
        raise ValueError("Training options differ from the Coach-735 recipe")
    prior = parent(stage, config.seed)
    if not prior:
        if resume not in ("", "auto"):
            raise ValueError("Foundation starts from random weights")
        return
    checkpoint = run.parent / prior / "checkpoints/final.pkl"
    receipt = json.loads((root / (prior + ".json")).read_text())
    if (
        resume not in ("auto", str(checkpoint))
        or sha(checkpoint) != receipt["checkpoint"]
    ):
        raise ValueError("Unexpected parent checkpoint")


def options(config, step, meta):
    import numpy as np

    name = Path(config.run_dir).name
    stage = name.split("-")[0]
    prior = parent(stage, config.seed)
    start = STAGES[prior.split("-")[0]] if prior else 0
    if step < start or (
        step and meta.get("run_name") != (prior if step == start else name)
    ):
        raise ValueError("Invalid stage transition")
    settings = dict(
        schema="emu-school-1",
        arm=stage,
        seed=config.seed,
        vary_lift=True,
        exploration_floor=0.10,
        demo_weight=0.0 if stage == "base" else 0.30,
    )
    if stage == "base":
        return settings, None
    obs, actions = examples()
    return settings, (obs, actions, np.full(len(obs), 0.30, np.float32))


def record_practice(run, step, metrics):
    """Count delivered practice frames. The reference and ordinary worlds are excluded."""
    import numpy as np

    practice = np.asarray(metrics["skill_uphill_id"]) >= 6
    speed = np.asarray(metrics["target_cmd_vx"])[practice]
    counts = [int(np.count_nonzero(np.abs(speed - v) < 1e-5)) for v in SPEEDS]
    if sum(counts) != len(speed):
        raise ValueError("Unexpected practice command")
    path = run / "practice.csv"
    with path.open("a") as f:
        if not f.tell():
            print("step,v10,v16,v25,v40,v45", file=f)
        print(step, *counts, sep=",", file=f)
