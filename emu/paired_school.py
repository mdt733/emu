"""Two independent foundations. Within each pair only late replay changes."""
from pathlib import Path
import json

from .school import RECIPE, FACULTY_FILENAME, HISTORICAL_DEMO, HISTORICAL_ROWS, load_memory, sha

SEEDS = (735, 736)
BATCH = 4096 * 32
BASE = 916 * BATCH
FINAL = BASE + 320 * BATCH
SCHEMA = "emu_paired_school_v1"
RUNS = {f"{arm}-{seed}": BASE if arm=="base" else FINAL
        for seed in SEEDS for arm in ("base","solo","demo")}
TOTAL = len(SEEDS)*(BASE+2*(FINAL-BASE))


def args_for(root, name):
    run = root/"runs"/name
    arm, seed = name.split("-")
    args = ["train", *RECIPE, "--seed", seed, "--steps", str(RUNS[name]), "--run-dir", str(run)]
    if any((run/"checkpoints").glob("*.pkl")):
        args += ["--resume","auto"]
    elif arm!="base":
        args += ["--resume",str(run.parent/f"base-{seed}"/"checkpoints/final.pkl")]
    return args


def registered(config):
    run = Path(config.run_dir).resolve()
    return run.parent.name=="runs" and (run.parent.parent/"paired-school.json").is_file()


def validate(config, revision, resume):
    run = Path(config.run_dir).resolve()
    root = run.parent.parent
    spec = json.loads((root/"paired-school.json").read_text())
    if (spec["schema"]!=SCHEMA or spec["source"]!=revision or spec["runs"]!=RUNS
            or spec["recipe"]!=list(RECIPE) or spec["examples"]!=HISTORICAL_DEMO
            or run.name not in RUNS or config.steps!=RUNS[run.name]
            or config.seed!=int(run.name.split("-")[1]) or config.envs!=4096
            or config.gen2 or config.physical_profile!="h40-spring-only"
            or config.skill_uphill_profile!="scaffold-transfer" or not config.live_skill_observer):
        raise ValueError("Paired school configuration or lineage mismatch")
    from dataclasses import asdict
    import hashlib
    recipe=asdict(config)
    for key in ("steps","run_dir","resume","device","seed"):
        recipe.pop(key)
    if hashlib.sha256(json.dumps(recipe,sort_keys=True,separators=(",",":")).encode()).hexdigest() != "e91161332e90a18f123ee5aeef6a4350748c60a7fc04d245a98e4ffa906eb58d":
        raise ValueError("Recipe differs from archived B training settings")
    if run.name.startswith("base-"):
        if resume not in ("","auto"):
            raise ValueError("Foundation must start cold")
    else:
        parent=run.parent/f"base-{config.seed}"/"checkpoints/final.pkl"
        seal=json.loads((root/f"base-{config.seed}.json").read_text())
        if (resume not in ("auto",str(parent)) or sha(parent)!=seal["checkpoint"]):
            raise ValueError("Wrong shared foundation")


def options(config, step, meta):
    import numpy as np
    run=Path(config.run_dir).resolve()
    arm=run.name.split("-")[0]
    if step==0 and arm!="base":
        raise ValueError("Missing paired foundation")
    if step:
        expected=f"base-{config.seed}" if step==BASE else run.name
        if meta.get("run_name")!=expected or (arm!="base" and step<BASE):
            raise ValueError("Wrong paired checkpoint")
    weight=.30 if arm=="demo" else 0.
    settings=dict(schema=SCHEMA,arm=arm,seed=config.seed,vary_lift=True,
                  exploration_floor=.10,demo_weight=weight)
    if not weight:
        return settings,None
    path=run.parent.parent/FACULTY_FILENAME
    if sha(path)!=HISTORICAL_DEMO:
        raise ValueError("Teaching file changed")
    obs,actions=load_memory(path)
    if len(obs)!=HISTORICAL_ROWS:
        raise ValueError("Incomplete teaching file")
    return settings,(obs,actions,np.full(len(obs),weight,np.float32))
