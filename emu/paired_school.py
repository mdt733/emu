"""Matched continuations of two replay students. Both use the same height and speed grids."""
from pathlib import Path
import json

from .school import RECIPE, FACULTY_FILENAME, HISTORICAL_DEMO, HISTORICAL_ROWS, load_memory, sha

SEEDS = (735, 736)
BATCH = 4096 * 32
BASE = 1236 * BATCH
FINAL = BASE + 240 * BATCH
SCHEMA = "emu_paired_transfer_v1"
SOURCE = "a69961630b0676ec7077cda38ba6b3df3818bb38"
STUDY = "emu-gen2-" + SOURCE[:12]
CHECKPOINTS = {
    735: "6800d217c8feeca6acac646cd5a6dce720fac1285056bb7674fc2dffa66e1b35",
    736: "8110df4b9385ef4822b1cbe28ab0ed7ca8ba3fae696cb6c7f48ed826a83e9396",
}
ACTORS = {
    "demo-735": "e40cf56c95697c46caa8764dccde16d9b99e890ba53c779a94cbad3733cc9b20",
    "demo-736": "b7616da39f51aecfdc0b19dced09cfd4e0020e1339a3e92f53a921cb6bcbe929",
}
HEIGHTS = (28, 40, 48, 56, 64, 80)
SPEEDS = {arm: [.10,.16,.25,.40,.45] for arm in ("fixed","coach")}
RUNS = {f"{arm}-{seed}": FINAL for seed in SEEDS for arm in SPEEDS}
TOTAL = len(RUNS)*(FINAL-BASE)


def parent_path(root,seed):
    return root.parent/STUDY/"runs"/f"demo-{seed}"/"checkpoints/final.pkl"


def check_parents(root):
    for seed in SEEDS:
        parent=parent_path(root,seed)
        actor=root.parent/STUDY/f"demo-{seed}.emupolicy"
        for path in (parent,parent.parent.parent/"training_config.json",actor):
            if not path.is_file():
                raise FileNotFoundError(f"Restore the original paired study file {path}. The ZIP omits PPO checkpoints.")
        if sha(parent)!=CHECKPOINTS[seed] or sha(actor)!=ACTORS[actor.stem]:
            raise ValueError(f"Unexpected demo-{seed} checkpoint or actor in {root.parent/STUDY}")


def args_for(root, name):
    run = root/"runs"/name
    arm, seed = name.split("-")
    args = ["train", *RECIPE, "--seed", seed, "--steps", str(RUNS[name]), "--run-dir", str(run)]
    if any((run/"checkpoints").glob("*.pkl")):
        args += ["--resume","auto"]
    else:
        args += ["--research-parent-source",SOURCE,"--research-parent-sha256",CHECKPOINTS[int(seed)],
                 "--resume",str(parent_path(root,seed))]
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
    parent=parent_path(root,config.seed)
    if resume not in ("auto",str(parent)) or sha(parent)!=CHECKPOINTS[config.seed]:
        raise ValueError("Wrong demo parent")


def options(config, step, meta):
    import numpy as np
    run=Path(config.run_dir).resolve()
    arm=run.name.split("-")[0]
    expected=f"demo-{config.seed}" if step==BASE else run.name
    if step<BASE or meta.get("run_name")!=expected:
        raise ValueError("Wrong paired checkpoint")
    weight=.30
    settings=dict(schema=SCHEMA,arm=arm,seed=config.seed,vary_lift=True,
                  practice_heights_mm=list(HEIGHTS),practice_speeds_mps=SPEEDS[arm],exploration_floor=.10,demo_weight=weight)
    path=run.parent.parent/FACULTY_FILENAME
    if sha(path)!=HISTORICAL_DEMO:
        raise ValueError("Teaching file changed")
    obs,actions=load_memory(path)
    if len(obs)!=HISTORICAL_ROWS:
        raise ValueError("Incomplete teaching file")
    return settings,(obs,actions,np.full(len(obs),weight,np.float32))

def record_practice(run,step,metrics):
    """Count delivered practice frames. The reference and ordinary worlds are excluded."""
    import numpy as np
    practice=np.asarray(metrics["skill_uphill_id"])>=6
    speed=np.asarray(metrics["target_cmd_vx"])[practice]
    counts=[int(np.count_nonzero(np.abs(speed-v)<1e-5)) for v in SPEEDS["fixed"]]
    if sum(counts)!=len(speed):
        raise ValueError("Unexpected practice command")
    path=run/"practice.csv"
    with path.open("a") as f:
        if not f.tell():
            print("step,v10,v16,v25,v40,v45",file=f)
        print(step,*counts,sep=",",file=f)
