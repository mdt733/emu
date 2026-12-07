"""Source-pinned matched continuation of the 260M consolidated learner."""
from pathlib import Path
from dataclasses import asdict
import os
from emu.school import MODEL, RECIPE, sha, read, load_memory, validate_recipe

SCHEMA="momentum_school_v1"
SOURCE="3784ae75694df77c425266cd0440e2c635ab5190"
PARENT_STUDY="consolidated-school-v2-3784ae75694d"
PARENT_NAME="school-s9701"
PARENT_STEP=260046848
PARENT_CHECKPOINT="ece8c6c3039b16043e152552a323e5bc99ca46b00ca0a9967e7e194f76bddb9c"
PARENT_ACTOR="c25270042d83055288832f6431d3ffca8c116c9db6109fa5883abab490d2eb93"
PARENT_MEMORY="a1da592af5e5e4a81c41ffccb3e9bfad06bbf21a102352e521b9299d077f300f"
WORLDS=4096
ROLLOUT=32
UPDATES=458
TARGET=PARENT_STEP+UPDATES*WORLDS*ROLLOUT
SEED=9701
STUDENTS=tuple(f"{a}-s{SEED}" for a in "ABCD")
HEIGHTS=(32,48,60,72,80,100)
EXAM_SEEDS=(9910,9911)
SPEED_SEEDS=(70611,70612)
RESULT="results-momentum-school-v1.zip"
ARMS={
 "A":dict(speeds=[.10,.16,.25],approaches=[.18,.22,.28],fresh=False),
 "B":dict(speeds=[.25,.35,.45,.50],approaches=[.18,.22,.28],fresh=False),
 "C":dict(speeds=[.25,.35,.45,.50,.65],approaches=[.28,.38,.48],fresh=False),
 "D":dict(speeds=[.25,.35,.45,.50,.65],approaches=[.28,.38,.48],fresh=True),
}

def registered(cfg):
    p=Path(cfg.run_dir).resolve().parent.parent/"study.json"
    return p.is_file() and read(p).get("schema")==SCHEMA

def identify(cfg):
    run=Path(cfg.run_dir).resolve();root=run.parent.parent
    if run.name not in STUDENTS or run.parent.name!="runs" or cfg.steps!=TARGET or cfg.envs!=WORLDS or cfg.seed!=SEED:
        raise RuntimeError("Unregistered momentum student")
    spec=read(root/"study.json")
    if spec.get("schema")!=SCHEMA or run.name not in spec.get("students",[]) or spec.get("arms")!=ARMS or spec.get("source_commit")!=os.environ.get("EMU_GIT_COMMIT",spec.get("source_commit")) or spec.get("parent_checkpoint")!=PARENT_CHECKPOINT:
        raise RuntimeError("Momentum registration mismatch")
    validate_recipe(cfg)
    return root,run,spec

def is_parent(cfg,meta):
    return registered(cfg) and meta.get("step")==PARENT_STEP and (meta.get("source_provenance") or {}).get("git_commit")==SOURCE

def validate_parent(cfg,path,meta):
    root,run,spec=identify(cfg)
    from emu.adaptive_scaffold import AdaptiveScaffold
    if not is_parent(cfg,meta) or meta.get("run_name")!=PARENT_NAME or meta.get("robot_model_sha256")!=MODEL or sha(path)!=PARENT_CHECKPOINT:
        raise RuntimeError("Wrong momentum parent")
    teacher=AdaptiveScaffold.from_state_dict(meta.get("adaptive_scaffold_teacher"),PARENT_STEP)
    # A retains exact history. Changed distributions retain doses but reset confirmation evidence.
    if run.name[0]!="A":
        from emu.scaffold_transfer import migrate_teacher
        teacher=migrate_teacher(teacher)
    return teacher

def options(cfg,step,parent_meta):
    if not registered(cfg):return None,None
    import numpy as np
    root,run,spec=identify(cfg)
    arm=run.name[0];t=ARMS[arm]
    folder=root/"education"/run.name
    seal=read(folder/"library.json");p=folder/"demo.npz"
    if seal.get("student")!=run.name or seal.get("source_commit")!=spec["source_commit"] or sha(p)!=seal.get("sha256"):
        raise RuntimeError("Unsealed momentum library")
    obs,act=load_memory(p)
    if len(obs)!=seal.get("rows"):raise RuntimeError("Momentum memory count mismatch")
    original=root/"parents"/"demo.npz"
    if sha(original)!=PARENT_MEMORY:raise RuntimeError("Parent memory changed")
    bo,ba=load_memory(original)
    if len(bo)!=11013 or len(obs)<len(bo) or not np.array_equal(obs[:len(bo)],bo) or not np.array_equal(act[:len(ba)],ba):
        raise RuntimeError("Parent memory not preserved")
    if not t["fresh"] and len(obs)!=len(bo):raise RuntimeError("Unexpected extra replay")
    settings=dict(schema=SCHEMA,arm=arm,seed=SEED,practice_heights_mm=list(HEIGHTS),
        practice_speeds_mps=t["speeds"],approach_m=t["approaches"],vary_lift=True,exploration_floor=.10,
        demo_weight=.30,library_sha256={"demo":seal["sha256"]},replay_rows={"demo":len(obs)})
    if step==PARENT_STEP:validate_parent(cfg,cfg.resume,parent_meta)
    elif not PARENT_STEP<step<TARGET or parent_meta.get("movement_lab")!=settings or parent_meta.get("run_name")!=run.name:
        raise RuntimeError("Momentum resume treatment differs")
    return settings,(obs,act,np.full(len(obs),.30,np.float32))
