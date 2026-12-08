"""Registered matched retention study, with fixed acquisition and task-balanced protection."""
from pathlib import Path
from emu.school import MODEL, RECIPE, HISTORICAL_DEMO, sha, read, load_memory, validate_recipe

SCHEMA="emu_skill_retention_v1"
SOURCE="2fe05ec778322ee0af84f8d06cb4a84c848198c4"
PARENT_STUDY="specialist-lab-v2-2fe05ec77832"
PARENT_STEP=346554368
WORLDS=4096
ROLLOUT=32
UPDATES=320
MIDPOINT=PARENT_STEP+160*WORLDS*ROLLOUT
TARGET=PARENT_STEP+UPDATES*WORLDS*ROLLOUT
SEEDS=(9501,9502)
ARMS={"A":dict(anchor_weight=0.,excess_weight=0.),
      "B":dict(anchor_weight=.30,excess_weight=0.),
      "C":dict(anchor_weight=.30,excess_weight=2.)}
STUDENTS=tuple(f"{a}-s{s}" for s in SEEDS for a in (tuple(ARMS) if s==9501 else tuple(reversed(ARMS))))
OLD_HEIGHTS=(28,30,32,34,38,48)
HEIGHTS=(28,32,40,48,60,80)
SPEEDS=(.25,.35,.45,.50)
APPROACHES=(.18,.22,.28)
FAMILIES=("control","command","slope","recovery","uphill","downhill")
ANCHOR_ROWS=256
ANCHOR_TOL=.01
EXAM_SEEDS=(9920,9921,9922)
SPEED_EXAM_SEEDS=(71011,71012)
MAX_REGRESSION_PP=3.
ACQUISITION_GAIN_PP=3.
RESULT="results-skill-retention-v1.zip"
NEW_STUDY="momentum-school-d-retry-v1-0eb9b160e781f"
NEW_DEMO="892d85d9f824ab1dc3f551a47dfc25a1437819f335c85da70791cfadfbeab1fd"

def registered(cfg):
    p=Path(cfg.run_dir).resolve().parent.parent/"study.json"
    return p.is_file() and read(p).get("schema")==SCHEMA

def identify(cfg):
    run=Path(cfg.run_dir).resolve();root=run.parent.parent
    if run.parent.name!="runs" or run.name not in STUDENTS or cfg.steps!=TARGET or cfg.envs!=WORLDS or cfg.seed!=int(run.name.rsplit("s",1)[1]):
        raise RuntimeError("Unregistered retention student")
    spec=read(root/"study.json")
    if (spec.get("schema")!=SCHEMA or spec.get("arms")!=ARMS or spec.get("students")!=list(STUDENTS) or
        spec.get("parent_source")!=SOURCE or spec.get("parent_step")!=PARENT_STEP or spec.get("target")!=TARGET or
        spec.get("practice_heights_mm")!=list(HEIGHTS) or spec.get("practice_speeds_mps")!=list(SPEEDS) or
        spec.get("approach_m")!=list(APPROACHES) or spec.get("new_demo_sha256")!=NEW_DEMO or spec.get("old_demo_sha256")!=HISTORICAL_DEMO):
        raise RuntimeError("Retention study registration differs")
    validate_recipe(cfg)
    return root,run,spec

def is_parent(cfg,meta):
    return registered(cfg) and meta.get("step")==PARENT_STEP and (meta.get("source_provenance") or {}).get("git_commit")==SOURCE

def validate_parent(cfg,path,meta):
    from emu.adaptive_scaffold import AdaptiveScaffold
    from emu.school import move_teacher
    from emu.scaffold_transfer import migrate_teacher
    root,run,spec=identify(cfg)
    name=f"B-s{cfg.seed}";pin=spec["parents"][name]
    old=meta.get("movement_lab") or {}
    if (not is_parent(cfg,meta) or meta.get("run_name")!=name or meta.get("robot_model_sha256")!=MODEL or
        old.get("arm")!="B" or old.get("library_sha256",{}).get("demo")!=HISTORICAL_DEMO or sha(path)!=pin["checkpoint"] or
        sha(Path(path).parent.parent/"training_config.json")!=pin["config"]):
        raise RuntimeError("Wrong historical B parent")
    teacher=AdaptiveScaffold.from_state_dict(meta.get("adaptive_scaffold_teacher"),PARENT_STEP)
    return migrate_teacher(move_teacher(teacher,OLD_HEIGHTS,HEIGHTS))

def anchor_arrays(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        o=np.asarray(z["obs"],np.float32);a=np.asarray(z["mean"],np.float32)
    if o.shape!=(len(FAMILIES),ANCHOR_ROWS,360) or a.shape!=(len(FAMILIES),ANCHOR_ROWS,6) or not np.isfinite(o).all() or not np.isfinite(a).all():
        raise RuntimeError("Invalid balanced retention anchors")
    return o,a

def options(cfg,step,meta):
    if not registered(cfg):return None,None,None
    import numpy as np
    root,run,spec=identify(cfg);arm=run.name[0];name=f"B-s{cfg.seed}"
    old=root/"education"/"old-demo.npz";new=root/"education"/"new-demo.npz"
    if sha(old)!=HISTORICAL_DEMO or sha(new)!=NEW_DEMO:raise RuntimeError("Acquisition library changed")
    o,a=load_memory(old);no,na=load_memory(new)
    if len(o)!=7944 or len(no)!=2100:raise RuntimeError("Wrong acquisition counts")
    obs=np.concatenate([o,no]);act=np.concatenate([a,na])
    folder=root/"education"/name;seal=read(folder/"library.json");anchor=folder/"anchor.npz"
    if (seal.get("source_commit")!=spec["source_commit"] or seal.get("actor_sha256")!=spec["parents"][name]["actor"] or
        seal.get("families")!=list(FAMILIES) or seal.get("sha256")!=sha(anchor)):
        raise RuntimeError("Unsealed retention anchors")
    ao,aa=anchor_arrays(anchor)
    settings=dict(schema=SCHEMA,arm=arm,seed=cfg.seed,practice_heights_mm=list(HEIGHTS),practice_speeds_mps=list(SPEEDS),
        approach_m=list(APPROACHES),vary_lift=True,exploration_floor=.10,demo_weight=.30,**ARMS[arm],
        anchor_tolerance=ANCHOR_TOL,anchor_families=list(FAMILIES),
        library_sha256={"old_demo":HISTORICAL_DEMO,"new_demo":NEW_DEMO,"anchor":seal["sha256"]},
        replay_rows={"old_demo":len(o),"new_demo":len(no),"anchor":int(ao.shape[0]*ao.shape[1])})
    if step==PARENT_STEP:validate_parent(cfg,cfg.resume,meta)
    elif (not PARENT_STEP<step<TARGET or meta.get("movement_lab")!=settings or meta.get("run_name")!=run.name or
        (meta.get("source_provenance") or {}).get("git_commit")!=spec["source_commit"]):
        raise RuntimeError("Retention resume identity differs")
    replay=(obs,act,np.full(len(obs),.30,np.float32))
    protection=(ao,aa,ARMS[arm]["anchor_weight"],ARMS[arm]["excess_weight"]) if ARMS[arm]["anchor_weight"] else None
    return settings,replay,protection

def protection_loss(xp,pred,target,base_weight,excess_weight,mask=None):
    """Equal family weight, excess penalty relative to frozen parent mean.
    This is a soft action-space constraint, not a hard guarantee of retention.
    """
    mse=xp.mean(xp.square(pred-target),axis=(1,2))
    active=xp.ones_like(mse) if mask is None else mask
    count=xp.maximum(xp.sum(active),1.)
    mse=mse*active
    excess=xp.sum(xp.maximum(mse-ANCHOR_TOL,0.)*active)/count
    return base_weight*xp.sum(mse)/count+excess_weight*excess, mse, excess
