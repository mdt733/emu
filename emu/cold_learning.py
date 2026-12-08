"""Self-contained school experiment. Every learner starts at zero and earns its own faculty."""
from pathlib import Path
from emu.school import MODEL,RECIPE,RECIPE_SHA256,WORLDS,ROLLOUT,BATCH,GOALS,sha,read,load_memory,validate_recipe
from emu.skill_retention import FAMILIES,ANCHOR_ROWS,ANCHOR_TOL

SCHEMA="emu_cold_learning_v1"
SEED=9801
STUDENTS=tuple(f"{a}-s{SEED}" for a in "ABC")
ARMS={"A":[0.,0.],"B":[.30,0.],"C":[.30,2.]}
STAGES=tuple(((s+BATCH-1)//BATCH)*BATCH for s in (20_000_000,80_000_000,120_000_000,180_000_000,240_000_000))
TARGET=STAGES[-1]
PRACTICE_HEIGHTS_MM=((20,24,28,30,32,38),(20,24,28,30,32,38),(28,30,32,40,48,60),(28,32,40,48,60,80),(32,48,60,72,80,100))
PRACTICE_SPEEDS=((.10,.16,.25),(.10,.16,.25),(.16,.25,.35),(.25,.35,.45,.50),(.25,.35,.45,.50))
APPROACHES=(.18,.22,.28)
EXAM_SEEDS=(9931,9932)
DEV_SEEDS=(9933,9933,9933,9933)
SPEED_SEEDS=(71111,71112)
RESULT="results-cold-learning-school-v2.zip"
CAP=16384
ANCHOR_START=STAGES[1]
SEARCH_START=STAGES[1]
FOUNDATION=STAGES[1]
REVIEW=STAGES[2]
TOTAL_STEPS=FOUNDATION+len(STUDENTS)*(TARGET-FOUNDATION)
REVIEW_STEPS=FOUNDATION+len(STUDENTS)*(REVIEW-FOUNDATION)
BASE=STUDENTS[0]
MATURE_GUARD_START=STAGES[2]

def practice_at(start):
    return tuple(h/1000 for h in PRACTICE_HEIGHTS_MM[next(i for i,s in enumerate(STAGES) if start<s)])
def library_folder(root,name,target):
    return root/"education"/name/f"step-{target}"
def stage_folder(root,name,step):
    return root/"evidence"/f"{name}-at-{step}"
def registration(commit):
    return dict(schema=SCHEMA,source_commit=commit,model_sha256=MODEL,recipe=list(RECIPE),recipe_sha256=RECIPE_SHA256,
        students=list(STUDENTS),arms=ARMS,stages=list(STAGES),worlds=WORLDS,rollout=ROLLOUT,target=TARGET,parent_step=0,
        initialization="random_shared_foundation",external_assets=False,foundation=FOUNDATION,review=REVIEW,review_steps=REVIEW_STEPS,practice_heights_mm=[list(x) for x in PRACTICE_HEIGHTS_MM],
        practice_speeds_mps=[list(x) for x in PRACTICE_SPEEDS],approach_m=list(APPROACHES),exam_seeds=list(EXAM_SEEDS),
        development_seeds=list(DEV_SEEDS),speed_seeds=list(SPEED_SEEDS),goals=GOALS,total_steps=TOTAL_STEPS)
def registered(cfg):
    p=Path(cfg.run_dir).resolve().parent.parent/"study.json"
    return p.is_file() and read(p).get("schema")==SCHEMA
def identify(cfg):
    run=Path(cfg.run_dir).resolve();root=run.parent.parent
    spec=read(root/"study.json")
    if run.name not in STUDENTS or run.parent.name!="runs" or cfg.seed!=SEED or cfg.envs!=WORLDS or cfg.steps not in STAGES or spec!=registration(spec["source_commit"]):
        raise RuntimeError("Invalid cold learning registration")
    validate_recipe(cfg)
    return root,run,spec
def shared_checkpoint(root):
    return root/"foundation"/"checkpoints"/"final.pkl"

def shared_stage_name(name,step):
    return BASE if step<=FOUNDATION else name

def is_shared_parent(cfg,meta):
    if not registered(cfg):return False
    root,run,spec=identify(cfg)
    return run.name!=BASE and cfg.steps==STAGES[2] and meta.get("run_name")==BASE and meta.get("step")==FOUNDATION

def validate_shared_parent(cfg,path,meta):
    from .adaptive_scaffold import AdaptiveScaffold
    from .training_config import TrainingConfig
    root,run,spec=identify(cfg);p=Path(path).resolve()
    receipt=read(stage_folder(root,BASE,FOUNDATION)/"training.json")
    if (not is_shared_parent(cfg,meta) or p!=shared_checkpoint(root).resolve() or
        receipt.get("student")!=BASE or receipt.get("step")!=FOUNDATION or receipt.get("source_commit")!=spec["source_commit"] or
        receipt.get("checkpoint_sha256")!=sha(p) or receipt.get("treatment")!=meta.get("movement_lab") or
        meta.get("robot_model_sha256")!=MODEL or (meta.get("source_provenance") or {}).get("git_commit")!=spec["source_commit"] or
        sha(p.parent.parent/"training_config.json")!=receipt["files"]["training_config.json"]):
        raise RuntimeError("Invalid same-study newborn foundation")
    validate_recipe(TrainingConfig.load(p.parent.parent/"training_config.json"))
    from .school import move_teacher
    from .scaffold_transfer import migrate_teacher
    teacher=AdaptiveScaffold.from_state_dict(meta.get("adaptive_scaffold_teacher"),FOUNDATION)
    return migrate_teacher(move_teacher(teacher,PRACTICE_HEIGHTS_MM[1],PRACTICE_HEIGHTS_MM[2]))

def discovery_heights(coverage):
    """Training capture determines a local frontier, with one stretch region."""
    best=max((int(k[2:]) for k in coverage.get("uphill",{}) if k.startswith("up") and k[2:].isdigit()),default=0)
    if best>=60:return (48,60,80,100)
    if best>=48:return (40,48,60,80)
    if best>=28:return (28,32,40,48)
    if best>=20:return (20,28,32,40)
    return (12,20,28,32)

def anchors(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        o=np.asarray(z["obs"],np.float32);a=np.asarray(z["mean"],np.float32);mask=np.asarray(z["active"],np.float32)
    if o.shape!=(len(FAMILIES),ANCHOR_ROWS,360) or a.shape!=(len(FAMILIES),ANCHOR_ROWS,6) or mask.shape!=(len(FAMILIES),) or not np.isfinite(o).all() or not np.isfinite(a).all() or not np.isin(mask,[0,1]).all():
        raise RuntimeError("Invalid earned anchor bank")
    return o,a,mask
def options(cfg,step,meta):
    if not registered(cfg):return None,None,None
    import numpy as np
    root,run,spec=identify(cfg);target=cfg.steps;i=STAGES.index(target);start=STAGES[i-1] if i else 0
    folder=library_folder(root,run.name,target);seal=read(folder/"library.json")
    if any(seal.get(k)!=v for k,v in dict(schema=SCHEMA,source_commit=spec["source_commit"],student=run.name,start=start,target=target).items()):
        raise RuntimeError("School memory identity mismatch")
    demo=folder/"demo.npz";anchor=folder/"anchor.npz"
    if sha(demo)!=seal["sha256"] or sha(anchor)!=seal["anchor_sha256"]:raise RuntimeError("Earned memory changed")
    o,a=load_memory(demo);ao,aa,mask=anchors(anchor)
    if len(o)!=seal["rows"] or mask.tolist()!=seal["active"]:raise RuntimeError("Earned memory counts differ")
    if start<ANCHOR_START and (len(o) or mask.any()):raise RuntimeError("Novice cannot inherit knowledge")
    if i:
        prior=library_folder(root,shared_stage_name(run.name,start),start);old=read(prior/"library.json")
        if sha(prior/"demo.npz")!=old["sha256"] or sha(prior/"anchor.npz")!=old["anchor_sha256"]:raise RuntimeError("Previous memory changed")
        po,pa=load_memory(prior/"demo.npz");xo,xa,xm=anchors(prior/"anchor.npz")
        if len(o)<len(po) or not np.array_equal(o[:len(po)],po) or not np.array_equal(a[:len(pa)],pa):raise RuntimeError("Lost earned demonstrations")
        known=xm.astype(bool)
        if not np.all(mask[known]) or not np.array_equal(ao[known],xo[known]) or not np.array_equal(aa[known],xa[known]):raise RuntimeError("Lost earned behaviour anchors")
    arm=run.name[0]
    settings=dict(schema=SCHEMA,arm=arm,seed=SEED,stage_start=start,stage_target=target,practice_heights_mm=list(PRACTICE_HEIGHTS_MM[i]),practice_speeds_mps=list(PRACTICE_SPEEDS[i]),approach_m=list(APPROACHES),vary_lift=True,exploration_floor=.10,demo_weight=.30,anchor_weight=ARMS[arm][0],excess_weight=ARMS[arm][1],
        library_sha256={"demo":seal["sha256"],"anchor":seal["anchor_sha256"]},replay_rows={"demo":len(o),"anchor":int(mask.sum()*ANCHOR_ROWS)},anchor_active=mask.tolist())
    if cfg.resume:
        p=Path(cfg.resume).resolve()
        if is_shared_parent(cfg,meta):
            validate_shared_parent(cfg,p,meta)
        elif p.parent!=(run/"checkpoints").resolve() or not start<=step<target or meta.get("run_name")!=run.name or (meta.get("source_provenance") or {}).get("git_commit")!=spec["source_commit"]:
            raise RuntimeError("Cannot inherit a foreign learner")
        elif start and step==start:
            q=read(stage_folder(root,run.name,start)/"training.json")
            if q.get("checkpoint_sha256")!=sha(p) or q.get("treatment")!=meta.get("movement_lab") or q.get("source_commit")!=spec["source_commit"] or q.get("student")!=run.name:raise RuntimeError("Unsealed prior stage")
        elif meta.get("movement_lab")!=settings:raise RuntimeError("Same-stage treatment changed")
    elif step or start:raise RuntimeError("Later stage requires own checkpoint")
    replay=(o,a,np.full(len(o),.30,np.float32)) if len(o) else None
    protection=(ao,aa,*ARMS[arm],mask) if ARMS[arm][0] and mask.any() else None
    return settings,replay,protection
