"""Cold-start school comparison. No inherited actor/optimizer/normalizer."""
from emu.school import MODEL,RECIPE,WORLDS,ROLLOUT,BATCH,HISTORICAL_STUDY,HISTORICAL_DEMO,HISTORICAL_ROWS,FACULTY_FILENAME,FACULTY_MEMBER,RECIPE_SHA256,validate_recipe,load_memory,sha,read,GOALS,move_teacher
from emu.skill_retention import FAMILIES,ANCHOR_ROWS,anchor_arrays
from pathlib import Path
SCHEMA="emu_cold_retention_v1"
SEED=9701
STUDENTS=("school-A-s9701","school-B-s9701")
STAGES=tuple(((n+BATCH-1)//BATCH)*BATCH for n in (20_000_000,40_000_000,80_000_000,120_000_000,180_000_000,260_000_000))
TARGET=STAGES[-1]
MATURE_GUARD_START=STAGES[3]
PRACTICE_HEIGHTS_MM=((28,30,32,34,38,48),)*4+((28,32,40,48,60,80),(32,48,60,72,80,100))
EXAM_SEEDS=(9931,9932)
SPEED_SEEDS=(71101,71102)
RESULT="results-cold-retention-school-v1.zip"
EDUCATION="fixed faculty plus cumulative self-knowledge"
MIN_SCORE=.50
UPGRADE_MARGIN=.02

def practice_for(target):return tuple(h/1000 for h in PRACTICE_HEIGHTS_MM[STAGES.index(target)])
def practice_at(start):return practice_for(next(s for s in STAGES if s>start))
def library_folder(root,name,target):return root/"education"/name/f"step-{target}"
def stage_folder(root,name,step):return root/"evidence"/f"{name}-at-{step}"
def registered(config):
    p=Path(config.run_dir).resolve().parent.parent/"study.json"
    return p.is_file() and read(p).get("schema")==SCHEMA
def identify(config):
    run=Path(config.run_dir).resolve();root=run.parent.parent;spec=read(root/"study.json")
    if (run.parent.name!="runs" or run.name not in STUDENTS or config.seed!=SEED or config.envs!=WORLDS or config.steps not in STAGES or
        spec.get("schema")!=SCHEMA or spec.get("model_sha256")!=MODEL or spec.get("students")!=list(STUDENTS) or
        spec.get("stages")!=list(STAGES) or spec.get("recipe")!=list(RECIPE) or
        spec.get("practice_heights_mm")!=[list(h) for h in PRACTICE_HEIGHTS_MM] or spec.get("education")!=EDUCATION):
        raise RuntimeError("Invalid cold retention registration")
    validate_recipe(config)
    return root,run,spec

def options(config,resumed_step,parent_meta):
    if not registered(config):return None,None,None
    import numpy as np
    root,run,spec=identify(config);target=config.steps;idx=STAGES.index(target);start=STAGES[idx-1] if idx else 0
    folder=library_folder(root,run.name,target);seal=read(folder/"library.json")
    if (seal.get("schema")!=SCHEMA or seal.get("source_commit")!=spec["source_commit"] or seal.get("student")!=run.name or seal.get("start")!=start or seal.get("target")!=target):
        raise RuntimeError("Wrong cold-stage library identity")
    demo=folder/"demo.npz";anchor=folder/"anchor.npz"
    if sha(demo)!=seal["sha256"] or sha(anchor)!=seal["anchor_sha256"]:raise RuntimeError("Cold memory changed")
    o,a=load_memory(demo);ao,aa=anchor_arrays(anchor);ledger=seal["ledger"]
    if set(ledger)!=set(FAMILIES) or len(o)!=(HISTORICAL_ROWS if idx else 0) or (idx and sha(demo)!=HISTORICAL_DEMO):raise RuntimeError("Unexpected shared faculty or ledger")
    mask=np.asarray([ledger[x] is not None for x in FAMILIES],np.float32)
    for value in ledger.values():
        if value is not None and (value["step"]>start or value["score"]<MIN_SCORE or value["step"] not in STAGES):raise RuntimeError("Unqualified memory")
    arm="A" if "-A-" in run.name else "B"
    settings=dict(schema=SCHEMA,arm=arm,seed=config.seed,stage_start=start,stage_target=target,practice_heights_mm=list(PRACTICE_HEIGHTS_MM[idx]),
      vary_lift=True,exploration_floor=.10,demo_weight=.30,library_sha256={"demo":seal["sha256"],"anchor":seal["anchor_sha256"]},
      replay_rows={"demo":len(o),"anchor":int(mask.sum())*ANCHOR_ROWS},anchor_weight=.30 if arm=="B" else 0.,excess_weight=2. if arm=="B" else 0.,
      active_families=[x for x in FAMILIES if ledger[x] is not None],ledger=ledger)
    if config.resume:
        cp=Path(config.resume).resolve()
        if cp.parent!=(run/"checkpoints").resolve() or not start<=resumed_step<target or (parent_meta.get("source_provenance") or {}).get("git_commit")!=spec["source_commit"] or parent_meta.get("run_name")!=run.name:
            raise RuntimeError("Cold school cannot inherit external learner")
        if resumed_step==start and start:
            prior=read(stage_folder(root,run.name,start)/"training.json")
            if prior.get("checkpoint_sha256")!=sha(cp) or prior.get("step")!=start or prior.get("student")!=run.name or prior.get("source_commit")!=spec["source_commit"] or prior.get("treatment")!=parent_meta.get("movement_lab"):raise RuntimeError("Unsealed own-stage continuation")
        elif parent_meta.get("movement_lab")!=settings:raise RuntimeError("Same-stage education changed")
    elif start or resumed_step:raise RuntimeError("Cold stage must start from random or own sealed learner")
    replay=(o,a,np.full(len(o),.30,np.float32)) if len(o) else None
    protection=(ao,aa,.30,2.,mask) if arm=="B" and mask.any() else None
    return settings,replay,protection

def select_ledger(old,candidates,step,actor_hash):
    result=dict(old)
    for family in FAMILIES:
        v=candidates.get(family)
        if v is None or v["score"]<MIN_SCORE or v["successful_seeds"]<2:continue
        prior=old[family]
        if prior is None or v["score"]>=prior["score"]+UPGRADE_MARGIN:
            result[family]=dict(step=step,score=v["score"],actor_sha256=actor_hash,successful_seeds=v["successful_seeds"])
    return result
