"""Evidence-directed school lesson selection and matched continuation contract."""
from pathlib import Path
from emu.school import MODEL,RECIPE,WORLDS,ROLLOUT,BATCH,sha,read,load_memory,validate_recipe,move_teacher
from emu.cold_learning import anchors
from emu.skill_retention import FAMILIES,ANCHOR_ROWS

SCHEMA="emu_frontier_school_v1"
SOURCE="073cb02de6c81dfa2166f986401bb03e25b30cf7"
PARENT_STUDY="cold-learning-school-v2-073cb02de6c8"
PARENT_NAME="B-s9801"
PARENT_STEP=120061952
PARENT_CHECKPOINT="d445d5607a7e0ac0fe96642b947dafa32cda0197d5ef2a908b4b7dbf9b40bdea"
PARENT_ACTOR="0b969680a61de32622067e5590eb69270eba729d1bb552b7c85d1f552d21c107"
PARENT_CONFIG="9f1c57757c1ee6dde333ea3cd71801fb553dd8308bc40b598abe3b30e905c79a"
PARENT_RECEIPT="ae881399f7dd444a827bef548ce4b85e43da021a26c8889b76344a14e38ae146"
PARENT_REGISTRATION="60931e55bc4b9c80ac031eb199174a94c063f1f6aebef118c6a24492f057b47e"
OLD_DEMO="4702e3158be4722473217108cdaaf82e215da2ba4621c9ed7baac5ffe2c41a65"
OLD_ANCHOR="1331e300527cd1128fe3334651a0b02bf9ba07309077be5e1ea2601ff02aefaf"
OLD_LIBRARY="6ce4afd39d5f41ca23acfeb8035342e4b0dc59c0a8c2d2587f03492df67ece60"
OLD_ANCHOR_WORLDS="d9a4662743f5c0cc22d5e7744fd4d2adfdfc33cd0de1a55d95f6b89576f712d9"
PARENT_MATRIX="d5d09203b65f28a7a450ed4c8ef90bcd3dc136ea7e9d517d08fdd24653da8f6b"
SEED=9801
STUDENTS=("F-s9801","T-s9801")
UPDATES=160
TARGET=PARENT_STEP+UPDATES*BATCH
RESULT="results-frontier-school-v1.zip"
EXAM_SEEDS=(9941,9942)
SPEED_EXAM_SEEDS=(71211,71212)
FIXED=(28,32,40,48,60,80)
OLD_HEIGHTS=(28,30,32,40,48,60)
SPEEDS=(.25,.35,.45,.50)
APPROACHES=(.18,.22,.28)

def frontier_lesson(rows):
    """Six slots, four at/below foothold frontier, one frontier, one stretch.
    Use unaided, surviving leading-foot evidence, not age or aided missions.
    This is a stage-boundary teaching decision, not an evaluation gate.
    """
    counts={}
    for r in rows:
        if r["kind"]!="step_up":continue
        h=round(float(r["exact_step_m"])*1000)
        if not 4<=h<=100:continue
        def yes(k):
            if r[k] not in ("True","False"):raise ValueError("Invalid physical exam boolean")
            return r[k]=="True"
        c=counts.setdefault(h,[0,0,0,0])
        c[0]+=1
        c[1]+=int(yes("survived") and yes("lead_foot_top"))
        c[2]+=int(yes("survived") and yes("both_feet_top_five"))
        c[3]+=int(yes("survived") and yes("traversed_5frame"))
    if not counts or any(v[0]<10 for v in counts.values()):raise ValueError("Insufficient frontier evidence")
    foothold=max((h for h,v in counts.items() if 2*v[1]>=v[0]),default=4)
    f=min(96,max(20,foothold))
    heights=tuple(f+d for d in (-16,-12,-8,-4,0,4))
    return dict(foothold_mm=foothold,heights_mm=list(heights),search_mm=list(heights[-4:]),counts={str(h):v for h,v in sorted(counts.items())},counts_columns=["trials","survived_lead","survived_bilateral","survived_full"])

def merge_anchors(old,new,old_coverage,new_coverage,old_scores,new_scores):
    """Do not overwrite first successful behaviour with a weaker teacher.
    Refresh half of an existing family only with coverage-preserving gains;
    acquire entirely new qualified families, retain the rest exactly.
    """
    import numpy as np
    o,a,m=(v.copy() for v in old);x,y,z=new
    decisions={}
    for i,f in enumerate(FAMILIES):
        before=set(old_coverage.get(f,{}));after=set(new_coverage.get(f,{}))
        if not z[i]:
            decisions[f]="retain" if m[i] else "unearned"
        elif not m[i]:
            o[i]=x[i];a[i]=y[i];m[i]=1;decisions[f]="acquire"
        elif before and before<=after and all(new_scores.get(k,0)>=old_scores.get(k,0) for k in before) and (after-before or any(new_scores.get(k,0)>=old_scores.get(k,0)+3 for k in before)):
            # Evenly sampled old and new rows; no full replacement.
            o[i]=np.concatenate((o[i,::2],x[i,::2]));a[i]=np.concatenate((a[i,::2],y[i,::2]));decisions[f]="refresh_half"
        else:decisions[f]="retain"
    return (o,a,m),decisions

def registered(cfg):
    p=Path(cfg.run_dir).resolve().parent.parent/"study.json"
    return p.is_file() and read(p).get("schema")==SCHEMA
def identify(cfg):
    run=Path(cfg.run_dir).resolve();root=run.parent.parent;spec=read(root/"study.json")
    if (run.parent.name!="runs" or run.name not in STUDENTS or cfg.steps!=TARGET or cfg.envs!=WORLDS or cfg.seed!=SEED
        or spec.get("schema")!=SCHEMA or spec.get("students")!=list(STUDENTS) or spec.get("parent_checkpoint")!=PARENT_CHECKPOINT or spec.get("target")!=TARGET or spec.get("parent_step")!=PARENT_STEP):
        raise RuntimeError("Unregistered frontier student")
    validate_recipe(cfg);return root,run,spec
def is_parent(cfg,meta):
    return registered(cfg) and meta.get("step")==PARENT_STEP and (meta.get("source_provenance") or {}).get("git_commit")==SOURCE
def settings_for(root,run,spec):
    folder=root/"education"/"shared";q=read(folder/"library.json")
    from csv import DictReader
    matrix=root/"parents"/"matrix_worlds.csv"
    if sha(matrix)!=PARENT_MATRIX:raise RuntimeError("Parent frontier evidence changed")
    with matrix.open(newline="") as f:decision=frontier_lesson(list(DictReader(f)))
    if q.get("decision")!=decision or q.get("source_commit")!=spec["source_commit"] or q.get("actor_sha256")!=PARENT_ACTOR or q.get("sha256")!=sha(folder/"demo.npz") or q.get("anchor_sha256")!=sha(folder/"anchor.npz"):
        raise RuntimeError("Unsealed frontier education")
    heights=list(FIXED) if run.name.startswith("F-") else decision["heights_mm"]
    return dict(schema=SCHEMA,arm=run.name[0],seed=SEED,practice_heights_mm=heights,practice_speeds_mps=list(SPEEDS),approach_m=list(APPROACHES),vary_lift=True,exploration_floor=.10,demo_weight=.30,anchor_weight=.30,excess_weight=0.,
        library_sha256={"demo":q["sha256"],"anchor":q["anchor_sha256"]},replay_rows={"demo":q["rows"],"anchor":int(sum(q["active"])*ANCHOR_ROWS)},anchor_active=q["active"])
def validate_parent(cfg,path,meta):
    from emu.adaptive_scaffold import AdaptiveScaffold
    from emu.scaffold_transfer import migrate_teacher
    root,run,spec=identify(cfg);p=Path(path).resolve()
    if (not is_parent(cfg,meta) or meta.get("run_name")!=PARENT_NAME or meta.get("robot_model_sha256")!=MODEL
        or p!=(root/"parents"/PARENT_NAME/"checkpoints"/"parent.pkl").resolve() or sha(p)!=PARENT_CHECKPOINT
        or sha(p.parent.parent/"training_config.json")!=PARENT_CONFIG or sha(p.parent.parent/"training.json")!=PARENT_RECEIPT
        or meta.get("movement_lab")!=read(p.parent.parent/"training.json")["treatment"]):
        raise RuntimeError("Wrong exact cold-school B parent")
    teacher=AdaptiveScaffold.from_state_dict(meta.get("adaptive_scaffold_teacher"),PARENT_STEP)
    return migrate_teacher(move_teacher(teacher,OLD_HEIGHTS,settings_for(root,run,spec)["practice_heights_mm"]))
def options(cfg,step,meta):
    if not registered(cfg):return None,None,None
    import numpy as np
    root,run,spec=identify(cfg);t=settings_for(root,run,spec)
    folder=root/"education"/"shared";q=read(folder/"library.json")
    obs,act=load_memory(folder/"demo.npz");ao,aa,mask=anchors(folder/"anchor.npz")
    old=root/"parents"/"demo.npz"
    if sha(old)!=OLD_DEMO:raise RuntimeError("Old faculty changed")
    bo,ba=load_memory(old)
    if len(obs)!=q["rows"] or len(bo)!=3430 or not np.array_equal(obs[:len(bo)],bo) or not np.array_equal(act[:len(ba)],ba) or mask.tolist()!=q["active"]:
        raise RuntimeError("Faculty continuity mismatch")
    if step==PARENT_STEP:validate_parent(cfg,cfg.resume,meta)
    elif not PARENT_STEP<step<TARGET or meta.get("run_name")!=run.name or meta.get("movement_lab")!=t or (meta.get("source_provenance") or {}).get("git_commit")!=spec["source_commit"]:
        raise RuntimeError("Frontier resume identity differs")
    return t,(obs,act,np.full(len(obs),.30,np.float32)),(ao,aa,.30,0.,mask)
