"""Matched physical-outcome retention experiment on the cold-school review brain."""
from pathlib import Path
from emu.school import MODEL,RECIPE,WORLDS,ROLLOUT,BATCH,sha,read,load_memory,validate_recipe,move_teacher
from emu.cold_learning import anchors
from emu.skill_retention import FAMILIES,ANCHOR_ROWS

SCHEMA="emu_outcome_school_v1"
SOURCE="073cb02de6c81dfa2166f986401bb03e25b30cf7"
PARENT_STUDY="frontier-school-v1-d8286f82d38b"
FRONTIER_REGISTRATION="c25fa06b55a9bd1ca4b8d56e3270dfd44d27523b8eeb7a96f8ee1df0ea4e738b"
FACULTY_RECEIPT="4cc77d1d7b82b3d908ff9a77e7603b59852cc8287187d18877ead7a0fe07c4ba"
FACULTY_DEMO="95197ab1a0e479057b19c3d7f539c724389b911f5925a8ff9bea8b0608b0aebf"
FACULTY_ANCHOR="1331e300527cd1128fe3334651a0b02bf9ba07309077be5e1ea2601ff02aefaf"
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
STUDENTS=("N-s9801","S-s9801","R-s9801")
TREATMENTS={"N":"ordinary","S":"fixed","R":"feedback"}
UPDATES=160
TARGET=PARENT_STEP+UPDATES*BATCH
RESULT="results-outcome-school-v1.zip"
EXAM_SEEDS=(9951,9952)
SPEED_EXAM_SEEDS=(71311,71312)
FIXED=(28,32,40,48,60,80)
OLD_HEIGHTS=(28,30,32,40,48,60)
SPEEDS=(.25,.35,.45,.50)
APPROACHES=(.18,.22,.28)

def registered(cfg):
    p=Path(cfg.run_dir).resolve().parent.parent/"study.json"
    return p.is_file() and read(p).get("schema")==SCHEMA
def identify(cfg):
    run=Path(cfg.run_dir).resolve();root=run.parent.parent;spec=read(root/"study.json")
    if (run.parent.name!="runs" or run.name not in STUDENTS or cfg.steps!=TARGET or cfg.envs!=WORLDS or cfg.seed!=SEED
        or spec.get("schema")!=SCHEMA or spec.get("students")!=list(STUDENTS) or spec.get("parent_checkpoint")!=PARENT_CHECKPOINT or spec.get("target")!=TARGET or spec.get("parent_step")!=PARENT_STEP or spec.get("treatments")!=TREATMENTS or spec.get("faculty_demo")!=FACULTY_DEMO):
        raise RuntimeError("Unregistered frontier student")
    validate_recipe(cfg);return root,run,spec
def is_parent(cfg,meta):
    return registered(cfg) and meta.get("step")==PARENT_STEP and (meta.get("source_provenance") or {}).get("git_commit")==SOURCE
def settings_for(root,run,spec):
    folder=root/"education"/"shared";q=read(folder/"library.json")
    if q.get("source_commit")!=spec["source_commit"] or q.get("actor_sha256")!=PARENT_ACTOR or q.get("source_library_sha256")!=FACULTY_RECEIPT or q.get("sha256")!=FACULTY_DEMO or q.get("anchor_sha256")!=FACULTY_ANCHOR or sha(folder/"demo.npz")!=FACULTY_DEMO or sha(folder/"anchor.npz")!=FACULTY_ANCHOR:
        raise RuntimeError("Unsealed outcome education")
    return dict(schema=SCHEMA,arm=run.name[0],seed=SEED,practice_heights_mm=list(FIXED),practice_speeds_mps=list(SPEEDS),approach_m=list(APPROACHES),vary_lift=True,exploration_floor=.10,demo_weight=.30,anchor_weight=.30,excess_weight=0.,outcome_mode=TREATMENTS[run.name[0]],
        library_sha256={"demo":FACULTY_DEMO,"anchor":FACULTY_ANCHOR},replay_rows={"demo":6008,"anchor":int(sum(q["active"])*ANCHOR_ROWS)},anchor_active=q["active"])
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
    if len(obs)!=6008 or q["rows"]!=6008 or len(bo)!=3430 or not np.array_equal(obs[:len(bo)],bo) or not np.array_equal(act[:len(ba)],ba) or mask.tolist()!=q["active"]:
        raise RuntimeError("Faculty continuity mismatch")
    if step==PARENT_STEP:validate_parent(cfg,cfg.resume,meta)
    elif not PARENT_STEP<step<TARGET or meta.get("run_name")!=run.name or meta.get("movement_lab")!=t or (meta.get("source_provenance") or {}).get("git_commit")!=spec["source_commit"]:
        raise RuntimeError("Frontier resume identity differs")
    return t,(obs,act,np.full(len(obs),.30,np.float32)),(ao,aa,.30,0.,mask)
