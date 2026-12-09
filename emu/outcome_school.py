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
STAGES=tuple(PARENT_STEP+i*40*BATCH for i in (1,2,3,4))
TARGET=STAGES[-1]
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
    if (run.parent.name!="runs" or run.name not in STUDENTS or cfg.steps not in STAGES or cfg.envs!=WORLDS or cfg.seed!=SEED
        or spec.get("schema")!=SCHEMA or spec.get("students")!=list(STUDENTS) or spec.get("parent_checkpoint")!=PARENT_CHECKPOINT or spec.get("target")!=TARGET or spec.get("parent_step")!=PARENT_STEP or spec.get("treatments")!=TREATMENTS or spec.get("faculty_demo")!=FACULTY_DEMO or spec.get("stages")!=list(STAGES)):
        raise RuntimeError("Unregistered frontier student")
    validate_recipe(cfg);return root,run,spec
def is_parent(cfg,meta):
    return registered(cfg) and cfg.steps==STAGES[0] and meta.get("step")==PARENT_STEP and (meta.get("source_provenance") or {}).get("git_commit")==SOURCE
def stage_folder(root,name,step):
    return root/"evidence"/(name if step==TARGET else f"{name}-at-{step}")

def probe_folder(root,name,step):
    return root/"development"/name/str(step)

def probe_counts(folder,artifact,step):
    import csv,io,zipfile,json
    from scripts.examine_h40_specialties import SCHEMA as pulse_schema,recovery_trials,score
    from scripts.mission_refresher_review import META,TEXT,BOOL,_boolean,source_hashes
    from emu.outcome_teacher import PROBE_SEED,PROBE_WORLDS,PROBE_HORIZON
    q=read(folder/"receipt.json");p=folder/"recovery.zip"
    if q.get("artifact_sha256")!=artifact or q.get("step")!=step or q.get("sha256")!=sha(p):raise RuntimeError("Unsealed development probe")
    with zipfile.ZipFile(p) as z:
        m=json.loads(z.read("manifest.json"))
        expected=dict(schema=pulse_schema,recovery_only=True,artifact_sha256=artifact,actor_step=step,seed=PROBE_SEED,worlds=PROBE_WORLDS,assigned_worlds=PROBE_WORLDS,horizon_frames=PROBE_HORIZON,training_updates=0,first_life_only=True,robot_model_sha256=MODEL,backend="gpu",physical_profile="h40-spring-only",source_sha256=source_hashes())
        if any(m.get(k)!=v for k,v in expected.items()):raise RuntimeError("Wrong development probe contract")
        rows=list(csv.DictReader(io.StringIO(z.read("worlds.csv").decode())))
    if len(rows)!=PROBE_WORLDS or any(None in r or any(v is None for v in r.values()) for r in rows):raise RuntimeError("Malformed recovery probe records")
    fields=set(rows[0])-META
    physical={k:[_boolean(r[k]) if k in BOOL else float(r[k]) for r in rows] for k in fields}
    rebuilt=score(recovery_trials(),physical,PROBE_HORIZON)
    for old,new in zip(rows,rebuilt):
        if set(old)!=set(new) or any((old[k] if k in TEXT else _boolean(old[k]) if k in BOOL else float(old[k]))!=v for k,v in new.items()):raise RuntimeError("Recovery probe physical re-score differs")
        if new["survived"] and new["first_life_frames"]!=PROBE_HORIZON:raise RuntimeError("Recovery probe first life incomplete")
    expected={(kind,level,rep) for kind in ("kick_forward","kick_backward") for level in range(1,5) for rep in range(64)}
    seen=set();counts=[0,0]
    for r in rows:
        k=(r["kind"],int(r["level"]),int(r["replicate"]))
        if r["specialty"]!="resilience" or k not in expected or k in seen or r["physical_mission_pass"] not in ("True","False"):raise RuntimeError("Invalid recovery probe world")
        seen.add(k);counts[k[2]//32]+=int(r["physical_mission_pass"]=="True")
    if seen!=expected or q.get("passes")!=counts or m.get("trials_per_case")!={f"resilience/{kind}/{level}":64 for kind in ("kick_forward","kick_backward") for level in range(1,5)}:raise RuntimeError("Incomplete recovery probe")
    return counts

def lesson_for(root,name,target,commit):
    from emu.outcome_teacher import decision
    idx=STAGES.index(target);start=PARENT_STEP if not idx else STAGES[idx-1]
    mode=TREATMENTS[name[0]]
    parent=probe_counts(probe_folder(root,"parent",PARENT_STEP),PARENT_ACTOR,PARENT_STEP)
    prior=None;current=None
    if idx:
        old=read(root/"lessons"/name/f"{start}.json")
        if old.get("source_commit")!=commit or old.get("student")!=name or old.get("target")!=start:raise RuntimeError("Prior teaching decision differs")
        rec=read(stage_folder(root,name,start)/"training.json")
        if rec.get("source_commit")!=commit or rec.get("student")!=name or rec.get("step")!=start:raise RuntimeError("Prior teaching actor differs")
        if old!=lesson_for(root,name,start,commit):raise RuntimeError("Prior teaching decision not reproducible")
        prior=old["decision"]["boost"];current=probe_counts(probe_folder(root,name,start),rec["artifact_sha256"],start)
    return dict(source_commit=commit,student=name,start=start,target=target,mode=mode,baseline_passes=parent,prior_passes=current,decision=decision(mode,prior,parent,current))

def settings_for(root,run,spec,target):
    folder=root/"education"/"shared";q=read(folder/"library.json")
    if q.get("source_commit")!=spec["source_commit"] or q.get("actor_sha256")!=PARENT_ACTOR or q.get("source_library_sha256")!=FACULTY_RECEIPT or q.get("sha256")!=FACULTY_DEMO or q.get("anchor_sha256")!=FACULTY_ANCHOR or sha(folder/"demo.npz")!=FACULTY_DEMO or sha(folder/"anchor.npz")!=FACULTY_ANCHOR:
        raise RuntimeError("Unsealed outcome education")
    lesson=read(root/"lessons"/run.name/f"{target}.json")
    if lesson!=lesson_for(root,run.name,target,spec["source_commit"]):raise RuntimeError("Outcome lesson decision changed")
    return dict(schema=SCHEMA,arm=run.name[0],seed=SEED,stage_start=lesson["start"],stage_target=target,outcome_boost=lesson["decision"]["boost"],practice_heights_mm=list(FIXED),practice_speeds_mps=list(SPEEDS),approach_m=list(APPROACHES),vary_lift=True,exploration_floor=.10,demo_weight=.30,anchor_weight=.30,excess_weight=0.,outcome_mode=TREATMENTS[run.name[0]],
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
    return migrate_teacher(move_teacher(teacher,OLD_HEIGHTS,settings_for(root,run,spec,cfg.steps)["practice_heights_mm"]))
def options(cfg,step,meta):
    if not registered(cfg):return None,None,None
    import numpy as np
    root,run,spec=identify(cfg);t=settings_for(root,run,spec,cfg.steps)
    folder=root/"education"/"shared";q=read(folder/"library.json")
    obs,act=load_memory(folder/"demo.npz");ao,aa,mask=anchors(folder/"anchor.npz")
    old=root/"parents"/"demo.npz"
    if sha(old)!=OLD_DEMO:raise RuntimeError("Old faculty changed")
    bo,ba=load_memory(old)
    if len(obs)!=6008 or q["rows"]!=6008 or len(bo)!=3430 or not np.array_equal(obs[:len(bo)],bo) or not np.array_equal(act[:len(ba)],ba) or mask.tolist()!=q["active"]:
        raise RuntimeError("Faculty continuity mismatch")
    if step==PARENT_STEP:validate_parent(cfg,cfg.resume,meta)
    else:
        p=Path(cfg.resume).resolve()
        if p.parent!=(run/"checkpoints").resolve() or not t["stage_start"]<=step<cfg.steps or meta.get("run_name")!=run.name or (meta.get("source_provenance") or {}).get("git_commit")!=spec["source_commit"]:raise RuntimeError("Outcome resume identity differs")
        if step==t["stage_start"]:
            r=read(stage_folder(root,run.name,step)/"training.json")
            if r.get("checkpoint_sha256")!=sha(p) or r.get("treatment")!=meta.get("movement_lab") or r.get("student")!=run.name or r.get("source_commit")!=spec["source_commit"]:raise RuntimeError("Unsealed prior outcome stage")
        elif meta.get("movement_lab")!=t:raise RuntimeError("Same-stage outcome treatment changed")
    return t,(obs,act,np.full(len(obs),.30,np.float32)),(ao,aa,.30,0.,mask)
