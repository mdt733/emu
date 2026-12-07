"""The consolidated cold-start school contract.

One learner from birth; the research conclusions are its education.
No tournament or inherited checkpoint. A fixed historical memory is
introduced after foundation and retained during its own discovery refresh.
"""
from pathlib import Path
import hashlib,json
from dataclasses import asdict

SCHEMA="emu_school_v2"
MODEL="21b5856b7a248e5d5b988e2735255d57ec79bae1a7cab0bcb72f481bfc36f470"
WORLDS=4096
ROLLOUT=32
BATCH=WORLDS*ROLLOUT
STAGES=tuple(((n+BATCH-1)//BATCH)*BATCH for n in (20_000_000,120_000_000,180_000_000,260_000_000))
TARGET=STAGES[-1]
# Only dedicated exact-seam practice changes. Sentinel and ordinary
# terrain caps remain fixed. Heights are immutable within each stage.
PRACTICE_HEIGHTS_MM=((28,30,32,34,38,48),(28,30,32,34,38,48),
                     (28,32,40,48,60,80),(32,48,60,72,80,100))
def practice_for(target):
    return tuple(h/1000 for h in PRACTICE_HEIGHTS_MM[STAGES.index(target)])
def practice_at(start):
    return practice_for(next(s for s in STAGES if s>start))

def move_teacher(teacher,old_heights,new_heights):
    """Preserve dose/history by physical height, not slot index."""
    from .adaptive_scaffold import AdaptiveScaffold
    result=AdaptiveScaffold()
    for i,h in enumerate(new_heights):
        if h not in old_heights:continue
        j=old_heights.index(h)
        result.table[i]=teacher.table[j][:]
        result.history[i]=[v[:] for v in teacher.history[j]]
        result.pending[i]={k:v[:] for k,v in teacher.pending[j].items()}
        result.confirm[i]=dict(teacher.confirm[j])
        result.regressions[i]=teacher.regressions[j]
    return result

SEED=9701
STUDENT=f"school-s{SEED}"
STUDENTS=(STUDENT,)
EDUCATION="consolidated targeted memory"
RESULT="results-consolidated-school-v2.zip"
EXAM_SEEDS=(9900,9901)
SPEED_SEEDS=(70501,70502)
LIBRARY_CAP=16384
HISTORICAL_STUDY="specialist-lab-v2-2fe05ec77832"
HISTORICAL_DEMO="6a2ef5bc3c5fa9ba99c512105500fcc6362eaaa1ec9dcf5c96f1ff6197718a86"
HISTORICAL_ROWS=7944
FACULTY_FILENAME="targeted-climbs-v1.npz"
FACULTY_MEMBER="discovery/faculty/demo.npz"
RECIPE_SHA256="71bdfa76589372d1a20b40e04a465c1b6782e368be46260be0ed9b25d66eb606"
# The prior catastrophic lesson guard assumed an already mature 120M actor.
# Novices may fail; physical torque/fall/nonfinite/rollback checks remain active.
MATURE_GUARD_START=STAGES[1]
RECIPE=(
    "--profile","sim2real","--envs","4096","--device","cuda",
    "--pitch-deg","8","--terrain-actor","--terrain-step-max-m",".055",
    "--unified-capabilities","--terrain-carpet","--carpet-prisms",
    "--carpet-transition-cap-deg","3","--academy-stream",
    "--stair-survival-curriculum","--terrain-lesson","coherent-careful",
    "--foundation-steps","20000000","--foundation-mix","main",
    "--growth-recipe","main-mature","--teaching-schedule","terrain-early",
    "--force-program","gentle","--athletic-rehearsal-share",".15",
    "--retention-share",".30","--academy-intro-steps","60000000",
    "--academy-start-steps","80000000","--academy-ramp-steps","20000000",
    "--academy-intro-share",".10","--academy-max-share",".28",
    "--academy-height-cap-m",".055","--academy-course-episode-frames","1200",
    "--fixed-eval-every-steps","0","--science-step-goal-weight",".12",
    "--science-step-velocity-relief",".55","--science-step-approach-m",".22",
    "--science-bilateral-support-bonus","6","--science-followthrough-bonus","7",
    "--live-skill-observer","--skill-reference-recovery-share",".50",
    "--skill-practice-recovery-share",".25","--skill-uphill-reference-share",".25",
    "--skill-uphill-practice-share",".25","--skill-uphill-profile","scaffold-transfer",
)
GOALS={"overall":.88,"resilience":.97,"slope":.85,"control":.99,
       "up48":.45,"up60":.25}
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def validate_recipe(config):
    data=asdict(config)
    for k in ("steps","run_dir","resume","device","seed"):data.pop(k)
    digest=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if digest!=RECIPE_SHA256:raise RuntimeError("Consolidated physical/teaching recipe differs from the proven B recipe: "+digest)

def identify(config):
    run=Path(config.run_dir).resolve()
    root=run.parent.parent
    if run.parent.name!="runs" or run.name not in STUDENTS or config.seed!=int(run.name.split("-s")[1]) or config.steps not in STAGES:
        raise RuntimeError("Unregistered consolidated learner")
    spec=read(root/"study.json")
    if (spec.get("schema")!=SCHEMA or spec.get("model_sha256")!=MODEL or spec.get("stages")!=list(STAGES)
        or spec.get("students")!=list(STUDENTS) or spec.get("recipe")!=list(RECIPE) or spec.get("education")!=EDUCATION
        or spec.get("practice_heights_mm")!=[list(h) for h in PRACTICE_HEIGHTS_MM]):
        raise RuntimeError("Consolidated study registration mismatch")
    return root,run,spec
def library_folder(root,name,target):
    return root/"education"/name/f"step-{target}"
def stage_folder(root,name,step):
    return root/"evidence"/f"{name}-at-{step}"
def load_memory(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        obs=np.asarray(z["obs"],np.float32);act=np.asarray(z["action"],np.float32)
    if obs.ndim!=2 or obs.shape[1]!=360 or act.shape!=(len(obs),6) or len(obs)>LIBRARY_CAP or not np.isfinite(obs).all() or not np.isfinite(act).all() or np.max(np.abs(act),initial=0.)>1.00001:
        raise RuntimeError("Invalid demonstration arrays")
    return obs,act
def registered(config):
    p=Path(config.run_dir).resolve().parent.parent/"study.json"
    return p.is_file() and read(p).get("schema")==SCHEMA
def options(config,resumed_step,parent_meta):
    """Validate immutable stage memory, and permit only a sealed same-lineage transition."""
    if not registered(config):return None,None
    import numpy as np
    root,run,spec=identify(config);target=config.steps
    idx=STAGES.index(target);start=0 if idx==0 else STAGES[idx-1]
    folder=library_folder(root,run.name,target);seal=read(folder/"library.json")
    if (seal.get("schema")!=SCHEMA or seal.get("source_commit")!=spec["source_commit"] or seal.get("student")!=run.name
        or seal.get("start")!=start or seal.get("target")!=target or seal.get("kind")!=EDUCATION):
        raise RuntimeError("Stage memory identity mismatch")
    path=folder/"demo.npz";digest=sha(path)
    if digest!=seal.get("sha256"):raise RuntimeError("Stage memory hash mismatch")
    obs,act=load_memory(path)
    if len(obs)!=seal.get("rows"):raise RuntimeError("Stage memory row count mismatch")
    if idx==0 and (len(obs) or seal.get("external")):raise RuntimeError("Unexpected foundation replay")
    if idx==1 and (digest!=HISTORICAL_DEMO or len(obs)!=HISTORICAL_ROWS):raise RuntimeError("Historical library differs")
    if idx>=2:
        prior_path=library_folder(root,run.name,STAGES[1])/"demo.npz"
        if sha(prior_path)!=HISTORICAL_DEMO:raise RuntimeError("Original faculty changed")
        base_obs,base_act=load_memory(prior_path)
        if len(obs)<HISTORICAL_ROWS or not np.array_equal(obs[:HISTORICAL_ROWS],base_obs) or not np.array_equal(act[:HISTORICAL_ROWS],base_act):
            raise RuntimeError("Refresh must retain the entire original faculty")
    settings=dict(schema=SCHEMA,arm="school",seed=config.seed,stage_start=start,stage_target=target,
        practice_heights_mm=list(PRACTICE_HEIGHTS_MM[idx]),exploration_floor=.10,vary_lift=True,demo_weight=.30,library_sha256={"demo":digest},replay_rows={"demo":len(obs)})
    if config.resume:
        p=Path(config.resume).resolve()
        if p.parent!=(run/"checkpoints").resolve() or not start<=resumed_step<target or (parent_meta.get("source_provenance") or {}).get("git_commit")!=spec["source_commit"] or parent_meta.get("run_name")!=run.name:
            raise RuntimeError("Cold school cannot inherit an external learner")
        if resumed_step==start and start:
            prior=read(stage_folder(root,run.name,start)/"training.json")
            if (prior.get("checkpoint_sha256")!=sha(p) or prior.get("step")!=start or prior.get("source_commit")!=spec["source_commit"]
                or prior.get("treatment")!=parent_meta.get("movement_lab") or prior.get("student")!=run.name):
                raise RuntimeError("Unsealed stage transition")
        elif parent_meta.get("movement_lab")!=settings:
            raise RuntimeError("Same-stage memory changed")
    elif start or resumed_step:
        raise RuntimeError("Later stage requires own previous checkpoint")
    return settings,((obs,act,np.full(len(obs),.30,np.float32)) if len(obs) else None)

def qualification(counts):
    """One frozen learner, two independent exam seeds."""
    if set(counts)!=set(EXAM_SEEDS):raise ValueError("Incomplete qualification exam")
    pooled={}
    for cells in counts.values():
        for k,(v,n) in cells.items():
            a,b=pooled.get(k,(0,0));pooled[k]=(a+v,b+n)
    def ratio(predicate):
        a,b=0,0
        for k,(v,n) in pooled.items():
            if predicate(k):a+=v;b+=n
        if not b:raise ValueError("Missing qualification cell")
        return a/b
    def pulse(family=None):return ratio(lambda k:k[0]=="pulse" and k[2]=="mission" and (family is None or k[1].startswith(family+"/")))
    scores=dict(overall=pulse(),resilience=pulse("resilience"),slope=pulse("slope"),control=pulse("control"))
    for h in (48,60):
        scores[f"up{h}"]=ratio(lambda k:k[0]=="signed_stairs" and k[1]==f"step_up/{float(h)}mm" and k[2]=="safe_traversal")
    repeat=all(c.get(("signed_stairs","step_up/80.0mm","safe_traversal"),(0,0))[0]>0 for c in counts.values())
    return dict(scores=scores,goals=GOALS,repeat80=repeat,pass_all=repeat and all(scores[k]>=v for k,v in GOALS.items()))
