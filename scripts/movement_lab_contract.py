"""Immutable workday movement laboratory registration and training inputs.

The recipe is derived from the source-pinned study and student ID, not
from an untracked environment variable. Library bytes are hashed and
checked at every launch/resume. No change to checkpoint or sensor schema.
"""
from pathlib import Path
from dataclasses import asdict
import json,hashlib

SCHEMA="emu_movement_lab_v1"
STUDY="ks150-live-skill-scaffold-v6-6da62a69f501"
SOURCE="6da62a69f5011e4905b237a40dc7c742197a1ee2"
PARENT_RESULT="results-live-skill-scaffold-v6.zip"
MODEL="21b5856b7a248e5d5b988e2735255d57ec79bae1a7cab0bcb72f481bfc36f470"
PARENT_STEP=245891072
WORLDS=4096
ROLLOUT=32
UPDATES=448
TARGET=PARENT_STEP+UPDATES*WORLDS*ROLLOUT
RESULT="results-movement-discovery-lab-v1.zip"
SEEDS=(9501,9502)
EXAM_SEEDS=(9880,9881)
PARENTS={
  9501:dict(checkpoint="0dabdf45524847b61ee85075c902f6591c8ae76cc177b8eed87da70ec83d6caa",
            actor="870ae9318dde47831275a270024f506ad493b35f74ce021846e242aacac33b4e",
            config="c05a92d0da81a4c41007c1f5c71517df05d56a6fa4af13525ac8d75ece1f67b6"),
  9502:dict(checkpoint="49cbd053af5fc47e84482292a2bdf63b60487236994e1a6672fc6b8db1cd8877",
            actor="83dad23ed139e85e8e97307b42d63dd63c235f91a6109f3ef228770456342aa1",
            config="c738b4b901a73333d4c1b53597eedb0b1bad2e8d219bb2eb3901ed6e2efbc48a"),
}
ARMS={
    "A":dict(exploration_floor=.10,vary_lift=False,demo_weight=0.,anchor_weight=0.),
    "E":dict(exploration_floor=.22,vary_lift=False,demo_weight=0.,anchor_weight=0.),
    "L":dict(exploration_floor=.10,vary_lift=True,demo_weight=0.,anchor_weight=0.),
    "D":dict(exploration_floor=.10,vary_lift=False,demo_weight=.30,anchor_weight=0.),
    "R":dict(exploration_floor=.10,vary_lift=False,demo_weight=0.,anchor_weight=.30),
    "X":dict(exploration_floor=.22,vary_lift=True,demo_weight=.30,anchor_weight=.30),
}
STUDENTS=tuple(f"{a}-s{s}" for s in SEEDS for a in (tuple(ARMS) if s==9501 else tuple(reversed(ARMS))))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def identify(config):
    run=Path(config.run_dir).resolve()
    if run.name not in STUDENTS or run.parent.name!="runs" or config.seed!=int(run.name.rsplit("s",1)[1]):
        raise ValueError("Unregistered movement lab student")
    return run,run.name.split("-")[0],config.seed

def matching_recipe(parent,child):
    identify(child)
    a,b=asdict(parent),asdict(child)
    if a['steps']!=PARENT_STEP or b['steps']!=TARGET:
        raise ValueError("Movement lab age mismatch")
    for k in ('steps','run_dir','resume','device'):
        a.pop(k);b.pop(k)
    if a!=b or child.skill_uphill_profile!="scaffold-transfer" or child.envs!=WORLDS:
        raise ValueError("Movement lab physical/school recipe changed")

def is_lab_parent(config,meta):
    return (config.steps==TARGET and
            (meta.get('source_provenance') or {}).get('git_commit')==SOURCE)

def validate_lab_parent(config,path,meta):
    from emu.training_config import TrainingConfig
    from emu.adaptive_scaffold import AdaptiveScaffold
    from emu.scaffold_transfer import migrate_teacher
    run,arm,seed=identify(config)
    p=Path(path).resolve();pin=PARENTS[seed]
    if (meta.get('run_name')!=f'B-s{seed}' or meta.get('step')!=PARENT_STEP
        or meta.get('robot_model_sha256')!=MODEL or
        (meta.get('source_provenance') or {}).get('git_commit')!=SOURCE
        or p.parent.name!='checkpoints' or sha(p)!=pin['checkpoint']):
        raise ValueError("Movement lab exact V6 parent mismatch")
    cfg=p.parent.parent/'training_config.json'
    if sha(cfg)!=pin['config']:raise ValueError("Movement lab parent recipe hash mismatch")
    matching_recipe(TrainingConfig.load(cfg),config)
    teacher=AdaptiveScaffold.from_state_dict(meta.get('adaptive_scaffold_teacher'),PARENT_STEP)
    # Changed clearance commands change the teacher's dose distribution;
    # do not mix previous evidence with this newly assigned task.
    return migrate_teacher(teacher) if ARMS[arm]['vary_lift'] else teacher

def training_options(config):
    if config.steps!=TARGET:return None,None
    import numpy as np
    run,arm,seed=identify(config)
    root=run.parent.parent
    spec=read(root/'study.json')
    if (spec.get('schema')!=SCHEMA or spec.get('arms')!=ARMS or
        spec.get('target')!=TARGET or spec.get('parent_source')!=SOURCE
        or spec.get('students')!=list(STUDENTS)):
        raise RuntimeError("Invalid movement lab registration")
    settings=dict(ARMS[arm],arm=arm,seed=seed,library_sha256={},replay_rows={})
    data=[]
    for kind in ('demo','anchor'):
        weight=settings[kind+'_weight']
        if not weight:continue
        folder=root/'discovery'/f'B-s{seed}'
        seal=read(folder/'library.json')
        if seal.get('actor_sha256')!=PARENTS[seed]['actor']:
            raise RuntimeError("Replay actor identity mismatch")
        p=folder/(kind+'.npz');digest=sha(p)
        if digest!=seal['files'][p.name]:raise RuntimeError("Replay library changed")
        with np.load(p,allow_pickle=False) as z:
            obs=np.asarray(z['obs'],dtype=np.float32)
            action=np.asarray(z['action'],dtype=np.float32)
        if (obs.ndim!=2 or obs.shape[1]!=360 or action.shape!=(len(obs),6)
            or len(obs)>16384 or not np.isfinite(obs).all() or not np.isfinite(action).all()
            or np.max(np.abs(action),initial=0.)>1.00001 or len(obs)!=seal[kind+'_rows']):
            raise RuntimeError("Invalid movement replay data")
        settings['library_sha256'][kind]=digest
        settings['replay_rows'][kind]=len(obs)
        if len(obs):data.append((obs,action,np.full(len(obs),weight,dtype=np.float32)))
    # Empty validated library is explicit evidence, never fabricated examples.
    # X still tests exploration/lift/available anchors; D without demos is
    # reported as inactive treatment by the final campaign summary.
    if not data:return settings,None
    return settings,tuple(np.concatenate([v[i] for v in data],axis=0) for i in range(3))



def lab_progress(focus,students,log,active,log_age=None):
    import re
    root=Path(focus['root'])
    try:q=read(root/'campaign-status.json')
    except (OSError,ValueError):q={}
    stages=q.get('stages',{});current=q.get('current')
    notices={n:int(s) for n,s in re.findall(r'^STUDIO TRAIN ([\w-]+) (\d+)$',log,re.M)}
    steps={}
    for s in students:
        name=s['name']
        step=max(PARENT_STEP,s.get('last',{}).get('step') or PARENT_STEP,notices.get(name,PARENT_STEP))
        if s.get('final_checkpoint'):step=TARGET
        steps[name]=max(PARENT_STEP,min(TARGET,step))
    training=sum(s-PARENT_STEP for s in steps.values())
    sealed=sum(s.get('endpoint',False) for s in students)
    if (root/RESULT).is_file():
        phase="Complete";detail="Evidence archive ready; "+("all cases succeeded" if q.get('all_successful') else "inspect failed/skipped cases")
        done,total,unit=1,1,"archive"
    elif not (root/'acceptance'/'combined.json').is_file():
        phase="GPU acceptance" if 'PRECHECK:' in log else "Preflight setup"
        detail="Authenticated V6 parents; baseline and combined GPU checks"
        done,total,unit=0,2,"acceptance profiles"
    elif current and current.startswith('discovery-'):
        phase="Movement discovery";detail="Frozen actor, residual search and physical trajectory library"
        done=sum(stages.get(f'discovery-{s}') in ('complete','failed') for s in SEEDS);total,unit=2,"libraries"
    elif current and (current.startswith('parent-') or current.count('-')==2):
        phase="Parent examinations" if current.startswith('parent-') else "Student examinations"
        detail="Independent autonomous frozen actor exams, two seeds"
        done=sum(stages.get(k)=='complete' for k in stages if k.startswith('parent-') or k.count('-')==2)
        total,unit=2*(len(STUDENTS)+len(SEEDS)),"exam suites"
    elif current in STUDENTS:
        phase="Student training";detail="Matched lab treatment: "+current
        done,total,unit=steps.get(current,PARENT_STEP)-PARENT_STEP,TARGET-PARENT_STEP,"world steps"
    else:
        phase="Packaging results";detail="Sealing comparison and failure evidence";done,total,unit=0,1,"archive"
    return dict(phase=phase,detail=detail,student=current if current in STUDENTS else None,
        done=done,total=total,unit=unit,lower_bound=False,training_done=training,
        training_total=len(STUDENTS)*(TARGET-PARENT_STEP),student_steps=steps,sealed=sealed,
        students_total=len(STUDENTS),log_age_seconds=log_age,active=active)

def lab_eta(focus,students,status,now):
    import statistics
    root=Path(focus['root'])
    try:q=read(root/'campaign-status.json')
    except (OSError,ValueError):q={}
    stages=q.get('stages',{})
    rates=[float(r['train_steps_per_sec']) for s in students for r in s.get('history',[])[-4:]
        if r.get('train_steps_per_sec') and 1000<float(r['train_steps_per_sec'])<150000]
    rate=statistics.median(rates) if rates else 41000.
    pending=[n for n in STUDENTS if stages.get(n) not in ('failed','skipped','complete')]
    work=sum(max(0,TARGET-status['student_steps'].get(n,PARENT_STEP)) for n in pending)
    nsearch=sum(stages.get(f'discovery-{s}') not in ('complete','failed') for s in SEEDS)
    exams=sum(stages.get(k)=='complete' for k in stages if k.startswith('parent-') or k.count('-')==2)
    expected_exams=2*(len(STUDENTS)+len(SEEDS))-2*sum(stages.get(n) in ('failed','skipped') for n in STUDENTS)
    parts=[('training',work/rate),('startup',len(pending)*50.),('discovery',nsearch*360.),
           ('exams',max(0,expected_exams-exams)*95.),('acceptance',0. if (root/'acceptance'/'combined.json').is_file() else 240.)]
    total=sum(v for k,v in parts)
    return dict(remaining_seconds=total,low_seconds=total*.82,high_seconds=total*1.55,finish_unix=now+total,
        current_seconds=None,rate=rate,components=[dict(kind=k,seconds=v) for k,v in parts],timeline=[],
        note="Workday lab estimate; search/compile/exam overhead provisional",sample_counts={"rate":len(rates)},stale=False)
