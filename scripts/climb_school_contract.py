"""Source-pinned V2 school of specialists. V1 remains reproducible."""
from dataclasses import asdict
from pathlib import Path
from scripts.movement_lab_contract import sha,read,MODEL,WORLDS,ROLLOUT,SEEDS

SCHEMA="emu_climb_school_v1"
SOURCE="2fe05ec778322ee0af84f8d06cb4a84c848198c4"
STUDY="specialist-lab-v2-2fe05ec77832"
PARENT_RESULT="results-specialist-lab-v2.zip"
PARENT_STEP=346554368
UPDATES=320
TARGET=PARENT_STEP+UPDATES*WORLDS*ROLLOUT
RESULT="results-climb-school-v1.zip"
EXAM_SEEDS=(9892,9893)
PARENTS={
9501:dict(checkpoint="e5cc98c9ea96432ff189160bee15c1d9391184a42127e0b4265a7477730b7d5a",actor="658a3dbf27b51e5689799dfb9bace71043a03e412ddeaa4abccc0c12d392e9b8",config="c9cd01001adebd690ee536b2d6cffadd85d8a255a1e8ae3cadf2646814e7f13c"),
9502:dict(checkpoint="c13f9333f205c0030cad55eaab2a8b04ae7cea6bfffdb0f5f624359d1b0cdc71",actor="83b6b5a3d20583a74d1998ae7c888451f0547a5e9f053dc7ee47e571b1c8df6c",config="050a35ac111e36960f97a6eeb617798a48fde3ac8396aad93018892f7c421209"),
}
FACULTY_SEAL="f38b80d04f2e416ddc2f44f3eda087940e795ac8f66bddd166279d258332a4be"
DEMO_PIN="6a2ef5bc3c5fa9ba99c512105500fcc6362eaaa1ec9dcf5c96f1ff6197718a86"
REVERSE_SEALS={"A-s9502":"b6a526cbafc6f2b827c547cc3975f6dd0f6c73dcbd3e75fe8e081dd8a229f3f9","X-s9502":"c0e78a28fb5bb2b9be01c0eda76e3bd84766379997783f1c34b65519d7c322f6"}
ARMS={
"A":dict(exploration_floor=.10,vary_lift=True,demo_weight=.30,expand=False),
"B":dict(exploration_floor=.10,vary_lift=True,demo_weight=.30,expand=True),
}
STUDENTS=("A-s9501","B-s9501","B-s9502","A-s9502")
MAX_ROWS=16384

def identify(config):
    run=Path(config.run_dir).resolve()
    if run.name not in STUDENTS or run.parent.name!="runs" or config.seed!=int(run.name.rsplit("s",1)[1]):
        raise ValueError("Unregistered specialist student")
    return run,run.name.split("-")[0],config.seed

def matching_recipe(parent,child):
    identify(child)
    a,b=asdict(parent),asdict(child)
    if a['steps']!=PARENT_STEP or b['steps']!=TARGET:raise ValueError("Specialist lab age mismatch")
    for k in ('steps','run_dir','resume','device'):a.pop(k);b.pop(k)
    if a!=b or child.skill_uphill_profile!="scaffold-transfer" or child.envs!=WORLDS:
        raise ValueError("Specialist lab physical/school recipe changed")

def is_lab_parent(config,meta):
    return config.steps==TARGET and (meta.get('source_provenance') or {}).get('git_commit')==SOURCE

def validate_lab_parent(config,path,meta):
    from emu.training_config import TrainingConfig
    from emu.adaptive_scaffold import AdaptiveScaffold
    _,arm,seed=identify(config);p=Path(path).resolve();pin=PARENTS[seed]
    if (meta.get('run_name')!=f'B-s{seed}' or meta.get('step')!=PARENT_STEP
        or meta.get('robot_model_sha256')!=MODEL or (meta.get('source_provenance') or {}).get('git_commit')!=SOURCE
        or p.parent.name!='checkpoints' or sha(p)!=pin['checkpoint']):
        raise ValueError("Climb school exact B parent mismatch")
    cfg=p.parent.parent/'training_config.json'
    if sha(cfg)!=pin['config']:raise ValueError("Specialist lab parent config changed")
    matching_recipe(TrainingConfig.load(cfg),config)
    settings=meta.get('movement_lab',{})
    if settings.get('arm')!='B' or settings.get('vary_lift') is not True or settings.get('exploration_floor')!=.10:
        raise ValueError("Wrong parent imitation treatment")
    return AdaptiveScaffold.from_state_dict(meta.get('adaptive_scaffold_teacher'),PARENT_STEP)

def training_options(config):
    if config.steps!=TARGET:return None,None
    import numpy as np
    run,arm,seed=identify(config);root=run.parent.parent
    spec=read(root/'study.json')
    if (spec.get('schema')!=SCHEMA or spec.get('arms')!=ARMS or spec.get('target')!=TARGET
        or spec.get('parent_source')!=SOURCE or spec.get('students')!=list(STUDENTS)):
        raise RuntimeError("Invalid specialist lab registration")
    settings=dict(ARMS[arm],arm=arm,seed=seed,library_sha256={},replay_rows={})
    folder=root/'discovery'/'faculty'
    seal=read(folder/'library.json')
    if seal.get('parent_source')!=SOURCE or seal.get('base_sha256')!=DEMO_PIN:raise RuntimeError("Wrong base faculty")
    name='expanded' if ARMS[arm]['expand'] else 'base'
    p=folder/(name+'.npz');digest=sha(p)
    if digest!=seal['files'][p.name] or (name=='base' and digest!=DEMO_PIN):raise RuntimeError("Climb library hash mismatch")
    with np.load(p,allow_pickle=False) as z:
        obs=np.asarray(z['obs'],np.float32);act=np.asarray(z['action'],np.float32)
    if (obs.shape!=(len(obs),360) or act.shape!=(len(obs),6) or not 0<len(obs)<=MAX_ROWS or
        not np.isfinite(obs).all() or not np.isfinite(act).all() or np.max(np.abs(act))>1.00001 or len(obs)!=seal[name+'_rows']):
        raise RuntimeError("Invalid climb library")
    if name=='expanded' and len(obs)<=seal['base_rows']:raise RuntimeError("No new demonstrations")
    settings['library_sha256']['demo']=digest;settings['replay_rows']['demo']=len(obs)
    return settings,(obs,act,np.full(len(obs),.30,np.float32))

def lab_progress(focus,students,log,active,log_age=None):
    import re
    root=Path(focus['root'])
    try:q=read(root/'campaign-status.json')
    except (OSError,ValueError):q={}
    stages=q.get('stages',{});cur=q.get('current')
    notices={n:int(s) for n,s in re.findall(r'^STUDIO TRAIN ([\w-]+) (\d+)$',log,re.M)}
    steps={s['name']:max(PARENT_STEP,min(TARGET,TARGET if s.get('final_checkpoint') else max(s.get('last',{}).get('step') or PARENT_STEP,notices.get(s['name'],PARENT_STEP)))) for s in students}
    if (root/RESULT).is_file():
        phase="Complete";detail="Archive ready; "+("all cases succeeded" if q.get('all_successful') else "inspect failed/skipped cases");done,total,unit=1,1,"archive"
    elif not (root/'acceptance'/'combined.json').is_file():
        phase="GPU acceptance" if 'PRECHECK:' in log else "Preflight setup";detail="Exact B parents and varied clearance/replay smoke";done,total,unit=0,1,"acceptance"
    elif cur and (cur.startswith('discovery-') or cur.startswith('reverse-') or cur=='faculty'):
        phase="Specialist discovery";detail=cur+" · search, dynamic-state capture, reverse PPO or library";done=sum(stages.get(k) in ('complete','failed') for k in ('discovery-B-s9501','discovery-B-s9502','faculty','reverse-A-s9502','reverse-X-s9502'));total,unit=5,"faculty stages"
    elif cur in STUDENTS:
        phase="Student training";detail="Matched continuation "+cur;done,total,unit=steps[cur]-PARENT_STEP,TARGET-PARENT_STEP,"world steps"
    elif cur and ('parent-' in cur or cur.count('-')>=2):
        phase="Independent examinations";detail=cur;done=sum(v=='complete' and ('parent-' in k or k.endswith(tuple(map(str,EXAM_SEEDS))) or k.endswith('-speeds')) for k,v in stages.items());total,unit=3*(len(STUDENTS)+len(SEEDS)),"exam suites"
    else:phase="Packaging results";detail="Sealing evidence";done,total,unit=0,1,"archive"
    return dict(phase=phase,detail=detail,student=cur if cur in STUDENTS else None,done=done,total=total,unit=unit,
        lower_bound=False,training_done=sum(v-PARENT_STEP for v in steps.values()),training_total=len(STUDENTS)*(TARGET-PARENT_STEP),
        student_steps=steps,sealed=sum(bool(s.get('endpoint')) for s in students),students_total=len(STUDENTS),log_age_seconds=log_age,active=active)

def lab_eta(focus,students,status,now):
    import statistics
    root=Path(focus['root'])
    try:q=read(root/'campaign-status.json')
    except (OSError,ValueError):q={}
    stages=q.get('stages',{})
    rates=[float(r['train_steps_per_sec']) for s in students for r in s.get('history',[])[-4:] if r.get('train_steps_per_sec') and 1000<float(r['train_steps_per_sec'])<150000]
    rate=statistics.median(rates) if rates else 41000.
    pending=[n for n in STUDENTS if stages.get(n) not in ('failed','skipped','complete')]
    work=sum(TARGET-status['student_steps'].get(n,PARENT_STEP) for n in pending)
    parts=[('training',work/rate),('startup',len(pending)*55.),('search',sum(stages.get('discovery-'+n) not in ('complete','failed') for n in ('B-s9501','B-s9502'))*360.),
        ('reverse',sum(stages.get('reverse-'+n) not in ('complete','failed','skipped') for n in REVERSE_SEALS)*600.),('exams',max(0,3*(len(STUDENTS)+len(SEEDS))-sum(v=='complete' and (k.endswith(tuple(map(str,EXAM_SEEDS))) or k.endswith('-speeds')) for k,v in stages.items()))*80.),
        ('acceptance',0. if (root/'acceptance'/'combined.json').exists() else 240.)]
    total=sum(v for _,v in parts)
    return dict(remaining_seconds=total,low_seconds=total*.8,high_seconds=total*1.65,finish_unix=now+total,current_seconds=None,rate=rate,
        components=[dict(kind=k,seconds=v) for k,v in parts],timeline=[],note="Provisional specialist search/compile/learning forecast",sample_counts={"rate":len(rates)},stale=False)
