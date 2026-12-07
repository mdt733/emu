"""Source-pinned V2 school of specialists. V1 remains reproducible."""
from dataclasses import asdict
from pathlib import Path
from scripts.movement_lab_contract import sha,read,MODEL,WORLDS,ROLLOUT,SEEDS

SCHEMA="emu_specialist_lab_v2"
SOURCE="e08b29a2cc72e5c4cab4aae30c9458001b5fe212"
STUDY="movement-discovery-lab-v1-e08b29a2cc72"
PARENT_RESULT="results-movement-discovery-lab-v1.zip"
PARENT_STEP=304611328
UPDATES=320
TARGET=PARENT_STEP+UPDATES*WORLDS*ROLLOUT
RESULT="results-specialist-lab-v2.zip"
EXAM_SEEDS=(9890,9891)
PARENTS={
9501:dict(checkpoint="597690c3e72c49d17f262da8346f596f2b8f7347092e0210f779e8c7f0e6f956",actor="a26ac17df620b32c17ff6e6c0781052266799f354db655297d85f6a8097e197e",config="0575e6ea23aacae00b38cb022e49ce1c1e08db102c73933cddca2c1d4e5f8ef8"),
9502:dict(checkpoint="c3f3ff5e2a0c50f435720e5ec8e8f5d9fabbcdc09bac96d18604c74b31fbc585",actor="19d5c78c1003aa02380b674199a3c2e60813f38dc3281ab0ca3071ae1e793eb0",config="d8fefac8b32c21c85119958e9a54e9d098123e428c202e808d743d6f96ab4728"),
}
TEACHERS={
"A-s9502":dict(actor="8be8fc0b84658913ac0e33136b03ff2c0701435ad05988fef58dc020872f3afe"),
"X-s9502":dict(actor="d693de1399b4b8cbd8ce6727ae9f4f93d0c344b574cc157eca63bde6962fc309"),
}
# Exact previous trace libraries, separately authenticated. New discovery
# receipts include all generated trace hashes; old trace files are immutable.
HISTORICAL={
"B-s9501":dict(actor="870ae9318dde47831275a270024f506ad493b35f74ce021846e242aacac33b4e",files={
"trajectories.json":"1f1e5835459ddfa42222f2b2cb1b4d95b36aa691bf4ca337bfe00077ec36b688",
"trajectories-70101.npz":"f4c6c8ae034dc51f40912be52de283e1f3ad09fa607f6b9e94d692d79236fe37",
"trajectories-70131.npz":"2739e746ac4b04804819d98ab547e027b880fadf1a4c88e1679ecbb840fd569d",
"trajectories-70132.npz":"0d4f2d853576f42ac76c29610ed9b71103f7c9c7de1e0e6a20066f767bcf20c7",
"trajectories-70133.npz":"be83e027c6c0e50ee5c22b0992a951298facd7b5efbfd7335fa7666c5625fc4d",
"trajectories-70134.npz":"b1e4f923dc2f4462f4148ab1f76e6f2c8596f0bb7bd9e1a6bc99b04e482d1b48"}),
"B-s9502":dict(actor="83dad23ed139e85e8e97307b42d63dd63c235f91a6109f3ef228770456342aa1",files={
"trajectories.json":"b2ea9f5a72f0988f01dc85d2f76300a176c8269ba7332f29926458dbfcbd07c8",
"trajectories-70101.npz":"44c793600adc8b6f43fe1f16262f8ad48bce1549d56963ab2e9934957993088c",
"trajectories-70131.npz":"d9f65c7935c88e27fc9de2bdf3e00bc368281df1bda36fd843601bea4c60e787",
"trajectories-70132.npz":"036f5bf3df22b2bcd5a04e7e699074d9edd40e4cf95b882c4e6dac3b558ed76f",
"trajectories-70133.npz":"82b599555924e4634c380cfc96ce11a35363ee2365157d4aaba56a57214eb013",
"trajectories-70134.npz":"6be233d94bb734631f3ba1ce3bcba2ca0f7596088122d9597c3196828584cd88"}),
}
ARMS={
"A":dict(exploration_floor=.10,vary_lift=True,demo_weight=0.,reverse_weight=0.),
"B":dict(exploration_floor=.10,vary_lift=True,demo_weight=.30,reverse_weight=0.),
"C":dict(exploration_floor=.10,vary_lift=True,demo_weight=0.,reverse_weight=.30),
"D":dict(exploration_floor=.10,vary_lift=True,demo_weight=.30,reverse_weight=.30),
}
STUDENTS=tuple(f"{a}-s{s}" for s in SEEDS for a in (tuple(ARMS) if s==9501 else tuple(reversed(ARMS))))
REVERSE_UPDATES=96
REVERSE_WORLDS=128
REVERSE_STAGES=("recovery","transfer","preparation","fresh")
SPEED_EXAM_SEEDS=(70381,70382)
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
    if (meta.get('run_name')!=f'L-s{seed}' or meta.get('step')!=PARENT_STEP
        or meta.get('robot_model_sha256')!=MODEL or (meta.get('source_provenance') or {}).get('git_commit')!=SOURCE
        or p.parent.name!='checkpoints' or sha(p)!=pin['checkpoint']):
        raise ValueError("Specialist lab exact L parent mismatch")
    cfg=p.parent.parent/'training_config.json'
    if sha(cfg)!=pin['config']:raise ValueError("Specialist lab parent config changed")
    matching_recipe(TrainingConfig.load(cfg),config)
    settings=meta.get('movement_lab',{})
    if settings.get('arm')!='L' or settings.get('vary_lift') is not True or settings.get('exploration_floor')!=.10:
        raise ValueError("Wrong parent clearance treatment")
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
    data=[]
    for kind in ('demo','reverse'):
        weight=settings[kind+'_weight']
        if not weight:continue
        folder=root/'discovery'/'faculty'
        seal=read(folder/'library.json');p=folder/(kind+'.npz')
        if seal.get('parent_source')!=SOURCE or seal.get('model_sha256')!=MODEL or seal.get('teachers')!=TEACHERS:
            raise RuntimeError("Faculty identity mismatch")
        digest=sha(p)
        if digest!=seal['files'][p.name]:raise RuntimeError("Faculty library changed")
        with np.load(p,allow_pickle=False) as z:
            obs=np.asarray(z['obs'],np.float32);act=np.asarray(z['action'],np.float32)
        if (obs.ndim!=2 or obs.shape[1]!=360 or act.shape!=(len(obs),6) or len(obs)>MAX_ROWS
            or not np.isfinite(obs).all() or not np.isfinite(act).all()
            or np.max(np.abs(act),initial=0.)>1.00001 or len(obs)!=seal[kind+'_rows']):
            raise RuntimeError("Invalid faculty library")
        settings['library_sha256'][kind]=digest;settings['replay_rows'][kind]=len(obs)
        if not len(obs):raise RuntimeError("Inactive "+kind+" treatment; no verified examples")
        data.append((obs,act,np.full(len(obs),weight,np.float32)))
    if not data:return settings,None
    # Equal exposure per active library in combined arm, irrespective of
    # raw number of rows. Deterministic balanced resampling preserves pins.
    n=max(len(x[0]) for x in data)
    balanced=[tuple(v[np.arange(n)%len(x[0])] for v in x) for x in data]
    return settings,tuple(np.concatenate([x[i] for x in balanced],axis=0) for i in range(3))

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
        phase="GPU acceptance" if 'PRECHECK:' in log else "Preflight setup";detail="Exact L parents and varied clearance/replay smoke";done,total,unit=0,1,"acceptance"
    elif cur and (cur.startswith('discovery-') or cur.startswith('reverse-') or cur=='faculty'):
        phase="Specialist discovery";detail=cur+" · search, dynamic-state capture, reverse PPO or library";done=sum(stages.get(k) in ('complete','failed') for k in ('discovery-A-s9502','discovery-X-s9502','reverse-A-s9502','reverse-X-s9502','faculty'));total,unit=5,"faculty stages"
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
    parts=[('training',work/rate),('startup',len(pending)*55.),('search',sum(stages.get('discovery-'+n) not in ('complete','failed') for n in TEACHERS)*360.),
        ('reverse',sum(stages.get('reverse-'+n) not in ('complete','failed','skipped') for n in TEACHERS)*600.),('exams',max(0,3*(len(STUDENTS)+len(SEEDS))-sum(v=='complete' and (k.endswith(tuple(map(str,EXAM_SEEDS))) or k.endswith('-speeds')) for k,v in stages.items()))*80.),
        ('acceptance',0. if (root/'acceptance'/'combined.json').exists() else 240.)]
    total=sum(v for _,v in parts)
    return dict(remaining_seconds=total,low_seconds=total*.8,high_seconds=total*1.65,finish_unix=now+total,current_seconds=None,rate=rate,
        components=[dict(kind=k,seconds=v) for k,v in parts],timeline=[],note="Provisional specialist search/compile/learning forecast",sample_counts={"rate":len(rates)},stale=False)
