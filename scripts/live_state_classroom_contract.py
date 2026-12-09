"""Host-only registration and Studio status for the support-transfer lab."""
import json, statistics,time
from pathlib import Path
SOURCE="78700c27158592b1948c1997ff81c7dd9f4ee523"
PARENT_STUDY="outcome-school-v1-78700c2715859"
PARENT_ACTOR="e9823ecb6d77b9d4f00706b34bad8784f6c7cdacd1cd6143bc61c757b3582cc0"
PARENT_RECEIPT="d8cdfe95260f0c6b126ee2fc4524f375ee2e0aa7c7a9e4433f0123d3ded3768c"
PARENT_REGISTRATION="2e91a852b556dd9d91737f91bc5b4f34d5088c5c40e044bda2d07fb2e4a1c25a"
PARENT_STEP=141033472
MODEL="21b5856b7a248e5d5b988e2735255d57ec79bae1a7cab0bcb72f481bfc36f470"
DISCOVERY_HEIGHTS=(28,32,40,48)
FACULTY_SEEDS=(71621,71622)
STUDENTS=("reverse","fresh")
STAGES=("finish","transfer","preparation","fresh")
WORLDS=96
ROLLOUT=32
UPDATES=1536
CHECK_EVERY=768
TARGET=WORLDS*ROLLOUT*UPDATES*len(STAGES)
HEIGHTS=(28,32,36,40,44,48)
SPEEDS=(.25,.35,.45,.50)
SEEDS=(71611,71612,71613,71614)
RESULT="results-live-state-classroom-v1.zip"

def read_status(focus):
    try:
        q=json.loads((Path(focus["root"])/"transfer-status.json").read_text())
        return q if q.get("source_commit")==focus["commit"] else {}
    except (OSError,ValueError):return {}

def progress(focus,students,log,active,log_age=None):
    q=read_status(focus);steps={n:int(q.get("steps",{}).get(n,0)) for n in STUDENTS}
    phase=q.get("phase","Authenticating discovery");name=q.get("actor");stage=q.get("stage")
    root=Path(focus["root"])
    manifest=focus.get("manifest",{})
    target=int(manifest.get("target_step",TARGET));stage_budget=target//len(STAGES)
    complete=(root/manifest.get("result",RESULT)).is_file()
    if complete and phase!="Failed":phase="Complete"
    if phase=="Specialist PPO":
        total=stage_budget;idx=q.get("stage_index",STAGES.index(stage) if stage in STAGES else 0)
        done=max(0,min(total,steps.get(name,0)-idx*total));unit="world steps"
    else:done=int(complete);total=1;unit="stage"
    return dict(phase=phase,detail=(str(stage)+" · "+str(q.get("detail",""))) if stage else q.get("detail","Verifying exact stored movement commands"),student=name,done=done,total=total,unit=unit,lower_bound=False,
        training_done=sum(steps.values()),training_total=target*len(STUDENTS),student_steps=steps,
        sealed=sum((root/"evidence"/n/"endpoint.json").is_file() for n in STUDENTS),students_total=len(STUDENTS),log_age_seconds=log_age,active=active)

def eta(focus,students,status,now):
    q=read_status(focus);rates=[r for r in q.get("rates",[]) if isinstance(r,(int,float)) and r>0]
    rate=statistics.median(rates[-12:]) if rates else 1500.
    components=[];timeline=[];total=0.
    def add(kind,name,seconds,current=False):
        nonlocal total
        total+=seconds;components.append(dict(kind=kind,name=name,seconds=seconds,current=current))
    if not q.get("captured"):add("startup","Discover, regenerate and audit",480,status["phase"]!="Specialist PPO")
    target=int(focus.get("manifest",{}).get("target_step",TARGET))
    for n in STUDENTS:
        remaining=max(0,target-status["student_steps"][n])
        if remaining:add("training",n,remaining/rate,n==status["student"] and status["phase"]=="Specialist PPO")
        timeline.append(dict(name=n,done=remaining==0,seconds=total))
    old=target!=TARGET
    check_names=STAGES if old else tuple(f"{s}-{u:04d}" for s in STAGES for u in range(CHECK_EVERY,UPDATES+1,CHECK_EVERY))
    checks=sum(not (Path(focus["root"])/"transfer-development"/n/s/"trajectories.json").is_file() for n in STUDENTS for s in check_names)
    if checks:add("exams","Development checks",checks*20.,status["phase"]=="Development examination")
    if not q.get("exam_complete"):add("exams","Independent fresh exam and separate faculty harvest",240,status["phase"]=="Fresh examination")
    add("package","Compact ZIP",8,status["phase"]=="Packaging results")
    return dict(remaining_seconds=total,low_seconds=total*.65,high_seconds=total*1.8,finish_unix=now+total,
        current_seconds=next((c["seconds"] for c in components if c["current"]),None),rate=rate if rates else None,components=components,timeline=timeline,
        sample_counts={"rate":len(rates)},note="Measured specialist PPO rate; capture/exam budgets provisional" if rates else "Provisional planning estimate until first PPO update",stale=False)

def cells(focus):
    import csv
    root=Path(focus["root"]);out={}
    for name in STUDENTS:
        if not (root/"evidence"/name/"endpoint.json").is_file():continue
        groups={}
        try:
            with (root/"evidence"/name/"worlds.csv").open(newline="") as f:
                for r in csv.DictReader(f):
                    h,v=int(r["height_mm"]),float(r["vx_mps"])
                    c=groups.setdefault((h,v),dict(height_mm=h,speed=v,n=0,lead=0,both=0,survived=0,near=0,strict=0,approach_vx=None,approach_n=0))
                    c["n"]+=1;c["lead"]+=int(r["lead_foot_top"]);c["both"]+=int(r["both_feet_top_five"]);c["survived"]+=int(r["survived"])
                    safe=int(r["trace_safe"]) and int(r["survived"])
                    c["near"]+=int(bool(safe and int(r["lab_near_traversal"])));c["strict"]+=int(bool(safe and int(r["traversed_5frame"])))
        except (OSError,ValueError,KeyError):continue
        out[name]=[c for c in groups.values() if c["n"]==16]
    return out
