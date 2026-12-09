"""Studio progress for real matched PPO continuations."""
import re,statistics
from pathlib import Path
from emu.momentum_school import *

def campaign_progress(focus,students,log,active,log_age=None):
    root=Path(focus["root"]); names=tuple(focus["manifest"]["students"])
    try:q=read(root/"campaign-status.json")
    except (OSError,ValueError):q={}
    cur=q.get("current") or "";stages=q.get("stages",{})
    notices={n:int(s) for n,s in re.findall(r"^STUDIO TRAIN ([\w-]+) (\d+)$",log,re.M)}
    steps={r["name"]:max(PARENT_STEP,min(TARGET,TARGET if r.get("final_checkpoint") else max(r.get("last",{}).get("step") or PARENT_STEP,notices.get(r["name"],PARENT_STEP)))) for r in students}
    name=next((n for n in names if cur.startswith(n)),None)
    if (root/focus["manifest"]["result"]).is_file():phase,detail,done,total,unit="Complete","Results ZIP ready",1,1,"archive"
    elif not (root/"acceptance"/"combined.json").is_file():phase,detail,done,total,unit=("GPU acceptance" if cur=="acceptance" else "Preflight setup"),"Checking exact parent and real PPO physics",0,1,"acceptance"
    elif cur.endswith("-memory"):phase,detail,done,total,unit="Movement discovery" if name=="D-s9701" else "Memory setup",cur,0,1,"library"
    elif cur.endswith("-exam"):phase,detail,done,total,unit="Independent examinations",cur,0,1,"exam suite"
    elif cur in names:phase,detail,done,total,unit="Student training",cur,steps.get(cur,PARENT_STEP)-PARENT_STEP,TARGET-PARENT_STEP,"world steps"
    else:phase,detail,done,total,unit="Packaging results",cur,0,1,"archive"
    return dict(phase=phase,detail=detail,student=name,done=done,total=total,unit=unit,lower_bound=False,
        training_done=sum(v-PARENT_STEP for v in steps.values()),training_total=(TARGET-PARENT_STEP)*len(names),
        student_steps=steps,sealed=sum(stages.get(n+"-exam")=="complete" for n in names),students_total=len(names),log_age_seconds=log_age,active=active)

def campaign_eta(focus,students,status,now):
    root=Path(focus["root"]); names=tuple(focus["manifest"]["students"])
    try:q=read(root/"campaign-status.json")
    except (OSError,ValueError):q={}
    stages=q.get("stages",{});cur=q.get("current")
    rates=[r["train_steps_per_sec"] for s in students for r in s.get("history",[])[-5:] if r.get("train_steps_per_sec") and 1000<r["train_steps_per_sec"]<150000]
    rate=statistics.median(rates) if rates else 38000.
    components=[];timeline=[];elapsed=0.
    def add(kind,name,seconds,current=False):
        components.append(dict(kind=kind,name=name,seconds=seconds,current=current))
    if not (root/"acceptance"/"combined.json").exists():add("acceptance","GPU smoke",300,True)
    for n in names:
        if stages.get(n) not in ("complete","failed"):
            if n=="D-s9701" and stages.get(n+"-memory")!="complete":add("discovery",n,240,cur==n+"-memory")
            remain=max(0,TARGET-status["student_steps"].get(n,PARENT_STEP))
            if remain:add("training",n,remain/rate+(60 if remain==TARGET-PARENT_STEP else 0),cur==n)
        if stages.get(n)!="failed" and stages.get(n+"-exam") not in ("complete","failed"):add("exams",n,240,cur==n+"-exam")
        timeline.append(dict(name=n,done=stages.get(n+"-exam")=="complete",seconds=sum(c["seconds"] for c in components)))
    if len(names)>1 and stages.get("parent-exam") not in ("complete","failed"):add("exams","parent",240,cur=="parent-exam")
    add("package","results ZIP",15,cur=="package")
    total=sum(c["seconds"] for c in components)
    return dict(remaining_seconds=total,low_seconds=total*.65,high_seconds=total*1.8,finish_unix=now+total,
        current_seconds=next((c["seconds"] for c in components if c["current"]),None),rate=rate,components=components,timeline=timeline,
        sample_counts={"rate":len(rates)},note="Measured PPO throughput; exam/search/compile budgets are provisional",stale=False)
