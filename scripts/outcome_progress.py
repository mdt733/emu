"""Host Studio counters and ETA for retention-first study."""
import re,statistics
from pathlib import Path
from emu.outcome_school import STUDENTS,PARENT_STEP,TARGET,RESULT,STAGES,stage_folder,read

def progress(focus,students,log,active,log_age=None):
    root=Path(focus["root"])
    try:q=read(root/"campaign-status.json")
    except (OSError,ValueError):q={}
    cur=q.get("current") or "";stages=q.get("stages",{})
    notices={n:int(s) for n,s in re.findall(r"^STUDIO TRAIN ([\w-]+) (\d+)$",log,re.M)}
    steps={n:max(PARENT_STEP,min(TARGET,notices.get(n,PARENT_STEP))) for n in STUDENTS}
    for r in students:
        n=r["name"]
        if n in steps:
            sealed=max((s for s in STAGES if (stage_folder(root,n,s)/"training.json").is_file()),default=PARENT_STEP)
            steps[n]=max(PARENT_STEP,min(TARGET,max(sealed,r.get("last",{}).get("step") or PARENT_STEP,notices.get(n,PARENT_STEP))))
    name=next((n for n in STUDENTS if cur.startswith(n)),None)
    if (root/RESULT).is_file():phase,detail,done,total,unit="Complete","Compact results ready",1,1,"archive"
    elif stages.get("acceptance")!="complete":phase,detail,done,total,unit="GPU acceptance","Authenticating parents and testing protected PPO",0,1,"acceptance"
    elif cur.startswith("anchors-"):phase,detail,done,total,unit="Shared faculty","Verify previously discovered teaching material",int(stages.get("anchors-shared")=="complete"),1,"library"
    elif cur.endswith("-development"):phase,detail,done,total,unit="Development recovery probe",cur,0,1,"probe"
    elif "-at-" in cur:
        n,age=cur.rsplit("-at-",1);end=int(age);idx=STAGES.index(end);start=PARENT_STEP if not idx else STAGES[idx-1]
        phase,detail,done,total,unit="Student training",cur,max(0,min(end-start,steps[n]-start)),end-start,"world steps"
    elif cur.endswith("-exam"):phase,detail,done,total,unit="Independent examinations",cur,0,1,"exam suite"
    elif cur in STUDENTS:phase,detail,done,total,unit="Student training",cur,steps[cur]-PARENT_STEP,TARGET-PARENT_STEP,"world steps"
    else:phase,detail,done,total,unit="Packaging results",cur,0,1,"archive"
    return dict(phase=phase,detail=detail,student=name,done=done,total=total,unit=unit,lower_bound=False,training_done=sum(v-PARENT_STEP for v in steps.values()),training_total=(TARGET-PARENT_STEP)*len(STUDENTS),student_steps=steps,sealed=sum(stages.get(n+"-exam")=="complete" for n in STUDENTS),students_total=len(STUDENTS),log_age_seconds=log_age,active=active)

def eta(focus,students,status,now):
    root=Path(focus["root"])
    try:q=read(root/"campaign-status.json")
    except (OSError,ValueError):q={}
    stages=q.get("stages",{});cur=q.get("current")
    rates=[float(r["train_steps_per_sec"]) for s in students for r in s.get("history",[])[-5:] if r.get("train_steps_per_sec") and 1000<float(r["train_steps_per_sec"])<150000]
    rate=statistics.median(rates) if rates else 38000.
    components=[];timeline=[]
    def add(kind,name,seconds,current=False):components.append(dict(kind=kind,name=name,seconds=seconds,current=current))
    if stages.get("acceptance")!="complete":add("acceptance","GPU smoke",300,cur=="acceptance")
    if stages.get("anchors-shared")!="complete":add("memory","Shared outcome faculty",360,cur=="anchors-shared")
    for n in STUDENTS:
        if stages.get(n) not in ("complete","failed"):
            remain=max(0,TARGET-status["student_steps"].get(n,PARENT_STEP))
            if remain:add("training",n,remain/rate+60,cur==n)
        if stages.get(n)!="failed":
            for s in STAGES:
                k=f"{n}-at-{s}-development"
                if stages.get(k)!="complete":add("development",k,100,cur==k)
        if stages.get(n)!="failed" and stages.get(n+"-exam") not in ("complete","failed"):add("exams",n,360,cur==n+"-exam")
        timeline.append(dict(name=n,done=stages.get(n+"-exam")=="complete",seconds=sum(c["seconds"] for c in components)))
    if stages.get("parent-development")!="complete":add("development","Parent recovery reference",100,cur=="parent-development")
    for s in (9801,):
        n=f"parent-s{s}-exam"
        if stages.get(n) not in ("complete","failed"):add("exams",n,360,cur==n)
    add("package","Compact evidence",15,cur=="package")
    total=sum(c["seconds"] for c in components)
    return dict(remaining_seconds=total,low_seconds=total*.70,high_seconds=total*1.8,finish_unix=now+total,current_seconds=next((c["seconds"] for c in components if c["current"]),None),rate=rate,components=components,timeline=timeline,sample_counts={"rate":len(rates)},note="Measured PPO throughput; anchor and exam budgets provisional",stale=False)
