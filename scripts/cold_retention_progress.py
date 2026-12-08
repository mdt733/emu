"""Stage-aware Studio status; an intermediate final.pkl is NOT graduation."""
from emu.cold_retention_school import *
import statistics

def school_progress(focus,students,log,active,log_age=None):
    root=Path(focus["root"])
    try:q=read(root/"campaign-status.json")
    except (OSError,ValueError):q={}
    stages=q.get("stages",{});current=q.get("current") or ""
    steps={n:0 for n in STUDENTS}
    for row in students:
        name=row["name"]
        sealed=max((s for s in STAGES if (stage_folder(root,name,s)/"training.json").is_file()),default=0)
        step=row.get("last",{}).get("step") or 0
        steps[name]=max(sealed,min(TARGET,int(step)))
    total=TARGET*len(STUDENTS);done=sum(steps.values())
    if (root/RESULT).is_file():
        phase="Complete";detail="Archive ready; inspect qualification.json";unit="archive";pd,pt=1,1
    elif not (root/"acceptance"/"retention.json").is_file():
        phase="GPU acceptance" if "PRECHECK:" in log else "Preflight setup";detail="Real physics and replay acceptance";unit="acceptance";pd,pt=0,1
    elif current.endswith("-summary") or current.endswith("-development") or current.endswith("-speeds") or current.endswith(tuple(map(str,EXAM_SEEDS))):
        phase="Independent examination";detail=current;unit="exam";pd,pt=0,1
    elif "-at-" in current and not current.endswith("-development"):
        name,age=current.rsplit("-at-",1);target=int(age);idx=STAGES.index(target);start=STAGES[idx-1] if idx else 0
        phase="Knowledge assessment" if start in STAGES[1:-1] and not (library_folder(root,name,target)/"library.json").is_file() else "Student training"
        detail=current;unit="world steps";pd=max(0,min(target,steps.get(name,0))-start);pt=target-start
    else:
        phase="Qualification";detail=current or "Starting";unit="stages";pd,pt=0,1
    return dict(phase=phase,detail=detail,student=next((n for n in STUDENTS if current.startswith(n)),None),
        done=pd,total=pt,unit=unit,lower_bound=False,training_done=done,training_total=total,student_steps=steps,
        sealed=sum(all(stages.get(f"{n}-{e}")=="complete" for e in EXAM_SEEDS) and stages.get(n+"-speeds")=="complete" for n in STUDENTS),students_total=len(STUDENTS),log_age_seconds=log_age,active=active)

def school_eta(focus,students,status,now):
    root=Path(focus["root"])
    try:q=read(root/"campaign-status.json")
    except (OSError,ValueError):q={}
    stages=q.get("stages",{});pending=[n for n in STUDENTS if stages.get(n) not in ("failed","skipped","complete")]
    rates=[float(r["train_steps_per_sec"]) for s in students for r in s.get("history",[])[-4:] if r.get("train_steps_per_sec") and 1000<float(r["train_steps_per_sec"])<150000]
    rate=statistics.median(rates) if rates else 38000.
    work=sum(max(0,TARGET-status["student_steps"].get(n,0)) for n in pending)
    starts=sum(not (stage_folder(root,n,s)/"training.json").is_file() for n in pending for s in STAGES)
    searches=sum(not (library_folder(root,n,s)/"library.json").is_file() for n in pending for s in STAGES[2:])
    exams=sum(stages.get(k)!="complete" for n in STUDENTS if stages.get(n) not in ("failed","skipped") for k in [*(f"{n}-at-{s}-development" for s in STAGES[1:-1]),*(f"{n}-{s}" for s in EXAM_SEEDS),n+"-speeds"])
    parts=[("training",work/rate),("startup",starts*55.),("knowledge",searches*240.),("exams",exams*100.),("acceptance",0. if (root/"acceptance"/"retention.json").is_file() else 240.)]
    total=sum(v for _,v in parts)
    return dict(remaining_seconds=total,low_seconds=total*.8,high_seconds=total*1.6,finish_unix=now+total,current_seconds=None,rate=rate,
        components=[dict(kind=k,seconds=v) for k,v in parts],timeline=[],note="Stage-aware estimate; compilation/search overhead provisional",sample_counts={"rate":len(rates)},stale=False)
