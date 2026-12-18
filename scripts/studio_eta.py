"""Read-only wall-clock forecasts, independent of the measured progress bar.

Durations are estimates, not evidence of finished work. Legacy pinned jobs
remain readable. New runner timing notices record successful wall-clock
stages, including process initialization, compilation and receipt writing.
"""
from __future__ import annotations
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from statistics import median
import math
import re
import time

# Warm recent KS150 archives, widened for cold compilation / host overhead.
# These are priors, not measured timings for the current job.
PRIORS={
    "setup":(30.,10.,120.), "acceptance":(150.,65.,360.),
    "startup":(75.,10.,180.), "pulse":(50.,35.,180.),
    "matrix":(30.,18.,120.), "seal":(8.,2.,30.),
    "package":(6.,2.,30.), "rate":(39700.,18000.,43000.),
}
NOTICE=re.compile(r"^STUDIO TIME (\d+(?:\.\d+)?) (setup|acceptance|train|pulse|matrix|seal|package) ([\w-]+) (start|end)$",re.M)

@contextmanager
def timed_stage(kind,name):
    print(f"STUDIO TIME {time.time():.3f} {kind} {name} start",flush=True)
    yield
    print(f"STUDIO TIME {time.time():.3f} {kind} {name} end",flush=True)

def valid(x):
    return isinstance(x,(int,float)) and math.isfinite(x) and x>0

def stat_time(path):
    try: return path.stat().st_mtime
    except OSError: return None

def read_timings(log):
    completed={}
    starts={}
    for line in log.splitlines():
        if line.startswith("--- "):
            starts.clear()
        match=NOTICE.fullmatch(line)
        if not match: continue
        stamp,kind,name,event=match.groups()
        key=(kind,name); stamp=float(stamp)
        if event=="start": starts[key]=stamp
        elif key in starts:
            seconds=stamp-starts.pop(key)
            if 0<seconds<86400:
                completed.setdefault(kind,[]).append(seconds)
    return completed,starts

@lru_cache(maxsize=32)
def log_samples(path,mtime,size):
    try:
        with open(path,"rb") as f:
            f.seek(max(0,size-2_000_000))
            log=f.read().decode(errors="replace")
    except OSError: return {}
    measured,_=read_timings(log)
    # Legacy timings cover compute only; allow explicit host overhead.
    if not measured.get("pulse"):
        measured["pulse"]=[float(x)+8 for x in re.findall(r"\(([\d.]+)s MJX call\)",log)]
    if not measured.get("matrix"):
        measured["matrix"]=[512*350/float(x.replace(",",""))+8
            for x in re.findall(r"v5053 complete: 400 independent trials, ([\d,]+) world-steps/s",log)
            if float(x.replace(",",""))>0]
    measured["startup"]=[float(x)+5 for x in re.findall(r"compile\+first_update=([\d.]+)s",log)]
    return measured

def history_samples(state,focus):
    result={}
    # Only local KS150 Study Studio logs; not unrelated jobs or network data.
    if focus["manifest"].get("profile")!="h40-spring-only" or focus["manifest"].get("worlds")!=4096:
        return result
    try:
        paths=sorted(Path(state).glob("ks150-live-skill-*.log"),
                     key=lambda p:p.stat().st_mtime,reverse=True)[:8]
        for p in reversed(paths):
            s=p.stat()
            for k,v in log_samples(str(p),s.st_mtime_ns,s.st_size).items():
                result.setdefault(k,[]).extend(x for x in v if valid(x))
    except OSError: pass
    return result

def recent_rates(history):
    rates=[]
    for a,b in zip(history,history[1:]):
        sa,sb=a.get("step"),b.get("step")
        ta,tb=a.get("elapsed_s"),b.get("elapsed_s")
        if all(valid(x) for x in (sa,sb,ta,tb)) and sb>sa and tb>ta:
            rate=(sb-sa)/(tb-ta)
            if 100<=rate<=1_000_000: rates.append(rate)
        else: rates=[] # do not bridge a resumed/rolled-back timeline
    return rates[-6:]

def estimate(kind,samples):
    v=[x for x in samples if valid(x)][-12:]
    mid,lo,hi=PRIORS[kind]
    if not v: return (mid,lo,hi)
    mid=median(v)
    # Empirical planning envelope, not a confidence interval. Preserve
    # observed slow/cold samples; sparse samples retain wide bounds.
    return (mid,min(v)*(.8 if len(v)>=3 else .55),
            max(v)*(1.25 if len(v)>=3 else 1.8))

def subtract(triple,elapsed):
    if elapsed is None: return triple
    mid,lo,hi=triple
    # Never claim an unfinished stage has zero time left. An overrun
    # expands the range instead of indefinitely counting down to zero.
    if elapsed>=mid:
        return (max(5.,mid*.3),2.,max(hi-elapsed,mid,elapsed*.35))
    return (max(2.,mid-elapsed),max(1.,lo-elapsed),max(5.,hi-elapsed))

def forecast(focus,students,status,log,state,now=None):
    now=time.time() if now is None else now
    m=focus["manifest"]; root=Path(focus["root"])
    phase=status["phase"]; active=status["active"]
    if phase=="Complete":
        return dict(remaining_seconds=0,low_seconds=0,high_seconds=0,
                    finish_unix=None,current_seconds=0,rate=None,components=[],timeline=[],
                    note="Results archive complete",sample_counts={},stale=False)
    if not active: return None
    if m.get("module")=="scripts.gen2":
        if phase!="Student training" or not students:
            return None
        rates=recent_rates(students[0].get("history", []))
        if not rates:
            return None
        remaining=status["training_total"]-status["training_done"]
        seconds=remaining/median(rates)
        return dict(remaining_seconds=seconds,low_seconds=remaining/max(rates),
                    high_seconds=remaining/min(rates),finish_unix=now+seconds,
                    current_seconds=seconds,rate=median(rates),timeline=[],
                    components=[dict(kind="Training",seconds=seconds)],
                    note="PPO finish only. Frozen exams follow.",
                    sample_counts={"rate":len(rates)},stale=False)
    if m.get("module")=="scripts.cold_learning_school":
        from scripts.cold_learning_progress import school_eta
        return school_eta(focus,students,status,now)
    if m.get("module")=="scripts.outcome_school":
        from scripts.outcome_progress import eta as outcome_eta
        return outcome_eta(focus,students,status,now)
    if m.get("module")=="scripts.frontier_school":
        from scripts.frontier_progress import eta as frontier_eta
        return frontier_eta(focus,students,status,now)
    if m.get("module")=="scripts.retention_school":
        from scripts.retention_progress import eta as retention_eta
        return retention_eta(focus,students,status,now)
    if m.get("module")=="scripts.momentum_transfer":
        from scripts.momentum_transfer_contract import eta as transfer_eta
        return transfer_eta(focus,students,status,now)
    if m.get("module")=="scripts.momentum_school":
        from scripts.momentum_school_progress import campaign_eta
        return campaign_eta(focus,students,status,now)
    if m.get("module")=="scripts.climbing_momentum":
        from scripts.momentum_progress import diagnostic_eta
        return diagnostic_eta(focus,now)
    if m.get("module")=="scripts.consolidated_school":
        from scripts.school_progress import school_eta
        return school_eta(focus,students,status,now)
    if m.get("module")=="scripts.specialist_lab":
        from scripts.specialist_lab_contract import lab_eta
        return lab_eta(focus,students,status,now)
    if m.get("module")=="scripts.movement_lab":
        from scripts.movement_lab_contract import lab_eta
        return lab_eta(focus,students,status,now)
    if m.get("module")=="scripts.nn_scaffold":
        from scripts.nn_scaffold_contract import diagnostic_eta
        return diagnostic_eta(focus,now)
    if m.get("module")=="scripts.support_transfer":
        from scripts.support_transfer_contract import diagnostic_eta
        return diagnostic_eta(focus,now)
    if m.get("module")=="scripts.physical_lab":
        from scripts.physical_lab_contract import diagnostic_eta
        return diagnostic_eta(focus,now)
    if m.get("module")=="scripts.cold_transfer":
        from scripts.cold_transfer_contract import diagnostic_eta
        return diagnostic_eta(focus,now)
    # The phase plan below is specific to this registered runner family.
    if m.get("module")!="scripts.live_skill_pilot": return None
    samples=history_samples(state,focus)
    # Read the full bounded current log for stage starts that may have
    # scrolled out of the dashboard tail. No writes to a running job.
    current_log=Path(state)/(m["id"]+"-"+focus["commit"][:12]+".log")
    try:
        with current_log.open("rb") as fp:
            fp.seek(0,2);size=fp.tell()
            fp.seek(max(0,size-2_000_000))
            log=fp.read().decode(errors="replace")
    except OSError: pass
    log=log.rsplit("\n--- ",1)[-1]
    _,starts=read_timings(log)
    launch_start=None
    header=re.search(r"^(?:--- )?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \| ",log)
    if header:
        try: launch_start=time.mktime(time.strptime(header.group(1),"%Y-%m-%d %H:%M:%S"))
        except ValueError: pass
    parent,target=m["parent_step"],m["target_step"]
    from emu.scaffold_continuation import parent_exam_names
    parent_names=parent_exam_names(m)
    by_name={s["name"]:s for s in students}
    all_rates=[]
    for s in students:
        r=recent_rates(s.get("history",[]))
        if r: all_rates.append(median(r))
    current=status.get("student")
    current_row=by_name.get(current,{})
    live_rates=recent_rates(current_row.get("history",[]))
    # On resume, previous CSV samples are not fresh measurements until
    # at least one new rollout notice arrives for this process.
    marker=list(re.finditer(r"^STUDENT ([\w-]+):",log,re.M))
    current_log_tail=log[marker[-1].start():] if marker and marker[-1][1]==current else log
    fresh_notice=bool(current and re.search(r"^STUDIO TRAIN "+re.escape(current)+r" \d+$",current_log_tail,re.M))
    compiling=phase=="Student training" and not fresh_notice and bool(marker and marker[-1][1]==current)
    if compiling: live_rates=[]
    # Wall-clock interval throughput includes host/observer/checkpoint
    # overhead. Prefer current student, then other students on this run.
    rate_samples=live_rates or all_rates
    if not rate_samples and not compiling:
        r=current_row.get("last",{}).get("train_steps_per_sec")
        if valid(r): rate_samples=[r*.94]
    rate,rate_low,rate_high=estimate("rate",rate_samples)
    future_rate,future_low,future_high=estimate("rate",all_rates or rate_samples)
    # A different process can run at a different speed (Retention had
    # both 19k and 43k students). Do not treat the current warm rate as
    # a precise prediction for every later process.
    future_low=min(future_low,PRIORS["rate"][1])
    future_high=max(future_high,PRIORS["rate"][2])
    estimates={k:estimate(k,samples.get(k,[])) for k in PRIORS if k!="rate"}
    # Use the measured stage events where available; for legacy jobs
    # receipt mtimes establish a rough stage start, not an exact timestamp.
    components=[]; timeline=[]; elapsed_unknown=False; overrun=False
    def add(kind,name,triple=None,started=None,is_current=False):
        nonlocal elapsed_unknown,overrun
        t=estimates[kind] if triple is None else triple
        start=starts.get((kind,name),started) if is_current else None
        if launch_start and start and start<launch_start: start=None
        if is_current and valid(start) and start<=now:
            age=now-start
            overrun=overrun or age>t[2]
            t=subtract(t,age)
        elif is_current and kind!="training":
            elapsed_unknown=True
        components.append(dict(kind=kind,name=name,seconds=t[0],low=t[1],high=t[2],current=is_current))
    def elapsed_stage(kind,name,default):
        return starts.get((kind,name),default)
    def exams(name,previous,first=False):
        folder=root/"evidence"/name
        if (folder/"endpoint.json").is_file(): return
        pulse=(folder/"pulse.json").is_file()
        matrix=(folder/"matrix.json").is_file()
        if not pulse:
            add("pulse",name,started=previous,is_current=first)
        if not matrix:
            add("matrix",name,started=stat_time(folder/"pulse.json"),
                is_current=first and pulse)
        add("seal",name,started=stat_time(folder/"matrix.json"),
            is_current=first and pulse and matrix)
    if phase=="Preflight setup":
        add("setup","study",started=launch_start,is_current=True)
    if phase in ("Preflight setup","GPU acceptance"):
        t=estimates["acceptance"]
        if phase=="GPU acceptance" and status["done"]>0:
            # The first update includes compilation. Once it has completed,
            # only remaining steady updates and final checks are predicted.
            n=max(0,status["total"]-status["done"])
            steps=n*m["worlds"]*32
            t=(steps/rate+15,steps/rate_high+5,steps/rate_low+60)
            add("acceptance","study",t)
            components[-1]["current"]=True
        else: add("acceptance","study",is_current=phase=="GPU acceptance")
    previous=stat_time(root/"acceptance"/"combined.json")
    for name in parent_names:
        seal=root/"evidence"/name/"endpoint.json"
        first=phase=="Parent examinations" and not components and not seal.is_file()
        exams(name,previous,first)
        previous=stat_time(seal) or previous
    for name in m["students"]:
        row=by_name.get(name,{})
        folder=root/"runs"/name
        seal=root/"evidence"/name/"endpoint.json"
        if row.get("endpoint") or seal.is_file():
            previous=stat_time(seal) or previous
            timeline.append(dict(name=name,done=True,seconds=0))
            continue
        step=status["student_steps"].get(name,parent)
        is_current=phase=="Student training" and current==name
        if not row.get("final_checkpoint"):
            remaining=max(0,target-step)
            if step==parent or (is_current and (compiling or not row.get("history"))):
                # First compile or a resumed process without fresh evidence.
                t=estimates["startup"]
                start=elapsed_stage("train",name,previous)
                add("startup",name,t,started=start,is_current=is_current)
            if remaining:
                t=((remaining/rate,remaining/rate_high,remaining/rate_low) if is_current
                   else (remaining/future_rate,remaining/future_high,remaining/future_low))
                add("training",name,t)
                components[-1]["current"]=is_current
            elif is_current:
                # Last PPO step may precede checkpoint serialization/export.
                add("seal",name,is_current=True)
        from emu.cold_school_contract import milestone_exam_names
        exam_previous=stat_time(folder/"checkpoints"/"final.pkl")
        first_exam=phase=="Student examinations" and name==current
        for exam_name in milestone_exam_names(name,parent,target):
            exam_seal=root/"evidence"/exam_name/"endpoint.json"
            exams(exam_name,exam_previous,first_exam and not exam_seal.is_file())
            if not exam_seal.is_file(): first_exam=False
            exam_previous=stat_time(exam_seal) or exam_previous
        timeline.append(dict(name=name,done=False,seconds=sum(c["seconds"] for c in components)))
        previous=stat_time(seal) or previous
    add("package","study",started=previous,is_current=phase=="Packaging results")
    if phase=="Packaging results" and len(components)>1:
        components=[components[-1]]
    total=[sum(c[k] for c in components) for k in ("seconds","low","high")]
    current_parts=[c for c in components if c["current"]]
    if phase in ("Parent examinations","Student examinations") and current_parts:
        name=current_parts[0]["name"]
        prefix=name.split("-at-",1)[0]
        current_parts=[c for c in components if (c["name"]==prefix or c["name"].startswith(prefix+"-at-"))
                       and c["kind"] in ("pulse","matrix","seal")]
    stale=bool(status.get("log_age_seconds") is not None and
               status["log_age_seconds"]>max(180,estimates["startup"][2]) and phase=="Student training")
    note=("Estimate overdue; stage completion not confirmed" if overrun else
          "No recent console progress; finish estimate provisional" if stale else
          "Legacy stage start unknown; full remaining-stage budget used" if elapsed_unknown else
          "Wall-clock forecast; range reflects observed variability and cold starts")
    return dict(remaining_seconds=total[0],low_seconds=total[1],high_seconds=total[2],
                finish_unix=now+total[0],current_seconds=sum(c["seconds"] for c in current_parts) if current_parts else None,
                rate=rate,future_rate=future_rate,rate_source="recent wall-clock intervals" if live_rates else
                     "other current-study intervals" if all_rates else "PPO rate adjusted for host overhead" if rate_samples else "historical prior",
                components=components,timeline=timeline,note=note,
                sample_counts={**{k:len(v) for k,v in samples.items()},"rate":len(rate_samples)},
                stale=stale or overrun)
