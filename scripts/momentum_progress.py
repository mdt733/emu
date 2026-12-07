"""Host-only Studio contract for frozen momentum diagnostics."""
import csv
import json
import math
import time
from statistics import median
import os
from pathlib import Path

ACTORS=("school-180M","school-260M","B-s9501","B-s9502")
BATCHES=4
SPEEDS=(.10,.16,.25,.30,.35,.40,.45,.50)
HEIGHTS=(0,32,40,48,60,80,100)
REPS=7
SEEDS=(70601,70602)
TRIALS_PER_BATCH=196
TRIALS_TOTAL=len(ACTORS)*BATCHES*TRIALS_PER_BATCH
RESULT="results-climbing-momentum-v1.zip"
CASES=tuple((f"{actor}-batch-{i+1}","exam") for actor in ACTORS for i in range(BATCHES))

def write_status(root,status):
    path=Path(root)/"diagnostic-progress.json"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)

def diagnostic_progress(focus,active,log_age=None):
    from scripts.physical_lab_contract import read_status
    root=Path(focus["root"])
    q=read_status(root)
    if q.get("source_commit")!=focus["commit"]:q={}
    finished=q.get("finished",{})
    counts={n:sum(f"{n}-batch-{i+1}" in finished for i in range(BATCHES)) for n in ACTORS}
    done=sum(counts.values())
    complete=(root/RESULT).is_file()
    current=q.get("current")
    actor=next((n for n in ACTORS if current in {f"{n}-batch-{i+1}" for i in range(BATCHES)}),None)
    if complete:phase,detail="Complete","Final diagnostic archive ready"
    elif done==len(CASES):phase,detail="Packaging results","All frozen trials completed; sealing evidence"
    elif current:phase,detail="Frozen momentum exams","Paired births, measured velocity, contact and survival; no PPO"
    elif done:phase,detail="Frozen momentum exams","Preparing next actor or batch"
    else:phase,detail="Diagnostic setup","Authenticating four local frozen actors"
    if not active and not complete:detail="Last observed phase — "+detail
    return dict(diagnostic=True,diagnostic_budget="3,136 frozen trials; 0 PPO",
        phase=phase,detail=detail,student=actor,done=done,total=len(CASES),unit="batches",
        lower_bound=False,training_done=done,training_total=len(CASES),
        student_steps=counts,sealed=sum(v==BATCHES for v in counts.values()),
        students_total=len(ACTORS),log_age_seconds=log_age,active=active,
        trials_done=done*TRIALS_PER_BATCH,trials_total=TRIALS_TOTAL)

def diagnostic_eta(focus,now=None):
    from scripts.physical_lab_contract import read_status
    now=time.time() if now is None else now
    q=read_status(focus["root"])
    if q.get("source_commit")!=focus["commit"]:q={}
    finished={k:v for k,v in q.get("finished",{}).items() if k in dict(CASES)
              and isinstance(v.get("seconds"),(float,int)) and math.isfinite(v["seconds"]) and v["seconds"]>0}
    samples=[v["seconds"] for v in finished.values()]
    mid=median(samples) if samples else 90.
    low=min(samples)*.65 if samples else 25.
    high=max(samples)*1.8 if samples else 300.
    components=[]; timeline=[]; running=0.
    current=q.get("current")
    for name in ACTORS:
        pending=[k for k,_ in CASES if k.startswith(name+"-batch-") and k not in finished]
        for k in pending:
            m,l,h=mid,low,high
            if k==current and isinstance(q.get("started"),(int,float)):
                age=max(0.,now-q["started"])
                m=max(2.,mid-age,mid*.2 if age>=mid else 0.)
                l=max(1.,low-age);h=max(m,high-age,age*.25)
            components.append(dict(kind="exam",name=k,seconds=m,low=l,high=h,current=k==current))
            running+=m
        timeline.append(dict(name=name,done=not pending,seconds=running if pending else 0))
    packaging=not any(c["kind"]=="exam" for c in components)
    components.append(dict(kind="package",name="results ZIP",seconds=8.,low=2.,high=40.,current=packaging))
    remaining=sum(c["seconds"] for c in components)
    return dict(remaining_seconds=remaining,low_seconds=sum(c["low"] for c in components),
        high_seconds=sum(c["high"] for c in components),finish_unix=now+remaining,
        current_seconds=next((c["seconds"] for c in components if c["current"]),None),
        rate=TRIALS_PER_BATCH*len(samples)/sum(samples) if samples else None,rate_unit="trials/s",
        components=components,timeline=timeline,sample_counts={"batches":len(samples)},stale=False,
        note=("Measured batch wall times include compilation and evidence writes; planning range, not guaranteed"
              if samples else "Provisional planning estimate; waiting for first completed batch, including GPU compilation"))

def diagnostic_cells(focus):
    """Only sealed batch CSV rows count; no fabricated zeroes or rates."""
    from scripts.physical_lab_contract import read_status
    root=Path(focus["root"])
    q=read_status(root)
    if q.get("source_commit")!=focus["commit"]:return {}
    finished=q.get("finished",{})
    result={}
    for name in ACTORS:
        cells={}; seen=set()
        try:
            with (root/name/"worlds.csv").open(newline="") as f:
                for r in csv.DictReader(f):
                    if r["actor"]!=name:continue
                    b=int(r["batch"]);h=int(r["height_mm"]);v=float(r["vx_mps"])
                    seed=int(r["seed"]);rep=int(r["rep"])
                    if (not 0<=b<BATCHES or f"{name}-batch-{b+1}" not in finished
                        or h not in HEIGHTS or v not in SPEEDS or seed not in SEEDS or not 0<=rep<REPS):continue
                    key=(b,h,v,seed,rep)
                    if key in seen:continue
                    gates=[int(r[k]) for k in ("lead_foot_top","both_feet_top_five","survived","trace_safe","lab_near_traversal","traversed_5frame")]
                    if any(x not in (0,1) for x in gates):continue
                    seen.add(key)
                    lead,both,survived,safe,near,strict=gates
                    c=cells.setdefault((h,v),dict(height_mm=h,speed=v,n=0,lead=0,both=0,survived=0,near=0,strict=0,approach_sum=0.,approach_n=0))
                    c["n"]+=1;c["lead"]+=lead;c["both"]+=both;c["survived"]+=survived
                    c["near"]+=int(bool(near and survived and safe));c["strict"]+=int(bool(strict and survived and safe))
                    if r.get("approach_tail_vx"):
                        x=float(r["approach_tail_vx"])
                        if math.isfinite(x):c["approach_sum"]+=x;c["approach_n"]+=1
        except (OSError,ValueError,KeyError,TypeError,csv.Error):pass
        # Whole cells, each with two sets of seven paired births.
        out=[]
        for c in cells.values():
            if c["n"]!=2*REPS:continue
            c["approach_vx"]=c["approach_sum"]/c["approach_n"] if c["approach_n"] else None
            del c["approach_sum"]
            out.append(c)
        result[name]=sorted(out,key=lambda c:(c["height_mm"],c["speed"]))
    return result
