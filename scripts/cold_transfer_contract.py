"""Registered, stdlib-only frozen transfer study and progress arithmetic."""
import json
from pathlib import Path
from statistics import median
import time

COLD_SOURCE="6052964d9169c6cc06eee335f5a0aca5bf31a61f"
COLD_STEP=160038912
# Frozen export digests independently read from the uploaded Cold V1 ZIP.
COLD_ARTIFACTS={
    "U-s9601":"016b1e300439a52192427e62e806a303ec74c5def889c08a95c67f42020ab864",
    "H-s9601":"b0bc5425cafd62844b7df3ab562f159ee3507a7023f55e6fb29be5945b92e9d7",
    "U-s9602":"a3ee185ffa0db65c1e90d7adac71c62b84b3959e736539fd5b0e4b3065ed54c0",
    "H-s9602":"73aae63795fa22449c1b3600e8af2422e7341f08c1b33410a735493463d116fe",
    "U-s9603":"51569d58eccd6e111afb01dc3008a8814a6f302ad6992d45906c6e38361fc2c1",
    "H-s9603":"4fead365a07ae3f9af326ec1665efacb40424232681699f2f695597e3fb209b9",
}
COLD_STUDENTS=tuple(f"{a}-s{s}" for s in (9601,9602,9603) for a in ("U","H"))
SPEEDS=(("slow",.10),("classroom",.16),("fast",.25))
AUDITS=("U-audit","U-repeat-audit","H-audit")
EXAM_SEED=9867
RESULT="results-cold-transfer.zip"
CASES=tuple((f"{s}-{label}","exam") for s in COLD_STUDENTS for label,_ in SPEEDS)+tuple((a,"audit") for a in AUDITS)
GATES=("lead_foot_top","both_feet_top_five","near_traversed_5frame",
       "traversed_5frame","destination_without_slip_5frame","completed_destination","survived")

def gate(value):
    if str(value).lower() in ("true","1"): return 1
    if str(value).lower() in ("false","0"): return 0
    raise ValueError(f"Invalid gate {value!r}")

def summarize_rows(rows):
    """Same trajectory at two ages; strict and relaxed are not equivalent."""
    groups={}
    for r in rows:
        height=round(float(r["exact_step_m"])*1000,4)
        for horizon in (350,1200):
            key=(height,horizon)
            d=groups.setdefault(key,dict(height_mm=height,horizon=horizon,attempts=0,**{g:0 for g in GATES}))
            prefix="snapshot_" if horizon==350 else ""
            d["attempts"]+=1
            for g in GATES:
                d[g]+=gate(r[prefix+g])
        for g in GATES[:-1]:
            if gate(r["snapshot_"+g])>gate(r[g]): raise ValueError("Event lost within same first life")
        if gate(r["survived"])>gate(r["snapshot_survived"]): raise ValueError("Reset contaminated survival")
        for prefix in ("snapshot_",""):
            if gate(r[prefix+"completed_destination"])>gate(r[prefix+"destination_without_slip_5frame"]):
                raise ValueError("Strict destination without relaxed destination")
    return [groups[k] for k in sorted(groups)]

def read_status(root):
    try: return json.loads((Path(root)/"diagnostic-progress.json").read_text())
    except (OSError,ValueError): return {}

def diagnostic_progress(focus,active,log_age=None):
    root=Path(focus["root"]); m=focus["manifest"]; q=read_status(root)
    done=len(q.get("finished",{})); total=len(CASES)
    complete=(root/m["result"]).is_file()
    return dict(diagnostic=True,phase="Complete" if complete else "Transfer diagnostics",
        detail="Frozen exams + bounded cold initialization audit; no graduate retraining",
        student=q.get("current"),done=total if complete else done,total=total,unit="cases",
        lower_bound=False,training_done=total if complete else done,training_total=total,
        student_steps={n:m.get("target_step",262144) if n in q.get("finished",{}) else 0 for n in m["students"]},sealed=done,students_total=total,
        log_age_seconds=log_age,active=active)

def diagnostic_eta(focus,now=None):
    now=time.time() if now is None else now
    q=read_status(focus["root"]); finished=q.get("finished",{}); current=q.get("current")
    components=[]; timeline=[]; running=0.
    for name,kind in CASES:
        if name in finished: continue
        samples=[x["seconds"] for n,x in finished.items() if x["kind"]==kind and x["seconds"]>0]
        mid=median(samples) if samples else (110. if kind=="exam" else 100.)
        lo=min(samples)*.7 if samples else mid*.45
        hi=max(samples)*1.6 if samples else mid*3.
        if name==current:
            age=max(0.,now-q.get("started",now))
            mid=max(mid-age,mid*.25,2.)
            lo=max(1.,lo-age); hi=max(mid,hi-age,age*.25)
        components.append(dict(kind=kind,name=name,seconds=mid,low=lo,high=hi,current=name==current))
        running+=mid
        timeline.append(dict(name=name,done=False,seconds=running))
    components.append(dict(kind="package",name="study",seconds=5.,low=2.,high=30.,current=False))
    sums=[sum(x[k] for x in components) for k in ("seconds","low","high")]
    return dict(remaining_seconds=sums[0],low_seconds=sums[1],high_seconds=sums[2],finish_unix=now+sums[0],
                current_seconds=next((x["seconds"] for x in components if x["current"]),None),
                rate=None,components=components,timeline=timeline,
                note="Case wall times include process startup, compilation and evaluation; planning range, not guaranteed",
                sample_counts={"cases":len(finished)},stale=False)
