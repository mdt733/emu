"""Registered frozen physical laboratory; no learning budget."""
import json,time
from pathlib import Path
from statistics import median

GRADUATE_SOURCE="5766d06bff8353bbd7ed169cb594a93ae2ed863f"
GRADUATE_STEP=151519232
ACTORS={
"W-s9501":"7c9d884eef71398d084f940d2c78b87628e5cfc5ac20210cd26779a0ead76a81",
"L-s9501":"225e3f27e60e34a084baa86d890f0bbf7dbed25b5081efe85ac1979a673fa633",
"O-s9501":"c90c19a9fb889ed92983c8f4629c67d0f20b43c0d6d97c70ea8814dd3cdf3276",
"W-s9502":"86b12c1d9f4f608f1021086524684f3345ce355c981efb595ed06aff4a20a0e6",
"L-s9502":"054e91707a425485e7e5bfacc6d13d7c7f64d16b075593f47fba388886bc566d",
"O-s9502":"ffbf6af0329fdd26b856e9ac76e7a91748699b7de304d29fd25db114694fbbfd",
}
PANELS={"flat":None,"slow":.16,"fast":.25}
CASES=(("fixture","fixture"),)+tuple((f"{a}-{p}","exam") for a in ACTORS for p in PANELS)
RESULT="results-physical-lab.zip"
SEED=9870
HEIGHTS_MM=(8,20,32,48,64,80)
JOINTS=("r_hip_roll","r_hip_pitch","r_knee","l_hip_roll","l_hip_pitch","l_knee")

def read_status(root):
    try: return json.loads((Path(root)/"diagnostic-progress.json").read_text())
    except (OSError,ValueError): return {}

def diagnostic_progress(focus,active,log_age=None):
    q=read_status(focus["root"]); done=len(q.get("finished",{})); total=len(CASES)
    complete=(Path(focus["root"])/RESULT).is_file()
    return dict(diagnostic=True,diagnostic_budget="1 mechanical fixture + 18 frozen panels; 0 PPO",
        phase="Complete" if complete else "Physical diagnostics",
        detail="Static reach, supported swing and frozen dynamic traces; no learning",
        student=q.get("current"),done=total if complete else done,total=total,unit="cases",
        lower_bound=False,training_done=total if complete else done,training_total=total,
        student_steps={n:int(n in q.get("finished",{})) for n in focus["manifest"]["students"]},
        sealed=done,students_total=total,log_age_seconds=log_age,active=active)

def diagnostic_eta(focus,now=None,*,cases=CASES,prior_seconds=None):
    now=time.time() if now is None else now
    q=read_status(focus["root"]); finished=q.get("finished",{}); current=q.get("current")
    components=[];timeline=[];running=0.
    for name,kind in cases:
        if name in finished: continue
        samples=[v["seconds"] for v in finished.values() if v["kind"]==kind and v["seconds"]>0]
        mid=median(samples) if samples else (prior_seconds if prior_seconds is not None else (50. if kind=="fixture" else 100.))
        lo=min(samples)*.7 if samples else mid*.4
        hi=max(samples)*1.6 if samples else mid*3.
        if name==current:
            age=max(0.,now-q.get("started",now))
            mid=max(mid-age,mid*.25,2.);lo=max(1.,lo-age);hi=max(mid,hi-age,age*.25)
        components.append(dict(kind=kind,name=name,seconds=mid,low=lo,high=hi,current=name==current))
        running+=mid;timeline.append(dict(name=name,done=False,seconds=running))
    components.append(dict(kind="package",name="study",seconds=8.,low=2.,high=40.,current=False))
    sums=[sum(x[k] for x in components) for k in ("seconds","low","high")]
    return dict(remaining_seconds=sums[0],low_seconds=sums[1],high_seconds=sums[2],
        finish_unix=now+sums[0],current_seconds=next((x["seconds"] for x in components if x["current"]),None),
        rate=None,components=components,timeline=timeline,sample_counts={"cases":len(finished)},stale=False,
        note="Measured case wall times include compilation; planning range, not guaranteed")
