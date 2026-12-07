"""Host-only Studio contract for frozen momentum diagnostics."""
import json
import os
from pathlib import Path

ACTORS=("school-180M","school-260M","B-s9501","B-s9502")
BATCHES=4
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
    else:phase,detail="Diagnostic setup","Authenticating four local frozen actors"
    if not active and not complete:detail="Last observed phase — "+detail
    return dict(diagnostic=True,diagnostic_budget="3,136 frozen trials; 0 PPO",
        phase=phase,detail=detail,student=actor,done=done,total=len(CASES),unit="batches",
        lower_bound=False,training_done=done,training_total=len(CASES),
        student_steps=counts,sealed=sum(v==BATCHES for v in counts.values()),
        students_total=len(ACTORS),log_age_seconds=log_age,active=active)

def diagnostic_eta(focus,now=None):
    from scripts.physical_lab_contract import read_status,diagnostic_eta as estimate
    q=read_status(focus["root"])
    if q.get("source_commit")!=focus["commit"] or not q.get("finished"):return None
    e=estimate(focus,now,cases=CASES)
    # Display the actual diagnostic throughput, not a PPO learning rate.
    times=[v["seconds"] for k,v in q["finished"].items() if k in dict(CASES) and v["seconds"]>0]
    if times:e["note"]+=f"; {196*len(times)/sum(times):.2f} completed trials/s"
    return e
