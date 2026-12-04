"""Matched frozen live-actor diagnostic registration."""
from pathlib import Path
from scripts.physical_lab_contract import ACTORS,read_status,diagnostic_eta as estimate
from emu.nn_scaffold import MODES,RELEASE_FRAME
RESULT="results-nn-scaffold.zip"
SEED=9870
CASES=tuple((f"{a}-{m}","exam") for a in ACTORS for m in MODES)

def diagnostic_progress(focus,active,log_age=None):
    q=read_status(focus["root"]);done=len(q.get("finished",{}));total=len(CASES)
    complete=(Path(focus["root"])/RESULT).is_file()
    return dict(diagnostic=True,diagnostic_budget="18 frozen NN panels; 2268 trials; 0 PPO",
        phase="Complete" if complete else "Live NN scaffold diagnostics",
        detail="Actor controls all motors; force withdrawn at 3s; 4s unassisted",
        student=q.get("current"),done=total if complete else done,total=total,unit="panels",
        lower_bound=False,training_done=total if complete else done,training_total=total,
        student_steps={n:int(n in q.get("finished",{})) for n in focus["manifest"]["students"]},
        sealed=done,students_total=total,log_age_seconds=log_age,active=active)

def diagnostic_eta(focus,now=None):
    return estimate(focus,now,cases=CASES,prior_seconds=30.)
