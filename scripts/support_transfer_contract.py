"""Fixed, bounded acquisition diagnostic; no learned policy or PPO."""
import time
from pathlib import Path
import numpy as np
from scripts.physical_lab_contract import read_status,diagnostic_eta as estimate
HEIGHTS=(0,8,20,32,48,64,80)
AIDS=(1.,.5,.25,0.)
SHIFTS=(.035,.065)
LEADS=(0,1)
CASES=tuple((f"height-{h}mm","transfer") for h in HEIGHTS)
RESULT="results-support-transfer.zip"
PARENT_SOURCE="0325bea6b71d05416a682c3d32cfb234eb891598"
DT=.02
STAGES=("settle","shift_to_trailing","lift_leading","reach_leading","place_leading","transfer_to_leading","lift_trailing","reach_trailing","place_trailing","center_and_hold","release")
FRAMES=(40,50,50,50,50,75,50,50,50,75,100)

def ramp(t):
    t=np.clip(t,0.,1.)
    return .5-.5*np.cos(np.pi*t)

def knots(height,lead,shift,radius):
    """Desired torso and sphere centers; reference trajectory, not imposed state."""
    if lead not in LEADS or shift not in SHIFTS: raise ValueError("Unregistered trajectory")
    h=float(height)
    r=np.array([-.12,0.,.4])
    feet=np.array([[-.12,-.08,radius-.001],[-.12,.08,radius-.001]])
    trail=1-lead
    out=[]
    def add():
        out.append((r.copy(),feet.copy()))
    add() # initial
    add() # settle
    r[1]=feet[trail,1]/.08*shift; r[2]=.39; add()
    feet[lead,2]=h+radius+.025;add()
    r[0]=-.075;feet[lead,0]=.065;add()
    r[0]=-.045;r[2]=.39+.30*h;feet[lead,2]=h+radius-.001;add()
    r[:]=(.025,feet[lead,1]/.08*shift,.39+.65*h);add()
    feet[trail,2]=h+radius+.025;add()
    feet[trail,0]=.115;add()
    feet[trail,2]=h+radius-.001; r[2]=.39+h;add()
    r[:]=(.09,0.,.39+h);add()
    add()
    return out

def capped(v,cap):
    v=np.asarray(v,dtype=float); n=np.linalg.norm(v)
    if cap<0:raise ValueError("Negative assistance cap")
    return v*min(1.,cap/max(n,1e-12))

def aid_at(aid,stage,fraction):
    if aid not in AIDS: raise ValueError("Unknown aid cap")
    return aid*(1.-ramp(min(fraction*2,1.))) if stage=="release" else aid

def update_streak(streak,condition):
    return streak+1 if condition else 0

def diagnostic_progress(focus,active,log_age=None):
    q=read_status(focus["root"]); done=len(q.get("finished",{})); total=len(CASES)
    complete=(Path(focus["root"])/RESULT).is_file()
    return dict(diagnostic=True,diagnostic_budget="112 scripted contact trials; 0 PPO",
        phase="Complete" if complete else "Support-transfer diagnostics",
        detail="Real step contacts, bounded torso assistance and complete release",
        student=q.get("current"),done=total if complete else done,total=total,unit="height panels",
        lower_bound=False,training_done=total if complete else done,training_total=total,
        student_steps={n:int(n in q.get("finished",{})) for n in focus["manifest"]["students"]},
        sealed=done,students_total=total,log_age_seconds=log_age,active=active)

def diagnostic_eta(focus,now=None):
    return estimate(focus,now,cases=CASES,prior_seconds=90.)
