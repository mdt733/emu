"""Stage-boundary teaching from frozen, matched physical recovery outcomes."""
from math import isfinite
from .capability_focus import COMMAND,RESILIENCE,SLOPE
MIN_BOOST=.02
MAX_BOOST=.10
FIXED_BOOST=.07
BASE_BOOST=.04
PROBE_SEED=71401
PROBE_WORLDS=512
PROBE_HORIZON=600

def allocation(weights,boost):
    w=list(map(float,weights))
    if len(w)!=6 or any(not isfinite(v) or v<0 for v in w) or abs(sum(w)-1)>1e-6 or not 0<=boost<=MAX_BOOST+1e-9:raise ValueError("Invalid outcome allocation")
    donors=w[COMMAND]+w[SLOPE]
    delta=min(boost,donors*.5)
    if delta:
        for i in (COMMAND,SLOPE):w[i]-=delta*w[i]/donors
        w[RESILIENCE]+=delta
    return tuple(w)

def decision(mode,previous=None,baseline=None,current=None):
    if mode not in ("ordinary","fixed","feedback"):raise ValueError("Unknown outcome treatment")
    if previous is None:
        return dict(boost={"ordinary":0.,"fixed":FIXED_BOOST,"feedback":BASE_BOOST}[mode],reason="initial",gaps_pp=None)
    if len(baseline)!=2 or len(current)!=2 or any(type(v) is not int or not 0<=v<=256 for v in (*baseline,*current)):raise ValueError("Invalid broad reference counts")
    gaps=[100*(a-b)/256 for a,b in zip(baseline,current)]
    if mode=="ordinary":boost,reason=0.,"ordinary"
    elif mode=="fixed":boost,reason=FIXED_BOOST,"fixed"
    elif min(gaps)>=5.:boost,reason=min(MAX_BOOST,previous+.03),"repair"
    elif max(gaps)<=3.:boost,reason=max(MIN_BOOST,previous-.02),"release"
    else:boost,reason=previous,"maintain"
    return dict(boost=round(boost,8),reason=reason,gaps_pp=gaps)
