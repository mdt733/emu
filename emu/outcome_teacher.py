"""A small, checkpointed physical-outcome controller for recovery practice.

Reference births retain the same six signed kick cases and physical gates.
Only the conditional birth share of resilience changes. Held-out exams are
never consulted. The fixed treatment controls for simply adding practice.
"""
from math import isfinite
from .capability_focus import COMMAND, RESILIENCE, SLOPE

MODES=("ordinary","fixed","feedback")
BASELINE=((97,67),(99,79),(102,77),(81,70),(75,50),(84,61))
REVIEW_STEPS=2_000_000
MIN_TOTAL=60
MIN_CASE=5
MIN_BOOST=.02
MAX_BOOST=.10
FIXED_BOOST=.07
BASE_BOOST=.04

def allocation(weights,boost):
    """Transfer only command/slope birth share, not STEP, Academy, CONTROL or transitions."""
    w=list(map(float,weights))
    if len(w)!=6 or any(not isfinite(v) or v<0 for v in w) or abs(sum(w)-1)>1e-6 or not 0<=boost<=MAX_BOOST+1e-9:
        raise ValueError("Invalid outcome allocation")
    donors=w[COMMAND]+w[SLOPE]
    # Retain at least half of each donor's original share.
    delta=min(boost,donors*.5)
    if delta:
        for i in (COMMAND,SLOPE):w[i]-=delta*w[i]/donors
        w[RESILIENCE]+=delta
    return tuple(w)

def standardized_gap(counts):
    """Equal weight per fixed kick; mild shrinkage for sparse cases.
    The earlier B live windows are a developmental reference, not a
    statistical guarantee or an independent frozen-policy examination.
    """
    rates=[k/n for n,k in BASELINE]
    current=[(k+8*r)/(n+8) for (n,k),r in zip(counts,rates)]
    return sum(r-c for r,c in zip(rates,current))/6,current

class OutcomeTeacher:
    SCHEMA="emu_outcome_recovery_v1"
    weights=(1/6,)*6
    def __init__(self,mode):
        if mode not in MODES:raise ValueError("Unknown outcome treatment")
        self.mode=mode;self.clock=0;self.review_clock=0
        self.pending=[[0,0] for _ in range(6)];self.total=[[0,0] for _ in range(6)]
        self.boost={"ordinary":0.,"fixed":FIXED_BOOST,"feedback":BASE_BOOST}[mode]
        self.direction=0;self.streak=0;self.reviews=0
    def observe(self,counts,world_steps):
        if type(world_steps) is not int or world_steps<=0 or len(counts)!=6:
            raise ValueError("Invalid outcome evidence")
        for i,(n,k) in enumerate(counts):
            if type(n) is not int or type(k) is not int or not 0<=k<=n:raise ValueError("Invalid reference counts")
            for bank in (self.pending,self.total):
                bank[i][0]+=n;bank[i][1]+=k
        self.clock+=world_steps
        if self.clock-self.review_clock<REVIEW_STEPS or sum(n for n,k in self.pending)<MIN_TOTAL or min(n for n,k in self.pending)<MIN_CASE:
            return None
        gap,rates=standardized_gap(self.pending)
        direction=1 if gap>=.07 else -1 if gap<=.03 else 0
        self.streak=(self.streak+1 if direction and direction==self.direction else int(direction!=0))
        self.direction=direction
        before=self.boost;reason="monitor"
        if self.mode=="feedback" and self.streak>=2:
            self.boost=round(min(MAX_BOOST,max(MIN_BOOST,self.boost+(.03 if direction>0 else -.02))),8)
            reason="repair" if direction>0 else "release"
            self.streak=0
        elif self.mode=="feedback":reason="await_confirmation" if direction else "maintenance"
        counts=[v[:] for v in self.pending]
        self.pending=[[0,0] for _ in range(6)]
        self.review_clock=self.clock;self.reviews+=1
        return dict(mode=self.mode,evidence_clock=self.clock,review=self.reviews,counts=counts,baseline=[list(v) for v in BASELINE],
            reference_rates=rates,gap=gap,old_boost=before,boost=self.boost,reason=reason,streak=self.streak,direction=self.direction)
    def state_dict(self,checkpoint_step):
        return dict(schema=self.SCHEMA,checkpoint_step=int(checkpoint_step),mode=self.mode,clock=self.clock,review_clock=self.review_clock,
            pending=[v[:] for v in self.pending],total=[v[:] for v in self.total],boost=self.boost,direction=self.direction,streak=self.streak,reviews=self.reviews)
    @classmethod
    def from_state_dict(cls,state,checkpoint_step,mode):
        obj=cls(mode)
        if not isinstance(state,dict) or set(state)!=set(obj.state_dict(checkpoint_step)) or state["schema"]!=cls.SCHEMA or state["checkpoint_step"]!=int(checkpoint_step) or state["mode"]!=mode:
            raise ValueError("Outcome teacher checkpoint identity differs")
        if not all(type(state[k]) is int and state[k]>=0 for k in ("clock","review_clock","streak","reviews")) or not 0<=state["review_clock"]<=state["clock"]<=checkpoint_step:
            raise ValueError("Invalid outcome teacher clock")
        if state["direction"] not in (-1,0,1) or not isfinite(state["boost"]) or not 0<=state["boost"]<=MAX_BOOST:
            raise ValueError("Invalid outcome teacher settings")
        if mode!="feedback" and state["boost"]!=obj.boost:raise ValueError("Fixed treatment altered")
        if mode=="feedback" and not MIN_BOOST<=state["boost"]<=MAX_BOOST:raise ValueError("Feedback dose outside bounds")
        for k in ("pending","total"):
            if len(state[k])!=6 or any(type(n) is not int or type(p) is not int or not 0<=p<=n for n,p in state[k]):raise ValueError("Invalid saved reference counts")
        if any(a>c or b>d for (a,b),(c,d) in zip(state["pending"],state["total"])):raise ValueError("Pending reference counts exceed totals")
        for k in ("clock","review_clock","boost","direction","streak","reviews"):setattr(obj,k,state[k])
        obj.pending=[v[:] for v in state["pending"]];obj.total=[v[:] for v in state["total"]]
        return obj
