"""Shared movement-memory selection; independent of reverse PPO."""
import numpy as np
from .school import read
HORIZON=350

def contact_frames(contacts):
    c=np.asarray(contacts,dtype=bool)
    if c.shape!=(HORIZON,2):raise ValueError("Expected one full contact trace")
    streak=np.zeros(2,int);confirmed=np.full(2,-1,int)
    for i,row in enumerate(c):
        streak=np.where(row,streak+1,0)
        confirmed=np.where((confirmed<0)&(streak>=5),i,confirmed)
    if np.min(confirmed)<0:raise ValueError("Missing real bilateral support")
    return int(np.min(confirmed)),int(np.max(confirmed))

def phase_frames(contacts):
    first,both=contact_frames(contacts)
    # Capture BEFORE the next action, after confirmed support. Preparation
    # is 0.4 s before first sustained contact. Fresh has no supplied history.
    return np.asarray([min(both+1,HORIZON-1),min(first+1,HORIZON-1),max(0,first-20),0],np.int32)

def targeted_indices(contacts):
    first,both=contact_frames(contacts)
    # The whole successful approach/transfer plus a short recovery margin;
    # only those frames, not unrelated steady walking after the manoeuvre.
    return np.arange(max(0,first-50),min(HORIZON,both+31),dtype=np.int32)

def records(folder):
    from scripts.movement_lab_search import trace_safe
    info=read(folder/'trajectories.json')
    rows=[]
    for seed in sorted({q['seed'] for q in info}):
        with np.load(folder/f'trajectories-{seed}.npz',allow_pickle=False) as z:
            for q in (v for v in info if v['seed']==seed):
                i=int(np.flatnonzero(z['world']==q['world']).item())
                tr={k:z[k][:,i] for k in z.files if k not in ('world','knots')}
                if not trace_safe({k:v[:,None] for k,v in tr.items()},0):
                    raise ValueError("Stored trajectory fails physical audit")
                idx=targeted_indices(tr['target_contact'])
                rows.append(dict(**q,knots=z['knots'][i].copy(),obs=tr['actor_obs'][idx].copy(),
                    action=tr['actor_action'][idx].copy(),frames=idx,phase=phase_frames(tr['target_contact'])))
    return rows

