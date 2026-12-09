"""Reduce first-life trace arrays, keeping named representative full traces."""
import csv,json
from pathlib import Path
import numpy as np
from scripts.physical_lab_contract import JOINTS,HEIGHTS_MM

def reduce_mechanics(trace,detail,lip):
    valid=np.asarray(trace["valid"],bool)
    if valid.ndim!=2 or np.any(valid[1:] & ~valid[:-1]):
        raise ValueError("Trace is not an unbroken first life")
    out=[]
    for d in detail:
        i=int(d["world"]); keep=valid[:,i]
        n=int(keep.sum())
        q=np.asarray(trace["joint_rad"])[keep,i]
        force=np.asarray(trace["torque_nm"])[keep,i]
        limit=np.asarray(trace["torque_limit_nm"])[keep,i]
        delivered=np.asarray(trace["delivered_rad"])[keep,i]
        root=np.asarray(trace["root_xyz"])[keep,i]
        feet=np.asarray(trace["foot_xyz"])[keep,i]
        bottom=np.asarray(trace["foot_bottom_m"])[keep,i]
        surf=np.asarray(trace["foot_surface_m"])[keep,i]
        if n and (not np.isfinite(q).all() or not np.isfinite(force).all() or np.any(limit<=0)):
            raise ValueError("Nonfinite physical trace")
        ratio=np.abs(force)/np.maximum(limit,1e-9)
        if n and np.any(ratio>1.001): raise ValueError("Actuator force exceeded recorded limit")
        approach=(root[:,0]<1.) if n else np.zeros(0,bool)
        # Foot sphere's leading edge enters x=1; bottom must be above
        # the upper surface to clear its top corner conservatively.
        near=(feet[:,:,0]>=.90)&(feet[:,:,0]<=1.10) if n else np.zeros((0,2),bool)
        upper=surf+np.where(feet[:,:,0]<1.,lip[i],0.) if n else surf
        record=dict(world=i,kind=d["kind"],height_mm=round(d["exact_step_m"]*1000,4),
            vx=d["vx"],valid_frames=n,approach_frames=int(approach.sum()),
            survived=d["survived"],leading_contact=d["lead_foot_top"],
            bilateral=d["both_feet_top_five"],traversal=d["traversed_5frame"],
            fall_frame=d["fall_frame"],any_saturated_frames=int(np.any(ratio>=.95,axis=1).sum()),
            all_saturated_frames=int(np.all(ratio>=.95,axis=1).sum()),
            near_lip_foot_frames=int(near.sum()),
            near_lip_clear_foot_frames=int((near & (bottom>=upper)).sum()),
            max_sole_above_local_m=float(np.max(bottom-surf)) if n else None,
            tof_all_valid_frames=int(np.all(np.asarray(trace["tof_valid"])[keep,i],axis=1).sum()))
        for j,name in enumerate(JOINTS):
            r=ratio[:,j]
            saturated=r>=.95
            runs=np.diff(np.flatnonzero(np.r_[True,~saturated,True]))-1
            record.update({name+"_sat_frames":int(saturated.sum()),
                name+"_approach_sat_frames":int((saturated&approach).sum()),
                name+"_longest_sat_frames":int(max(0,runs.max(initial=0))),
                name+"_max_abs_nm":float(np.max(np.abs(force[:,j]))) if n else None,
                name+"_min_rad":float(np.min(q[:,j])) if n else None,
                name+"_max_rad":float(np.max(q[:,j])) if n else None,
                name+"_mean_abs_tracking_error_rad":float(np.mean(np.abs(delivered[:,j]-q[:,j]))) if n else None})
        out.append(record)
    return out

def select_representatives(rows):
    # Deterministic selection: first passing contact and first noncontact
    # case at each registered height. If only one category, one trace.
    indices=[]
    for h in ((0,) if all(r["height_mm"]==0 for r in rows) else HEIGHTS_MM):
        candidates=[r for r in rows if r["height_mm"]==h]
        for passed in (True,False):
            selected=next((r for r in candidates if bool(r["leading_contact"])==passed),None)
            if selected is not None: indices.append(selected["world"])
    return indices

def save_mechanics(output,trace,detail,lip):
    output=Path(output)
    rows=reduce_mechanics(trace,detail,lip)
    with (output/"mechanical_worlds.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    indices=select_representatives(rows)
    # Nonvalid data are reset aftermath; explicitly zero them before export,
    # preserving validity, live-before and first-fall flags.
    valid=np.asarray(trace["valid"])[:,indices]
    compact={}
    for k,v in trace.items():
        a=np.asarray(v)[:,indices]
        if k not in ("valid","live_before","fall"):
            a=np.where(valid.reshape(valid.shape+(1,)*(a.ndim-2)),a,0)
        compact[k]=a
    np.savez_compressed(output/"representative_traces.npz",world_indices=np.asarray(indices),
                        lip_m=np.asarray(lip)[indices],**compact)
    (output/"trace_contract.json").write_text(json.dumps(dict(
        frame_dt_s=.02,axes="time,selected_world,channel",joint_names=JOINTS,
        world_indices=indices,valid="healthy post-step first-life frames; terminal reset excluded",
        request="new request chosen before step",delivered="previous request applied during step",
        tof="delayed raw sensor sample before action; only valid flag indicates usable ray",
        torque="last reported MuJoCo actuator force, not substep peak or electrical load",
        near_lip="foot center x in [.90,1.10]; bottom above upper surface conservative proxy",
        passive="joint passive generalized force; not isolated tendon torque",
        selection="first contact and first noncontact at selected heights; not representative rates"),indent=2)+"\n")
