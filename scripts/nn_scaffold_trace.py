"""First-life assisted vs fully released motion, measured from actual traces."""
import json,csv
from pathlib import Path
import numpy as np
from emu.nn_scaffold import MODES,RELEASE_FRAME,UP_BW,FORWARD_BW,scaffold_force,envelope

def streak_event(mask,n=5):
    a=np.asarray(mask,dtype=bool)
    if len(a)<n:return False
    return bool(np.any(np.convolve(a.astype(int),np.ones(n,int),mode="valid")==n))

def reduce_scaffold(trace,detail,mode,bw):
    if mode not in MODES or not np.isfinite(bw) or bw<=0:raise ValueError("Bad registration")
    valid=np.asarray(trace["valid"],bool);live=np.asarray(trace["live_before"],bool)
    if valid.shape!=(350,128) or live.shape!=valid.shape or np.any(valid[1:]&~valid[:-1]):
        raise ValueError("Bad first-life trace")
    aid=np.asarray(trace["aid_force_n"]);actual=np.asarray(trace["actual_wrench"])
    if aid.shape!=(350,128,3) or actual.shape!=(350,128,6) or not np.isfinite(aid).all():
        raise ValueError("Bad wrench arrays")
    cap=envelope(np,np.arange(350))[:,None]*live
    if (np.any(aid[:,:,1]!=0) or np.any(aid<0) or np.any(aid[:,:,0]>FORWARD_BW*bw*cap+1e-5)
        or np.any(aid[:,:,2]>UP_BW*bw*cap+1e-5) or np.any(aid[RELEASE_FRAME:]!=0)
        or np.any(aid[~live]!=0) or (mode=="control" and np.any(aid!=0))
        or (mode=="unload" and np.any(aid[:,:,0]!=0))):
        raise ValueError("Assistance scope/cap violation")
    if not np.allclose(actual[valid,:3],aid[valid],atol=1e-6,rtol=0) or np.any(actual[valid,3:]!=0):
        raise ValueError("Actual simulator wrench differs from registered force")
    rows=[]
    for d in detail:
        i=int(d["world"]);v=valid[:,i];x=np.asarray(trace["root_xyz"])[:,i,0];y=np.asarray(trace["root_xyz"])[:,i,1]
        contacts=np.asarray(trace["target_contact"])[:,i]&v[:,None]
        upright=np.asarray(trace["gravity_z"])[:,i]>=.8
        support=np.asarray(trace["support_proxy"])[:,i]>=.5
        clean=np.asarray(trace["bad_contact"])[:,i]<.5
        aligned=np.abs(np.asarray(trace["heading_rad"])[:,i])<=.55
        seen=np.zeros(2,bool);run=np.zeros(2,int);both=np.zeros(350,bool)
        for j,c in enumerate(contacts):
            run=np.where(c,run+1,0);seen|=run>=5;both[j]=seen.all()
        released=bool(v[RELEASE_FRAME-1])
        later=v & (np.arange(350)>=RELEASE_FRAME)
        origin=float(x[RELEASE_FRAME-1]) if released else None
        delta=x-origin if released else np.zeros(350)
        advancing=(later&both&upright&support&clean&aligned&(np.abs(y-.5)<=.25)&(x>=1.10)&(delta>=.10))
        pass_after=bool(released and streak_event(advancing))
        # Contact acquired after release is reported separately, not
        # conflated with a foothold physically assisted earlier.
        post_both=all(streak_event(contacts[RELEASE_FRAME:,leg]) for leg in range(2))
        rows.append(dict(world=i,kind=d["kind"],height_mm=round(d["exact_step_m"]*1000,4),mode=mode,
            healthy_frames=int(v.sum()),alive_at_release=released,survived=bool(d["survived"]),
            lead_contact=bool(d["lead_foot_top"]),both_top=bool(d["both_feet_top_five"]),
            historical_traversal=bool(d["traversed_5frame"]),
            lead_before_release=bool(contacts[:RELEASE_FRAME].any()),
            both_before_release=bool(both[RELEASE_FRAME-1]),both_reconfirmed_after_release=bool(post_both),
            first_contact_after_release=bool(not contacts[:RELEASE_FRAME].any() and contacts[RELEASE_FRAME:].any()),
            root_x_at_release_m=origin,
            max_unaided_advance_m=float(max(0.,np.max(delta[later]))) if released and later.any() else None,
            final_unaided_advance_m=float(delta[np.flatnonzero(later)[-1]]) if released and later.any() else None,
            post_release_traversal=pass_after,post_release_mission=bool(pass_after and d["survived"]),
            aid_frames=int(np.any(aid[:,i]!=0,axis=1).sum()),
            upward_impulse_ns=float(aid[:,i,2].sum()*.02),forward_impulse_ns=float(aid[:,i,0].sum()*.02)))
    return rows

def save_scaffold(output,trace,detail,mode,bw):
    output=Path(output);rows=reduce_scaffold(trace,detail,mode,bw)
    with (output/"scaffold_worlds.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Compact raw evidence for EVERY assigned first life, including
    # actual wrench and commanded force even at terminal frames.
    keys=("valid","live_before","root_xyz","target_contact","gravity_z","support_proxy","bad_contact","heading_rad","aid_force_n","actual_wrench")
    np.savez_compressed(output/"scaffold_evidence.npz",**{k:np.asarray(trace[k]) for k in keys})
    (output/"scaffold_contract.json").write_text(json.dumps(dict(mode=mode,nominal_bodyweight_n=bw,
        release_frame_index=RELEASE_FRAME,control_dt_s=.02,
        motor_commands="frozen actor only; same normalizer and sensors",
        aid="world-frame torso translation force, no applied moment, zero from index150",
        post_release="both feet independently verified 5 consecutive top frames at any time; 5 consecutive healthy aligned upright support frames with root x>=1.1m and >=.1m advance after release",
        mission="post_release plus survives full 350 frames; not independent acquisition",
        note="assisted contact may count toward traversal; separately report reconfirmation and first contact after release"),indent=2)+"\n")
