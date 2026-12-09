"""Static and supported-swing tests using the exact generated robot XML.

Torso is externally fixed in an explicitly labelled CPU-only fixture.
The fixture is NOT a dynamic walking/climbing test. No force cap, spring,
joint range or actuator tuning is changed.
"""
import argparse,csv,json,math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scripts.physical_lab_contract import HEIGHTS_MM,JOINTS

def planar_foot(p,k,a,b,hip_z,radius):
    # Actual neutral diagonal link vectors: a=(negative x,negative z)
    # and b=(positive x,negative z). Shin flex and hip roll held at zero.
    x=a[0]*np.cos(p)+a[1]*np.sin(p)+b[0]*np.cos(p+k)+b[1]*np.sin(p+k)
    z=-a[0]*np.sin(p)+a[1]*np.cos(p)-b[0]*np.sin(p+k)+b[1]*np.cos(p+k)+hip_z-radius
    return x,z

def nearest(grid,target):
    p,k,x,z=grid
    i=np.unravel_index(np.argmin((x-target[0])**2+(z-target[1])**2),x.shape)
    return float(p[i]),float(k[i]),float(np.hypot(x[i]-target[0],z[i]-target[1]))

def grid_for(ranges,a,b,hip_z,radius):
    p,k=np.meshgrid(np.linspace(*ranges[0],401),np.linspace(*ranges[1],401))
    return p,k,*planar_foot(p,k,a,b,hip_z,radius)

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(output):
    import mujoco as mj
    from emu.contracts import ROBOT_XML
    from emu.environment import TARGET_SPAN
    from scripts.ks150_abc_school import verify_model,sha
    verify_model()
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    original=mj.MjModel.from_xml_path(str(ROBOT_XML))
    xml=ET.fromstring(Path(ROBOT_XML).read_text())
    torso=xml.find(".//body[@name='torso']")
    torso.remove(torso.find("freejoint"))
    # This is a fixture, not another physics candidate. No actuator edits.
    model=mj.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode"))
    for field in ("actuator_forcerange","actuator_ctrlrange","actuator_gainprm","actuator_biasprm","tendon_stiffness","tendon_lengthspring"):
        np.testing.assert_array_equal(getattr(original,field),getattr(model,field))
    assert np.all(model.actuator_forcelimited) and np.max(np.abs(model.actuator_forcerange))<=.980666
    data=mj.MjData(model)
    jid=[mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,n) for n in JOINTS]
    qa=model.jnt_qposadr[jid]; da=model.jnt_dofadr[jid]
    ranges=model.jnt_range[jid]
    hip_z=float(torso.get("pos").split()[2])
    a=model.body_pos[mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,"r_shin")][[0,2]]
    b=sum((model.body_pos[mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,n)][[0,2]] for n in ("r_shin_lower","r_foot")),np.zeros(2))
    foot=mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,"r_foot_ball")
    radius=float(model.geom_size[foot,0]); span=np.asarray(TARGET_SPAN)
    limits=np.max(np.abs(model.actuator_forcerange),axis=1)
    kp=model.actuator_gainprm[:,0]
    flex=mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,"r_shin_flex")
    flex_qa=model.jnt_qposadr[flex]
    def pose(p,k):
        mj.mj_resetData(model,data)
        data.qpos[qa[1:3]]=(p,k)
        data.qpos[flex_qa]=0.
        mj.mj_forward(model,data)
        # Required generalized torque with zero velocities, no contact
        # reaction, and externally held torso/flex. Not full static balance.
        req=(data.qfrc_bias-data.qfrc_passive)[da]
        xy=data.geom_xpos[foot][[0,2]].copy();xy[1]-=radius
        predicted=planar_foot(p,k,a,b,hip_z,radius)
        np.testing.assert_allclose(xy,predicted,atol=1e-6)
        ctrl=data.qpos[qa]+req/kp
        return xy,req,ctrl,float(data.ten_length[0])
    rows=[];grids={}
    for envelope,bounds in (("policy_position_envelope",np.stack((-span,span),axis=1)),("physical_ROM",ranges)):
        grid=grid_for(bounds[1:3],a,b,hip_z,radius);grids[envelope]=grid
        for h in HEIGHTS_MM:
            for x in (.10,.14,.18,.22,.24):
                p,k,error=nearest(grid,(x,h/1000.))
                xy,req,ctrl,length=pose(p,k)
                rows.append(dict(envelope=envelope,height_mm=h,target_x_m=x,
                    hip_pitch_rad=p,knee_rad=k,sole_x_m=float(xy[0]),sole_z_m=float(xy[1]),
                    position_error_m=error,within_2mm=error<=.002,
                    hip_required_nm=float(req[1]),knee_required_nm=float(req[2]),
                    hip_equilibrium_ctrl_rad=float(ctrl[1]),knee_equilibrium_ctrl_rad=float(ctrl[2]),
                    within_torque=bool(np.all(np.abs(req[1:3])<=limits[1:3])),
                    within_policy_equilibrium_command=bool(np.all(np.abs(ctrl[1:3])<=span[1:3])),
                    strut_length_m=length))
    write_csv(output/"reachability.csv",rows)
    # Actual torque-limited servo movement with torso fixed. Flat floor only,
    # no claim of collision-free lip crossing. Lift then reach a virtual
    # foothold, hold, and measure whether actual sole approaches target.
    swings=[];traces=[]
    grid=grids["policy_position_envelope"]
    for h in HEIGHTS_MM:
        for x in (.10,.14,.18):
            p0,k0,_=nearest(grid,(0.,h/1000.+.02))
            p1,k1,error=nearest(grid,(x,h/1000.))
            _,_,c0,_=pose(p0,k0);_,_,c1,_=pose(p1,k1)
            target0=np.clip(c0,-span,span);target1=np.clip(c1,-span,span)
            mj.mj_resetData(model,data);mj.mj_forward(model,data)
            frames=[]
            for i in range(150):
                if i<50: target=target0*(.5-.5*np.cos(np.pi*(i+1)/50))
                elif i<100:
                    t=.5-.5*np.cos(np.pi*(i-49)/50)
                    target=(1-t)*target0+t*target1
                else: target=target1
                data.ctrl[:]=target
                for _ in range(4):mj.mj_step(model,data)
                # Refresh derived position/force fields at the saved qpos.
                mj.mj_forward(model,data)
                pos=data.geom_xpos[foot].copy();pos[2]-=radius
                frames.append(np.r_[pos,data.qpos[qa],data.ctrl,data.actuator_force,data.ten_length])
            tr=np.asarray(frames);traces.append(tr)
            if not np.isfinite(tr).all():raise RuntimeError("Nonfinite fixture")
            if np.max(np.abs(tr[:,15:21]))>.980666:raise RuntimeError("Fixture force cap violated")
            dist=np.linalg.norm(tr[-10:,[0,2]]-np.array([x,h/1000.]),axis=1)
            swings.append(dict(height_mm=h,target_x_m=x,kinematic_error_m=error,
                final_sole_x_m=float(tr[-1,0]),final_sole_z_m=float(tr[-1,2]),
                final_10frame_mean_error_m=float(dist.mean()),held_within_5mm=bool(np.all(dist<=.005)),
                max_sole_z_m=float(tr[:,2].max()),hip_sat_frames=int((np.abs(tr[:,16])>=.95*limits[1]).sum()),
                knee_sat_frames=int((np.abs(tr[:,17])>=.95*limits[2]).sum())))
    write_csv(output/"swing_fixture.csv",swings)
    np.savez_compressed(output/"swing_fixture_traces.npz",trace=np.asarray(traces))
    (output/"fixture_manifest.json").write_text(json.dumps(dict(model_sha256=sha(ROBOT_XML),
        fixture="torso fixed by removing freejoint; original flat floor, virtual target only",
        static="planar geometry; zero roll/flex; no contact or root equilibrium certification",
        swing="actual CPU physics, fixed torso, unchanged motor cap/spring, compensated commands within policy span",
        hip_height_m=hip_z,foot_radius_m=radius,policy_span_rad=span.tolist(),joint_ranges_rad=ranges.tolist(),
        actuator_limits_nm=limits.tolist(),mujoco=mj.mj_versionString(),trace_dt_s=.02,
        trace_columns=["sole_x","sole_y","sole_z",*[n+"_q" for n in JOINTS],*[n+"_ctrl" for n in JOINTS],*[n+"_torque" for n in JOINTS],"right_strut_length","left_strut_length"],
        trace_order="swing_fixture.csv row order",no_optimizer_updates=True),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);run(p.parse_args().output)
