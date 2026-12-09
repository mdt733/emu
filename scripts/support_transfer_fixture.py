"""Free-root CPU MuJoCo acquisition fixture. Assistance is external wrench only.

Privileged scripted feedback deliberately makes this a feasibility diagnostic,
not an autonomous controller or a qualification exam. Never teleport after reset.
"""
import argparse,csv,json,math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scripts.support_transfer_contract import *
from scripts.physical_lab_contract import JOINTS

class Fixture:
    def __init__(self,height):
        import mujoco as mj
        from emu.contracts import ROBOT_XML,CONTROL_DT,CONTROL_SUBSTEPS
        from emu.environment import TARGET_SPAN
        from scripts.ks150_abc_school import verify_model,sha
        verify_model();self.mj=mj;self.h=height/1000.
        self.model_sha=sha(ROBOT_XML);self.substeps=CONTROL_SUBSTEPS
        if abs(CONTROL_DT-DT)>1e-9:raise RuntimeError("Control period changed")
        original=mj.MjModel.from_xml_path(str(ROBOT_XML))
        xml=ET.fromstring(Path(ROBOT_XML).read_text())
        if height:
            ET.SubElement(xml.find("worldbody"),"geom",name="lab_step",type="box",
                pos=f".5 0 {self.h/2}",size=f".5 .5 {self.h/2}",rgba=".4 .5 .6 1")
        self.model=m=mj.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode"))
        for field in ("body_mass","body_inertia","jnt_range","dof_armature","dof_frictionloss",
                      "actuator_forcerange","actuator_ctrlrange","actuator_gainprm","actuator_biasprm",
                      "tendon_stiffness","tendon_lengthspring"):
            np.testing.assert_array_equal(getattr(original,field),getattr(m,field))
        assert np.all(m.actuator_forcelimited) and np.max(np.abs(m.actuator_forcerange))<=.980666
        assert m.nq==original.nq and m.nv==original.nv and m.nu==6
        self.data=mj.MjData(m);self.scratch=mj.MjData(m)
        self.span=np.asarray(TARGET_SPAN,dtype=float)
        self.limits=np.max(np.abs(m.actuator_forcerange),axis=1);self.kp=m.actuator_gainprm[:,0]
        def ident(kind,n):
            i=mj.mj_name2id(m,kind,n)
            if i<0:raise RuntimeError("Missing "+n)
            return i
        j=[ident(mj.mjtObj.mjOBJ_JOINT,n) for n in JOINTS]
        self.qa=m.jnt_qposadr[j];self.da=m.jnt_dofadr[j]
        self.root=ident(mj.mjtObj.mjOBJ_BODY,"torso")
        self.torso_geom=ident(mj.mjtObj.mjOBJ_GEOM,"torso_box")
        self.feet=[ident(mj.mjtObj.mjOBJ_GEOM,s+"_foot_ball") for s in ("r","l")]
        self.radius=float(m.geom_size[self.feet[0],0])
        self.floor=ident(mj.mjtObj.mjOBJ_GEOM,"floor")
        self.top=ident(mj.mjtObj.mjOBJ_GEOM,"lab_step") if height else self.floor
        self.bw=float(np.sum(m.body_mass)*abs(m.opt.gravity[2]))
        self.jac=np.zeros((3,m.nv));self.jacr=np.zeros_like(self.jac)
        self.previous_q=np.zeros(6)
    def solve(self,root_target,feet):
        """Solve at DESIRED torso pose, so stance motor targets drive the shift.

        Using actual torso pose alone would let the harness do the moving.
        Only scratch qpos is edited; actual passive shin flex is retained.
        """
        m,d,s,mj=self.model,self.data,self.scratch,self.mj
        s.qpos[:]=d.qpos;s.qvel[:]=0.
        s.qpos[:3]=root_target;s.qpos[3:7]=(1.,0.,0.,0.)
        s.qpos[self.qa]=self.previous_q
        for _ in range(9):
            mj.mj_forward(m,s)
            err=feet-s.geom_xpos[self.feet]
            if np.max(np.linalg.norm(err,axis=1))<.001:break
            for leg,g in enumerate(self.feet):
                a=slice(3*leg,3*leg+3)
                mj.mj_jacGeom(m,s,self.jac,self.jacr,g)
                J=self.jac[:,self.da[a]]
                delta=J.T@np.linalg.solve(J@J.T+np.eye(3)*.0001,err[leg])
                s.qpos[self.qa[a]]=np.clip(s.qpos[self.qa[a]]+np.clip(delta,-.12,.12),-self.span[a],self.span[a])
        mj.mj_forward(m,s)
        self.previous_q=s.qpos[self.qa].copy()
        demand=(s.qfrc_bias-s.qfrc_passive)[self.da]
        ctrl=np.clip(self.previous_q+demand/self.kp,-self.span,self.span)
        return ctrl,np.linalg.norm(feet-s.geom_xpos[self.feet],axis=1)
    def contacts(self):
        m,d,mj=self.model,self.data,self.mj
        loads=np.zeros(2);top=np.zeros(2);torso=False;raw=np.zeros(6)
        for i in range(d.ncon):
            c=d.contact[i];g1,g2=int(c.geom1),int(c.geom2)
            if self.torso_geom in (g1,g2):torso=True
            for leg,g in enumerate(self.feet):
                if g not in (g1,g2):continue
                other=g2 if g==g1 else g1
                if other not in (self.floor,self.top):continue
                mj.mj_contactForce(m,d,i,raw)
                normal=np.asarray(c.frame).reshape(3,3)[0]
                # Count vertical component of compressive normal load;
                # friction and edge support deliberately excluded from top.
                nz=float(normal[2])*(1. if g==g2 else -1.)
                up=max(0.,float(raw[0])*nz)
                loads[leg]+=up
                if (other==self.top and nz>=.8
                    and abs(float(c.pos[2])-self.h)<=.008
                    and d.geom_xpos[g,0]>=self.radius):
                    top[leg]+=up
        return loads,top,torso
    def assistance(self,root_target,aid):
        m,d,mj=self.model,self.data,self.mj
        if aid==0.:return np.zeros(6)
        vel=np.zeros(6);mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,self.root,vel,0)
        R=d.xmat[self.root].reshape(3,3)
        rotation_error=sum((np.cross(R[:,i],np.eye(3)[:,i]) for i in range(3)),np.zeros(3))*.5
        force=35.*(root_target-d.qpos[:3])-5.*vel[3:]+np.array([0.,0.,.4*aid*self.bw])
        moment=2.*rotation_error-.15*vel[:3]
        return np.r_[capped(force,1.5*aid*self.bw),capped(moment,.12*aid*self.bw)]
    def trial(self,lead,shift,aid):
        m,d,mj=self.model,self.data,self.mj
        plan=knots(self.h,lead,shift,self.radius)
        mj.mj_resetData(m,d);d.qpos[:3]=plan[0][0];mj.mj_forward(m,d)
        self.previous_q[:]=0.
        delivered=np.zeros(6);trace=[];max_sat=np.zeros(6,int);sat=np.zeros(6,int);sat_run=np.zeros(6,int)
        max_force=0.;max_moment=0.
        events={k:None for k in ("lead_contact","lead_loaded","both_top","released_hold")}
        streak={k:0 for k in events};best=np.zeros(2);fall=None
        stage_name="settle";frame=0
        for stage_index,(stage,n) in enumerate(zip(STAGES,FRAMES)):
            stage_name=stage
            for j in range(n):
                t=(j+1)/n;u=ramp(t)
                a,b=plan[stage_index],plan[stage_index+1]
                root_target=(1-u)*a[0]+u*b[0]
                feet_target=(1-u)*a[1]+u*b[1]
                request,ik_error=self.solve(root_target,feet_target)
                assistance=aid_at(aid,stage,t)
                wrench=self.assistance(root_target,assistance)
                d.xfrc_applied[:]=0.;d.xfrc_applied[self.root]=wrench
                d.ctrl[:]=delivered # same one-control-frame delivery delay
                applied=delivered.copy();delivered=request.copy()
                if (np.linalg.norm(wrench[:3])>1.5*assistance*self.bw+1e-9 or
                    np.linalg.norm(wrench[3:])>.12*assistance*self.bw+1e-9):
                    raise RuntimeError("Assistance cap exceeded")
                max_force=max(max_force,float(np.linalg.norm(wrench[:3])))
                max_moment=max(max_moment,float(np.linalg.norm(wrench[3:])))
                t0=float(d.time)
                for _ in range(self.substeps):mj.mj_step(m,d)
                mj.mj_forward(m,d);frame+=1
                if abs(float(d.time)-t0-DT)>1e-8:
                    fall="physics_reset";break
                if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and np.isfinite(d.actuator_force).all()):
                    fall="nonfinite";break
                if np.any(np.abs(d.actuator_force)>self.limits+1e-5):raise RuntimeError("Motor force cap exceeded")
                if np.any(np.abs(applied)>self.span+1e-8):raise RuntimeError("Command span exceeded")
                if assistance==0. and np.any(wrench!=0.):raise RuntimeError("Release not zero")
                loads,top,torso=self.contacts();best=np.maximum(best,top/self.bw)
                upright=float(d.xmat[self.root,8]);vel=np.linalg.norm(d.qvel[:3])
                safe=upright>=.85 and not torso and d.qpos[2]>=.33+self.h
                cond=dict(
                    lead_contact=top[lead]>=.05*self.bw,
                    lead_loaded=events["lead_contact"] is not None and top[lead]>=.65*self.bw and loads[1-lead]<=.20*self.bw,
                    both_top=events["lead_contact"] is not None and np.min(top)>=.05*self.bw and top.sum()>=.20*self.bw,
                    released_hold=stage=="release" and assistance==0. and safe and vel<=.12 and np.min(top)>=.10*self.bw and top.sum()>=.80*self.bw)
                for key,ok in cond.items():
                    streak[key]=update_streak(streak[key],ok)
                    if streak[key]>=(25 if key=="released_hold" else 10) and events[key] is None:events[key]=frame
                motor=np.abs(d.actuator_force)>=.95*self.limits
                sat+=motor;sat_run=np.where(motor,sat_run+1,0);max_sat=np.maximum(max_sat,sat_run)
                trace.append(np.r_[frame,stage_index,assistance,d.qpos[:7],d.qvel[:6],
                    root_target,feet_target.ravel(),d.geom_xpos[self.feet].ravel(),
                    request,applied,d.qpos[self.qa],d.qvel[self.da],d.actuator_force,
                    d.ten_length,loads,top,wrench,ik_error,upright,float(torso)])
                if torso or upright<.4 or d.qpos[2]<.18:
                    fall="body_contact_or_fall";break
            if fall:break
        tr=np.asarray(trace,dtype=np.float64)
        if tr.ndim!=2 or not len(tr):raise RuntimeError("No valid physical frames")
        result=dict(lead="right" if lead==0 else "left",shift_m=shift,aid_cap_fraction=aid,
            frames=len(tr),failure=fall or "",last_stage=stage_name,
            **{k+"_frame":v for k,v in events.items()},
            peak_right_top_bw=float(best[0]),peak_left_top_bw=float(best[1]),
            final_root_x_m=float(d.qpos[0]),final_root_z_m=float(d.qpos[2]),
            max_assistance_force_n=max_force,max_assistance_moment_nm=max_moment,
            zero_assistance_entire_trial=aid==0. and max_force==0. and max_moment==0.,
            unsupported_sequence_success=aid==0. and not fall and events["released_hold"] is not None and streak["released_hold"]>=25,
            release_success=not fall and events["released_hold"] is not None and streak["released_hold"]>=25)
        for j,name in enumerate(JOINTS):
            result[name+"_sat_frames"]=int(sat[j]);result[name+"_max_sat_run_frames"]=int(max_sat[j])
        return result,tr

def run(height,output):
    if height not in HEIGHTS:raise ValueError("Unregistered height")
    fixture=Fixture(height);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=[];traces={}
    for aid in AIDS:
        for shift in SHIFTS:
            for lead in LEADS:
                r,t=fixture.trial(lead,shift,aid)
                name=f"trial_{len(rows):02d}"
                rows.append(dict(height_mm=height,trace=name,**r));traces[name]=t
                print("SUPPORT TRIAL",height,aid,shift,r["lead"],r["last_stage"],"released",r["release_success"],flush=True)
    with (output/"trials.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(output/"traces.npz",**traces)
    cols=["frame","stage","aid_fraction",*[f"root_qpos_{i}" for i in range(7)],*[f"root_qvel_{i}" for i in range(6)],
        *[f"root_target_{i}" for i in range(3)],*[f"foot_target_{i}" for i in range(6)],*[f"foot_actual_{i}" for i in range(6)],
        *[f"{k}_{n}" for k in ("request","delivered","q","qvel","torque") for n in JOINTS],
        "strut_r_m","strut_l_m","normal_r_n","normal_l_n","top_r_n","top_l_n",
        *[f"aid_wrench_{i}" for i in range(6)],"ik_error_r_m","ik_error_l_m","upright","torso_contact"]
    if any(t.shape[1]!=len(cols) for t in traces.values()):raise RuntimeError("Trace schema mismatch")
    (output/"fixture_manifest.json").write_text(json.dumps(dict(model_sha256=fixture.model_sha,height_mm=height,
        trials=len(rows),stages=STAGES,stage_frames=FRAMES,frame_dt=DT,columns=cols,bw_n=fixture.bw,
        geometry="original free-root model plus static box step; flat floor control at 0mm",
        assistance="external torso force <=1.5*aid*BW, torque <=.12*aid*BW; tapered to zero halfway through release",
        contact_load="vertical component of compressive normal force, no friction component",
        controller="privileged scripted IK at desired torso pose, scratch qpos only, actual passive shin flex, unloaded passive/gravity compensation, existing delayed position targets",
        released_hold="25 consecutive final zero-aid frames, upright, root elevated, both top contacts >=.1BW, total >=.8BW, root speed <=.12",
        no_optimizer_updates=True,mujoco=fixture.mj.mj_versionString()),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--height",type=int,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();run(a.height,a.output)
