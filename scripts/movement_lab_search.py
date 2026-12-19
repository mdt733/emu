"""GPU movement discovery: frozen live balance plus bounded command residuals.

Not an independent actor exam. Search learns candidate command sequences;
no external force, teleportation, motor torque override or PPO here.
"""
import argparse,csv,json,os,time
from pathlib import Path
import numpy as np
from emu.movement_search import *
from scripts.movement_lab_contract import PARENTS,SOURCE,PARENT_STEP,MODEL,sha

HORIZON=350
TRACE_WORLDS=128
SEARCH_WORLDS=len(GROUPS)*CANDIDATES
KEEP_TRAJECTORIES=24

def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

def csv_out(path,rows):
    if not rows:return
    with path.open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def actor_setup(policy,seed,teacher_name=None,school_receipt=None):
    from emu.policy_export import load_exported_actor_for_exam
    from emu.ppo import configure_jax,require_backend
    configure_jax("cuda")
    require_backend(False)
    params,norm,actor=load_exported_actor_for_exam(policy)
    src=actor["source"]
    if school_receipt is not None:
        from emu.school import STAGES,STUDENT,SEED,SCHEMA
        from scripts.ks150_abc_school import source as current_source
        receipt=json.loads(Path(school_receipt).read_text())
        name=receipt.get('student');source=current_source();step=receipt.get('step');pin=receipt.get('artifact_sha256')
        if (name!=STUDENT or seed!=SEED or step not in STAGES[1:-1]
            or receipt.get('source_commit')!=source or receipt.get('schema')!=SCHEMA
            or receipt.get('actor_source')!=src or sha(policy)!=pin):
            raise RuntimeError("Wrong self-discovery source")
    elif teacher_name is None:
        name,source,step,pin=f'B-s{seed}',SOURCE,PARENT_STEP,PARENTS[seed]['actor']
    else:
        from scripts.specialist_lab_contract import SOURCE as source,PARENT_STEP as step,TEACHERS
        name,pin=teacher_name,TEACHERS[teacher_name]['actor']
    if (src.get("run_name")!=name or src.get("git_commit")!=source
        or src.get("step")!=step or actor["artifact_sha256"]!=pin
        or actor["robot_model_sha256"]!=MODEL or not actor["array_only"]):
        raise RuntimeError("Movement search actor identity mismatch")
    return params,norm,actor

def evaluator(params,norm,actor,heights,commands,grades=None,kicks=None,*,gen2_probe=None,trail_rows=None):
    import jax,jax.numpy as jnp
    from emu.environment import EmuMJXEnv
    from emu.contracts import ROBOT_XML,OBS_SCHEMA_TERRAIN,sensor_observation_contract
    from emu.ppo import make_trainer
    from emu.training_config import PPO_LR
    heights=np.asarray(heights,dtype=np.float32)
    commands=np.asarray(commands,dtype=np.float32)
    worlds=len(heights)
    train=actor["training"]; sensor=actor["sensor_settings"];control=actor["control"]
    vi=control.get("velocity_i") or {}
    env=EmuMJXEnv(str(ROBOT_XML),num_envs=worlds,seed=735,max_episode_steps=900 if trail_rows is not None else 700,
        push_max_force_n=.7,observation_schema=OBS_SCHEMA_TERRAIN,
        terrain_step_max_m=.08,unified_capability_focus=True,terrain_carpet=True,
        terrain_carpet_prisms=True,solver_iterations=train.get("solver_iterations"),
        solver_ls_iterations=train.get("solver_ls_iterations"),academy_stream=True,
        academy_height_cap_m=.15,terrain_lesson="coherent-careful",
        attitude_profile=train["attitude_profile"],pitch_command_max_deg=float(train["pitch_command_max_deg"]),
        phase_speed_gain=float(control["phase_speed_gain"]),
        science_phase_lowcmd_scale=float(train.get("science_phase_lowcmd_scale",1.)),
        velocity_i_ramp_s=float(vi.get("ramp_s",.4)),
        velocity_i_multiplier=float(vi.get("multiplier",1.)),
        sensor_noise_scale=float(sensor.get("sensor_noise_scale",0.)),
        exam_fixture_steps_m=heights,
        exam_fixture_grades_deg=np.zeros(worlds,np.float32) if grades is None else grades,
        exam_fixture_kicks_mps=np.zeros(worlds,np.float32) if kicks is None else np.asarray(kicks,np.float32),movement_lab_fixture=True,gen2_probe=gen2_probe,
        **{k:v for k,v in sensor.items() if k!="sensor_noise_scale"})
    expected=sensor_observation_contract(sensor,schema=OBS_SCHEMA_TERRAIN,array_only=True)
    if env.sensor_contract!=expected:raise RuntimeError("Search sensor topology mismatch")
    if trail_rows is not None:
        from emu import trails
        env.trail=trails.fixture(jnp,trail_rows)
        env.exam_fixture_grades=None
    trainer=make_trainer(env,seed=735,lr=PPO_LR,rollout=32,epochs=1,minibatches=1)
    teacher=dict(specialist_mix=0.,athletic_rehearsal_frac=0.,
        regime_frac_steady=1.,regime_frac_transition=0.,regime_frac_resilience=0.,
        probe_cmd_vx=0.,probe_cmd_vy=0.,probe_cmd_yaw=0.,probe_push_n=0.,
        probe_tilt_rad=0.,probe_linvel_mps=0.,probe_angvel_rad_s=0.,
        probe_joint_rad=0.,terrain_exposure=0.,slope_exposure=0.,academy_episode_probability=0.)
    packet=env.params_array(teacher)
    if trail_rows is not None:
        return jax.device_get(trainer["evaluate_matrix"](params,packet,jnp.asarray(norm["mean"]),
            jnp.asarray(norm["std"]),jnp.asarray(commands),jnp.ones(worlds,dtype=bool),
            jax.random.PRNGKey(trails.SEED),trails.HORIZON))
    target=jnp.asarray(heights>0)
    def run(knots,groups,lifts,seed,trace=False,*,birth_keys=None,actor_params=None,capture_frames=None):
        knots=np.asarray(knots,dtype=np.float32);groups=np.asarray(groups,dtype=np.int32)
        lifts=np.asarray(lifts,dtype=np.float32)
        if (knots.shape!=(worlds,9,6) or not np.isfinite(knots).all() or
            np.max(np.abs(knots))>BOUND+1e-6 or groups.shape!=(worlds,) or
            np.min(groups)<0 or np.max(groups)>=worlds or lifts.shape!=(worlds,) or
            np.min(lifts)<.012-1e-6 or np.max(lifts)>.08+1e-6):
            raise ValueError("Invalid search command packet")
        import faulthandler
        faulthandler.dump_traceback_later(900,exit=True)
        try:
            result=trainer["evaluate_matrix"](params if actor_params is None else actor_params,packet,
                jnp.asarray(norm["mean"]),jnp.asarray(norm["std"]),jnp.asarray(commands),target,
                jax.random.PRNGKey(seed),HORIZON,mechanical_trace=trace,
                lab_residuals=jnp.asarray(knots),lab_reset_groups=jnp.asarray(groups),
                lab_lifts=jnp.asarray(lifts),lab_trace=trace,
                lab_birth_keys=None if birth_keys is None else jnp.asarray(birth_keys,dtype=jnp.uint32),
                lab_capture_frames=None if capture_frames is None else jnp.asarray(capture_frames,dtype=jnp.int32))
            if capture_frames is not None:
                # Keep the complete MJX state on-device for reverse learning.
                bank=result.pop('captured_state');jax.block_until_ready(bank)
                result=jax.device_get(result);result['captured_state']=bank
            else:result=jax.device_get(result)
        finally:faulthandler.cancel_dump_traceback_later()
        if not np.allclose(result["actual_lip_m"],heights,atol=.0005,rtol=0):
            raise RuntimeError("Search fixture measured incorrectly")
        expected_grade=np.zeros(worlds) if grades is None else grades
        if not np.allclose(result["actual_grade_deg"],expected_grade,atol=.30,rtol=0):
            raise RuntimeError("Search grade measured incorrectly")
        return result
    run.env=env;run.packet=packet
    return run

def layout(replicates,padded=None):
    heights=np.repeat([h/1000 for h,v in GROUPS],replicates).astype(np.float32)
    speed=np.repeat([v for h,v in GROUPS],replicates).astype(np.float32)
    groups=np.repeat(np.arange(len(GROUPS)),replicates).astype(np.int32)
    if padded is not None:
        n=padded-len(heights)
        heights=np.pad(heights,(0,n));speed=np.pad(speed,(0,n));groups=np.pad(groups,(0,n))
    cmd=np.stack((speed,np.zeros_like(speed),np.zeros_like(speed)),axis=1)
    return heights,cmd,groups

GATES=("survived","lead_foot_top","both_feet_top_five","lab_near_traversal","traversed_5frame","completed_destination")
def outcome(result,i):
    return dict(**{k:int(result[k][i]) for k in GATES},
        best_forward_progress_m=float(result["best_forward_progress_m"][i]),
        speed_mae_mps=float(result["speed_mae_mps"][i]),
        first_both_frame=int(result["first_both_foot_frame"][i]))

def trace_safe(tr,i):
    valid=np.asarray(tr["valid"][:,i],bool)
    if not valid.any() or not np.all(valid):return False
    torque=np.asarray(tr["torque_nm"][:,i])
    lim=np.asarray(tr["torque_limit_nm"][:,i])
    obs=tr["actor_obs"][:,i]
    action=tr["actor_action"][:,i]
    return (np.isfinite(obs).all() and np.isfinite(action).all() and
            np.isfinite(torque).all() and np.all(np.abs(torque)<=lim+1e-4) and
            np.max(np.abs(action))<=1.00001 and
            np.max(np.abs(tr["actual_wrench"][:,i]))<=1e-6)

def sample_rows(tr,i,limit):
    # One trajectory is a unit of evidence. Preserve complete trajectories
    # separately; sample a bounded, uniformly spaced subset for replay.
    idx=np.linspace(0,HORIZON-1,min(HORIZON,limit),dtype=int)
    return tr["actor_obs"][idx,i].astype(np.float32),tr["actor_action"][idx,i].astype(np.float32)

def save_library(path,pairs):
    obs=np.concatenate([x[0] for x in pairs]) if pairs else np.empty((0,360),np.float32)
    act=np.concatenate([x[1] for x in pairs]) if pairs else np.empty((0,6),np.float32)
    np.savez_compressed(path,obs=obs,action=act)
    return len(obs)

def search(policy,seed,out,teacher_name=None,school_receipt=None):
    import gc
    out.mkdir(parents=True,exist_ok=False)
    params,norm,actor=actor_setup(policy,seed,teacher_name,school_receipt)
    import jax
    heights,cmd,groups=layout(CANDIDATES)
    run=evaluator(params,norm,actor,heights,cmd)
    rng=np.random.default_rng(8300+seed)
    mean=np.zeros((len(GROUPS),KNOTS,6),np.float32)
    std=np.full_like(mean,.24)
    elite=None;records=[];populations=[];scores=[]
    lifts=np.full(SEARCH_WORLDS,.012,np.float32)
    for round in range(SEARCH_ROUNDS):
        knots=population(rng,mean,std,elite)
        flat=knots.reshape(SEARCH_WORLDS,KNOTS,6)
        result=run(flat,groups,lifts,DISCOVERY_SEED)
        rank=score(result,flat).reshape(len(GROUPS),CANDIDATES)
        mean,std,elite=refine(knots,rank)
        populations.append(knots);scores.append(rank)
        for i in range(SEARCH_WORLDS):
            h,v=GROUPS[groups[i]]
            records.append(dict(round=round,group=int(groups[i]),candidate=i%CANDIDATES,
                height_mm=h,vx_mps=v,score=float(rank.ravel()[i]),**outcome(result,i)))
        n=int(np.sum(result["lab_near_traversal"]&result["survived"]))
        print(f"LAB SEARCH B-s{seed} {round+1}/{SEARCH_ROUNDS}: {n} near missions / {SEARCH_WORLDS}",flush=True)
    csv_out(out/"search_worlds.csv",records)
    np.savez_compressed(out/"search_populations.npz",knots=np.asarray(populations),scores=np.asarray(scores),elite=elite)
    del run,result,populations,scores,records
    jax.clear_caches();gc.collect()
    # Baseline, height-informed clearance and four optimized sequences,
    # all from identical initial keys within each height/speed/seed cell.
    reps=6;heights,cmd,groups=layout(reps,TRACE_WORLDS)
    run=evaluator(params,norm,actor,heights,cmd)
    knots=np.zeros((TRACE_WORLDS,KNOTS,6),np.float32)
    lifts=np.full(TRACE_WORLDS,.012,np.float32)
    for g,(h,v) in enumerate(GROUPS):
        base=g*reps
        lifts[base+1]=min(.08,h/1000+.012)
        knots[base+2:base+6]=elite[g]
    validations=[];demos=[];demos_by_height={};manifest=[]
    # Discovery-key replay is separately labelled, never counted as a
    # held-out robustness test. Every accepted trajectory is unassisted.
    for eval_seed in (DISCOVERY_SEED,*VALIDATION_SEEDS):
        result=run(knots,groups,lifts,eval_seed,trace=True)
        tr=result.pop("mechanical_trace")
        selected=[];eligible={}
        for i in range(len(GROUPS)*reps):
            g=i//reps;slot=i%reps;h,v=GROUPS[g]
            safe=trace_safe(tr,i)
            mission=bool(result["lab_near_traversal"][i] and result["survived"][i] and safe)
            validations.append(dict(seed=eval_seed,held_out=int(eval_seed!=DISCOVERY_SEED),
                group=g,height_mm=h,vx_mps=v,slot=slot,
                mode="baseline" if slot==0 else "height_command" if slot==1 else "residual",
                lift_m=float(lifts[i]),trace_safe=int(safe),near_mission=int(mission),**outcome(result,i)))
            # Never imitate a privileged height command. Retain original
            # actor observation/command contract for the demonstration arm.
            if h>=40 and slot!=1 and mission and (slot==0 or np.any(knots[i])):
                eligible.setdefault(h,[]).append(i)
        # At most one example per height and reset seed; prioritize tall
        # movements and genuine residual discoveries, not repeated copies.
        for h,indices in sorted(eligible.items(),reverse=True):
            if len(demos)>=KEEP_TRAJECTORIES:break
            i=max(indices,key=lambda j:(j%reps>=2,bool(result['traversed_5frame'][j]),
                                          float(result['best_forward_progress_m'][j])))
            v=GROUPS[i//reps][1];slot=i%reps
            demos_by_height[h]=demos_by_height.get(h,0)+1
            selected.append(i);demos.append(sample_rows(tr,i,350))
            manifest.append(dict(seed=eval_seed,world=i,height_mm=h,vx_mps=v,slot=slot,held_out=eval_seed!=DISCOVERY_SEED))
        if selected:
            np.savez_compressed(out/f"trajectories-{eval_seed}.npz",
                world=np.asarray(selected),knots=knots[selected],
                **{k:np.asarray(v)[:,selected] for k,v in tr.items()})
        del tr,result
        print(f"LAB VALIDATION B-s{seed} seed {eval_seed}: {len(selected)} retained trajectories",flush=True)
    csv_out(out/"validation_worlds.csv",validations)
    demo_rows=save_library(out/"demo.npz",demos)
    del run,demos
    jax.clear_caches();gc.collect()
    # Retention library: unmodified parent actions on real familiar tasks,
    # across multiple initial seeds. No residual and no height oracle.
    scenarios=[
        ("stand",0.,0.,0.,0.,0.),("slow",0.,0.,.10,0.,0.),
        ("walk",0.,0.,.25,0.,0.),("fast",0.,0.,.45,0.,0.),
        ("slope_up6",0.,6.,.25,0.,0.),("slope_up10",0.,10.,.25,0.,0.),
        ("slope_down6",0.,-6.,.25,0.,0.),("slope_down10",0.,-10.,.25,0.,0.),
        ("down20",-.02,0.,.25,0.,0.),("down32",-.032,0.,.25,0.,0.),
        ("up20",.02,0.,.25,0.,0.),("up28",.028,0.,.16,0.,0.),
        ("lateral_left",0.,0.,.10,.08,0.),("lateral_right",0.,0.,.10,-.08,0.),
        ("yaw_left",0.,0.,.10,0.,.35),("yaw_right",0.,0.,.10,0.,-.35)]
    hs=np.repeat([x[1] for x in scenarios],8).astype(np.float32)
    gs=np.repeat([x[2] for x in scenarios],8).astype(np.float32)
    cs=np.repeat(np.asarray([x[3:] for x in scenarios],np.float32),8,axis=0)
    run=evaluator(params,norm,actor,hs,cs,gs)
    anchor=[];anchor_stats=[]
    for eval_seed in (70201,70202):
        result=run(np.zeros((128,9,6),np.float32),np.arange(128),np.full(128,.012),eval_seed,trace=True)
        tr=result.pop("mechanical_trace")
        for g,sc in enumerate(scenarios):
            eligible=[i for i in range(g*8,g*8+8) if result["survived"][i] and trace_safe(tr,i)
                and result["speed_mae_mps"][i]<=.15 and result["yaw_mae_rad_s"][i]<=.6
                and result["bad_contact_fraction"][i]<.05]
            chosen=sorted(eligible,key=lambda i:result["speed_mae_mps"][i])[:2]
            for i in chosen:anchor.append(sample_rows(tr,i,128))
            anchor_stats.append(dict(scenario=sc[0],seed=eval_seed,attempted=8,eligible=len(eligible),retained=len(chosen)))
        del result,tr
    anchor_rows=save_library(out/"anchor.npz",anchor)
    csv_out(out/"anchor_worlds.csv",anchor_stats)
    write_json(out/"trajectories.json",manifest)
    files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    write_json(out/"library.json",dict(actor_sha256=actor['artifact_sha256'],seed=seed,source=actor['source']['git_commit'],
        model_sha256=MODEL,search_rounds=SEARCH_ROUNDS,search_worlds=SEARCH_WORLDS,
        search_attempts=SEARCH_WORLDS*SEARCH_ROUNDS,validation_seeds=list(VALIDATION_SEEDS),
        demo_rows=demo_rows,anchor_rows=anchor_rows,retained_trajectories=len(manifest),
        files=files,notes="Search controls live balance with bounded servo-request residual. Validation not independent final actor exam. No external force; only successful full first-life traces enter library."))
    print(f"LAB LIBRARY B-s{seed}: {demo_rows} demo frames, {anchor_rows} retention frames",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor",type=Path,required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument('--teacher-name',choices=('A-s9502','X-s9502'))
    p.add_argument('--school-receipt',type=Path)
    a=p.parse_args();search(a.actor,a.seed,a.output,a.teacher_name,a.school_receipt)

if __name__=="__main__":main()
