"""Full-state reverse specialist PPO in the same exact physical fixture.

Re-run authenticated successful commands; capture EnvState (including MJX
data, terrain, history, sensor queues, servo lag, RNG) immediately before
a real action. No pose synthesis. After capture only the NN controls motors.
The specialist is not a deployable generalist or a production checkpoint.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scripts.specialist_lab_contract import *
from scripts.movement_lab_search import (actor_setup,evaluator,trace_safe,outcome,write_json,csv_out)
from emu.movement_search import GROUPS,KNOTS

HORIZON=350
FRESH_SEEDS=(70401,70402,70403,70404)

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

def choose_bank(jax,jnp,bank,step,mask):
    def select(a,b):
        if hasattr(a,'shape') and a.ndim and a.shape[0]==len(mask):
            return jnp.where(mask.reshape((len(mask),)+(1,)*(a.ndim-1)),a,b)
        return b
    return jax.tree_util.tree_map(select,bank,step)

class ReverseEnv:
    """Same physical env; replace only an ended episode by a captured state."""
    def __init__(self,env):
        self.env=env
        self.num_envs=env.num_envs
        self.observation_schema=env.observation_schema
    def __getattr__(self,name):return getattr(self.env,name)
    def reset(self,params):return self.env.reset(params)
    def step(self,state,action,lesson):
        import jax,jax.numpy as jnp
        packet,bank=lesson
        out=self.env.step(state,action,packet)
        m=out.metrics
        done=(out.done>.5)|(state.ep_len+1>=HORIZON)
        # At reset retain every physical/contact/sensor field from the
        # captured bank. Only reseed future exogenous noise using the
        # just-ended world's already advanced independent RNG.
        next_bank=bank._replace(rng=out.state.rng)
        next_state=choose_bank(jax,jnp,next_bank,out.state,done)
        # A local forward-progress objective on genuine physical state.
        # No privileged information enters actor observations.
        dx=m['physical_position_xy_after_step'][:,0]-state.data.qpos[:,0]
        healthy=(m['episode_fell']<.5)&(m['gravity_z']>=.8)&(m['bad_contact']<.5)
        reward=out.reward+40.*jnp.clip(dx,-.03,.03)*healthy.astype(jnp.float32)
        metrics={**m,'reverse_done':done.astype(jnp.float32),'reverse_forward_m':dx,
            'reverse_force_max':jnp.max(jnp.abs(out.state.data.xfrc_applied),axis=(1,2))}
        return out._replace(state=next_state,obs=self.env.obs(next_state),done=done.astype(out.done.dtype),reward=reward,metrics=metrics)

def save_library(out,pairs):
    obs=np.concatenate([x[0] for x in pairs],axis=0) if pairs else np.empty((0,360),np.float32)
    act=np.concatenate([x[1] for x in pairs],axis=0) if pairs else np.empty((0,6),np.float32)
    if len(obs)>MAX_ROWS:
        idx=np.linspace(0,len(obs)-1,MAX_ROWS,dtype=int);obs=obs[idx];act=act[idx]
    np.savez_compressed(out,obs=obs.astype(np.float32),action=act.astype(np.float32))
    return len(obs)

def train(policy,teacher_name,library,out):
    out.mkdir(parents=True,exist_ok=False)
    params,norm,actor=actor_setup(policy,9502,teacher_name)
    import jax,jax.numpy as jnp
    from emu.ppo import make_trainer
    seal=read(library/'library.json')
    if seal['actor_sha256']!=TEACHERS[teacher_name]['actor']:raise RuntimeError("Wrong search teacher")
    for f,d in seal['files'].items():
        if sha(library/f)!=d:raise RuntimeError("Search library hash changed")
    pool=records(library)
    if not pool:raise RuntimeError("No real successful dynamic trajectories to restore")
    # Favor high steps, but cycle through unique successful trajectories;
    # repeat only to fill the fixed physics batch.
    pool.sort(key=lambda v:(-v['height_mm'],not v['held_out'],v['seed'],v['world']))
    chosen=[pool[i%len(pool)] for i in range(REVERSE_WORLDS)]
    heights=np.asarray([v['height_mm']/1000 for v in chosen],np.float32)
    cmd=np.zeros((REVERSE_WORLDS,3),np.float32);cmd[:,0]=[v['vx_mps'] for v in chosen]
    groups=np.asarray([v['world']//6 for v in chosen],np.int32)
    keys=jnp.stack([jax.random.fold_in(jax.random.PRNGKey(v['seed']),int(g)) for v,g in zip(chosen,groups)])
    knots=np.stack([v['knots'] for v in chosen])
    lifts=np.full(REVERSE_WORLDS,.012,np.float32)
    run=evaluator(params,norm,actor,heights,cmd)
    # Re-evaluate the movements in this exact 128-world topology before
    # choosing frames. Do not pretend old qpos alone is a complete state.
    regenerated=run(knots,groups,lifts,0,trace=True,birth_keys=keys)
    tr=regenerated.pop('mechanical_trace')
    scout_good=np.asarray([trace_safe(tr,i) and bool(regenerated['survived'][i]) and bool(regenerated['lab_near_traversal'][i]) for i in range(REVERSE_WORLDS)])
    scout_frames=np.stack([phase_frames(tr['target_contact'][:,i]) if scout_good[i] else np.zeros(4,np.int32) for i in range(REVERSE_WORLDS)],axis=1)
    del tr,regenerated
    got=run(knots,groups,lifts,0,trace=True,birth_keys=keys,capture_frames=scout_frames)
    raw_banks=got.pop('captured_state');tr=got.pop('mechanical_trace')
    at=np.asarray(got.pop('captured_at'));valid=np.asarray(got.pop('captured_live'))
    good=np.asarray([trace_safe(tr,i) and bool(got['survived'][i]) and bool(got['lab_near_traversal'][i]) for i in range(REVERSE_WORLDS)])
    expected=np.stack([phase_frames(tr['target_contact'][:,i]) if good[i] else np.zeros(4,np.int32) for i in range(REVERSE_WORLDS)],axis=1)
    good &= valid.all(axis=0) & (at[0]==expected[0]) & (at[1]==expected[1]) & (np.abs(at[2]-expected[2])<=10) & (at[2]<at[1])
    if not good.any():raise RuntimeError("No successful same-pass audited reverse birth")
    write_json(out/'births.json',dict(teacher=teacher_name,scout_successes=int(scout_good.sum()),regenerated_successes=int(good.sum()),total=REVERSE_WORLDS,
        rows=[dict(height_mm=v['height_mm'],vx_mps=v['vx_mps'],seed=v['seed'],world=v['world'],valid=bool(good[i]),frames=at[:,i].tolist()) for i,v in enumerate(chosen)]))
    banks=[];audits=[];idx=np.arange(REVERSE_WORLDS)
    for k,(stage,raw_bank) in enumerate(zip(REVERSE_STAGES,raw_banks)):
        bank=choose_bank(jax,jnp,raw_bank,raw_banks[3],jnp.asarray(good))
        frame=np.where(good,at[k],0);obs=np.asarray(run.env.obs(bank))
        qerr=np.max(np.abs(np.asarray(bank.data.qpos)-tr['pre_qpos'][frame,idx]),axis=1)
        verr=np.max(np.abs(np.asarray(bank.data.qvel)-tr['pre_qvel'][frame,idx]),axis=1)
        oerr=np.max(np.abs(obs-tr['actor_obs'][frame,idx]),axis=1)
        if (not np.isfinite(obs).all() or np.max(qerr)>1e-5 or np.max(verr)>1e-5 or np.max(oerr)>1e-5):
            raise RuntimeError(f"Same-pass capture audit failed {stage}: {qerr.max()} {verr.max()} {oerr.max()}")
        if np.max(np.abs(np.asarray(bank.data.xfrc_applied)))>1e-6:raise RuntimeError("Captured external assistance")
        banks.append(bank)
        audits.append(dict(stage=stage,minimum_frame=int(frame.min()),maximum_frame=int(frame.max()),
            restored_nonzero=int(np.count_nonzero(frame)),qpos_error=float(qerr.max()),qvel_error=float(verr.max()),obs_error=float(oerr.max()),
            state_array_leaves=sum(hasattr(v,'shape') for v in jax.tree_util.tree_leaves(bank))))
    write_json(out/'capture-audit.json',audits)
    del tr,got,raw_banks
    print("REVERSE SAME-PASS CAPTURE PASS",teacher_name,int(good.sum()),"verified births",flush=True)
    # The specialist retains the teacher actor, but uses a fresh value
    # function and optimizer. Its learning is deliberately separate from
    # the mature generalist's PPO lineage.
    proxy=ReverseEnv(run.env)
    trainer=make_trainer(proxy,seed=70411,lr=1e-4,rollout=32,epochs=4,minibatches=4)
    state=trainer['make_initial_state']({})
    state=state._replace(params={**state.params,'pi':jax.device_put(params['pi']),
        'log_std':jnp.full((6,),np.log(.10),dtype=jnp.float32)})
    mean=jnp.asarray(norm['mean']);std=jnp.asarray(norm['std'])
    log=[]
    initial=state
    import faulthandler
    def fit(variant,schedule):
        state=initial
        for stage,bank in zip(REVERSE_STAGES,schedule):
            state=state._replace(env_state=bank,obs=run.env.obs(bank))
            for update in range(REVERSE_UPDATES):
                faulthandler.dump_traceback_later(900,exit=True)
                try:
                    state,metrics,aux,raw,previous=trainer['train_update'](state,(run.packet,bank),mean,std,.5)
                    # Every update audits actual external force, including
                    # force from previous-frame state. Do not allow an
                    # assisted specialist to masquerade as a physical one.
                    force=float(np.asarray(jnp.max(metrics['reverse_force_max'])))
                    if force>1e-6 or not np.isfinite(force):raise RuntimeError("Reverse training external force")
                finally:faulthandler.cancel_dump_traceback_later()
                if update%8==0 or update+1==REVERSE_UPDATES:
                    a=jax.device_get(aux)
                    if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(state.params)):
                        raise RuntimeError("Nonfinite specialist")
                    row=dict(variant=variant,stage=stage,update=update+1,reward=float(a['rollout_reward_mean']),
                        done=float(a['rollout_done_rate']),kl=float(a['approx_kl_final']),
                        exploration=float(a['exploration_std_mean']),fall_fraction=float(np.asarray(metrics['episode_fell']).mean()),
                        mean_dx=float(np.asarray(metrics['reverse_forward_m']).mean()),max_external_force_n=force)
                    log.append(row);csv_out(out/'reverse-training.csv',log)
                    print("SPECIALIST PPO",teacher_name,variant,stage,update+1,"/",REVERSE_UPDATES,row,flush=True)
                del metrics,aux,raw,previous
        return {'pi':state.params['pi']}
    trained=fit("reverse",banks)
    # Matched control: same actor, fresh critic/optimizer, RNG and budget,
    # same exact terrain distribution and reward; only reset-state schedule
    # changes. Even the stage-boundary reset cadence is identical.
    forward=fit("fresh_only",[banks[-1]]*len(banks))
    # Independent fresh births, no saved states, no residual, normal 12mm
    # clearance command. Only verified successes become student examples.
    pairs=[];rows=[];selected_records=[]
    zero=np.zeros_like(knots);fresh_groups=np.arange(REVERSE_WORLDS,dtype=np.int32)
    for seed in FRESH_SEEDS:
        def safe_outcomes(actor_params=None):
            q=run(zero,fresh_groups,lifts,seed,trace=True,actor_params=actor_params)
            t=q.pop('mechanical_trace')
            return np.asarray([bool(q['survived'][i] and q['lab_near_traversal'][i] and trace_safe(t,i)) for i in range(REVERSE_WORLDS)])
        base=safe_outcomes()
        forward_result=safe_outcomes(forward)
        result=run(zero,fresh_groups,lifts,seed,trace=True,actor_params=trained)
        tr=result.pop('mechanical_trace');selected=[];seen=set()
        for i,v in enumerate(chosen):
            success=bool(result['survived'][i] and result['lab_near_traversal'][i] and trace_safe(tr,i))
            base_success=bool(base[i])
            rows.append(dict(seed=seed,world=i,height_mm=v['height_mm'],vx_mps=v['vx_mps'],
                parent_mission=int(base_success),forward_mission=int(forward_result[i]),
                reverse_mission=int(success),**outcome(result,i)))
            cell=(v['height_mm'],v['vx_mps'])
            if not success or cell in seen:continue
            seen.add(cell);selected.append(i)
            take=targeted_indices(tr['target_contact'][:,i])
            pairs.append((tr['actor_obs'][take,i],tr['actor_action'][take,i]))
            selected_records.append(dict(seed=seed,world=i,height_mm=v['height_mm'],vx_mps=v['vx_mps'],frames=take.tolist()))
        if selected:
            np.savez_compressed(out/f'fresh-{seed}.npz',world=np.asarray(selected),
                **{k:np.asarray(v)[:,selected] for k,v in tr.items()})
        del tr,result,base,forward_result
    count=save_library(out/'reverse.npz',pairs)
    csv_out(out/'fresh-worlds.csv',rows)
    write_json(out/'fresh-trajectories.json',selected_records)
    # Portable non-executable actor weights, for later diagnostics only.
    np.savez_compressed(out/'specialist-weights.npz',**{f'{i}_{k}':np.asarray(v) for i,l in enumerate(trained['pi']) for k,v in l.items()},
        mean=np.asarray(mean),std=np.asarray(std))
    np.savez_compressed(out/'forward-control-weights.npz',**{f'{i}_{k}':np.asarray(v) for i,l in enumerate(forward['pi']) for k,v in l.items()},
        mean=np.asarray(mean),std=np.asarray(std))
    files={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    write_json(out/'library.json',dict(teacher=teacher_name,actor_sha256=TEACHERS[teacher_name]['actor'],
        reverse_rows=count,stages=list(REVERSE_STAGES),updates_per_stage=REVERSE_UPDATES,worlds=REVERSE_WORLDS,
        matched_fresh_control=True,specialist_world_steps=2*len(REVERSE_STAGES)*REVERSE_UPDATES*REVERSE_WORLDS*32,
        fresh_seeds=list(FRESH_SEEDS),files=files,regenerated_successes=int(good.sum()),
        note="Separate specialist; fresh autonomous examples only, no inherited capture or residual at evaluation."))
    print("REVERSE LIBRARY",teacher_name,count,"rows",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor',type=Path,required=True);p.add_argument('--teacher',choices=tuple(TEACHERS),required=True)
    p.add_argument('--library',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();train(a.actor,a.teacher,a.library,a.output)

if __name__=='__main__':main()
