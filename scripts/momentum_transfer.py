"""Matched live-balance reverse versus fresh-start PPO, from authenticated tall-step discoveries."""
import argparse,csv,json,os,time,gc,zipfile
from pathlib import Path
from scripts.momentum_transfer_contract import *
from scripts.ks150_abc_school import source,verify_model,root_checked,locked,sha
from scripts.research_archive import AnalysisArchive
from scripts.transfer_checkpoint import save_stage, restore_stage, preserve_partial

def atomic(path,obj):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)

def records(parent):
    import numpy as np
    if parent.name!=PARENT_STUDY:raise RuntimeError("Wrong D retry study")
    lib=parent/"discovery"/"fresh-momentum"
    receipt=json.loads((lib/"receipt.json").read_text())
    if receipt["actor_sha256"]!=PARENT_ACTOR or receipt["model_sha256"]!=MODEL or not receipt["zero_external_force"]:raise RuntimeError("Discovery source mismatch")
    for n,d in LIBRARY_FILES.items():
        if receipt["files"].get(n)!=d or sha(lib/n)!=d:raise RuntimeError("Stored trajectory changed: "+n)
    rows=json.loads((lib/"trajectories.json").read_text())
    if len(rows)!=6 or sum(r["height_mm"]==100 for r in rows)!=1:raise RuntimeError("Discovery set changed")
    result=[]
    for r in rows:
        with np.load(lib/f"trajectories-{r['seed']}.npz",allow_pickle=False) as z:
            i=int(np.flatnonzero(z["world"]==r["world"]).item())
            result.append(dict(**r,knots=z["knots"][i].copy()))
    return result

def run(root,parent,commit,status):
    import numpy as np
    from scripts.momentum_school_exam import load
    from scripts.movement_lab_search import evaluator,trace_safe,outcome,csv_out
    from emu.movement_memory import phase_frames,targeted_indices
    from scripts.reverse_specialist import ReverseEnv
    from emu.ppo import make_trainer
    import jax,jax.numpy as jnp
    from emu.movement_search import KNOTS
    policy=parent/"parents"/"school-s9701"/"actor.emupolicy"
    params,norm,actor=load(policy,PARENT_ACTOR)
    if actor["source"]["step"]!=260046848 or actor["source"]["run_name"]!="school-s9701":raise RuntimeError("Wrong source learner")
    pool=records(parent)
    # Equal trajectory exposure (six sources x sixteen). Original validation used 5 slots per cell.
    chosen=[pool[i%len(pool)] for i in range(WORLDS)]
    h=np.asarray([r["height_mm"]/1000 for r in chosen],np.float32)
    cmd=np.zeros((WORLDS,3),np.float32);cmd[:,0]=[r["vx_mps"] for r in chosen]
    groups=np.asarray([r["world"]//5 for r in chosen],np.int32)
    keys=jnp.stack([jax.random.fold_in(jax.random.PRNGKey(r["seed"]),int(g)) for r,g in zip(chosen,groups)])
    knots=np.stack([r["knots"] for r in chosen]);lifts=np.full(WORLDS,.012,np.float32)
    evaluate=evaluator(params,norm,actor,h,cmd)
    def update(**kw):
        status.update(kw);atomic(root/"transfer-status.json",status)
    update(phase="Regenerate and audit",actor=None,stage=None,detail="Replay exact original residuals and birth keys")
    d=evaluate(knots,groups,lifts,0,trace=True,birth_keys=keys);tr=d.pop("mechanical_trace")
    good=[bool(d["survived"][i] and d["lab_near_traversal"][i] and trace_safe(tr,i)) for i in range(WORLDS)]
    rows=[dict(height_mm=r["height_mm"],vx_mps=r["vx_mps"],seed=r["seed"],world=r["world"],regenerated=good[i],**outcome(d,i)) for i,r in enumerate(chosen)]
    csv_out(root/"regeneration.csv",rows)
    # No failed trajectory silently becomes a teacher or a fresh-only reset.
    if not all(good):raise RuntimeError(f"Exact regeneration failed for {len(good)-sum(good)} worlds; see regeneration.csv")
    frames=np.stack([phase_frames(tr["target_contact"][:,i]) for i in range(WORLDS)],axis=1)
    banks=[];audits=[]
    for stage,at in zip(STAGES,frames):
        update(detail="Capture "+stage)
        got=evaluate(knots,groups,lifts,0,birth_keys=keys,capture_frames=at);bank=got["captured_state"]
        i=np.arange(WORLDS);obs=np.asarray(evaluate.env.obs(bank))
        qerr=float(np.max(np.abs(np.asarray(bank.data.qpos)-tr["pre_qpos"][at,i])))
        verr=float(np.max(np.abs(np.asarray(bank.data.qvel)-tr["pre_qvel"][at,i])))
        oerr=float(np.max(np.abs(obs-tr["actor_obs"][at,i])))
        if not np.all(got["captured_live"]) or not np.isfinite(obs).all() or qerr>1e-3 or verr>.02 or oerr>.02 or np.max(np.abs(np.asarray(bank.data.xfrc_applied)))>1e-6:
            raise RuntimeError(f"Full-state capture failed: {stage}, {qerr}, {verr}, {oerr}")
        # Distinct noise streams after physical-state capture; same across treatment arms.
        bank=bank._replace(rng=jax.vmap(lambda k,i:jax.random.fold_in(k,i))(bank.rng,jnp.arange(WORLDS)))
        banks.append(bank);audits.append(dict(stage=stage,qpos_error=qerr,qvel_error=verr,obs_error=oerr,frames=at.tolist()))
    atomic(root/"capture-audit.json",audits);del tr,d,got;gc.collect()
    update(captured=True,detail="All full-state captures verified")
    proxy=ReverseEnv(evaluate.env)
    trainer=make_trainer(proxy,seed=70901,lr=1e-4,rollout=ROLLOUT,epochs=4,minibatches=4,exploration_floor=.10)
    initial=trainer["make_initial_state"]({})
    initial=initial._replace(params={**initial.params,"pi":jax.device_put(params["pi"]),"log_std":jnp.full((6,),np.log(.10),dtype=jnp.float32)})
    mean=jnp.asarray(norm["mean"]);std=jnp.asarray(norm["std"])
    trained={}
    for name,schedule in (("reverse",banks),("fresh",[banks[-1]]*len(STAGES))):
        state=initial;folder=root/"runs"/name;folder.mkdir(parents=True,exist_ok=True)
        identity=dict(source_commit=commit,student=name,parent_actor=PARENT_ACTOR,worlds=WORLDS,updates_per_stage=UPDATES,stages=list(STAGES))
        state,completed=restore_stage(folder,initial,identity)
        sealed_steps=completed*UPDATES*WORLDS*ROLLOUT
        status["steps"][name]=sealed_steps;update()
        rows=[];metrics_file=folder/"metrics.csv"
        if metrics_file.exists():
            with metrics_file.open(newline="") as f:prior=list(csv.DictReader(f))
            rows=[r for r in prior if int(r["step"])<=sealed_steps]
            if len(rows)!=len(prior):preserve_partial(metrics_file)
            if rows:csv_out(metrics_file,rows)
        start=time.monotonic()-(float(rows[-1]["elapsed_s"]) if rows else 0.)
        for stage_no,(stage,bank) in enumerate(zip(STAGES,schedule)):
            if stage_no<completed:continue
            state=state._replace(env_state=bank,obs=evaluate.env.obs(bank))
            update(phase="Specialist PPO",actor=name,stage=stage,stage_index=stage_no,detail=("Live NN from captured phase" if name=="reverse" else "Matched fresh-only start")+"; no residual or external assistance")
            for u in range(UPDATES):
                import faulthandler
                t=time.monotonic();faulthandler.dump_traceback_later(900,exit=True)
                try:
                    state,metrics,aux,_,_=trainer["train_update"](state,(evaluate.packet,bank),mean,std,.5)
                    force=float(jnp.max(metrics["reverse_force_max"]))
                    if not np.isfinite(force) or force>1e-6:raise RuntimeError("External force in specialist training")
                    a=jax.device_get(aux)
                finally:faulthandler.cancel_dump_traceback_later()
                elapsed=max(.001,time.monotonic()-t)
                steps=(stage_no*UPDATES+u+1)*WORLDS*ROLLOUT
                status["steps"][name]=steps
                status["rates"]=(status.get("rates",[])+[WORLDS*ROLLOUT/elapsed])[-32:]
                if u%8==0 or u==UPDATES-1:
                    if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(state.params)):raise RuntimeError("Nonfinite specialist")
                    row=dict(step=steps,stage=stage,update=u+1,reward_mean=float(a["rollout_reward_mean"]),fall_rate=float(np.asarray(metrics["episode_fell"]).mean()),vx_mean=float(np.asarray(metrics["vx"]).mean()),cmd_vx_mean=float(cmd[:,0].mean()),train_steps_per_sec=WORLDS*ROLLOUT/elapsed,steps_per_sec=steps/max(.001,time.monotonic()-start),elapsed_s=time.monotonic()-start,kl=float(a["approx_kl_final"]),max_external_force_n=force)
                    rows.append(row);csv_out(folder/"metrics.csv.tmp",rows);os.replace(folder/"metrics.csv.tmp",folder/"metrics.csv")
                    print("STUDIO TRAIN",name,steps,stage,flush=True)
                update()
                del metrics,aux
                if (u+1)%CHECK_EVERY:continue
                # Paired development checks never change the training state or curriculum.
                update(phase="Development examination",detail=f"Fresh autonomous check: {stage} {u+1}/{UPDATES}")
                dev=root/"transfer-development"/name/f"{stage}-{u+1:04d}"
                preserve_partial(dev);dev.mkdir(parents=True)
                dz=np.zeros_like(knots);seed=70921+stage_no
                q=evaluate(dz,np.arange(WORLDS,dtype=np.int32),lifts,seed,trace=True,actor_params={"pi":state.params["pi"]})
                tr=q.pop("mechanical_trace");devrows=[];clips=[];selected=[]
                for i,r in enumerate(chosen):
                    safe=trace_safe(tr,i);ok=bool(safe and q["survived"][i] and q["lab_near_traversal"][i])
                    devrows.append(dict(seed=seed,world=i,height_mm=r["height_mm"],vx_mps=r["vx_mps"],trace_safe=int(safe),**outcome(q,i)))
                for cell in sorted({(r["height_mm"],r["vx_mps"]) for r in chosen}):
                    ix=[i for i,r in enumerate(chosen) if (r["height_mm"],r["vx_mps"])==cell and tr["valid"][:,i].any()]
                    if not ix:continue
                    i=max(ix,key=lambda i:(bool(devrows[i]["trace_safe"] and devrows[i]["survived"] and devrows[i]["traversed_5frame"]),bool(devrows[i]["trace_safe"] and devrows[i]["survived"] and devrows[i]["lab_near_traversal"]),float(q["best_forward_progress_m"][i])))
                    selected.append(i);r=devrows[i];clips.append(dict(seed=seed,world=i,height_mm=cell[0],vx_mps=cell[1],slot=0,held_out=False,success=bool(r["trace_safe"] and r["survived"] and r["lab_near_traversal"]),kind="development "+stage))
                if selected:np.savez_compressed(dev/f"trajectories-{seed}.npz",world=np.asarray(selected),knots=dz[selected],**{k:np.asarray(v)[:,selected] for k,v in tr.items() if k not in ("actor_obs","pre_qpos","pre_qvel","post_qvel")})
                csv_out(dev/"worlds.csv",devrows);atomic(dev/"trajectories.json",clips)
                del q,tr
                update(phase="Specialist PPO",detail=f"{stage}: {u+1}/{UPDATES} updates")
            save_stage(folder,state,identity,stage_no+1)
        trained[name]={"pi":state.params["pi"]}
        weight_file=folder/"specialist-weights.npz"
        # A sealed independent endpoint owns the original weight hash.
        # Never reserialize its weights on restart.
        if not (root/"evidence"/name/"endpoint.json").exists():
            tmp=weight_file.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez_compressed(f,**{f"{i}_{k}":np.asarray(v) for i,l in enumerate(trained[name]["pi"]) for k,v in l.items()},mean=np.asarray(mean),std=np.asarray(std))
            os.replace(tmp,weight_file)
    # Held-out fresh physical births; same cells, keys, zero residual, standard clearance.
    update(phase="Fresh examination",actor=None,stage=None,detail="Compare parent, fresh-only and reverse specialists")
    del initial,state,trainer,proxy,banks,evaluate; jax.clear_caches();gc.collect()
    cells=[(hh,v) for hh in HEIGHTS for v in SPEEDS]
    hh=np.repeat([h/1000 for h,v in cells],6).astype(np.float32)
    vv=np.repeat([v for h,v in cells],6).astype(np.float32)
    commands=np.stack((vv,np.zeros_like(vv),np.zeros_like(vv)),axis=1)
    evaluate=evaluator(params,norm,actor,hh,commands)
    zero=np.zeros((WORLDS,KNOTS,6),np.float32);groups=np.tile(np.arange(6),len(cells))
    for name,weights in (("parent",params),("fresh",trained["fresh"]),("reverse",trained["reverse"])):
        folder=root/"evidence"/name;replay=root/"transfer-replays"/name
        seal=folder/"endpoint.json"
        if seal.is_file():
            receipt=json.loads(seal.read_text())
            if receipt.get("source_commit")!=commit or receipt.get("actor")!=name or receipt.get("worlds")!=384:raise RuntimeError("Invalid endpoint identity")
            for rel,digest in receipt["files"].items():
                if sha(root/rel)!=digest:raise RuntimeError("Endpoint evidence changed: "+rel)
            continue
        preserve_partial(folder);preserve_partial(replay);folder.mkdir(parents=True);replay.mkdir(parents=True)
        rows=[];clips=[];pairs=[]
        update(actor=name if name in STUDENTS else None,detail="Fresh exam: "+name)
        for seed in SEEDS:
            d=evaluate(zero,groups,lifts,seed,trace=True,actor_params=weights);tr=d.pop("mechanical_trace");selected=[]
            for g,(height,v) in enumerate(cells):
                ix=list(range(g*6,(g+1)*6));success=[];failure=[]
                for i in ix:
                    safe=trace_safe(tr,i);near=bool(safe and d["survived"][i] and d["lab_near_traversal"][i])
                    rows.append(dict(seed=seed,world=i,height_mm=height,vx_mps=v,trace_safe=int(safe),**outcome(d,i)))
                    if near:success.append(i)
                    elif tr["valid"][:,i].any():failure.append(i)
                good=sorted(success,key=lambda i:(bool(d["traversed_5frame"][i]),float(d["best_forward_progress_m"][i])),reverse=True)
                for i in good[:1]+sorted(failure,key=lambda i:float(d["best_forward_progress_m"][i]),reverse=True)[:1]:
                    selected.append(i);clips.append(dict(seed=seed,world=i,height_mm=height,vx_mps=v,slot=0,held_out=True,success=i in success,kind="autonomous specialist exam"))
                if good and name!="parent":
                    i=good[0];take=targeted_indices(tr["target_contact"][:,i])
                    pairs.append((tr["actor_obs"][take,i],tr["actor_action"][take,i]))
            if selected:np.savez_compressed(replay/f"trajectories-{seed}.npz",world=np.asarray(selected),knots=zero[selected],**{k:np.asarray(v)[:,selected] for k,v in tr.items() if k not in ("actor_obs","pre_qpos","pre_qvel","post_qvel")})
            del tr,d
        csv_out(folder/"worlds.csv",rows);atomic(replay/"trajectories.json",clips)
        from scripts.reverse_specialist import save_library
        count=save_library(folder/"demo.npz",pairs)
        atomic(folder/"endpoint.json",dict(actor=name,source_commit=commit,parent_actor=PARENT_ACTOR,worlds=len(rows),seeds=list(SEEDS),zero_external_force=True,zero_residual=True,retained_rows=count,
            files={str(p.relative_to(root)):sha(p) for p in [folder/"worlds.csv",folder/"demo.npz",*replay.iterdir(),*([root/"runs"/name/"specialist-weights.npz"] if name in STUDENTS else [])]}))
    update(exam_complete=True,actor=None,phase="Packaging results",detail="Numerical evidence; replay and faculty remain local")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--parent-root",type=Path,required=True);a=p.parse_args()
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only";os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
    root=root_checked(a.root);parent=a.parent_root.resolve();commit=source();verify_model()
    if root==parent or root in parent.parents or parent in root.parents:raise RuntimeError("Separate study required")
    root.mkdir(parents=True,exist_ok=True)
    with locked(root):
        if (root/RESULT).exists():print("UPLOAD READY:",root/RESULT,flush=True);return
        spec=dict(source_commit=commit,parent=str(parent),parent_actor=PARENT_ACTOR,students=list(STUDENTS),stages=list(STAGES),worlds=WORLDS,updates_per_stage=UPDATES,world_steps_per_student=TARGET,held_out_seeds=list(SEEDS),library_files=LIBRARY_FILES)
        registration=root/"study.json"
        if registration.exists():
            if json.loads(registration.read_text())!=spec:raise RuntimeError("Study registration changed; resume only on identical pinned source")
        else:atomic(registration,spec)
        status=dict(source_commit=commit,phase="Authenticating discovery",steps={n:0 for n in STUDENTS},rates=[])
        atomic(root/"transfer-status.json",status)
        try:run(root,parent,commit,status)
        except Exception as e:
            status.update(phase="Failed",detail=str(e));atomic(root/"transfer-status.json",status);raise
        tmp=root/(RESULT+".partial");preserve_partial(tmp)
        with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            archive=AnalysisArchive(root,z)
            for f in sorted(root.rglob("*")):
                if f.is_file() and f not in (tmp,root/"campaign.lock") and not any(".interrupted-" in p for p in f.relative_to(root).parts):archive.add(f)
            archive.finish()
        os.replace(tmp,root/RESULT);print("UPLOAD READY:",root/RESULT,flush=True)
if __name__=="__main__":main()
