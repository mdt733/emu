"""Matched live-state skill acquisition with an earned autonomous faculty."""
import argparse,csv,json,os,time,gc,zipfile
from pathlib import Path
from scripts.live_state_classroom_contract import *
from scripts.ks150_abc_school import source,verify_model,root_checked,locked,sha
from scripts.research_archive import AnalysisArchive
from scripts.transfer_checkpoint import save_stage, restore_stage, preserve_partial

def atomic(path,obj):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)

def locate(preferred):
    matches=[]
    for p in dict.fromkeys([preferred,*sorted(preferred.parent.glob("*"))]):
        q=p/"study.json";r=p/"evidence"/"S-s9801"/"training.json"
        if q.is_file() and r.is_file() and sha(q)==PARENT_REGISTRATION and sha(r)==PARENT_RECEIPT:matches.append(p.resolve())
    if len(set(matches))!=1:raise RuntimeError("Expected exactly one authenticated Outcome School S study under "+str(preferred.parent))
    return matches[0]

def prepare(root,parent,commit,status):
    from scripts.live_skill_pilot import publish_copy,require_files
    from scripts.school_runtime import logged_call
    src=parent/"evidence"/"S-s9801";dest=root/"parents"/"S-s9801"
    r=json.loads((src/"training.json").read_text())
    if r["step"]!=PARENT_STEP or r["student"]!="S-s9801" or r["source_commit"]!=SOURCE or r["artifact_sha256"]!=PARENT_ACTOR or r["actor_source"]["robot_model_sha256"]!=MODEL:
        raise RuntimeError("Wrong source teacher")
    publish_copy(src/"training.json",dest/"training.json",PARENT_RECEIPT)
    publish_copy(src/"actor.emupolicy",dest/"actor.emupolicy",PARENT_ACTOR)
    folder=root/"discovery"/"classroom"
    if not (folder/"receipt.json").is_file():
        preserve_partial(folder)
        status.update(phase="Movement discovery",detail="Find coordinated support transfers around 28–48 mm")
        atomic(root/"transfer-status.json",status)
        logged_call(root/"discovery"/"search.log","-m","scripts.momentum_school_exam","--actor",dest/"actor.emupolicy","--hash",PARENT_ACTOR,"--output",folder,"--discover","--discovery-heights",*DISCOVERY_HEIGHTS,"--targeted")
    receipt=json.loads((folder/"receipt.json").read_text())
    if receipt["actor_sha256"]!=PARENT_ACTOR or receipt["model_sha256"]!=MODEL or receipt["actor_source"]!=r["actor_source"] or not receipt["zero_external_force"]:raise RuntimeError("Discovery source mismatch")
    require_files(folder,receipt["files"])
    return dest/"actor.emupolicy",folder

def records(folder):
    import numpy as np
    rows=json.loads((folder/"trajectories.json").read_text());result=[]
    for r in rows:
        if r["height_mm"] not in DISCOVERY_HEIGHTS or r["seed"] not in (70811,70812,70813) or r["world"]%5==0 or not r["success"]:raise RuntimeError("Unregistered teaching trajectory")
        with np.load(folder/f"trajectories-{r['seed']}.npz",allow_pickle=False) as z:
            i=int(np.flatnonzero(z["world"]==r["world"]).item())
            result.append(dict(**r,knots=z["knots"][i].copy()))
    return result

def run(root,parent,commit,status):
    import numpy as np
    from scripts.momentum_school_exam import load
    from scripts.movement_lab_search import evaluator,trace_safe,outcome,csv_out
    from emu.movement_memory import phase_frames,targeted_indices
    from scripts.reverse_specialist import ReverseEnv,choose_bank
    from emu.live_state_classroom import balanced_pool,fresh_mask,teacher_gate
    from emu.ppo import make_trainer
    import jax,jax.numpy as jnp
    from emu.movement_search import KNOTS
    def update(**kw):
        status.update(kw);atomic(root/"transfer-status.json",status)
    policy,library=prepare(root,parent,commit,status)
    params,norm,actor=load(policy,PARENT_ACTOR)
    pool=records(library)
    update(phase="Regenerate and audit",actor=None,stage=None,detail="Replay exact discovered commands and birth keys")
    # Drop non-reproducible sources rather than training on invented states.
    for attempt in range(3):
        chosen=balanced_pool(pool,WORLDS)
        h=np.asarray([r["height_mm"]/1000 for r in chosen],np.float32)
        cmd=np.zeros((WORLDS,3),np.float32);cmd[:,0]=[r["vx_mps"] for r in chosen]
        groups=np.asarray([r["world"]//5 for r in chosen],np.int32)
        keys=jnp.stack([jax.random.fold_in(jax.random.PRNGKey(r["seed"]),int(g)) for r,g in zip(chosen,groups)])
        knots=np.stack([r["knots"] for r in chosen]);lifts=np.full(WORLDS,.012,np.float32)
        evaluate=evaluator(params,norm,actor,h,cmd)
        d=evaluate(knots,groups,lifts,0,trace=True,birth_keys=keys);tr=d.pop("mechanical_trace")
        good=[];phases=[]
        for i,r in enumerate(chosen):
            valid=bool(d["survived"][i] and d["lab_near_traversal"][i] and trace_safe(tr,i))
            try:at=phase_frames(tr["target_contact"][:,i]) if valid else np.zeros(4,np.int32)
            except ValueError:valid=False;at=np.zeros(4,np.int32)
            good.append(valid);phases.append(at)
        rows=[dict(height_mm=r["height_mm"],vx_mps=r["vx_mps"],seed=r["seed"],world=r["world"],regenerated=int(good[i]),**outcome(d,i)) for i,r in enumerate(chosen)]
        csv_out(root/f"regeneration-{attempt+1}.csv",rows)
        if all(good):break
        rejected={(r["seed"],r["world"]) for r,ok in zip(chosen,good) if not ok}
        pool=[r for r in pool if (r["seed"],r["world"]) not in rejected]
        del tr,d,evaluate;jax.clear_caches();gc.collect()
    else:raise RuntimeError("Unable to regenerate a diverse physically valid classroom")
    csv_out(root/"regeneration.csv",rows)
    frames=np.stack(phases,axis=1);banks=[];audits=[]
    for stage,at in zip(STAGES,frames):
        update(detail="Capture "+stage)
        got=evaluate(knots,groups,lifts,0,birth_keys=keys,capture_frames=at);bank=got["captured_state"]
        i=np.arange(WORLDS);obs=np.asarray(evaluate.env.obs(bank))
        qerr=float(np.max(np.abs(np.asarray(bank.data.qpos)-tr["pre_qpos"][at,i])))
        verr=float(np.max(np.abs(np.asarray(bank.data.qvel)-tr["pre_qvel"][at,i])))
        oerr=float(np.max(np.abs(obs-tr["actor_obs"][at,i])))
        if not np.all(got["captured_live"]) or not np.isfinite(obs).all() or qerr>1e-3 or verr>.02 or oerr>.02 or np.max(np.abs(np.asarray(bank.data.xfrc_applied)))>1e-6:
            raise RuntimeError(f"Full-state capture failed: {stage}, {qerr}, {verr}, {oerr}")
        bank=bank._replace(rng=jax.vmap(lambda k,i:jax.random.fold_in(k,i))(bank.rng,jnp.arange(WORLDS)))
        banks.append(bank);audits.append(dict(stage=stage,qpos_error=qerr,qvel_error=verr,obs_error=oerr,frames=at.tolist()))
    fresh=banks[-1]
    for i in range(3):
        mask=fresh_mask(WORLDS,i)
        banks[i]=choose_bank(jax,jnp,fresh,banks[i],jnp.asarray(mask))
        audits[i]["fresh_worlds"]=np.flatnonzero(mask).tolist()
    audits[-1]["fresh_worlds"]=list(range(WORLDS))
    unique=len({(r["seed"],r["world"]) for r in chosen})
    audit=dict(unique_trajectories=unique,cells=sorted({(r["height_mm"],r["vx_mps"]) for r in chosen}),audits=audits,strict_source_worlds=sum(r["traversed_5frame"] for r in rows))
    # Seal selection separately from floating point audit magnitudes.
    atomic(root/"capture-audit.json",audit)
    identity_rows=[dict(seed=r["seed"],world=r["world"],height_mm=r["height_mm"],vx_mps=r["vx_mps"],frames=frames[:,i].tolist()) for i,r in enumerate(chosen)]
    layout=root/"capture-layout.json"
    if layout.is_file() and json.loads(layout.read_text())!=identity_rows:raise RuntimeError("Regenerated classroom layout changed; resume cannot mix different banks")
    atomic(layout,identity_rows)
    del tr,d,got;gc.collect()
    update(captured=True,detail=f"All full-state captures verified; {unique} unique source trajectories")
    proxy=ReverseEnv(evaluate.env)
    trainer=make_trainer(proxy,seed=71602,lr=1e-4,rollout=ROLLOUT,epochs=4,minibatches=4,exploration_floor=.10)
    initial=trainer["make_initial_state"]({})
    initial=initial._replace(params={**initial.params,"pi":jax.device_put(params["pi"]),"log_std":jnp.full((6,),np.log(.10),dtype=jnp.float32)})
    mean=jnp.asarray(norm["mean"]);std=jnp.asarray(norm["std"])
    trained={}
    for name,schedule in (("reverse",banks),("fresh",[banks[-1]]*len(STAGES))):
        state=initial;folder=root/"runs"/name;folder.mkdir(parents=True,exist_ok=True)
        identity=dict(source_commit=commit,student=name,parent_actor=PARENT_ACTOR,discovery_sha256=sha(library/"receipt.json"),capture_layout_sha256=sha(root/"capture-layout.json"),worlds=WORLDS,updates_per_stage=UPDATES,stages=list(STAGES))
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
                    row=dict(step=steps,stage=stage,update=u+1,reward_mean=float(a["rollout_reward_mean"]),fall_rate=float(np.asarray(metrics["episode_fell"]).mean()),vx_mean=float(np.asarray(metrics["reverse_forward_m"]).mean()/.02),cmd_vx_mean=float(cmd[:,0].mean()),train_steps_per_sec=WORLDS*ROLLOUT/elapsed,steps_per_sec=steps/max(.001,time.monotonic()-start),elapsed_s=time.monotonic()-start,kl=float(a["approx_kl_final"]),max_external_force_n=force)
                    rows.append(row);csv_out(folder/"metrics.csv.tmp",rows);os.replace(folder/"metrics.csv.tmp",folder/"metrics.csv")
                    print("STUDIO TRAIN",name,steps,stage,flush=True)
                update()
                del metrics,aux
                if (u+1)%CHECK_EVERY:continue
                # Paired development checks never change the training state or curriculum.
                update(phase="Development examination",detail=f"Fresh autonomous check: {stage} {u+1}/{UPDATES}")
                dev=root/"transfer-development"/name/f"{stage}-{u+1:04d}"
                preserve_partial(dev);dev.mkdir(parents=True)
                dz=np.zeros_like(knots);seed=71631+stage_no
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
        if not (root/"evidence"/name/"endpoint.json").exists() and not (root/"education"/name/"library.json").exists():
            tmp=weight_file.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez_compressed(f,**{f"{i}_{k}":np.asarray(v) for i,l in enumerate(trained[name]["pi"]) for k,v in l.items()},mean=np.asarray(mean),std=np.asarray(std))
            os.replace(tmp,weight_file)
    # Held-out fresh physical births; same cells, keys, zero residual, standard clearance.
    update(phase="Fresh examination",actor=None,stage=None,detail="Compare parent, fresh-only and reverse specialists")
    del initial,state,trainer,proxy,banks,evaluate,fresh,bank,schedule; jax.clear_caches();gc.collect()
    cells=[(hh,v) for hh in HEIGHTS for v in SPEEDS]
    hh=np.repeat([h/1000 for h,v in cells],4).astype(np.float32)
    vv=np.repeat([v for h,v in cells],4).astype(np.float32)
    commands=np.stack((vv,np.zeros_like(vv),np.zeros_like(vv)),axis=1)
    evaluate=evaluator(params,norm,actor,hh,commands)
    zero=np.zeros((WORLDS,KNOTS,6),np.float32);groups=np.tile(np.arange(4),len(cells))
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
        rows=[];clips=[]
        update(actor=name if name in STUDENTS else None,detail="Fresh exam: "+name)
        for seed in SEEDS:
            d=evaluate(zero,groups,lifts,seed,trace=True,actor_params=weights);tr=d.pop("mechanical_trace");selected=[]
            for g,(height,v) in enumerate(cells):
                ix=list(range(g*4,(g+1)*4));success=[];failure=[]
                for i in ix:
                    safe=trace_safe(tr,i);near=bool(safe and d["survived"][i] and d["lab_near_traversal"][i])
                    rows.append(dict(seed=seed,world=i,height_mm=height,vx_mps=v,trace_safe=int(safe),**outcome(d,i)))
                    if near:success.append(i)
                    elif tr["valid"][:,i].any():failure.append(i)
                good=sorted(success,key=lambda i:(bool(d["traversed_5frame"][i]),float(d["best_forward_progress_m"][i])),reverse=True)
                for i in good[:1]+sorted(failure,key=lambda i:float(d["best_forward_progress_m"][i]),reverse=True)[:1]:
                    selected.append(i);clips.append(dict(seed=seed,world=i,height_mm=height,vx_mps=v,slot=0,held_out=True,success=i in success,kind="autonomous specialist exam"))
            if selected:np.savez_compressed(replay/f"trajectories-{seed}.npz",world=np.asarray(selected),knots=zero[selected],**{k:np.asarray(v)[:,selected] for k,v in tr.items() if k not in ("actor_obs","pre_qpos","pre_qvel","post_qvel")})
            del tr,d
        csv_out(folder/"worlds.csv",rows);atomic(replay/"trajectories.json",clips)
        atomic(folder/"endpoint.json",dict(actor=name,source_commit=commit,parent_actor=PARENT_ACTOR,worlds=len(rows),seeds=list(SEEDS),zero_external_force=True,zero_residual=True,retained_rows=0,
            files={str(p.relative_to(root)):sha(p) for p in [folder/"worlds.csv",*replay.iterdir(),*([root/"runs"/name/"specialist-weights.npz"] if name in STUDENTS else [])]}))
    # Qualification is based only on independent full approaches, never captured starts.
    counts={}
    for name in ("parent","fresh","reverse"):
        with (root/"evidence"/name/"worlds.csv").open(newline="") as f: rr=list(csv.DictReader(f))
        counts[name]=(sum(all(int(r[k]) for k in ("trace_safe","survived","traversed_5frame")) for r in rr),len(rr))
    gate=teacher_gate(counts["parent"],counts["fresh"],counts["reverse"])
    atomic(root/"qualification.json",dict(counts=counts,**gate,automatic_promotion=False))
    # Separate seed set for faculty: do not put final examination trajectories in the textbook.
    update(phase="Fresh examination",actor=None,stage=None,detail="Harvest new autonomous teaching material on separate seeds")
    from scripts.movement_lab_search import save_library
    for name,weights in trained.items():
        folder=root/"education"/name;seal=folder/"library.json"
        if seal.is_file():
            q=json.loads(seal.read_text())
            if q["actor"]!=name or q["source_commit"]!=commit or q["weight_sha256"]!=sha(root/"runs"/name/"specialist-weights.npz") or q["sha256"]!=sha(folder/"demo.npz"):raise RuntimeError("Faculty receipt changed")
            continue
        preserve_partial(folder);folder.mkdir(parents=True)
        pairs=[];records=[]
        for seed in FACULTY_SEEDS:
            q=evaluate(zero,groups,lifts,seed,trace=True,actor_params=weights);tr=q.pop("mechanical_trace")
            for g,(height,v) in enumerate(cells):
                candidates=[i for i in range(g*4,(g+1)*4) if q["survived"][i] and q["traversed_5frame"][i] and trace_safe(tr,i)]
                if not candidates:continue
                i=max(candidates,key=lambda i:float(q["best_forward_progress_m"][i]))
                try:take=targeted_indices(tr["target_contact"][:,i])
                except ValueError:continue
                pairs.append((tr["actor_obs"][take,i].astype(np.float32),tr["actor_action"][take,i].astype(np.float32)))
                records.append(dict(seed=seed,world=i,height_mm=height,vx_mps=v,frames=take.tolist(),safe_full=True))
            del q,tr
        count=save_library(folder/"demo.npz",pairs)
        atomic(folder/"trajectories.json",records)
        atomic(seal,dict(actor=name,source_commit=commit,weight_sha256=sha(root/"runs"/name/"specialist-weights.npz"),parent_actor=PARENT_ACTOR,seeds=list(FACULTY_SEEDS),rows=count,trajectories=len(records),zero_residual=True,zero_external_force=True,strict_full_traversal=True,sha256=sha(folder/"demo.npz"),qualified_candidate=bool(name=="reverse" and gate["qualified"] and count>0),automatic_promotion=False))
    update(exam_complete=True,actor=None,phase="Packaging results",detail="Numerical evidence; separate autonomous faculty retained locally")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--parent-root",type=Path,required=True);a=p.parse_args()
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only";os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
    root=root_checked(a.root);parent=locate(a.parent_root.resolve());commit=source();verify_model()
    if root==parent or root in parent.parents or parent in root.parents:raise RuntimeError("Separate study required")
    root.mkdir(parents=True,exist_ok=True)
    with locked(root):
        if (root/RESULT).exists():print("UPLOAD READY:",root/RESULT,flush=True);return
        spec=dict(source_commit=commit,parent=str(parent),parent_actor=PARENT_ACTOR,students=list(STUDENTS),stages=list(STAGES),worlds=WORLDS,updates_per_stage=UPDATES,world_steps_per_student=TARGET,held_out_seeds=list(SEEDS),faculty_seeds=list(FACULTY_SEEDS),discovery_heights=list(DISCOVERY_HEIGHTS),parent_registration=PARENT_REGISTRATION,parent_receipt=PARENT_RECEIPT,early_fresh_share=.25)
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
                if f.is_file() and f not in (tmp,root/"campaign.lock") and f.suffix not in (".pkl",".emupolicy") and not any(".interrupted-" in p for p in f.relative_to(root).parts):archive.add(f)
            archive.finish()
        os.replace(tmp,root/RESULT);print("UPLOAD READY:",root/RESULT,flush=True)
if __name__=="__main__":main()
