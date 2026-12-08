"""Fresh bounded movement search and paired autonomous high-speed exams."""
import argparse,gc
from pathlib import Path
import numpy as np
from emu.momentum_school import MODEL,sha,SPEED_SEEDS
from emu.movement_search import KNOTS,BOUND,score,refine
from scripts.movement_lab_search import evaluator,outcome,trace_safe,csv_out,write_json,save_library
from scripts.climbing_momentum import approach_metrics

def load(path,digest):
    from emu.ppo import configure_jax,require_backend
    configure_jax("cuda");require_backend(False)
    from emu.policy_export import load_exported_actor_for_exam
    params,norm,actor=load_exported_actor_for_exam(path)
    if actor["artifact_sha256"]!=digest or actor["robot_model_sha256"]!=MODEL:raise RuntimeError("Wrong actor")
    return params,norm,actor

def packet(cells,reps):
    h=np.repeat([h/1000 for h,v in cells],reps).astype(np.float32)
    v=np.repeat([v for h,v in cells],reps).astype(np.float32)
    return h,np.stack((v,np.zeros_like(v),np.zeros_like(v)),axis=1)

def seal(out,actor,**extra):
    write_json(out/"receipt.json",dict(actor_sha256=actor["artifact_sha256"],actor_source=actor["source"],model_sha256=MODEL,
        files={str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file()},**extra))

def discover(params,norm,actor,out,heights=(48,60,80,100),targeted=False):
    import jax
    cells=[(h,v) for h in heights for v in (.30,.40,.50,.65)]
    reps=32;rounds=8;n=len(cells)*reps
    h,cmd=packet(cells,reps);groups=np.repeat(np.arange(len(cells)),reps)
    evaluate=evaluator(params,norm,actor,h,cmd)
    rng=np.random.default_rng(70801);mean=np.zeros((len(cells),KNOTS,6),np.float32);std=np.full_like(mean,.24)
    elite=None;rows=[]
    for r in range(rounds):
        a=np.clip(mean[:,None]+std[:,None]*rng.standard_normal((len(cells),reps,KNOTS,6)),-BOUND,BOUND).astype(np.float32)
        a[:,:,0]=0;a[:,:,-1]=0;a[:,0]=0
        if elite is not None:a[:,1:5]=elite
        flat=a.reshape(n,KNOTS,6)
        d=evaluate(flat,groups,np.full(n,.012,np.float32),70801)
        rank=score(d,flat).reshape(len(cells),reps);mean,std,elite=refine(a,rank)
        for i in range(n):
            hh,v=cells[i//reps];rows.append(dict(round=r,height_mm=hh,vx_mps=v,candidate=i%reps,score=float(rank.ravel()[i]),**outcome(d,i)))
        print("MOMENTUM DISCOVERY",r+1,"/",rounds,flush=True)
    csv_out(out/"search_worlds.csv",rows);del evaluate,d;jax.clear_caches();gc.collect()
    reps=5;n=len(cells)*reps;h,cmd=packet(cells,reps);groups=np.repeat(np.arange(len(cells)),reps)
    knots=np.zeros((n,KNOTS,6),np.float32)
    for i in range(len(cells)):knots[i*reps+1:(i+1)*reps]=elite[i]
    evaluate=evaluator(params,norm,actor,h,cmd)
    pairs=[];validations=[];clips=[]
    for seed in (70811,70812,70813):
        d=evaluate(knots,groups,np.full(n,.012,np.float32),seed,trace=True);tr=d.pop("mechanical_trace");selected=[]
        for g,(hh,v) in enumerate(cells):
            choices=[]
            for i in range(g*reps,(g+1)*reps):
                ok=bool(d["survived"][i] and d["lab_near_traversal"][i] and trace_safe(tr,i))
                validations.append(dict(seed=seed,height_mm=hh,vx_mps=v,slot=i%reps,accepted=int(ok),**outcome(d,i)))
                if ok and i%reps:choices.append(i)
            if choices:
                i=max(choices,key=lambda j:(bool(d["traversed_5frame"][j]),float(d["best_forward_progress_m"][j])))
                if targeted:
                    from emu.movement_memory import targeted_indices
                    try:idx=targeted_indices(tr["target_contact"][:,i])
                    except ValueError:continue
                else:idx=np.arange(tr["actor_obs"].shape[0])
                selected.append(i);pairs.append((tr["actor_obs"][idx,i].astype(np.float32),tr["actor_action"][idx,i].astype(np.float32)))
                clips.append(dict(seed=seed,world=i,height_mm=hh,vx_mps=v,slot=i%reps,held_out=True,success=True,kind="bounded residual discovery"))
        if selected:np.savez_compressed(out/f"trajectories-{seed}.npz",world=np.asarray(selected),knots=knots[selected],**{k:np.asarray(v)[:,selected] for k,v in tr.items() if k not in ("actor_obs","pre_qpos","pre_qvel","post_qvel")})
        del d,tr
    csv_out(out/"validation_worlds.csv",validations);write_json(out/"trajectories.json",clips)
    # Keep at most 5,371 new rows, preserving all accepted trajectories in the raw manifest.
    if pairs:
        o=np.concatenate([x[0] for x in pairs]);a=np.concatenate([x[1] for x in pairs]);i=np.linspace(0,len(o)-1,min(5371,len(o)),dtype=int)
        pairs=[(o[i],a[i])]
    count=save_library(out/"demo.npz",pairs)
    seal(out,actor,rows=count,search_attempts=rounds*len(cells)*32,validation_seeds=[70811,70812,70813],zero_external_force=True,residual_bound=BOUND)

def exam(params,norm,actor,out,seeds=SPEED_SEEDS):
    import jax
    speeds=(.10,.16,.25,.30,.35,.40,.45,.50,.65)
    cells=[(h,v) for v in speeds for h in (0,32,40,48,60,80,100)]
    rows=[];replay=out/"replays";replay.mkdir()
    for b in range(0,len(cells),14):
        chunk=cells[b:b+14];h,cmd=packet(chunk,7);n=len(h)
        evaluate=evaluator(params,norm,actor,h,cmd);groups=np.tile(np.arange(7),len(chunk))
        folder=replay/f"batch-{b//14}";folder.mkdir();clips=[]
        for seed in seeds:
            d=evaluate(np.zeros((n,KNOTS,6),np.float32),groups,np.full(n,.012,np.float32),seed,trace=True);tr=d.pop("mechanical_trace");selected=[]
            for g,(hh,v) in enumerate(chunk):
                ix=list(range(g*7,(g+1)*7));good=[i for i in ix if d["survived"][i] and (hh==0 or d["lab_near_traversal"][i]) and trace_safe(tr,i)]
                bad=[i for i in ix if i not in good and tr["valid"][:,i].any()]
                for i in good[:1]+sorted(bad,key=lambda i:float(d["best_forward_progress_m"][i]),reverse=True)[:1]:
                    selected.append(i);clips.append(dict(seed=seed,world=i,height_mm=hh,vx_mps=v,slot=0,held_out=True,success=i in good,kind="autonomous exam"))
                for i in ix:rows.append(dict(seed=seed,world=i,batch=b//14,height_mm=hh,vx_mps=v,trace_safe=int(trace_safe(tr,i)),**outcome(d,i),**approach_metrics(tr,i)))
            np.savez_compressed(folder/f"trajectories-{seed}.npz",world=np.asarray(selected),knots=np.zeros((len(selected),KNOTS,6),np.float32),**{k:np.asarray(v)[:,selected] for k,v in tr.items() if k not in ("actor_obs","pre_qpos","pre_qvel","post_qvel")})
            del d,tr
        write_json(folder/"trajectories.json",clips)
        del evaluate;jax.clear_caches();gc.collect()
    if len(rows)!=882:raise RuntimeError("Incomplete speed exam")
    csv_out(out/"worlds.csv",rows);seal(out,actor,seeds=list(seeds),worlds=len(rows),zero_residual=True,zero_external_force=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor",type=Path,required=True);p.add_argument("--hash",required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--discover",action="store_true")
    p.add_argument("--exam-seeds",type=int,nargs=2,default=None)
    p.add_argument("--discovery-heights",type=int,nargs=4,default=(48,60,80,100))
    p.add_argument("--targeted",action="store_true")
    a=p.parse_args()
    if a.exam_seeds is not None and (a.discover or len(set(a.exam_seeds))!=2 or any(not 0<=s<2**31 for s in a.exam_seeds)):p.error("Two distinct valid speed exam seeds required")
    params,norm,actor=load(a.actor,a.hash);a.output.mkdir(parents=True,exist_ok=False)
    if a.discover:
        if len(set(a.discovery_heights))!=4 or any(not 4<=h<=100 for h in a.discovery_heights):p.error("Four distinct discovery heights 4..100mm required")
        discover(params,norm,actor,a.output,tuple(a.discovery_heights),a.targeted)
    else:exam(params,norm,actor,a.output,tuple(a.exam_seeds) if a.exam_seeds is not None else SPEED_SEEDS)
if __name__=="__main__":main()
