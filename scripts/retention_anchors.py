"""Capture balanced, physically successful old-skill states from a frozen parent."""
import argparse,json,os
from pathlib import Path
import numpy as np
from emu.skill_retention import FAMILIES,ANCHOR_ROWS,MODEL,sha
from scripts.movement_lab_search import evaluator,trace_safe,sample_rows,csv_out,write_json
from scripts.momentum_school_exam import load

# Family, scenario, lip, grade, vx, vy, yaw, initial longitudinal kick.
SCENARIOS=[
 ("control","stand",0,0,0,0,0,0),("control","slow",0,0,.10,0,0,0),
 ("command","walk",0,0,.25,0,0,0),("command","fast",0,0,.45,0,0,0),
 ("command","lateral-left",0,0,.10,.08,0,0),("command","lateral-right",0,0,.10,-.08,0,0),
 ("command","yaw-left",0,0,.10,0,.35,0),("command","yaw-right",0,0,.10,0,-.35,0),
 ("slope","up6",0,6,.25,0,0,0),("slope","up10",0,10,.25,0,0,0),
 ("slope","down6",0,-6,.25,0,0,0),("slope","down10",0,-10,.25,0,0,0),
 ("recovery","kick-back",0,0,.16,0,0,-.25),("recovery","kick-forward",0,0,.16,0,0,.25),
 ("recovery","kick-back-light",0,0,.16,0,0,-.12),("recovery","kick-forward-light",0,0,.16,0,0,.12),
 ("uphill","up20",.020,0,.25,0,0,0),("uphill","up28",.028,0,.25,0,0,0),
 ("uphill","up48",.048,0,.25,0,0,0),("uphill","up60",.060,0,.25,0,0,0),
 ("downhill","down20",-.020,0,.25,0,0,0),("downhill","down32",-.032,0,.25,0,0,0),
 ("downhill","down48",-.048,0,.25,0,0,0),("downhill","down60",-.060,0,.25,0,0,0)]
SEEDS=(71001,71002,71003)

def means(params,norm,obs):
    import jax,jax.numpy as jnp
    from emu.ppo import normalize_obs,build_obs_norm_mask
    x=normalize_obs(jnp.asarray(obs),jnp.asarray(norm["mean"]),jnp.asarray(norm["std"]),jnp.asarray(build_obs_norm_mask()))
    layers=params["pi"]
    for l in layers[:-1]:x=jnp.tanh(x@l["w"]+l["b"])
    return np.asarray(jax.device_get(x@layers[-1]["w"]+layers[-1]["b"]),np.float32)

def collect(actor_path,digest,out,commit,partial=False):
    import jax,gc
    params,norm,actor=load(actor_path,digest)
    out.mkdir(parents=True,exist_ok=False)
    library={f:{} for f in FAMILIES};rows=[]
    for b in range(0,len(SCENARIOS),8):
        cells=SCENARIOS[b:b+8];reps=12;n=len(cells)*reps
        h,g,k=(np.repeat([x[i] for x in cells],reps).astype(np.float32) for i in (2,3,7))
        cmd=np.repeat(np.asarray([x[4:7] for x in cells],np.float32),reps,axis=0)
        run=evaluator(params,norm,actor,h,cmd,g,k)
        for seed in SEEDS:
            d=run(np.zeros((n,9,6),np.float32),np.tile(np.arange(reps),len(cells)),np.full(n,.012,np.float32),seed,trace=True)
            tr=d.pop("mechanical_trace")
            for j,(family,scenario,lip,grade,vx,vy,yaw,kick) in enumerate(cells):
                choices=[]
                for i in range(j*reps,(j+1)*reps):
                    safe=bool(d["survived"][i] and trace_safe(tr,i))
                    good=bool(safe and d["speed_mae_mps"][i]<=.15 and d["lateral_mae_mps"][i]<=.12 and d["yaw_mae_rad_s"][i]<=.6 and d["bad_contact_fraction"][i]<.05)
                    if lip>0:good=good and bool(d["lab_near_traversal"][i])
                    if lip<0:good=good and bool(d["best_forward_progress_m"][i]>=.8)
                    if family=="control" and vx==0:good=good and bool(d["mean_horizontal_speed_mps"][i]<=.10)
                    if good:choices.append(i)
                    rows.append(dict(family=family,scenario=scenario,seed=seed,world=i,eligible=int(good),survived=int(d["survived"][i]),trace_safe=int(safe),speed_mae=float(d["speed_mae_mps"][i]),lateral_mae=float(d["lateral_mae_mps"][i]),yaw_mae=float(d["yaw_mae_rad_s"][i]),progress=float(d["best_forward_progress_m"][i]),near=int(d["lab_near_traversal"][i])))
                for i in sorted(choices,key=lambda i:float(d["speed_mae_mps"][i]))[:3]:
                    o,a=sample_rows(tr,i,128)
                    target=means(params,norm,o)
                    if not np.isfinite(target).all() or not np.allclose(np.clip(target,-1,1),a,rtol=1e-4,atol=2e-4):raise RuntimeError("Frozen parent action reconstruction differs")
                    library[family].setdefault(scenario,[]).append((o,target))
            del d,tr
        del run;jax.clear_caches();gc.collect()
    csv_out(out/"anchor_worlds.csv",rows)
    obs=[];acts=[];coverage={};active=[]
    for family in FAMILIES:
        groups=library[family]
        if partial:
            # A scenario must pass at least half of its independent trials on two seeds.
            groups={k:v for k,v in groups.items() if sum(sum(r['eligible'] for r in rows if r['scenario']==k and r['seed']==seed)>=6 for seed in SEEDS)>=2}
        if not groups:
            if not partial:raise RuntimeError("No eligible parent anchor for "+family+"; inspect anchor_worlds.csv")
            obs.append(np.zeros((ANCHOR_ROWS,360),np.float32));acts.append(np.zeros((ANCHOR_ROWS,6),np.float32));coverage[family]={};active.append(0);continue
        active.append(1)
        bank=[tuple(np.concatenate([r[i] for r in values]) for i in range(2)) for values in groups.values()]
        # Equal family size and round-robin exposure over successful scenarios.
        oo=[];aa=[]
        for j,group in enumerate(bank):
            n=len(range(j,ANCHOR_ROWS,len(bank)))
            ix=np.linspace(0,len(group[0])-1,n,dtype=int)
            oo.append(group[0][ix]);aa.append(group[1][ix])
        obs.append(np.concatenate(oo));acts.append(np.concatenate(aa))
        coverage[family]={k:len(v) for k,v in groups.items()}
    np.savez_compressed(out/"anchor.npz",obs=np.stack(obs),mean=np.stack(acts),active=np.asarray(active,np.float32))
    write_json(out/"library.json",dict(source_commit=commit,actor_sha256=digest,model_sha256=MODEL,families=list(FAMILIES),rows_per_family=ANCHOR_ROWS,coverage=coverage,active=active,sha256=sha(out/"anchor.npz"),worlds_sha256=sha(out/"anchor_worlds.csv"),seeds=list(SEEDS),zero_residual=True,zero_external_force=True))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--actor",type=Path,required=True);p.add_argument("--hash",required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--source",required=True);p.add_argument("--allow-partial",action="store_true");a=p.parse_args()
    collect(a.actor,a.hash,a.output,a.source,a.allow_partial)
if __name__=="__main__":main()
