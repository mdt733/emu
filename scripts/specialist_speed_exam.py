"""Extra independent frozen speed/height exam, no residual or supplied states."""
import argparse
from pathlib import Path
import numpy as np
from scripts.specialist_lab_contract import SPEED_EXAM_SEEDS,MODEL,sha
from scripts.movement_lab_search import evaluator,layout,outcome,write_json,csv_out,trace_safe
from emu.movement_search import GROUPS,KNOTS

def run(policy,digest,out,seeds=SPEED_EXAM_SEEDS):
    from emu.ppo import configure_jax,require_backend
    configure_jax("cuda");require_backend(False)
    from emu.policy_export import load_exported_actor_for_exam
    params,norm,actor=load_exported_actor_for_exam(policy)
    if actor["artifact_sha256"]!=digest or actor["robot_model_sha256"]!=MODEL:raise RuntimeError("Wrong frozen actor")
    out.mkdir(parents=True,exist_ok=False)
    heights,cmd,_=layout(7,128)
    evaluate=evaluator(params,norm,actor,heights,cmd)
    rows=[];clips=[];replay=out/"replays";replay.mkdir()
    for seed in seeds:
        d=evaluate(np.zeros((128,KNOTS,6),np.float32),np.arange(128,dtype=np.int32),np.full(128,.012,np.float32),seed,trace=True)
        tr=d.pop("mechanical_trace");selected=[]
        for g,(h,v) in enumerate(GROUPS):
            cell=list(range(g*7,g*7+7))
            successes=[i for i in cell if d["survived"][i] and d["lab_near_traversal"][i] and trace_safe(tr,i)]
            fails=[i for i in cell if i not in successes and np.asarray(tr["valid"][:,i]).any()]
            for i in successes[:1]+sorted(fails,key=lambda i:float(d["best_forward_progress_m"][i]),reverse=True)[:1]:
                selected.append(i);clips.append(dict(seed=seed,world=i,height_mm=h,vx_mps=v,slot=0,held_out=True,success=i in successes,kind="autonomous exam"))
        np.savez_compressed(replay/f"trajectories-{seed}.npz",world=np.asarray(selected),knots=np.zeros((len(selected),KNOTS,6),np.float32),**{k:np.asarray(v)[:,selected] for k,v in tr.items()})
        for i in range(126):
            h,v=GROUPS[i//7]
            rows.append(dict(seed=seed,world=i,height_mm=h,vx_mps=v,trace_safe=int(trace_safe(tr,i)),**outcome(d,i)))
    csv_out(out/"worlds.csv",rows)
    write_json(replay/"trajectories.json",clips)
    write_json(out/"receipt.json",dict(actor_sha256=digest,actor_source=actor["source"],model_sha256=MODEL,
        seeds=list(seeds),worlds_per_seed=126,fixture="real prisms, .012m clearance, zero residual and external aid",
        files={str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file()}))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor",type=Path,required=True);p.add_argument("--expected-hash",required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--exam-seed",type=int,action="append");a=p.parse_args()
    seeds=tuple(a.exam_seed or SPEED_EXAM_SEEDS)
    if len(seeds)!=2 or len(set(seeds))!=2:raise ValueError("Two distinct exam seeds required")
    run(a.actor,a.expected_hash,a.output,seeds)
if __name__=="__main__":main()
