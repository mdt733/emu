"""Frozen actor momentum screen: paired births, no PPO, no assistance.

Run from the repository root on the existing CUDA environment:
  python -m scripts.climbing_momentum --output ~/emu-data/studies/climbing-momentum-v1
No source actor/checkpoint is modified. A separate run with --lift-mm 60
is a diagnostic command intervention, not autonomous qualification.
"""
import argparse
import gc
import itertools
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np

from scripts.momentum_progress import ACTORS, BATCHES, RESULT, SPEEDS, HEIGHTS, SEEDS, REPS, write_status

SCHOOL_SOURCE = "3784ae75694df77c425266cd0440e2c635ab5190"
SPECIALIST_SOURCE = "2fe05ec778322ee0af84f8d06cb4a84c848198c4"
SCHOOL_PINS = {
    180092928: "ad39f6ab5b2351eadc43fa215304c6782cb28ab14a5481c90b01d894e1935c9a",
    260046848: "c25270042d83055288832f6431d3ffca8c116c9db6109fa5883abab490d2eb93",
}
CELLS_PER_BATCH = 14

def plan():
    cells = tuple(itertools.product(SPEEDS, HEIGHTS))
    return [cells[i:i+CELLS_PER_BATCH] for i in range(0, len(cells), CELLS_PER_BATCH)]

def packet(cells):
    heights = np.repeat([h / 1000 for v,h in cells], REPS).astype(np.float32)
    speeds = np.repeat([v for v,h in cells], REPS).astype(np.float32)
    commands = np.stack((speeds, np.zeros_like(speeds), np.zeros_like(speeds)), axis=1)
    # Same seven random births in every cell and actor, separate seeds.
    groups = np.tile(np.arange(REPS, dtype=np.int32), len(cells))
    return heights, commands, groups

def sources(studies):
    school = studies / "consolidated-school-v2-3784ae75694d"
    old = studies / "specialist-lab-v2-2fe05ec77832"
    items = []
    for step,pin in SCHOOL_PINS.items():
        items.append((f"school-{round(step/1e6)}M", school/"evidence"/f"school-s9701-at-{step}",
                      "school-s9701", SCHOOL_SOURCE, step, pin))
    for seed in (9501,9502):
        name = f"B-s{seed}"
        items.append((name, old/"evidence"/name, name, SPECIALIST_SOURCE,346554368,None))
    return items

def authenticate(item):
    from scripts.specialist_lab_contract import MODEL, sha
    label, folder, name, source, step, pin = item
    path = folder/"actor.emupolicy"
    rec = json.loads((folder/"training.json").read_text())
    digest = sha(path)
    identity = rec["actor_source"]
    if (rec["artifact_sha256"] != digest or rec["source_commit"] != source or rec["step"] != step
        or identity.get("run_name") != name or identity.get("git_commit") != source
        or identity.get("step") != step or identity.get("robot_model_sha256") != MODEL
        or (pin is not None and digest != pin)):
        raise RuntimeError(f"Actor provenance failed: {label}")
    return path, digest, identity

def approach_metrics(tr, i):
    valid = np.asarray(tr["valid"][:,i],bool)
    contact = np.flatnonzero(np.any(tr["target_contact"][:,i],axis=1) & valid)
    # Measure only live pre-contact frames on the approach side of the seam.
    before = np.arange(len(valid)) < (contact[0] if len(contact) else len(valid))
    before &= valid & (tr["root_xyz"][:,i,0] < 1.)
    vx = np.asarray(tr["root_vx"][:,i])[before]
    # No fake zero-speed observation if there were no eligible frames.
    return dict(approach_frames=len(vx),
                approach_peak_vx=float(vx.max()) if len(vx) else "",
                approach_tail_vx=float(vx[-10:].mean()) if len(vx) else "",
                first_contact_frame=int(contact[0]) if len(contact) else -1)

def run(studies, out, lift):
    # Match the original school runtime before importing any EMU modules.
    # Pure matrix/metric helpers must not alter the test process environment.
    if os.environ.get("EMU_PHYSICAL_PROFILE","h40-spring-only") != "h40-spring-only":
        raise RuntimeError("Momentum diagnostic requires h40-spring-only")
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    os.environ["EMU_UNIFIED_CONTINUOUS"]="cold-growth-approved"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false")
    from emu.movement_search import KNOTS
    from scripts.movement_lab_search import evaluator, outcome, trace_safe, csv_out, write_json
    from scripts.specialist_lab_contract import MODEL, sha
    from scripts.ks150_abc_school import source, verify_model
    commit=source(); verify_model()
    from emu.ppo import configure_jax, require_backend
    configure_jax("cuda"); require_backend(False)
    from emu.policy_export import load_exported_actor_for_exam
    import jax

    items = sources(studies)
    if tuple(item[0] for item in items) != ACTORS or len(plan()) != BATCHES:
        raise RuntimeError("Diagnostic matrix differs from Studio contract")
    authenticated = [(item[0], *authenticate(item)) for item in items]
    out.mkdir(parents=True,exist_ok=False)
    manifest = dict(source_commit=commit, model_sha256=MODEL, seeds=list(SEEDS), speeds=list(SPEEDS),
        heights_mm=list(HEIGHTS), reps=REPS, lift_m=lift, zero_residual=True,
        zero_external_assistance=True, school_source=SCHOOL_SOURCE,
        specialist_source=SPECIALIST_SOURCE,
        historical_pins="verified against local sealed training receipts",
        flat_clip_success="survival only; consult speed error and progress for flat locomotion",
        actors=[dict(name=name,artifact_sha256=digest,source=identity)
                for name,path,digest,identity in authenticated])
    write_json(out/"plan.json",manifest)
    rows = []
    status = dict(source_commit=commit, current=None, started=None, finished={})
    write_status(out,status)
    for name,path,digest,identity in authenticated:
        params,norm,actor = load_exported_actor_for_exam(path)
        if (actor["artifact_sha256"] != digest or actor["source"] != identity
            or actor["robot_model_sha256"] != MODEL or not actor["array_only"]):
            raise RuntimeError(f"Loaded actor differs: {name}")
        dest = out/name; dest.mkdir()
        actor_rows=[]; clips=[]
        for batch,cells in enumerate(plan()):
            case=f"{name}-batch-{batch+1}"
            started=time.time()
            status.update(current=case,started=started)
            write_status(out,status)
            heights,commands,groups=packet(cells)
            n=len(heights)
            evaluate=evaluator(params,norm,actor,heights,commands)
            for seed in SEEDS:
                d=evaluate(np.zeros((n,KNOTS,6),np.float32),groups,
                           np.full(n,lift,np.float32),seed,trace=True)
                tr=d.pop("mechanical_trace")
                selected=[]
                for c,(v,h) in enumerate(cells):
                    ix=list(range(c*REPS,(c+1)*REPS))
                    good=[i for i in ix if d["survived"][i] and
                          (h==0 or d["lab_near_traversal"][i]) and trace_safe(tr,i)]
                    bad=[i for i in ix if i not in good and np.any(tr["valid"][:,i])]
                    for i in good[:1]+sorted(bad,key=lambda i:float(d["best_forward_progress_m"][i]),reverse=True)[:1]:
                        selected.append(i)
                        clips.append(dict(batch=batch,seed=seed,world=i,height_mm=h,
                                          vx_mps=v,success=i in good,held_out=True,slot=0,kind="autonomous momentum diagnostic"))
                    for i in ix:
                        valid=np.asarray(tr["valid"][:,i],bool)
                        wrench=np.asarray(tr["actual_wrench"][:,i])[valid]
                        torque=np.asarray(tr["torque_nm"][:,i])[valid]
                        limits=np.asarray(tr["torque_limit_nm"][:,i])[valid]
                        if (not np.isfinite(wrench).all() or np.any(np.abs(wrench)>1e-6)
                            or not np.isfinite(torque).all() or not np.isfinite(limits).all() or np.any(np.abs(torque)>limits+1e-4)):
                            raise RuntimeError("Live frame physical audit failed")
                        actor_rows.append(dict(actor=name,batch=batch,seed=seed,rep=int(groups[i]),
                            world=i,height_mm=h,vx_mps=v,lift_m=lift,
                            trace_safe=int(trace_safe(tr,i)),**outcome(d,i),**approach_metrics(tr,i)))
                # Mechanical diagnostics only, not a new imitation library.
                # Omit duplicated observation history and full simulator states.
                omit={"actor_obs","pre_qpos","pre_qvel","post_qvel"}
                np.savez_compressed(dest/f"traces-{batch}-{seed}.npz",world=np.asarray(selected,dtype=np.int32),
                    **{k:np.asarray(a)[:,selected] for k,a in tr.items() if k not in omit})
                del d,tr
            csv_out(dest/"worlds.csv.tmp",actor_rows)
            os.replace(dest/"worlds.csv.tmp",dest/"worlds.csv")
            write_json(dest/"trajectories.json.tmp",clips)
            os.replace(dest/"trajectories.json.tmp",dest/"trajectories.json")
            del evaluate
            jax.clear_caches();gc.collect()
            status["finished"][case]=dict(kind="exam",seconds=max(.001,time.time()-started))
            status.update(current=None,started=None)
            write_status(out,status)
            print(f"{name}: batch {batch+1}/{len(plan())}, {len(actor_rows)} worlds",flush=True)
        rows.extend(actor_rows)
    expected=len(items)*len(HEIGHTS)*len(SPEEDS)*REPS*len(SEEDS)
    if len(rows)!=expected: raise RuntimeError("Incomplete momentum screen")
    csv_out(out/"worlds.csv",rows)
    write_json(out/"receipt.json",dict(**manifest,worlds=len(rows),
        files={str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file()}))
    archive(out)
    print(f"Results ready: {out/RESULT}",flush=True)

def archive(out):
    if not (out/"receipt.json").is_file():
        raise RuntimeError("Cannot package an unfinished diagnostic")
    final=out/RESULT
    temp=out/(RESULT+".partial")
    if final.exists() or temp.exists():
        raise RuntimeError("Diagnostic archive already exists")
    files=sorted(p for p in out.rglob("*") if p.is_file())
    with zipfile.ZipFile(temp,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for path in files:
            z.write(path,path.relative_to(out))
    os.replace(temp,final)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies",type=Path,default=Path.home()/"emu-data/studies")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--lift-mm",type=int,choices=(12,36,60,80),default=12)
    p.add_argument("--parent-root",type=Path,help="Studio's pinned consolidated study")
    a=p.parse_args()
    studies=a.studies
    if a.parent_root is not None:
        parent=a.parent_root.resolve()
        if parent.name!="consolidated-school-v2-3784ae75694d" or not parent.is_dir():
            raise RuntimeError("Wrong consolidated study directory")
        studies=parent.parent
    ui=os.environ.get("EMU_STUDIO_UI_REV")
    if ui is not None and ui!="studio-dashboard-v2":
        raise RuntimeError("Studio dashboard is older than this diagnostic. Restart idle Studio from the latest update channel; see handover.md. No diagnostic started.")
    # The current Studio owns the ETA and viewer. Do not spawn another UI or console forecast thread.
    run(studies.resolve(),a.output.resolve(),a.lift_mm/1000)

if __name__=="__main__":main()
