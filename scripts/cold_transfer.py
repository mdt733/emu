"""One unattended read-only graduate diagnostic and small initialization audit."""
from __future__ import annotations
import argparse
import csv
import io
import json
import os
from pathlib import Path
import time
import zipfile
from scripts.ks150_abc_school import call,locked,read,root_checked,sha,source,verify_model,write_new
from scripts.live_skill_pilot import cold_plan,preserve_unsealed,require_files
from scripts.cold_transfer_contract import *
from scripts.studio_bridge import legacy_eta_monitor

def status(root,finished,current=None):
    q=dict(finished=finished,current=current,started=time.time())
    tmp=root/"diagnostic-progress.partial"
    tmp.write_text(json.dumps(q)+"\n"); os.replace(tmp,root/"diagnostic-progress.json")

def checked_actor(parent,name):
    folder=parent/"evidence"/name
    receipt=read(folder/"training.json")
    ep=read(folder/"endpoint.json")
    policy=folder/"actor.emupolicy"
    if (receipt["source_commit"]!=COLD_SOURCE or receipt["step"]!=COLD_STEP
        or receipt["initialization"]!="random" or receipt["parent_sha256"] is not None
        or receipt["seed"]!=int(name.split("-s")[1])
        or receipt["artifact_sha256"]!=COLD_ARTIFACTS[name] or
        ep["actor_source"]!=receipt["actor_source"] or
        sha(policy)!=receipt["artifact_sha256"] or ep["artifact_sha256"]!=receipt["artifact_sha256"]):
        raise RuntimeError("Graduate does not match frozen cold receipt: "+name)
    require_files(folder,receipt["files"])
    require_files(folder,ep["files"])
    return policy,receipt["artifact_sha256"]

def exam(root,parent,name,label,vx):
    from scripts.v5053_matrix_exam import exam_source_fingerprint
    policy,digest=checked_actor(parent,name)
    case=root/"cases"/f"{name}-{label}"
    case.mkdir(parents=True,exist_ok=True)
    seal=case/"receipt.json"; folder=case/"matrix"
    if not seal.exists():
        preserve_unsealed(folder); preserve_unsealed(case/"gates.json"); t=time.monotonic()
        call("-m","scripts.v5053_matrix_exam","--school-diagnostic-case","--cold-transfer",
             "--policy",policy,"--output",folder,"--mode","stairs_up","--worlds","512",
             "--levels","20","--trials-per-level","20","--horizon","1200",
             "--snapshot-frame","350","--stair-vx-mps",str(vx),"--seed",str(EXAM_SEED),"--device","cuda")
        m=read(folder/"matrix_summary.json")["manifest"]
        expected=dict(policy_sha256=digest,exam_source_sha256=exam_source_fingerprint(),
            cold_transfer=True,seed=EXAM_SEED,worlds=512,assigned_worlds=400,
            horizon=1200,mode="stairs_up",diagnostic_vx_mps=vx,same_rollout_snapshot_frame=350,
            device="gpu",zero_optimizer_updates=True,first_life_only=True)
        if any(m.get(k)!=v for k,v in expected.items()):
            raise RuntimeError("Transfer exam manifest differs from registration")
        with (folder/"matrix_worlds.csv").open(newline="") as fp: rows=list(csv.DictReader(fp))
        if (len(rows)!=400 or {int(r["world"]) for r in rows}!=set(range(400))
                or any(r["kind"]!="step_up" or abs(float(r["vx"])-vx)>1e-6 for r in rows)):
            raise RuntimeError("Transfer exam denominator mismatch")
        summary=summarize_rows(rows)
        if ({(r["height_mm"],r["horizon"]) for r in summary}!=
                {(float(h),t) for h in range(4,81,4) for t in (350,1200)}
                or any(r["attempts"]!=20 for r in summary)):
            raise RuntimeError("Transfer exam height denominator mismatch")
        write_new(case/"gates.json",summary)
        files={str(p.relative_to(case)):sha(p) for p in (*folder.glob("matrix_*.csv"),folder/"matrix_summary.json",case/"gates.json")}
        write_new(seal,dict(kind="exam",seconds=time.monotonic()-t,artifact_sha256=digest,vx=vx,files=files))
    receipt=read(seal)
    if receipt["artifact_sha256"]!=digest or receipt["vx"]!=vx: raise RuntimeError("Frozen actor changed")
    require_files(case,receipt["files"])
    return receipt

def audit(root,name,commit):
    from emu.checkpoint_io import load_checkpoint
    from emu.training_config import TrainingConfig,training_sensor_contract
    from emu.initial_audit import tree_digest
    run=root/"runs"/name; case=root/"cases"/name; case.mkdir(parents=True,exist_ok=True)
    seal=case/"receipt.json"
    if not seal.exists():
        plan=cold_plan(); arm="H" if name=="H-audit" else "U"
        # Never resume a partial audit: each case is a fresh two-update
        # reproducibility test. Preserve incomplete output separately.
        if not (run/"checkpoints/final.pkl").is_file(): preserve_unsealed(run)
        args=[*plan.common,*dict(plan.arms)[arm],"--seed","9601","--steps","262144","--run-dir",str(run)]
        t=time.monotonic()
        if not (run/"checkpoints/final.pkl").is_file():
            os.environ["EMU_INITIAL_AUDIT"]="two-update-v1"
            try: call("-m","emu.cli","train",*args,bounded=True)
            finally: os.environ.pop("EMU_INITIAL_AUDIT",None)
        cfg=TrainingConfig.load(run/"training_config.json")
        ck=run/"checkpoints/final.pkl"
        p=load_checkpoint(ck,expected_sensor_contract=training_sensor_contract(cfg))
        m=p["meta"]
        if (m["step"]!=262144 or m["source_provenance"]["git_commit"]!=commit or
            cfg.seed!=9601 or cfg.envs!=4096 or cfg.skill_adaptive_uphill!=(arm=="H")):
            raise RuntimeError("Invalid initial audit lineage")
        import jax
        result=dict(initial=read(run/"initial_audit.json"),
            final={k:tree_digest(jax,p["state"][k]) for k in ("params","opt_state")},
            normalizer=tree_digest(jax,p["obs_norm"]),
            checkpoint_sha256=sha(ck))
        preserve_unsealed(case/"fingerprints.json")
        write_new(case/"fingerprints.json",result)
        import shutil
        for n in ("training_config.json","run_meta.json","metrics.csv"):
            shutil.copyfile(run/n,case/n)
        write_new(seal,dict(kind="audit",seconds=time.monotonic()-t,
            files={n:sha(case/n) for n in ("fingerprints.json","training_config.json","run_meta.json","metrics.csv")}))
    receipt=read(seal);require_files(case,receipt["files"]);return receipt

def report(root,spec,finished):
    rows=[]
    for name in COLD_STUDENTS:
        for label,vx in SPEEDS:
            for row in read(root/"cases"/f"{name}-{label}"/"gates.json"):
                rows.append(dict(student=name,speed_mps=vx,**row))
    stream=io.StringIO(); w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fp={n:read(root/"cases"/n/"fingerprints.json") for n in AUDITS}
    comparisons={}
    for name in AUDITS[1:]:
        a,b=fp[AUDITS[0]],fp[name]
        comparisons[name]=dict(initial={k:a["initial"][k]==b["initial"][k] for k in a["initial"]},
            final={k:a["final"][k]==b["final"][k] for k in a["final"]},
            normalizer=a["normalizer"]==b["normalizer"])
    out=root/RESULT; tmp=out.with_suffix(".partial")
    preserve_unsealed(tmp)
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED) as z:
        z.write(root/"study.json","study.json")
        z.writestr("transfer_curves.csv",stream.getvalue())
        z.writestr("initial_comparison.json",json.dumps(comparisons,indent=2))
        z.write(root/"diagnostic-progress.json","diagnostic-progress.json")
        for name,receipt in finished.items():
            case=root/"cases"/name
            require_files(case,receipt["files"])
            for rel in ("receipt.json",*receipt["files"]):
                z.write(case/rel,str((case/rel).relative_to(root)))
    os.replace(tmp,out)
    return out

def go(root,parent):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
    os.environ.pop("EMU_INITIAL_AUDIT",None)
    commit=source();verify_model();root=root_checked(root);parent=Path(parent).resolve()
    if root==parent or parent in root.parents or root in parent.parents: raise ValueError("Separate diagnostic root required")
    registration=read(parent/"study.json")
    if registration["source_commit"]!=COLD_SOURCE or registration["initialization"]!="random":
        raise RuntimeError("Incorrect cold study root")
    spec=dict(schema="cold_transfer_v1",source_commit=commit,graduate_source=COLD_SOURCE,
        actors={n:checked_actor(parent,n)[1] for n in COLD_STUDENTS},cases=CASES,
        speeds=SPEEDS,horizons=[350,1200],seed=EXAM_SEED,audit_updates=2,audit_worlds=4096)
    spec=json.loads(json.dumps(spec));root.mkdir(parents=True,exist_ok=True)
    with locked(root):
        reg=root/"study.json"
        if reg.exists():
            if read(reg)!=spec: raise RuntimeError("Diagnostic registration changed")
        else: write_new(reg,spec)
        if (root/RESULT).is_file():
            with zipfile.ZipFile(root/RESULT) as z:
                if z.testzip() is not None or json.loads(z.read("study.json"))!=spec:
                    raise RuntimeError("Existing diagnostic archive differs from registration")
            print("UPLOAD READY:",root/RESULT,flush=True);return
        finished={}
        for name,kind in CASES:
            status(root,finished,name)
            print("TRANSFER CASE",len(finished)+1,"/",len(CASES),name,flush=True)
            if kind=="exam":
                student,label=name.rsplit("-",1);receipt=exam(root,parent,student,label,dict(SPEEDS)[label])
            else: receipt=audit(root,name,commit)
            finished[name]=receipt;status(root,finished)
            print("TRANSFER SEALED",name,round(receipt["seconds"],1),"s",flush=True)
            # Independent of the monitor and its compatibility discovery.
            eta=diagnostic_eta(dict(root=str(root)))
            from scripts.studio_bridge import duration
            print(f"TRANSFER ETA {len(finished)}/{len(CASES)} sealed | "
                  f"remaining {duration(eta['remaining_seconds'])} | "
                  f"finish {time.strftime('%H:%M',time.localtime(eta['finish_unix']))} | "
                  f"range {duration(eta['low_seconds'])}–{duration(eta['high_seconds'])}",flush=True)
        print("UPLOAD READY:",report(root,spec,finished),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--parent-root",type=Path,required=True)
    a=p.parse_args()
    with legacy_eta_monitor(a.root): go(a.root,a.parent_root)

if __name__=="__main__": main()
