"""Unattended physical capability lab, source-pinned and read-only."""
from __future__ import annotations
import argparse,json,os,time,zipfile
from pathlib import Path
from scripts.ks150_abc_school import sha,read,write_new,source,verify_model,root_checked,locked,call,MODEL
from scripts.live_skill_pilot import require_files,preserve_unsealed
from scripts.cold_transfer import status
from scripts.physical_lab_contract import *
from scripts.studio_bridge import legacy_eta_monitor,duration

def checked_actor(parent,name):
    folder=parent/"evidence"/name
    t=read(folder/"training.json");e=read(folder/"endpoint.json")
    actor=folder/"actor.emupolicy"
    if (t["source_commit"]!=GRADUATE_SOURCE or t["step"]!=GRADUATE_STEP or
        t["seed"]!=int(name.split("-s")[1]) or t["artifact_sha256"]!=ACTORS[name] or
        e["artifact_sha256"]!=ACTORS[name] or e["actor_source"]!=t["actor_source"] or sha(actor)!=ACTORS[name]):
        raise RuntimeError("Movement graduate receipt mismatch: "+name)
    require_files(folder,t["files"]);require_files(folder,e["files"])
    return actor

def run_case(root,parent,name,kind):
    case=root/"cases"/name;seal=case/"receipt.json"
    identity=dict(case=name,kind=kind,model_sha256=MODEL)
    if kind!="fixture":
        student,label=name.rsplit("-",1)
        identity.update(actor_sha256=ACTORS[student],panel=label)
    if seal.exists():
        receipt=read(seal);require_files(case,receipt["files"])
        if any(receipt.get(k)!=v for k,v in identity.items()): raise RuntimeError("Case identity changed")
        return receipt
    preserve_unsealed(case);case.mkdir(parents=True)
    t=time.monotonic()
    if kind=="fixture":
        call("-m","scripts.physical_lab_kinematics","--output",case)
        if read(case/"fixture_manifest.json")["model_sha256"]!=MODEL: raise RuntimeError("Fixture model mismatch")
    else:
        student,label=name.rsplit("-",1)
        call("-m","scripts.physical_lab","--panel",label,"--actor",checked_actor(parent,student),"--output",case)
        manifest=read(case/"matrix_summary.json")["manifest"]
        expected=dict(policy_sha256=ACTORS[student],physical_lab=True,seed=SEED,worlds=128,
            assigned_worlds=120,horizon=350,device="gpu",first_life_only=True,zero_optimizer_updates=True,
            robot_model_sha256=MODEL,mode="flat" if label=="flat" else "stairs_up",
            diagnostic_vx_mps=PANELS[label])
        if any(manifest.get(k)!=v for k,v in expected.items()): raise RuntimeError("Panel registration mismatch")
    files={p.name:sha(p) for p in sorted(case.iterdir()) if p.is_file() and p.suffix in (".csv",".json",".npz")}
    required=("reachability.csv","swing_fixture.csv","fixture_manifest.json") if kind=="fixture" else (
        "matrix_worlds.csv","matrix_summary.json","mechanical_worlds.csv","representative_traces.npz","trace_contract.json")
    if not set(required)<=files.keys(): raise RuntimeError("Incomplete physical evidence")
    receipt=dict(**identity,seconds=time.monotonic()-t,files=files)
    write_new(seal,receipt);return receipt

def go(root,parent):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    commit=source();verify_model();root=root_checked(root);parent=Path(parent).resolve()
    if root==parent or root in parent.parents or parent in root.parents: raise ValueError("Separate root required")
    reg=read(parent/"study.json")
    if reg["source_commit"]!=GRADUATE_SOURCE: raise RuntimeError("Incorrect Movement study")
    for n in ACTORS: checked_actor(parent,n)
    root.mkdir(parents=True,exist_ok=True)
    spec=json.loads(json.dumps(dict(schema="physical_lab_v1",source_commit=commit,
        graduate_source=GRADUATE_SOURCE,actors=ACTORS,cases=CASES,seed=SEED,worlds=128,horizon=350,
        optimizer_updates=0)))
    with locked(root):
        if (root/"study.json").exists():
            if read(root/"study.json")!=spec: raise RuntimeError("Study registration changed")
        else: write_new(root/"study.json",spec)
        out=root/RESULT
        if out.exists():
            with zipfile.ZipFile(out) as z:
                if z.testzip() is not None or json.loads(z.read("study.json"))!=spec:
                    raise RuntimeError("Existing archive differs")
            print("UPLOAD READY:",out,flush=True);return
        finished={}
        for name,kind in CASES:
            status(root,finished,name)
            print("PHYSICAL CASE",len(finished)+1,"/",len(CASES),name,flush=True)
            receipt=run_case(root,parent,name,kind)
            finished[name]=receipt;status(root,finished)
            eta=diagnostic_eta(dict(root=str(root)))
            print(f"PHYSICAL ETA {len(finished)}/{len(CASES)} sealed | remaining {duration(eta['remaining_seconds'])} | finish {time.strftime('%H:%M',time.localtime(eta['finish_unix']))} | range {duration(eta['low_seconds'])}–{duration(eta['high_seconds'])}",flush=True)
        tmp=out.with_suffix(".partial");preserve_unsealed(tmp)
        with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED) as z:
            for n in ("study.json","diagnostic-progress.json"):z.write(root/n,n)
            for name,receipt in finished.items():
                case=root/"cases"/name;require_files(case,receipt["files"])
                for n in ("receipt.json",*receipt["files"]):
                    z.write(case/n,str((case/n).relative_to(root)))
        os.replace(tmp,out);print("UPLOAD READY:",out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path);p.add_argument("--parent-root",type=Path)
    p.add_argument("--panel",choices=tuple(PANELS));p.add_argument("--actor",type=Path);p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.panel:
        if not a.actor or not a.output: p.error("Panel requires actor and output")
        from scripts.v5053_matrix_exam import run_matrix
        vx=PANELS[a.panel]
        run_matrix(policy=a.actor,output=a.output,mode="flat" if vx is None else "stairs_up",
            worlds=128,horizon=350,seed=SEED,levels=20,trials_per_level=120 if vx is None else 6,
            device="cuda",stair_vx_mps=vx,physical_lab=True)
    else:
        if not a.root or not a.parent_root: p.error("Study requires root and parent-root")
        with legacy_eta_monitor(a.root):go(a.root,a.parent_root)

if __name__=="__main__":main()
