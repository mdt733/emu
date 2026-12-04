"""Source-pinned live NN scaffold diagnostic. No PPO."""
import argparse,csv,json,os,time,zipfile
from pathlib import Path
from scripts.ks150_abc_school import MODEL,sha,read,write_new,source,verify_model,root_checked,locked,call
from scripts.live_skill_pilot import require_files,preserve_unsealed
from scripts.cold_transfer import status
from scripts.physical_lab import checked_actor
from scripts.physical_lab_contract import GRADUATE_SOURCE
from scripts.studio_bridge import legacy_eta_monitor,duration
from scripts.nn_scaffold_contract import *

def go(root,parent):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    commit=source();verify_model();root=root_checked(root);parent=Path(parent).resolve()
    if root==parent or root in parent.parents or parent in root.parents:raise ValueError("Separate roots required")
    if read(parent/"study.json")["source_commit"]!=GRADUATE_SOURCE:raise RuntimeError("Wrong Movement study")
    for n in ACTORS:checked_actor(parent,n)
    root.mkdir(parents=True,exist_ok=True)
    spec=json.loads(json.dumps(dict(schema="nn_scaffold_v1",source_commit=commit,
        model_sha256=MODEL,actor_source=GRADUATE_SOURCE,actors=ACTORS,cases=CASES,seed=SEED,
        worlds=128,assigned_per_case=126,horizon=350,release_frame=RELEASE_FRAME,optimizer_updates=0)))
    with locked(root):
        if (root/"study.json").exists():
            if read(root/"study.json")!=spec:raise RuntimeError("Study changed")
        else:write_new(root/"study.json",spec)
        out=root/RESULT
        if out.exists():
            with zipfile.ZipFile(out) as z:
                if z.testzip() is not None or json.loads(z.read("study.json"))!=spec:raise RuntimeError("Invalid archive")
            print("UPLOAD READY:",out,flush=True);return
        finished={};allrows=[]
        for name,kind in CASES:
            status(root,finished,name);print("NN SCAFFOLD CASE",name,flush=True)
            student,mode=name.rsplit("-",1);case=root/"cases"/name;seal=case/"receipt.json"
            identity=dict(case=name,kind=kind,actor_sha256=ACTORS[student],mode=mode)
            if not seal.exists():
                preserve_unsealed(case);case.mkdir(parents=True)
                start=time.monotonic()
                call("-m","scripts.nn_scaffold","--panel",mode,"--actor",checked_actor(parent,student),"--output",case)
                mf=read(case/"matrix_summary.json")["manifest"]
                expected=dict(policy_sha256=ACTORS[student],robot_model_sha256=MODEL,scaffold_mode=mode,
                    release_frame_index=RELEASE_FRAME,worlds=128,assigned_worlds=126,horizon=350,seed=SEED,
                    zero_optimizer_updates=True,all_motor_commands_from_actor=True,qualification_eligible=False,device="gpu")
                if any(mf.get(k)!=v for k,v in expected.items()):raise RuntimeError("Panel identity differs")
                files={p.name:sha(p) for p in sorted(case.iterdir()) if p.is_file() and p.suffix in (".csv",".json",".npz")}
                if not {"matrix_worlds.csv","matrix_summary.json","mechanical_worlds.csv","scaffold_worlds.csv","scaffold_contract.json","scaffold_evidence.npz","representative_traces.npz"}<=files.keys():
                    raise RuntimeError("Incomplete panel")
                write_new(seal,dict(**identity,seconds=time.monotonic()-start,files=files))
            q=read(seal);require_files(case,q["files"])
            if any(q.get(k)!=v for k,v in identity.items()):raise RuntimeError("Case changed")
            with (case/"scaffold_worlds.csv").open(newline="") as fp:rows=list(csv.DictReader(fp))
            if len(rows)!=126 or {int(x["world"]) for x in rows}!=set(range(126)) or any(x["mode"]!=mode for x in rows):
                raise RuntimeError("Wrong panel denominator")
            allrows.extend(dict(student=student,**x) for x in rows)
            finished[name]=q;status(root,finished)
            e=diagnostic_eta(dict(root=str(root)))
            print(f"NN SCAFFOLD ETA {len(finished)}/{len(CASES)} | remaining {duration(e['remaining_seconds'])} | range {duration(e['low_seconds'])}–{duration(e['high_seconds'])}",flush=True)
        with (root/"summary.csv").open("w",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
        tmp=out.with_suffix(".partial");preserve_unsealed(tmp)
        with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED) as z:
            for n in ("study.json","summary.csv","diagnostic-progress.json"):z.write(root/n,n)
            for name,q in finished.items():
                case=root/"cases"/name;require_files(case,q["files"])
                for n in ("receipt.json",*q["files"]):z.write(case/n,str((case/n).relative_to(root)))
        os.replace(tmp,out);print("UPLOAD READY:",out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path);p.add_argument("--parent-root",type=Path)
    p.add_argument("--panel",choices=MODES);p.add_argument("--actor",type=Path);p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.panel:
        if not a.actor or not a.output:p.error("Panel requires actor and output")
        from scripts.v5053_matrix_exam import run_matrix
        run_matrix(policy=a.actor,output=a.output,mode="stairs_up",worlds=128,horizon=350,seed=SEED,
                   levels=20,trials_per_level=6,device="cuda",stair_vx_mps=.25,physical_lab=True,scaffold_mode=a.panel)
    else:
        if not a.root or not a.parent_root:p.error("Study requires roots")
        with legacy_eta_monitor(a.root):go(a.root,a.parent_root)

if __name__=="__main__":main()
