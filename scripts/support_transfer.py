"""Magic-button unattended support transfer campaign."""
import argparse,csv,json,os,time,zipfile
from pathlib import Path
from scripts.ks150_abc_school import MODEL,sha,read,write_new,source,verify_model,root_checked,locked,call
from scripts.live_skill_pilot import require_files,preserve_unsealed
from scripts.cold_transfer import status
from scripts.studio_bridge import legacy_eta_monitor,duration
from scripts.support_transfer_contract import *

def validate_panel(case,rows,height):
    """Cross-check sealed summary against recorded first-life frames."""
    import numpy as np
    mf=read(case/"fixture_manifest.json")
    cols=mf["columns"];bw=float(mf["bw_n"])
    if bw<=0 or not np.isfinite(bw):raise RuntimeError("Invalid body weight")
    if mf["height_mm"]!=height or mf["model_sha256"]!=MODEL:raise RuntimeError("Wrong trace model")
    with np.load(case/"traces.npz",allow_pickle=False) as traces:
        if set(traces.files)!={r["trace"] for r in rows}:raise RuntimeError("Trace names differ")
        for r in rows:
            t=traces[r["trace"]]
            if t.shape!=(int(r["frames"]),len(cols)) or not 1<=len(t)<=sum(FRAMES) or not np.isfinite(t).all():
                raise RuntimeError("Invalid trace shape or values")
            def column(name):return t[:,cols.index(name)]
            def vector(prefix,count):return np.column_stack([column(f"{prefix}_{i}") for i in range(count)])
            aid=column("aid_fraction");cap=float(r["aid_cap_fraction"])
            if np.any(aid<0) or np.any(aid>cap+1e-9):raise RuntimeError("Aid schedule escaped cap")
            wrench=vector("aid_wrench",6)
            fn=np.linalg.norm(wrench[:,:3],axis=1);mn=np.linalg.norm(wrench[:,3:],axis=1)
            if np.any(fn>1.5*aid*bw+1e-8) or np.any(mn>.12*aid*bw+1e-8):
                raise RuntimeError("Trace assistance exceeds cap")
            if np.any(wrench[aid==0]!=0):raise RuntimeError("Zero assistance trace is not clean")
            if cap==0 and (float(r["max_assistance_force_n"])!=0 or float(r["max_assistance_moment_nm"])!=0):
                raise RuntimeError("Zero assistance summary is not clean")
            from scripts.physical_lab_contract import JOINTS
            for k,n in enumerate(JOINTS):
                span=(.38,.48,.58)[k%3]
                if np.any(np.abs(column("request_"+n))>span+1e-6) or np.any(np.abs(column("delivered_"+n))>span+1e-6):
                    raise RuntimeError("Recorded command exceeds span")
                if np.any(np.abs(column("torque_"+n))>.980676):
                    raise RuntimeError("Recorded actuator cap violation")
            top=np.column_stack((column("top_r_n"),column("top_l_n")))
            release=(column("stage")==len(STAGES)-1)&(aid==0)&(column("upright")>=.85)&(column("torso_contact")==0)&(column("root_qpos_2")>=.33+height/1000.)&(np.linalg.norm(vector("root_qvel",6)[:,:3],axis=1)<=.12)&(np.min(top,axis=1)>=.10*bw)&(top.sum(axis=1)>=.80*bw)
            success=len(t)==sum(FRAMES) and not r["failure"] and bool(np.all(release[-25:]))
            if success!=(r["release_success"]=="True") or (success and cap==0)!=(r["unsupported_sequence_success"]=="True"):
                raise RuntimeError("Release verdict differs from raw evidence")


def go(root,parent):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    commit=source();verify_model();root=root_checked(root);parent=Path(parent).resolve()
    if root==parent or root in parent.parents or parent in root.parents:raise ValueError("Separate roots required")
    if read(parent/"study.json")["source_commit"]!=PARENT_SOURCE:raise RuntimeError("Incorrect Physical Lab parent")
    folder=parent/"cases"/"fixture";receipt=read(folder/"receipt.json")
    require_files(folder,receipt["files"])
    if sha(folder/"receipt.json")!="6604d37c4f0d320dc8c3b57a86c5f384d2f9f9cb71b7534adf6de4be17a4a75e":
        raise RuntimeError("Parent fixture receipt differs from uploaded evidence")
    if read(folder/"fixture_manifest.json")["model_sha256"]!=MODEL:raise RuntimeError("Parent model mismatch")
    root.mkdir(parents=True,exist_ok=True)
    spec=json.loads(json.dumps(dict(schema="support_transfer_v1",source_commit=commit,
        model_sha256=MODEL,parent_source=PARENT_SOURCE,parent_fixture_receipt_sha256=sha(folder/"receipt.json"),
        heights=HEIGHTS,aids=AIDS,shifts=SHIFTS,leads=LEADS,stage_frames=FRAMES,optimizer_updates=0)))
    with locked(root):
        if (root/"study.json").exists():
            if read(root/"study.json")!=spec:raise RuntimeError("Registration changed")
        else:write_new(root/"study.json",spec)
        out=root/RESULT
        if out.exists():
            with zipfile.ZipFile(out) as z:
                if z.testzip() is not None or json.loads(z.read("study.json"))!=spec:raise RuntimeError("Invalid archive")
            print("UPLOAD READY:",out,flush=True);return
        finished={};rows=[]
        for h,(name,kind) in zip(HEIGHTS,CASES):
            status(root,finished,name);print("SUPPORT CASE",name,flush=True)
            case=root/"cases"/name;seal=case/"receipt.json"
            if not seal.exists():
                preserve_unsealed(case);case.mkdir(parents=True)
                start=time.monotonic()
                call("-m","scripts.support_transfer_fixture","--height",h,"--output",case)
                mf=read(case/"fixture_manifest.json")
                if mf["height_mm"]!=h or mf["model_sha256"]!=MODEL or mf["trials"]!=16:raise RuntimeError("Wrong fixture")
                files={n:sha(case/n) for n in ("fixture_manifest.json","trials.csv","traces.npz")}
                write_new(seal,dict(kind=kind,height_mm=h,seconds=time.monotonic()-start,files=files))
            q=read(seal);require_files(case,q["files"])
            if q["kind"]!=kind or q["height_mm"]!=h:raise RuntimeError("Case changed")
            with (case/"trials.csv").open(newline="") as fp:data=list(csv.DictReader(fp))
            expected={(str(h),a,s,l) for a in AIDS for s in SHIFTS for l in ("right","left")}
            if len(data)!=16 or {(x["height_mm"],float(x["aid_cap_fraction"]),float(x["shift_m"]),x["lead"]) for x in data}!=expected:
                raise RuntimeError("Trial denominator mismatch")
            validate_panel(case,data,h)
            rows.extend(data);finished[name]=q;status(root,finished)
            e=diagnostic_eta(dict(root=str(root)))
            print(f"SUPPORT ETA {len(finished)}/{len(CASES)} sealed | remaining {duration(e['remaining_seconds'])} | finish {time.strftime('%H:%M',time.localtime(e['finish_unix']))} | range {duration(e['low_seconds'])}–{duration(e['high_seconds'])}",flush=True)
        with (root/"summary.csv").open("w",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        tmp=out.with_suffix(".partial");preserve_unsealed(tmp)
        with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED) as z:
            for n in ("study.json","summary.csv","diagnostic-progress.json"):z.write(root/n,n)
            for name,q in finished.items():
                case=root/"cases"/name;require_files(case,q["files"])
                for n in ("receipt.json",*q["files"]):z.write(case/n,str((case/n).relative_to(root)))
        os.replace(tmp,out);print("UPLOAD READY:",out,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--parent-root",type=Path,required=True)
    a=p.parse_args()
    with legacy_eta_monitor(a.root):go(a.root,a.parent_root)

if __name__=="__main__":main()
