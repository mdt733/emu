"""Magic-button unattended support transfer campaign."""
import argparse,csv,json,os,time,zipfile
from pathlib import Path
from scripts.ks150_abc_school import MODEL,sha,read,write_new,source,verify_model,root_checked,locked,call
from scripts.live_skill_pilot import require_files,preserve_unsealed
from scripts.cold_transfer import status
from scripts.studio_bridge import legacy_eta_monitor,duration
from scripts.support_transfer_contract import *

def go(root,parent):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    commit=source();verify_model();root=root_checked(root);parent=Path(parent).resolve()
    if root==parent or root in parent.parents or parent in root.parents:raise ValueError("Separate roots required")
    if read(parent/"study.json")["source_commit"]!=PARENT_SOURCE:raise RuntimeError("Incorrect Physical Lab parent")
    folder=parent/"cases"/"fixture";receipt=read(folder/"receipt.json")
    require_files(folder,receipt["files"])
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
                for row in data:
                if float(row["aid_cap_fraction"])==0. and (float(row["max_assistance_force_n"])!=0. or float(row["max_assistance_moment_nm"])!=0.):
                    raise RuntimeError("Zero assistance trial is not clean")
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
