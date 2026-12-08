"""One bounded teaching experiment on the authenticated cold-school review student."""
import argparse,csv,json,os,traceback
from pathlib import Path
import numpy as np
from emu.frontier_school import *
from scripts.ks150_abc_school import source,verify_model,root_checked,locked,call,write_new
from scripts.live_skill_pilot import publish_copy,require_files,preserve_unsealed,live_coverage
from scripts.school_runtime import logged_call
from scripts.studio_eta import timed_stage
from scripts.cold_learning_school import protected_smoke
from types import SimpleNamespace

def atomic(path,obj):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)
def rows(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))
def locate(preferred):
    # Exact receipt, not guessed filename; tolerate a moved study among siblings.
    candidates=[preferred,*sorted(preferred.parent.glob("*"))]
    matches=[]
    for p in dict.fromkeys(candidates):
        q=p/"evidence"/f"{PARENT_NAME}-at-{PARENT_STEP}"/"training.json"
        if q.is_file() and sha(q)==PARENT_RECEIPT and (p/"study.json").is_file() and sha(p/"study.json")==PARENT_REGISTRATION:
            matches.append(p.resolve())
    if len(set(matches))!=1:raise RuntimeError("Expected exactly one authenticated 120M B study under "+str(preferred.parent)+"; preserve the reviewed study or remove ambiguous duplicates")
    return matches[0]
def parent_assets(root,parent):
    ev=parent/"evidence"/f"{PARENT_NAME}-at-{PARENT_STEP}";dest=root/"parents"/PARENT_NAME;mem=parent/"education"/PARENT_NAME/f"step-{PARENT_STEP}"
    q=read(ev/"training.json")
    if sha(mem/"library.json")!=OLD_LIBRARY or q["memory"]!=read(mem/"library.json"):raise RuntimeError("Parent memory receipt differs")
    for src,out,digest in (
        (ev/"training.json",dest/"training.json",PARENT_RECEIPT),
        (ev/"training_config.json",dest/"training_config.json",PARENT_CONFIG),
        (ev/"actor.emupolicy",dest/"actor.emupolicy",PARENT_ACTOR),
        (parent/"runs"/PARENT_NAME/"checkpoints"/"final.pkl",dest/"checkpoints"/"parent.pkl",PARENT_CHECKPOINT),
        (mem/"demo.npz",root/"parents"/"demo.npz",OLD_DEMO),
        (mem/"anchor.npz",root/"parents"/"anchor.npz",OLD_ANCHOR),
        (mem/"library.json",root/"parents"/"library.json",OLD_LIBRARY),
        (ev/"stairs-9933"/"matrix_worlds.csv",root/"parents"/"matrix_worlds.csv",PARENT_MATRIX),
        (parent/"discovery"/"A-s9801-at-80084992"/"anchors"/"anchor_worlds.csv",root/"parents"/"anchor_worlds.csv",OLD_ANCHOR_WORLDS),
        (parent/"study.json",root/"parents"/"study.json",PARENT_REGISTRATION)):
        publish_copy(src,out,digest)
    return dest,q
def eligible_scores(data):
    out={}
    for r in data:out[r["scenario"]]=out.get(r["scenario"],0)+int(r["eligible"])
    return out
def memory(root,commit,actor):
    folder=root/"education"/"shared";seal=folder/"library.json"
    if seal.is_file():
        q=read(seal)
        if q["source_commit"]!=commit or q["actor_sha256"]!=PARENT_ACTOR or sha(folder/"anchor.npz")!=q["anchor_sha256"] or sha(folder/"demo.npz")!=q["sha256"]:raise RuntimeError("Education seal changed")
        return
    preserve_unsealed(folder);folder.mkdir(parents=True)
    cap=root/"discovery"/"anchors";disc=root/"discovery"/"movement"
    if not (cap/"library.json").is_file():
        preserve_unsealed(cap)
        logged_call(root/"discovery"/"anchors.log","-m","scripts.retention_anchors","--actor",actor,"--hash",PARENT_ACTOR,"--output",cap,"--source",commit,"--allow-partial")
    r=read(cap/"library.json")
    if r["source_commit"]!=commit or r["actor_sha256"]!=PARENT_ACTOR or r["sha256"]!=sha(cap/"anchor.npz") or r["worlds_sha256"]!=sha(cap/"anchor_worlds.csv"):raise RuntimeError("New capture seal differs")
    old=read(root/"parents"/"library.json")
    before={f:v["scenarios"] for f,v in old["earned"].items()}
    (o,a,m),changes=merge_anchors(anchors(root/"parents"/"anchor.npz"),anchors(cap/"anchor.npz"),before,r["coverage"],eligible_scores(rows(root/"parents"/"anchor_worlds.csv")),eligible_scores(rows(cap/"anchor_worlds.csv")))
    np.savez_compressed(folder/"anchor.npz",obs=o,mean=a,active=m)
    d=frontier_lesson(rows(root/"parents"/"matrix_worlds.csv"))
    atomic(root/"lesson-decision.json",d)
    if not (disc/"receipt.json").is_file():
        preserve_unsealed(disc)
        logged_call(root/"discovery"/"movement.log","-m","scripts.momentum_school_exam","--actor",actor,"--hash",PARENT_ACTOR,"--output",disc,"--discover","--discovery-heights",*d["search_mm"],"--targeted")
    receipt=read(disc/"receipt.json")
    if receipt["actor_sha256"]!=PARENT_ACTOR or not receipt["zero_external_force"]:raise RuntimeError("Discovery identity differs")
    require_files(disc,receipt["files"])
    bo,ba=load_memory(root/"parents"/"demo.npz");no,na=load_memory(disc/"demo.npz")
    take=min(len(no),16384-len(bo));ix=np.linspace(0,len(no)-1,take,dtype=int) if take else np.empty(0,int)
    np.savez_compressed(folder/"demo.npz",obs=np.concatenate((bo,no[ix])),action=np.concatenate((ba,na[ix])))
    atomic(seal,dict(source_commit=commit,actor_sha256=PARENT_ACTOR,decision=d,changes=changes,active=m.tolist(),rows=len(bo)+take,new_rows=take,
        sha256=sha(folder/"demo.npz"),anchor_sha256=sha(folder/"anchor.npz"),capture_sha256=r["sha256"],search_sha256=receipt["files"]["demo.npz"]))
    print("FRONTIER TEACHER",d["heights_mm"],"new demo rows",take,"anchor changes",changes,flush=True)
def train_args(root,name):
    from emu.checkpoint_io import find_resume
    run=root/"runs"/name
    args=[*RECIPE,"--steps",str(TARGET),"--seed",str(SEED),"--run-dir",str(run)]
    if find_resume(run) is not None:args+=["--resume","auto"]
    else:args+=["--resume",str(root/"parents"/PARENT_NAME/"checkpoints"/"parent.pkl"),"--research-parent-source",SOURCE,"--research-parent-sha256",PARENT_CHECKPOINT]
    return args
def freeze(root,name,commit):
    from emu.checkpoint_io import load_checkpoint
    from emu.training_config import TrainingConfig,training_sensor_contract
    from emu.policy_export import build_bundle,write_bundle,load_exported_actor_for_exam
    run=root/"runs"/name;folder=root/"evidence"/name;folder.mkdir(parents=True,exist_ok=True)
    cfg=TrainingConfig.load(run/"training_config.json");validate_recipe(cfg)
    ck=run/"checkpoints"/"final.pkl";payload=load_checkpoint(ck,expected_sensor_contract=training_sensor_contract(cfg));meta=payload["meta"]
    _,_,spec=identify(cfg);t=settings_for(root,run,spec)
    if (meta["step"]!=TARGET or meta["run_name"]!=name or meta["source_provenance"]["git_commit"]!=commit or meta["robot_model_sha256"]!=MODEL or meta.get("movement_lab")!=t):
        raise RuntimeError("Frontier endpoint lineage mismatch")
    p=folder/"actor.emupolicy";bundle=build_bundle(ck)
    if not p.is_file():
        tmp=p.with_suffix(".partial");write_bundle(bundle,tmp);os.replace(tmp,p)
    if read(p)!=json.loads(json.dumps(bundle)):raise RuntimeError("Actor export differs")
    _,_,actor=load_exported_actor_for_exam(p)
    files={}
    for f in [*(run/"live_skills").glob("*.jsonl"),*(run/n for n in ("training_config.json","run_meta.json","metrics.csv","performance.json","results_data.json"))]:
        if f.is_file():
            rel=str(f.relative_to(run));publish_copy(f,folder/rel,sha(f));files[rel]=sha(folder/rel)
    plan=SimpleNamespace(name="scaffold",parent_step=PARENT_STEP,target=TARGET,profile="scaffold-transfer",practice_at=lambda step:tuple(h/1000 for h in t["practice_heights_mm"]),variable_speeds=True,unaided_evidence_start=PARENT_STEP)
    coverage=live_coverage(run,commit,plan,"scaffold-transfer")
    q=dict(source_commit=commit,student=name,step=TARGET,checkpoint_sha256=sha(ck),actor_source=actor["source"],artifact_sha256=actor["artifact_sha256"],treatment=t,live_coverage=coverage,files=files)
    if (folder/"training.json").exists():
        if read(folder/"training.json")!=q:raise RuntimeError("Frozen receipt changed")
    else:write_new(folder/"training.json",q)
    return folder,cfg,q

from scripts.live_skill_pilot import endpoint,_exam_cells
def exam(root,label,folder,cfg,rec,seeds,speed=False):
    for seed in seeds:
        dest=root/"exam"/label/str(seed)
        endpoint(dest,folder/"actor.emupolicy",cfg,rec["actor_source"],SimpleNamespace(exam_seed=seed))
    if speed:
        out=root/"speeds"/label
        if not (out/"receipt.json").is_file():
            preserve_unsealed(out)
            logged_call(root/"speeds"/(label+".log"),"-m","scripts.momentum_school_exam","--actor",folder/"actor.emupolicy","--hash",rec["artifact_sha256"],"--output",out,"--exam-seeds",*SPEED_EXAM_SEEDS)
        q=read(out/"receipt.json")
        if q["actor_sha256"]!=rec["artifact_sha256"] or q.get("seeds")!=list(SPEED_EXAM_SEEDS) or q.get("worlds")!=882:raise RuntimeError("Speed exam source differs")
        require_files(out,q["files"])


def compare(root):
    detail=[];summary=[]
    for name in STUDENTS:
        for seed in EXAM_SEEDS:
            p=root/"exam"/"parent-s9801"/str(seed);q=root/"exam"/name/str(seed)
            if not (p/"endpoint.json").is_file() or not (q/"endpoint.json").is_file():continue
            a,rt=_exam_cells(read(p/"endpoint.json"),seed);b,rt2=_exam_cells(read(q/"endpoint.json"),seed)
            if rt!=rt2 or set(a)!=set(b):raise RuntimeError("Unmatched exams")
            for k,(v,n) in sorted(a.items()):
                w,m=b[k]
                if m!=n:raise RuntimeError("Unmatched denominators")
                detail.append(dict(student=name,seed=seed,exam=k[0],task=k[1],gate=k[2],attempts=n,parent_pass=v,student_pass=w))
            aa=rows(p/f"stairs-{seed}"/"matrix_worlds.csv");bb=rows(q/f"stairs-{seed}"/"matrix_worlds.csv")
            for h in range(4,81,4):
                def count(data,gate):
                    z=[r for r in data if r["kind"]=="step_up" and round(float(r["exact_step_m"])*1000)==h]
                    if len(z)!=10:raise RuntimeError("Incomplete signed height")
                    return sum(r["survived"]=="True" and r[gate]=="True" for r in z)
                for gate in ("lead_foot_top","both_feet_top_five","traversed_5frame"):
                    detail.append(dict(student=name,seed=seed,exam="safe_uphill",task=str(h),gate=gate,attempts=10,parent_pass=count(aa,gate),student_pass=count(bb,gate)))
        rr=[r for r in detail if r["student"]==name]
        if set(r["seed"] for r in rr)!=set(EXAM_SEEDS):continue
        def aggregate(kind,family,z):
            n=sum(r["attempts"] for r in z)
            if n:
                a=sum(r["parent_pass"] for r in z);b=sum(r["student_pass"] for r in z)
                summary.append(dict(student=name,kind=kind,family=family,attempts=n,parent_pass=a,student_pass=b,delta_pp=100*(b-a)/n))
        for f in ("command","control","transition","slope","step","resilience"):
            aggregate("retention",f,[r for r in rr if r["exam"]=="pulse" and r["gate"]=="mission" and r["task"].startswith(f+"/")])
        for h in range(4,81,4):
            for gate in ("lead_foot_top","both_feet_top_five","traversed_5frame"):
                aggregate("acquisition",f"{h}mm/{gate}",[r for r in rr if r["exam"]=="safe_uphill" and r["task"]==str(h) and r["gate"]==gate])
        aggregate("acquisition","24–40mm safe full",[r for r in rr if r["exam"]=="safe_uphill" and 24<=int(r["task"])<=40 and r["gate"]=="traversed_5frame"])
    for path,data in ((root/"comparison.csv",detail),(root/"retention-summary.csv",summary)):
        if data:
            tmp=path.with_suffix(".tmp")
            with tmp.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
            os.replace(tmp,path)

def archive(root):
    import zipfile
    from scripts.research_archive import AnalysisArchive
    p=root/RESULT;tmp=p.with_suffix(".partial");preserve_unsealed(tmp)
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        a=AnalysisArchive(root,z)
        for n in ("study.json","campaign-status.json","comparison.csv","retention-summary.csv","lesson-decision.json"):
            if (root/n).is_file():a.add(root/n)
        for folder in ("acceptance","education","parents","discovery","evidence","exam","speeds","runs"):
            for p0 in sorted((root/folder).rglob("*")):
                if p0.is_file() and p0.suffix in (".json",".jsonl",".csv",".zip",".log",".npz") and not any(".unsealed-" in s or s.endswith(".partial") for s in p0.relative_to(root).parts):a.add(p0)
        a.finish()
    os.replace(tmp,p);print("UPLOAD READY:",p,flush=True)
def go(root,preferred):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only";os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false";os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
    commit=source();verify_model();root=root_checked(root);parent=locate(preferred.resolve())
    if root==parent or root in parent.parents or parent in root.parents:raise RuntimeError("Separate research output required")
    root.mkdir(parents=True,exist_ok=True)
    with locked(root):
        spec=dict(schema=SCHEMA,source_commit=commit,parent_source=SOURCE,parent_step=PARENT_STEP,parent_checkpoint=PARENT_CHECKPOINT,parent_actor=PARENT_ACTOR,
            parent_registration=PARENT_REGISTRATION,students=list(STUDENTS),target=TARGET,worlds=WORLDS,rollout=ROLLOUT,seed=SEED,exam_seeds=list(EXAM_SEEDS),speed_seeds=list(SPEED_EXAM_SEEDS),total_additional_steps=(TARGET-PARENT_STEP)*len(STUDENTS))
        if (root/"study.json").exists():
            if read(root/"study.json")!=spec:raise RuntimeError("Registration differs")
        else:write_new(root/"study.json",spec)
        if (root/RESULT).exists():print("UPLOAD READY:",root/RESULT,flush=True);return
        dest,q=parent_assets(root,parent)
        print("AUTHENTICATED REVIEW PARENT:",parent,flush=True)
        path=root/"campaign-status.json";status=read(path) if path.is_file() else dict(current=None,stages={},failures={})
        def record(key,fn,fatal=False):
            status["current"]=key;atomic(path,status)
            if status["stages"].get(key)=="complete":return True
            try:fn()
            except Exception as e:
                traceback.print_exc();status["stages"][key]="failed";status["failures"][key]=str(e);atomic(path,status)
                if fatal:raise
                return False
            status["stages"][key]="complete";status["failures"].pop(key,None);atomic(path,status);return True
        record("acceptance",lambda:protected_smoke(root,commit),True)
        record("anchors-shared",lambda:memory(root,commit,dest/"actor.emupolicy"),True)
        # Authenticate both learning contracts before spending the first update.
        from emu.training_config import TrainingConfig
        for name in STUDENTS:
            if not (root/"evidence"/name/"training.json").is_file():call("-m","emu.cli","train","--check-resume-only",*train_args(root,name))
        from emu.training_config import TrainingConfig
        cfg=TrainingConfig.load(dest/"training_config.json")
        for name in STUDENTS:
            def train():
                if (root/"runs"/name/"scaffold_abort.json").exists():raise RuntimeError("Catastrophic stop requires review")
                if not (root/"evidence"/name/"training.json").is_file():
                    args=train_args(root,name)
                    call("-m","emu.cli","train","--check-resume-only",*args)
                    with timed_stage("train",name):call("-m","emu.cli","train",*args)
                freeze(root,name,commit)
            if not record(name,train):continue
            def exams():
                folder,cc,r=freeze(root,name,commit);exam(root,name,folder,cc,r,EXAM_SEEDS,speed=True)
            record(name+"-exam",exams)
        record("parent-s9801-exam",lambda:exam(root,"parent-s9801",dest,cfg,q,EXAM_SEEDS,speed=True))
        record("comparison",lambda:compare(root))
        status["current"]="package";status["all_successful"]=not status["failures"];atomic(path,status);archive(root)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--parent-root",type=Path,required=True);a=p.parse_args();go(a.root,a.parent_root)
if __name__=="__main__":main()
