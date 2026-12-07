"""Four real PPO continuations, independent final exams, no automatic promotion."""
import argparse,csv,json,os,traceback,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from emu.momentum_school import *
from scripts.ks150_abc_school import source,verify_model,root_checked,locked,call,write_new
from scripts.live_skill_pilot import publish_copy,require_files,preserve_unsealed,endpoint
from scripts.school_runtime import acceptance,logged_call
from scripts.studio_eta import timed_stage

def atomic(path,value):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)

def stage_parent(root,parent):
    if parent.name!=PARENT_STUDY:raise RuntimeError("Wrong consolidated parent folder")
    ev=parent/"evidence"/f"{PARENT_NAME}-at-{PARENT_STEP}"
    rec=read(ev/"training.json")
    if rec["source_commit"]!=SOURCE or rec["step"]!=PARENT_STEP or rec["checkpoint_sha256"]!=PARENT_CHECKPOINT or rec["artifact_sha256"]!=PARENT_ACTOR or rec["memory"]["sha256"]!=PARENT_MEMORY:
        raise RuntimeError("Parent receipt differs from original results")
    dest=root/"parents"/PARENT_NAME
    publish_copy(parent/"runs"/PARENT_NAME/"checkpoints"/"final.pkl",dest/"checkpoints"/"parent.pkl",PARENT_CHECKPOINT)
    publish_copy(ev/"training_config.json",dest/"training_config.json",rec["files"]["training_config.json"])
    publish_copy(ev/"actor.emupolicy",dest/"actor.emupolicy",PARENT_ACTOR)
    publish_copy(parent/"education"/PARENT_NAME/f"step-{PARENT_STEP}"/"demo.npz",root/"parents"/"demo.npz",PARENT_MEMORY)
    publish_copy(ev/"training.json",dest/"training.json",sha(ev/"training.json"))
    return dest

def train_args(root,name,parent):
    from emu.checkpoint_io import find_resume
    run=root/"runs"/name
    args=[*RECIPE,"--steps",str(TARGET),"--seed",str(SEED),"--run-dir",str(run)]
    if find_resume(run) is not None:args+=["--resume","auto"]
    else:args+=["--resume",str(parent/"checkpoints"/"parent.pkl"),
          "--research-parent-source",SOURCE,"--research-parent-sha256",PARENT_CHECKPOINT]
    return args

def prepare_memory(root,name,parent,commit):
    folder=root/"education"/name;seal=folder/"library.json"
    if seal.exists():
        q=read(seal)
        if q["source_commit"]!=commit or q["student"]!=name or sha(folder/"demo.npz")!=q["sha256"]:raise RuntimeError("Memory changed")
        return q
    preserve_unsealed(folder);folder.mkdir(parents=True)
    path=folder/"demo.npz";original=root/"parents"/"demo.npz"
    obs,act=load_memory(original);extra=0;discovery="not scheduled"
    if ARMS[name[0]]["fresh"]:
        search=root/"discovery"/"fresh-momentum"
        if not (search/"receipt.json").is_file():
            preserve_unsealed(search)
            logged_call(root/"discovery"/"search.log","-m","scripts.momentum_school_exam","--actor",parent/"actor.emupolicy","--hash",PARENT_ACTOR,"--output",search,"--discover")
        rec=read(search/"receipt.json")
        if rec["actor_sha256"]!=PARENT_ACTOR:raise RuntimeError("Foreign search source")
        require_files(search,rec["files"])
        no,na=load_memory(search/"demo.npz")
        extra=min(len(no),16384-len(obs))
        if extra:
            idx=np.linspace(0,len(no)-1,extra,dtype=int)
            obs=np.concatenate([obs,no[idx]]);act=np.concatenate([act,na[idx]])
            discovery="validated new trajectories"
        else:discovery="no successful discovery; D remains C-equivalent"
    if extra:np.savez_compressed(path,obs=obs,action=act)
    else:publish_copy(original,path,PARENT_MEMORY)
    q=dict(student=name,source_commit=commit,sha256=sha(path),rows=len(obs),new_rows=extra,discovery=discovery)
    write_new(seal,q);return q

def seal_student(root,name,commit):
    from emu.checkpoint_io import load_checkpoint
    from emu.training_config import TrainingConfig,training_sensor_contract
    from emu.policy_export import build_bundle,write_bundle,load_exported_actor_for_exam
    run=root/"runs"/name;folder=root/"evidence"/name;folder.mkdir(parents=True,exist_ok=True)
    cfg=TrainingConfig.load(run/"training_config.json");validate_recipe(cfg)
    ck=run/"checkpoints"/"final.pkl";payload=load_checkpoint(ck,expected_sensor_contract=training_sensor_contract(cfg))
    meta=payload["meta"];t=meta.get("movement_lab",{})
    mem=read(root/"education"/name/"library.json")
    if meta["step"]!=TARGET or meta["run_name"]!=name or meta["source_provenance"]["git_commit"]!=commit or meta["robot_model_sha256"]!=MODEL or t.get("schema")!=SCHEMA or t.get("library_sha256",{}).get("demo")!=mem["sha256"]:
        raise RuntimeError("Final learner identity mismatch")
    actor_path=folder/"actor.emupolicy";bundle=build_bundle(ck)
    if not actor_path.exists():
        tmp=actor_path.with_suffix(".partial");write_bundle(bundle,tmp);os.replace(tmp,actor_path)
    if read(actor_path)!=json.loads(json.dumps(bundle)):raise RuntimeError("Export differs")
    _,_,actor=load_exported_actor_for_exam(actor_path)
    files={}
    for p in [*(run/"live_skills").glob("*.jsonl"),*(run/n for n in ("training_config.json","run_meta.json","metrics.csv","performance.json","results_data.json"))]:
        if p.is_file():
            rel=str(p.relative_to(run));publish_copy(p,folder/rel,sha(p));files[rel]=sha(folder/rel)
    q=dict(source_commit=commit,student=name,step=TARGET,checkpoint_sha256=sha(ck),actor_source=actor["source"],artifact_sha256=actor["artifact_sha256"],treatment=t,memory=mem,files=files)
    if (folder/"training.json").exists():
        if read(folder/"training.json")!=q:raise RuntimeError("Final receipt changed")
    else:write_new(folder/"training.json",q)
    return q

def examine(root,name,folder,receipt):
    from emu.training_config import TrainingConfig
    cfg=TrainingConfig.load(folder/"training_config.json")
    for seed in EXAM_SEEDS:
        dest=root/("evidence" if seed==EXAM_SEEDS[0] else "secondary")/name
        endpoint(dest,folder/"actor.emupolicy",cfg,receipt["actor_source"],SimpleNamespace(exam_seed=seed))
    out=root/"speeds"/name
    if not (out/"receipt.json").exists():
        preserve_unsealed(out)
        logged_call(root/"speeds"/(name+".log"),"-m","scripts.momentum_school_exam","--actor",folder/"actor.emupolicy","--hash",receipt["artifact_sha256"],"--output",out)
    q=read(out/"receipt.json")
    if q["actor_sha256"]!=receipt["artifact_sha256"]:raise RuntimeError("Speed exam source mismatch")
    require_files(out,q["files"])

def archive(root,students=STUDENTS,result=RESULT):
    dest=root/result;tmp=dest.with_suffix(".partial");preserve_unsealed(tmp)
    from scripts.research_archive import AnalysisArchive
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        compact=AnalysisArchive(root,z)
        for p in (root/"study.json",root/"campaign-status.json"):
            compact.add(p)
        for kind in ("acceptance","education","discovery","evidence","secondary","speeds"):
            for p in sorted((root/kind).rglob("*")):
                if p.is_file() and p.suffix not in (".pkl",".emupolicy") and not any(".unsealed-" in x or x.endswith(".partial") for x in p.relative_to(root).parts):
                    compact.add(p)
        for name in students:
            for rel in ("console.log","run_meta.json","training_config.json","metrics.csv","scaffold_abort.json"):
                p=root/"runs"/name/rel
                if p.is_file():compact.add(p)
        compact.finish()
    os.replace(tmp,dest);print("UPLOAD READY:",dest,flush=True)

def go(root,parent,only_d=False):
    students=(STUDENTS[-1],) if only_d else STUDENTS
    result='results-momentum-school-d-retry-v1.zip' if only_d else RESULT
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
    root=root_checked(root);parent=parent.resolve();commit=source();verify_model()
    if root==parent or root in parent.parents or parent in root.parents:raise RuntimeError("Separate study required")
    root.mkdir(parents=True,exist_ok=True)
    spec=dict(schema=SCHEMA,source_commit=commit,parent_source=SOURCE,parent_checkpoint=PARENT_CHECKPOINT,parent_memory=PARENT_MEMORY,
        parent_step=PARENT_STEP,target=TARGET,students=list(students),arms=ARMS,worlds=WORLDS,rollout=ROLLOUT,
        total_additional_steps=(TARGET-PARENT_STEP)*len(students),heights_mm=list(HEIGHTS),exam_seeds=list(EXAM_SEEDS),speed_seeds=list(SPEED_SEEDS))
    with locked(root):
        if (root/"study.json").exists():
            if read(root/"study.json")!=spec:raise RuntimeError("Study registration changed")
        else:write_new(root/"study.json",spec)
        if (root/result).exists():print("UPLOAD READY:",root/result,flush=True);return
        dest=stage_parent(root,parent)
        path=root/"campaign-status.json";status=read(path) if path.exists() else dict(current=None,stages={},failures={})
        def record(key,fn):
            if status["stages"].get(key)=="complete":return True
            status["current"]=key;atomic(path,status)
            try:fn()
            except Exception as e:
                traceback.print_exc();status["stages"][key]="failed";status["failures"][key]=str(e);atomic(path,status);return False
            status["stages"][key]="complete";status["failures"].pop(key,None);atomic(path,status);return True
        # Check all exact resume contracts before GPU work.
        for name in students:
            if not (root/"evidence"/name/"training.json").exists():call("-m","emu.cli","train","--check-resume-only",*train_args(root,name,dest))
        status["current"]="acceptance";atomic(path,status);acceptance(root,commit,tall_school=True)
        for name in students:
            if not record(name+"-memory",lambda:prepare_memory(root,name,dest,commit)):continue
            def train():
                run=root/"runs"/name
                if (run/"scaffold_abort.json").exists():raise RuntimeError("Previous catastrophic stop requires review")
                if not (root/"evidence"/name/"training.json").exists():
                    with timed_stage("train",name):call("-m","emu.cli","train",*train_args(root,name,dest))
                    seal_student(root,name,commit)
            if not record(name,train):continue
            record(name+"-exam",lambda:examine(root,name,root/"evidence"/name,read(root/"evidence"/name/"training.json")))
        if not only_d:record("parent-exam",lambda:examine(root,"parent",dest,read(dest/"training.json")))
        # D retry compares to the original sealed parent exam on the same seeds.
        status["current"]="package";status["all_successful"]=not status["failures"];atomic(path,status);archive(root,students,result)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--parent-root",type=Path,required=True)
    p.add_argument("--only-d",action="store_true",help="Retry missing D from the exact original parent; never retrain A/B/C")
    a=p.parse_args();go(a.root,a.parent_root,a.only_d)
if __name__=="__main__":main()
