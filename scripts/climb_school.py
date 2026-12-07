"""Unattended workday movement discovery and matched training campaign.

Fatal ancestry/setup failures stop the study. Once acceptance passes,
independent case failures are recorded and other cases continue. Final
ZIP contains available evidence plus explicit incomplete-case receipts.
"""
import argparse,csv,json,os,subprocess,time,zipfile,traceback
from pathlib import Path
from types import SimpleNamespace
from scripts.climb_school_contract import *
from scripts.specialist_lab_contract import TEACHERS as REVERSE_TEACHERS
from scripts.specialist_lab import logged_call, speed_exam
from scripts.ks150_abc_school import source,verify_model,root_checked,locked,call,write_new
from scripts.live_skill_pilot import (scaffold_plan,publish_copy,require_files,preserve_unsealed,
    endpoint,live_coverage,_exam_cells,timed_stage)
from scripts.studio_bridge import legacy_eta_monitor

def plan(seed=EXAM_SEEDS[0]):
    return SimpleNamespace(name="scaffold",parent_step=PARENT_STEP,target=TARGET,
                           profile="scaffold-transfer",exam_seed=seed)

def stage_parent(root,parent,seed):
    pin=PARENTS[seed];name=f"B-s{seed}"
    old=parent/"runs"/name;ev=parent/"evidence"/name
    training=read(ev/"training.json");ep=read(ev/"endpoint.json")
    if (training.get("source_commit")!=SOURCE or training.get("step")!=PARENT_STEP
        or training.get("seed")!=seed or training.get("checkpoint_sha256")!=pin["checkpoint"]
        or training.get("artifact_sha256")!=pin["actor"]
        or training.get("files",{}).get("training_config.json")!=pin["config"]
        or ep.get("artifact_sha256")!=pin["actor"] or ep.get("actor_source")!=training.get("actor_source")):
        raise RuntimeError("V2 B parent receipt mismatch")
    dest=root/"parents"/name
    publish_copy(old/"checkpoints"/"final.pkl",dest/"checkpoints"/"parent.pkl",pin["checkpoint"])
    publish_copy(old/"training_config.json",dest/"training_config.json",pin["config"])
    publish_copy(ev/"actor.emupolicy",dest/"actor.emupolicy",pin["actor"])
    publish_copy(ev/"training.json",dest/"stage.json",sha(ev/"training.json"))
    return dest

def train_args(root,name,parent):
    from emu.checkpoint_io import find_resume
    seed=int(name.rsplit("s",1)[1]);run=root/"runs"/name
    old=scaffold_plan();flags=dict(old.arms)["A"][:-1]+("scaffold-transfer",)
    args=[*old.common,*flags,"--seed",str(seed),"--steps",str(TARGET),"--run-dir",str(run)]
    if find_resume(run) is not None:
        args+=["--resume","auto"]
    else:
        args+=["--resume",str(parent/"checkpoints"/"parent.pkl"),
            "--research-parent-source",SOURCE,"--research-parent-sha256",PARENTS[seed]["checkpoint"]]
    return args

def acceptance(root,commit):
    seal=root/"acceptance"/"combined.json"
    args=["-m","scripts.smoke_gpu_carpet","--worlds","4096","--device","cuda","--prisms","--ppo",
          "--full-update","--stair-survival-curriculum","--live-recovery-smoke","--live-uphill-smoke",
          "--benchmark-updates","12","--uphill-profile","scaffold-transfer",
          "--recovery-reference-share",".50","--recovery-practice-share",".25"]
    variants=[args,args+["--movement-lab-smoke"]]
    want=dict(source_commit=commit,args=args,variants=variants)
    if seal.exists():
        if read(seal)!=want:raise RuntimeError("Acceptance receipt changed")
        return
    seal.parent.mkdir(exist_ok=True)
    print("PRECHECK: both mature lesson families, 12 updates",flush=True)
    with timed_stage("acceptance","study"):
        for variant in variants:call(*variant)
    write_new(seal,want)

def seal_student(root,name,parent,commit):
    from emu.checkpoint_io import load_checkpoint
    from emu.training_config import TrainingConfig,training_sensor_contract
    from emu.policy_export import build_bundle,write_bundle,load_exported_actor_for_exam
    from emu.adaptive_scaffold import AdaptiveScaffold
    run=root/"runs"/name;out=root/"evidence"/name;seed=int(name.rsplit("s",1)[1])
    cfg=TrainingConfig.load(run/"training_config.json")
    matching_recipe(TrainingConfig.load(parent/"training_config.json"),cfg)
    ck=run/"checkpoints"/"final.pkl"
    payload=load_checkpoint(ck,expected_sensor_contract=training_sensor_contract(cfg))
    meta=payload["meta"]
    settings,_=training_options(cfg)
    if (meta["step"]!=TARGET or meta["run_name"]!=name or meta["source_provenance"]["git_commit"]!=commit
        or meta["robot_model_sha256"]!=MODEL or meta.get("movement_lab")!=settings):
        raise RuntimeError("Final movement learner identity differs")
    prior=load_checkpoint(parent/"checkpoints"/"parent.pkl",expected_sensor_contract=training_sensor_contract(cfg))
    initial=validate_lab_parent(cfg,parent/"checkpoints"/"parent.pkl",prior["meta"]).state_dict(PARENT_STEP)
    final=AdaptiveScaffold.from_state_dict(meta["adaptive_scaffold_teacher"],TARGET).state_dict(TARGET)
    rm=read(run/"run_meta.json")
    if rm.get("movement_lab")!=settings or rm.get("effective_ppo_minibatches")!=16:
        raise RuntimeError("Movement lab treatment metadata missing")
    coverage=live_coverage(run,commit,plan(),"scaffold-transfer")
    if not any(g["start_step"]==PARENT_STEP for g in coverage["segments"]):
        raise RuntimeError("Missing original learning start")
    out.mkdir(parents=True,exist_ok=True);actor_path=out/"actor.emupolicy"
    bundle=build_bundle(ck)
    if not actor_path.exists():
        tmp=actor_path.with_suffix(".partial");write_bundle(bundle,tmp);os.replace(tmp,actor_path)
    if read(actor_path)!=json.loads(json.dumps(bundle)):
        raise RuntimeError("Actor export differs from final checkpoint")
    _,_,actor=load_exported_actor_for_exam(actor_path)
    files={}
    for p in sorted((run/"live_skills").glob("*.jsonl")):
        rel="live_skills/"+p.name;publish_copy(p,out/rel,sha(p));files[rel]=sha(out/rel)
    for rel in ("training_config.json","run_meta.json","metrics.csv","performance.json","results_data.json"):
        if (run/rel).is_file():
            publish_copy(run/rel,out/rel,sha(run/rel));files[rel]=sha(out/rel)
    receipt=dict(source_commit=commit,seed=seed,arm=name.split("-")[0],step=TARGET,
        parent_sha256=PARENTS[seed]["checkpoint"],checkpoint_sha256=sha(ck),
        actor_source=actor["source"],artifact_sha256=actor["artifact_sha256"],
        treatment=settings,teacher_initial=initial,teacher_final=final,
        live_coverage=coverage,files=files)
    seal=out/"training.json"
    if seal.exists():
        if read(seal)!=receipt:raise RuntimeError("Training receipt changed")
    else:write_new(seal,receipt)
    return cfg,actor_path,actor["source"]

def atomic_json(path,value):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)

def compare(root):
    rows=[]
    for seed in SEEDS:
        for exam_seed in EXAM_SEEDS:
            base=root/("evidence" if exam_seed==EXAM_SEEDS[0] else "secondary")/f"parent-s{seed}"/"endpoint.json"
            if not base.exists():continue
            baseline,runtime=_exam_cells(read(base),exam_seed)
            final={}
            for arm in ARMS:
                p=base.parent.parent/f"{arm}-s{seed}"/"endpoint.json"
                if p.exists():
                    cells,rt=_exam_cells(read(p),exam_seed)
                    if rt!=runtime or set(cells)!=set(baseline):raise RuntimeError("Unmatched exam contract")
                    final[arm]=cells
            for key,(k,n) in sorted(baseline.items()):
                for arm,cells in final.items():
                    v,denom=cells[key]
                    if denom!=n:raise RuntimeError("Unmatched exam denominator")
                    control=final.get("A",{}).get(key)
                    rows.append(dict(training_seed=seed,exam_seed=exam_seed,arm=arm,exam=key[0],task=key[1],
                        gate=key[2],attempts=n,parent_pass=k,final_pass=v,
                        change_pp=round(100*(v-k)/n,6),
                        A_pass="" if control is None else control[0],
                        minus_A_pp="" if control is None else round(100*(v-control[0])/n,6)))
    if rows:
        with (root/"comparison.csv").open("w",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return len(rows)

def archive(root):
    result=root/RESULT;tmp=result.with_suffix(".partial");preserve_unsealed(tmp)
    # All new recorded raw movement traces and learning evidence, but no
    # checkpoint binaries or policy copies. Include failures and unsealed
    # logs without treating their contents as validated outcomes.
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in ("study.json","campaign-status.json","comparison.csv","README.md"):
            p=root/name
            if p.is_file():z.write(p,name)
        for folder in ("acceptance","discovery","parents","evidence","secondary","speeds"):
            for p in sorted((root/folder).rglob("*")):
                if not p.is_file() or p.suffix in (".pkl",".emupolicy") or any(".unsealed-" in part or part.endswith(".partial") for part in p.relative_to(root).parts):
                    continue
                z.write(p,str(p.relative_to(root)))
        for name in STUDENTS:
            for rel in ("console.log","run_meta.json","training_config.json","metrics.csv","scaffold_abort.json"):
                p=root/"runs"/name/rel
                if p.is_file():z.write(p,str(p.relative_to(root)))
    os.replace(tmp,result)
    print("UPLOAD READY:",result,flush=True)


def build_faculty(root,parent):
    import numpy as np
    from scripts.reverse_specialist import records
    folder=root/"discovery"/"faculty";seal=folder/"library.json"
    if seal.is_file():
        q=read(seal);require_files(folder,q["files"]);return q
    preserve_unsealed(folder);folder.mkdir(parents=True)
    prior=parent/"discovery"/"faculty"
    if sha(prior/"library.json")!=FACULTY_SEAL:raise RuntimeError("Original faculty receipt changed")
    publish_copy(prior/"demo.npz",folder/"base.npz",DEMO_PIN)
    with np.load(folder/"base.npz",allow_pickle=False) as z:
        obs=z["obs"].copy();act=z["action"].copy()
    if len(obs)!=7944:raise RuntimeError("Wrong original demonstration size")
    new=[];rows=[]
    for seed in SEEDS:
        name=f"B-s{seed}";src=root/"discovery"/name
        if not (src/"library.json").exists():continue
        q=read(src/"library.json")
        if q["actor_sha256"]!=PARENTS[seed]["actor"]:raise RuntimeError("Wrong new search actor")
        require_files(src,q["files"])
        for x in records(src):
            new.append((x["obs"],x["action"]));rows.append(dict(teacher=name,seed=x["seed"],world=x["world"],height_mm=x["height_mm"],frames=x["frames"].tolist()))
    if new:
        nobs=np.concatenate([x[0] for x in new]);nact=np.concatenate([x[1] for x in new])
        n=min(MAX_ROWS-len(obs),len(nobs));idx=np.linspace(0,len(nobs)-1,n,dtype=int)
        obs2=np.concatenate([obs,nobs[idx]]);act2=np.concatenate([act,nact[idx]])
    else:obs2,act2=obs,act
    np.savez_compressed(folder/"expanded.npz",obs=obs2,action=act2)
    atomic_json(folder/"sources.json",rows)
    q=dict(parent_source=SOURCE,base_sha256=DEMO_PIN,base_rows=len(obs),expanded_rows=len(obs2),
        files={p.name:sha(p) for p in folder.iterdir() if p.is_file()})
    write_new(seal,q);print("CLIMB FACULTY",q["base_rows"],"->",q["expanded_rows"],flush=True);return q

def go(root,parent):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
    commit=source();verify_model();root=root_checked(root);parent=Path(parent).expanduser().resolve()
    if root==parent or root in parent.parents or parent in root.parents or parent.name!=STUDY:
        raise ValueError("Separate registered V2 root required")
    prior=read(parent/"study.json")
    if prior.get("source_commit")!=SOURCE or prior.get("target")!=PARENT_STEP or not (parent/PARENT_RESULT).is_file():
        raise RuntimeError("V2 study archive required")
    root.mkdir(parents=True,exist_ok=True)
    from emu.movement_search import GROUPS,SEARCH_ROUNDS,CANDIDATES,VALIDATION_SEEDS
    spec=dict(schema=SCHEMA,source_commit=commit,parent_source=SOURCE,model_sha256=MODEL,parent_root=str(parent),
        parent_step=PARENT_STEP,target=TARGET,worlds=WORLDS,rollout=ROLLOUT,updates=UPDATES,arms=ARMS,
        students=list(STUDENTS),parents={str(k):v for k,v in PARENTS.items()},
        exam_seeds=list(EXAM_SEEDS),result=RESULT,total_additional_steps=len(STUDENTS)*UPDATES*WORLDS*ROLLOUT,
        base_faculty=FACULTY_SEAL,reverse_seals=REVERSE_SEALS,
        search=dict(groups=[list(g) for g in GROUPS],rounds=SEARCH_ROUNDS,candidates=CANDIDATES,validation_seeds=list(VALIDATION_SEEDS)))
    with locked(root):
        if (root/"study.json").exists():
            if read(root/"study.json")!=spec:raise RuntimeError("Movement lab registration changed")
        else:write_new(root/"study.json",spec)
        if (root/RESULT).exists():
            print("UPLOAD READY:",root/RESULT,flush=True);return
        status_path=root/"campaign-status.json"
        status=read(status_path) if status_path.exists() else dict(stages={},failures={},current=None)
        def record(key,fn):
            status["current"]=key;atomic_json(status_path,status)
            try:
                value=fn()
            except Exception as e:
                traceback.print_exc()
                status["failures"][key]=dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc())
                status["stages"][key]="failed";atomic_json(status_path,status)
                print("LAB CASE FAILED:",key,str(e),flush=True)
                return False,None
            status["failures"].pop(key,None);status["stages"][key]="complete"
            atomic_json(status_path,status)
            return True,value
        # Exact production CLI validation before any GPU work.
        with timed_stage("setup","study"):
            parents={s:stage_parent(root,parent,s) for s in SEEDS}
            for name in STUDENTS:
                seed=int(name.rsplit("s",1)[1])
                call("-m","emu.cli","train","--check-resume-only",*train_args(root,name,parents[seed]))
        prior=parent/"discovery"/"faculty"
        if sha(prior/"library.json")!=FACULTY_SEAL or sha(prior/"demo.npz")!=DEMO_PIN:raise RuntimeError("Original faculty hash mismatch")
        for name,digest in REVERSE_SEALS.items():
            if sha(parent/"discovery"/name/"library.json")!=digest:raise RuntimeError("Reverse source receipt changed")
            if sha(parent/"parents"/name/"actor.emupolicy")!=REVERSE_TEACHERS[name]["actor"]:raise RuntimeError("Reverse source actor changed")
        acceptance(root,commit)
        for seed in SEEDS:
            name=f"B-s{seed}";folder=root/"discovery"/name
            def discover():
                if not (folder/"library.json").is_file():
                    preserve_unsealed(folder);folder.parent.mkdir(parents=True,exist_ok=True)
                    logged_call(root/"discovery"/(name+"-search.log"),"-m","scripts.movement_lab_search",
                        "--actor",parents[seed]/"actor.emupolicy","--seed",seed,"--teacher-name",name,"--output",folder)
                q=read(folder/"library.json")
                if q["actor_sha256"]!=PARENTS[seed]["actor"]:raise RuntimeError("New discovery actor differs")
                require_files(folder,q["files"]);return q
            record("discovery-"+name,discover)
        ok,faculty=record("faculty",lambda:build_faculty(root,parent))
        if not ok:raise RuntimeError("No authenticated base faculty")
        from emu.training_config import TrainingConfig
        for seed in SEEDS:
            cfg=TrainingConfig.load(parents[seed]/"training_config.json")
            src=dict(git_commit=SOURCE,step=PARENT_STEP,seed=seed,robot_model_sha256=MODEL,run_name=f"B-s{seed}")
            for i,exam_seed in enumerate(EXAM_SEEDS):
                folder=root/("evidence" if i==0 else "secondary")/f"parent-s{seed}"
                record(f"parent-{seed}-{exam_seed}",lambda:endpoint(folder,parents[seed]/"actor.emupolicy",cfg,src,plan(exam_seed)))
            record(f"parent-{seed}-speeds",lambda:speed_exam(root,f"parent-s{seed}",parents[seed]/"actor.emupolicy",PARENTS[seed]["actor"]))
        for name in STUDENTS:
            seed=int(name.rsplit("s",1)[1]);arm=name.split("-")[0]
            if ARMS[arm]["expand"] and faculty["expanded_rows"]<=faculty["base_rows"]:
                status["stages"][name]="skipped";status["failures"][name]=dict(type="MissingLibrary",message="No new validated demonstrations")
                atomic_json(status_path,status);continue
            def train():
                if (root/"runs"/name/"scaffold_abort.json").is_file():
                    raise RuntimeError("Catastrophic stop previously recorded; refusing automatic resume")
                print(f"STUDENT {name}: {PARENT_STEP:,} -> {TARGET:,}",flush=True)
                with timed_stage("train",name):
                    call("-m","emu.cli","train",*train_args(root,name,parents[seed]))
                    return seal_student(root,name,parents[seed],commit)
            ok,value=record(name,train)
            if not ok:continue
            cfg,policy,src=value
            for i,exam_seed in enumerate(EXAM_SEEDS):
                folder=root/("evidence" if i==0 else "secondary")/name
                record(f"{name}-{exam_seed}",lambda:endpoint(folder,policy,cfg,src,plan(exam_seed)))
            record(f"{name}-speeds",lambda:speed_exam(root,name,policy,sha(policy)))
        # Independent retry after the main line, never a prerequisite for it.
        for name,digest in REVERSE_SEALS.items():
            folder=root/"discovery"/("reverse-"+name);src=parent/"discovery"/name
            def backwards():
                if sha(src/"library.json")!=digest:raise RuntimeError("Reverse source receipt changed")
                if not (folder/"library.json").is_file():
                    preserve_unsealed(folder)
                    logged_call(root/"discovery"/(name+"-reverse.log"),"-m","scripts.reverse_specialist",
                        "--actor",parent/"parents"/name/"actor.emupolicy","--teacher",name,"--library",src,"--output",folder)
                q=read(folder/"library.json");require_files(folder,q["files"]);return q
            record("reverse-"+name,backwards)
        status["current"]="package"
        ok,count=record("comparison",lambda:compare(root))
        status["current"]="package";status["comparison_rows"]=count if ok else 0
        status["complete_students"]=sum(status["stages"].get(n)=="complete" for n in STUDENTS)
        status["complete_exams"]=sum((root/folder/n/"endpoint.json").is_file() for folder in ("evidence","secondary") for n in (*STUDENTS,*(f"parent-s{s}" for s in SEEDS)))
        status['complete_speed_exams']=sum((root/'speeds'/n/'receipt.json').is_file() for n in (*STUDENTS,*(f'parent-s{s}' for s in SEEDS)))
        status["all_successful"]=not status["failures"]
        atomic_json(status_path,status)
        (root/"README.md").write_text("Targeted Climb School V1. Read campaign-status.json first. A: exact original B demonstration library; B: original + new targeted examples from B parents. Same PPO and clearance. Independent reverse retry after main training; no dependency on reverse output. Speed exam replays are recorded in the same scan as scored results.\\n")
        archive(root)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--parent-root",type=Path,required=True)
    a=p.parse_args()
    with legacy_eta_monitor(a.root):go(a.root,a.parent_root)

if __name__=="__main__":main()
