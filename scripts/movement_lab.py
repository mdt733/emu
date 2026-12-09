"""Unattended workday movement discovery and matched training campaign.

Fatal ancestry/setup failures stop the study. Once acceptance passes,
independent case failures are recorded and other cases continue. Final
ZIP contains available evidence plus explicit incomplete-case receipts.
"""
import argparse,csv,json,os,subprocess,time,zipfile,traceback
from pathlib import Path
from types import SimpleNamespace
from scripts.movement_lab_contract import *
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
        raise RuntimeError("V6 parent receipt mismatch")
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
        for folder in ("acceptance","discovery","parents","evidence","secondary"):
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

def go(root,parent):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
    commit=source();verify_model();root=root_checked(root);parent=Path(parent).expanduser().resolve()
    if root==parent or root in parent.parents or parent in root.parents or parent.name!=STUDY:
        raise ValueError("Separate registered V6 root required")
    prior=read(parent/"study.json")
    if prior.get("source_commit")!=SOURCE or prior.get("target")!=PARENT_STEP or not (parent/PARENT_RESULT).is_file():
        raise RuntimeError("Completed V6 study required")
    root.mkdir(parents=True,exist_ok=True)
    from emu.movement_search import GROUPS,SEARCH_ROUNDS,CANDIDATES,VALIDATION_SEEDS
    spec=dict(schema=SCHEMA,source_commit=commit,parent_source=SOURCE,model_sha256=MODEL,parent_root=str(parent),
        parent_step=PARENT_STEP,target=TARGET,worlds=WORLDS,rollout=ROLLOUT,updates=UPDATES,arms=ARMS,
        students=list(STUDENTS),parents={str(k):v for k,v in PARENTS.items()},
        exam_seeds=list(EXAM_SEEDS),result=RESULT,total_additional_steps=len(STUDENTS)*UPDATES*WORLDS*ROLLOUT,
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
        acceptance(root,commit)
        libraries={}
        for seed in SEEDS:
            folder=root/"discovery"/f"B-s{seed}"
            def discover():
                seal=folder/"library.json"
                if not seal.is_file():
                    preserve_unsealed(folder);folder.parent.mkdir(parents=True,exist_ok=True)
                    from scripts.ks150_abc_school import env_for,REPO
                    import sys
                    command=[sys.executable,"-m","scripts.movement_lab_search","--actor",str(parents[seed]/"actor.emupolicy"),"--seed",str(seed),"--output",str(folder)]
                    with (folder.parent/(folder.name+".log")).open("a") as log:
                        proc=subprocess.Popen(command,cwd=REPO,env=env_for(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                        for line in proc.stdout:
                            log.write(line);log.flush();print(line,end="",flush=True)
                        if proc.wait()!=0:raise subprocess.CalledProcessError(proc.returncode,command)
                q=read(seal)
                if q["actor_sha256"]!=PARENTS[seed]["actor"]:raise RuntimeError("Library actor changed")
                require_files(folder,q["files"])
                return q
            ok,q=record(f"discovery-{seed}",discover)
            libraries[seed]=q if ok else None
        from emu.training_config import TrainingConfig
        for seed in SEEDS:
            cfg=TrainingConfig.load(parents[seed]/"training_config.json")
            src=dict(git_commit=SOURCE,step=PARENT_STEP,seed=seed,robot_model_sha256=MODEL,run_name=f"B-s{seed}")
            for i,exam_seed in enumerate(EXAM_SEEDS):
                folder=root/("evidence" if i==0 else "secondary")/f"parent-s{seed}"
                record(f"parent-{seed}-{exam_seed}",lambda:endpoint(folder,parents[seed]/"actor.emupolicy",cfg,src,plan(exam_seed)))
        for name in STUDENTS:
            seed=int(name.rsplit("s",1)[1]);arm=name.split("-")[0]
            if libraries[seed] is None and (ARMS[arm]["demo_weight"] or ARMS[arm]["anchor_weight"]):
                status["stages"][name]="skipped";status["failures"][name]=dict(type="MissingLibrary",message="Discovery failed; dependent treatment not run")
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
        status["current"]="package"
        ok,count=record("comparison",lambda:compare(root))
        status["current"]="package";status["comparison_rows"]=count if ok else 0
        status["complete_students"]=sum(status["stages"].get(n)=="complete" for n in STUDENTS)
        status["complete_exams"]=sum((root/folder/n/"endpoint.json").is_file() for folder in ("evidence","secondary") for n in (*STUDENTS,*(f"parent-s{s}" for s in SEEDS)))
        status["all_successful"]=not status["failures"]
        atomic_json(status_path,status)
        (root/"README.md").write_text("Movement Discovery Lab. Read campaign-status.json first: archive does not imply every case completed.\n"
            "Search is bounded residual motion optimization, not autonomous actor mastery. Final frozen exams never use residuals, replay or extra commands.\n"
            "D/X replay rows may be zero when no verified movement was discovered; report inactive treatment.\n"
            "comparison.csv contains matched own-parent and A-control comparisons for both independent exam seeds.\n")
        archive(root)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--parent-root",type=Path,required=True)
    a=p.parse_args()
    with legacy_eta_monitor(a.root):go(a.root,a.parent_root)

if __name__=="__main__":main()
