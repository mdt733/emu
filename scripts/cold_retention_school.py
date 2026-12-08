"""Default consolidated cold school: one fresh learner, reusable movement memory.

The same production trainer is used throughout. No inherited actor or optimizer.
Search is outside the training process, after a sealed completed stage; the
final held-out exam never supplies learning data. Earlier research stays intact.
"""
import argparse,csv,json,os,zipfile,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from emu.cold_retention_school import *
from scripts.consolidated_school import install_faculty,verify_faculty,faculty_path
from scripts.research_archive import AnalysisArchive
from scripts.ks150_abc_school import source,verify_model,root_checked,locked,call,write_new
from scripts.live_skill_pilot import publish_copy,require_files,preserve_unsealed,endpoint,live_coverage,_exam_cells,timed_stage
from scripts.school_runtime import logged_call,acceptance
from scripts.studio_bridge import legacy_eta_monitor

def atomic(path,value):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)
def plan(step,seed=EXAM_SEEDS[0]):
    return SimpleNamespace(name="scaffold",parent_step=0,target=step,profile="scaffold-transfer",exam_seed=seed,practice_at=practice_at)
def args_for(root,name,target):
    from emu.checkpoint_io import find_resume
    run=root/"runs"/name
    args=[*RECIPE,"--seed",name.split("-s")[1],"--steps",str(target),"--run-dir",str(run)]
    if find_resume(run) is not None:args+=["--resume","auto"]
    return args

def stage_memory(root,parent,name,target,commit):
    idx=STAGES.index(target);start=STAGES[idx-1] if idx else 0
    folder=library_folder(root,name,target);seal=folder/"library.json"
    if seal.is_file():
        q=read(seal)
        if q["student"]!=name or q["target"]!=target or q["source_commit"]!=commit or sha(folder/"demo.npz")!=q["sha256"] or sha(folder/"anchor.npz")!=q["anchor_sha256"]:raise RuntimeError("Sealed education changed")
        return q
    preserve_unsealed(folder);folder.mkdir(parents=True)
    path=folder/"demo.npz";ap=folder/"anchor.npz"
    ledger={x:None for x in FAMILIES}
    ao=np.zeros((len(FAMILIES),ANCHOR_ROWS,360),np.float32);aa=np.zeros((len(FAMILIES),ANCHOR_ROWS,6),np.float32)
    if idx:publish_copy(verify_faculty(faculty_path(root)),path,HISTORICAL_DEMO)
    else:np.savez_compressed(path,obs=np.empty((0,360),np.float32),action=np.empty((0,6),np.float32))
    if idx:
        prior=library_folder(root,name,start);old=read(prior/"library.json")
        if sha(prior/"anchor.npz")!=old["anchor_sha256"]:raise RuntimeError("Prior earned knowledge changed")
        ao,aa=anchor_arrays(prior/"anchor.npz");ledger=old["ledger"]
    candidate=None
    if idx>=2:
        prev=stage_folder(root,name,start);receipt=read(prev/"training.json")
        if receipt["student"]!=name or receipt["step"]!=start or receipt["source_commit"]!=commit:raise RuntimeError("Foreign teaching actor")
        src=root/"knowledge"/name/str(start)
        if not (src/"library.json").is_file():
            preserve_unsealed(src)
            logged_call(src.parent/(str(start)+".log"),"-m","scripts.retention_anchors","--actor",prev/"actor.emupolicy","--hash",receipt["artifact_sha256"],"--output",src,"--source",commit,"--allow-partial")
        q=read(src/"library.json")
        if q["actor_sha256"]!=receipt["artifact_sha256"] or q["source_commit"]!=commit or sha(src/"anchor.npz")!=q["sha256"] or sha(src/"anchor_worlds.csv")!=q["worlds_sha256"]:raise RuntimeError("Candidate memory receipt differs")
        no,na=anchor_arrays(src/"anchor.npz")
        with (src/"anchor_worlds.csv").open(newline="") as f:rows=list(csv.DictReader(f))
        candidates={}
        for family in FAMILIES:
            rr=[r for r in rows if r["family"]==family]
            if not rr:raise RuntimeError("Missing knowledge-screen family")
            good=[r for r in rr if int(r["eligible"])==1]
            candidates[family]=dict(score=len(good)/len(rr),successful_seeds=len({r["seed"] for r in good}))
        updated=select_ledger(ledger,candidates,start,receipt["artifact_sha256"])
        for i,family in enumerate(FAMILIES):
            if updated[family]!=ledger[family]:ao[i]=no[i];aa[i]=na[i]
        ledger=updated;candidate=candidates
    np.savez_compressed(ap,obs=ao,mean=aa)
    q=dict(schema=SCHEMA,source_commit=commit,student=name,start=start,target=target,kind=EDUCATION,
      sha256=sha(path),rows=HISTORICAL_ROWS if idx else 0,anchor_sha256=sha(ap),ledger=ledger,candidate=candidate)
    write_new(seal,q);print("SCHOOL KNOWLEDGE",name,target,[x for x in FAMILIES if ledger[x] is not None],flush=True);return q

def seal_stage(root,name,target,commit):
    from emu.checkpoint_io import load_checkpoint
    from emu.training_config import TrainingConfig,training_sensor_contract
    from emu.policy_export import build_bundle,write_bundle,load_exported_actor_for_exam
    from emu.adaptive_scaffold import AdaptiveScaffold
    run=root/"runs"/name;out=stage_folder(root,name,target);out.mkdir(parents=True,exist_ok=True)
    cfg=TrainingConfig.load(run/"training_config.json")
    validate_recipe(cfg)
    ck=run/"checkpoints"/"final.pkl";payload=load_checkpoint(ck,expected_sensor_contract=training_sensor_contract(cfg))
    meta=payload["meta"];t=meta.get("movement_lab",{})
    mem=read(library_folder(root,name,target)/"library.json")
    if (cfg.steps!=target or cfg.envs!=WORLDS or cfg.seed!=int(name.split("-s")[1]) or cfg.skill_uphill_profile!="scaffold-transfer"
        or meta["step"]!=target or meta["run_name"]!=name or meta["source_provenance"]["git_commit"]!=commit
        or meta["robot_model_sha256"]!=MODEL or t.get("schema")!=SCHEMA or t.get("stage_target")!=target
        or t.get("library_sha256",{}).get("demo")!=mem["sha256"] or t.get("replay_rows",{}).get("demo")!=mem["rows"] or t.get("library_sha256",{}).get("anchor")!=mem["anchor_sha256"] or t.get("ledger")!=mem["ledger"]):
        raise RuntimeError("Cold stage identity mismatch")
    rm=read(run/"run_meta.json")
    if rm.get("effective_ppo_minibatches")!=16 or rm.get("movement_lab")!=t:raise RuntimeError("Training recipe mismatch")
    ancestor=rm.get("ancestor_checkpoint_path")
    if ancestor and Path(ancestor).resolve().parent!=(run/"checkpoints").resolve():raise RuntimeError("Foreign learner ancestry")
    if rm.get("ancestor_checkpoint_source") not in (None,commit):raise RuntimeError("Foreign learner source")
    teacher=AdaptiveScaffold.from_state_dict(meta["adaptive_scaffold_teacher"],target).state_dict(target)
    actor_path=out/"actor.emupolicy";bundle=build_bundle(ck)
    if not actor_path.is_file():
        tmp=actor_path.with_suffix(".partial");write_bundle(bundle,tmp);os.replace(tmp,actor_path)
    if read(actor_path)!=json.loads(json.dumps(bundle)):raise RuntimeError("Stage export differs")
    _,_,actor=load_exported_actor_for_exam(actor_path)
    files={}
    for n in ("training_config.json","run_meta.json","metrics.csv","performance.json","results_data.json"):
        if (run/n).is_file():publish_copy(run/n,out/n,sha(run/n));files[n]=sha(out/n)
    # Final coverage checks all stages, including assistance/dose counts.
    if target==TARGET:
        coverage=live_coverage(run,commit,plan(target),"scaffold-transfer")
        if not any(g["start_step"]==0 for g in coverage["segments"]):raise RuntimeError("No cold observation lineage")
        for p in sorted((run/"live_skills").glob("*.jsonl")):
            rel="live_skills/"+p.name;publish_copy(p,out/rel,sha(p));files[rel]=sha(out/rel)
    else:coverage=None
    receipt=dict(schema=SCHEMA,student=name,step=target,source_commit=commit,checkpoint_sha256=sha(ck),actor_source=actor["source"],
        artifact_sha256=actor["artifact_sha256"],treatment=t,teacher=teacher,initialization="random_then_own_stages",
        memory=mem,live_coverage=coverage,files=files)
    write_new(out/"training.json",receipt);return receipt

def completed_stage(root,name,step,commit):
    out=stage_folder(root,name,step);p=out/"training.json"
    if not p.is_file():return False
    q=read(p)
    if q["student"]!=name or q["step"]!=step or q["source_commit"]!=commit or sha(out/"actor.emupolicy")!=q["artifact_sha256"]:raise RuntimeError("Sealed stage changed")
    require_files(out,q["files"]);return True

def exam(root,name,step,seed):
    from emu.training_config import TrainingConfig
    src=stage_folder(root,name,step);q=read(src/"training.json")
    folder=root/("secondary" if seed==EXAM_SEEDS[1] else "evidence")/(name if step==TARGET else f"{name}-at-{step}")
    cfg=TrainingConfig.load(src/"training_config.json")
    return endpoint(folder,src/"actor.emupolicy",cfg,q["actor_source"],plan(step,seed))

def speed_panel(root,name,commit):
    src=stage_folder(root,name,TARGET);q=read(src/"training.json")
    folder=root/"speeds"/name
    if not (folder/"receipt.json").is_file():
        preserve_unsealed(folder);folder.parent.mkdir(parents=True,exist_ok=True)
        logged_call(root/"speeds"/(name+".log"),"-m","scripts.momentum_school_exam","--actor",src/"actor.emupolicy",
            "--hash",q["artifact_sha256"],"--output",folder,"--exam-seeds",*SPEED_SEEDS)
    rec=read(folder/"receipt.json")
    if rec["actor_sha256"]!=q["artifact_sha256"] or rec["seeds"]!=list(SPEED_SEEDS):raise RuntimeError("Wrong speed panel")
    require_files(folder,rec["files"]);return rec

def evaluate_release(root,status):
    rows=[];summary=[]
    for name in STUDENTS:
        for step in STAGES[1:]:
            for seed in (EXAM_SEEDS if step==TARGET else (9930,)):
                folder=root/("secondary" if seed==EXAM_SEEDS[1] else "evidence")/(name if step==TARGET else f"{name}-at-{step}")
                if not (folder/"endpoint.json").is_file():continue
                receipt=read(folder/"endpoint.json");require_files(folder,receipt["files"])
                cells,_=_exam_cells(receipt,seed)
                for key,(k,n) in sorted(cells.items()):rows.append(dict(student=name,step=step,exam_seed=seed,exam=key[0],task=key[1],gate=key[2],passes=k,attempts=n))
                for family in ("command","control","transition","slope","step","resilience"):
                    values=[v for k,v in cells.items() if k[0]=="pulse" and k[2]=="mission" and k[1].startswith(family+"/")]
                    n=sum(v[1] for v in values);k=sum(v[0] for v in values)
                    if n:summary.append(dict(student=name,step=step,exam_seed=seed,family=family,passes=k,attempts=n,rate=k/n))
    for file,table in (("comparison.csv",rows),("school-progress.csv",summary)):
        if table:
            tmp=root/(file+".tmp")
            with tmp.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
            os.replace(tmp,root/file)
    paired=[]
    for family in sorted({r["family"] for r in summary}):
        def pooled(name):
            v=[r for r in summary if r["student"]==name and r["step"]==TARGET and r["family"]==family]
            if {r["exam_seed"] for r in v}!=set(EXAM_SEEDS):return None
            return sum(r["passes"] for r in v)/sum(r["attempts"] for r in v)
        a,b=map(pooled,STUDENTS)
        if a is not None and b is not None:paired.append(dict(family=family,A=a,B=b,delta_pp=100*(b-a)))
    tall=[]
    for h in (48,60,80,100):
        rates=[]
        for name in STUDENTS:
            p=root/"speeds"/name/"worlds.csv"
            if not p.is_file():break
            with p.open(newline="") as f:rr=[r for r in csv.DictReader(f) if int(r["height_mm"])==h and float(r["vx_mps"])>=.25]
            if len(rr)!=98 or {int(r["seed"]) for r in rr}!=set(SPEED_SEEDS):raise RuntimeError("Incomplete speed comparison")
            rates.append(sum(all(int(r[k]) for k in ("trace_safe","survived","traversed_5frame")) for r in rr)/len(rr))
        if len(rates)==2:tall.append(dict(height_mm=h,A=rates[0],B=rates[1],delta_pp=100*(rates[1]-rates[0])))
    atomic(root/"qualification.json",dict(cold_start=True,paired_final=paired,tall_steps=tall,complete=len(paired)==6 and len(tall)==4,automatic_promotion=False,
      note="One matched random seed is a screen, not reproducible qualification. Repeat winning curriculum on independent seeds. See raw signed and speed trials."))

def archive(root):
    dest=root/RESULT;tmp=dest.with_suffix(".partial");preserve_unsealed(tmp)
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        a=AnalysisArchive(root,z)
        for n in ("study.json","campaign-status.json","qualification.json","comparison.csv","school-progress.csv"):
            if (root/n).is_file():a.add(root/n)
        for kind in ("acceptance","education","knowledge","evidence","secondary","speeds"):
            for p in sorted((root/kind).rglob("*")):
                if p.is_file() and p.suffix not in (".pkl",".emupolicy") and not any(".unsealed-" in x or x.endswith(".partial") for x in p.relative_to(root).parts):a.add(p)
        for n in STUDENTS:
            for rel in ("run_meta.json","training_config.json","metrics.csv","scaffold_abort.json"):
                p=root/"runs"/n/rel
                if p.is_file():a.add(p)
        a.finish()
    os.replace(tmp,dest);print("UPLOAD READY:",dest,flush=True)

def go(root,parent):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
    commit=source();verify_model();root=root_checked(root);parent=Path(parent).expanduser().resolve()
    if root==parent or root in parent.parents or parent in root.parents:raise ValueError("Separate study root required")
    root.mkdir(parents=True,exist_ok=True)
    spec=dict(schema=SCHEMA,source_commit=commit,model_sha256=MODEL,recipe=list(RECIPE),stages=list(STAGES),students=list(STUDENTS),
        education=EDUCATION,worlds=WORLDS,rollout=ROLLOUT,target=TARGET,parent_step=0,exam_seeds=list(EXAM_SEEDS),speed_seeds=list(SPEED_SEEDS),
        practice_heights_mm=[list(h) for h in PRACTICE_HEIGHTS_MM],goals=GOALS,recipe_sha256=RECIPE_SHA256,mature_guard_start=MATURE_GUARD_START,historical_demo_sha256=HISTORICAL_DEMO,historical_root=str(parent),initialization="random",total_steps=TARGET*len(STUDENTS))
    with locked(root):
        if (root/"study.json").is_file():
            if read(root/"study.json")!=spec:raise RuntimeError("Study registration changed")
        else:write_new(root/"study.json",spec)
        if (root/RESULT).is_file():print("UPLOAD READY:",root/RESULT,flush=True);return
        path=root/"campaign-status.json";status=read(path) if path.is_file() else dict(stages={},failures={},current=None)
        def record(key,fn):
            status.update(current=key);atomic(path,status)
            try:value=fn()
            except Exception as e:
                traceback.print_exc();status["stages"][key]="failed";status["failures"][key]=dict(message=str(e),traceback=traceback.format_exc());atomic(path,status);return False,None
            status["stages"][key]="complete";status["failures"].pop(key,None);atomic(path,status);return True,value
        # The teaching asset is required; never silently run a different school.
        install_faculty(root,parent)
        # Verify every new cold CLI recipe before expensive GPU acceptance.
        for name in STUDENTS:
            if not (root/"runs"/name/"training_config.json").is_file():
                call("-m","emu.cli","train","--check-resume-only",*args_for(root,name,STAGES[0]))
        # Real 4096-world varied-clearance and replay smoke plus baseline.
        status["current"]="acceptance";atomic(path,status);acceptance(root,commit,tall_school=True)
        from scripts.cold_retention_acceptance import protected_acceptance
        protected_acceptance(root,commit)
        for name in STUDENTS:
            for target in STAGES:
                key=f"{name}-at-{target}"
                def train_stage():
                    if completed_stage(root,name,target,commit):return
                    run=root/"runs"/name
                    if (run/"scaffold_abort.json").is_file():raise RuntimeError("Prior catastrophic stop; manual review required")
                    mem=stage_memory(root,parent,name,target,commit)
                    args=args_for(root,name,target)
                    call("-m","emu.cli","train","--check-resume-only",*args)
                    with timed_stage("train",key):call("-m","emu.cli","train",*args)
                    seal_stage(root,name,target,commit)
                ok,_=record(key,train_stage)
                if not ok:break
                # Separate development checks, never used as teaching data.
                if target in STAGES[1:-1]:
                    record(key+"-development",lambda:exam(root,name,target,9930))
                    record(key+"-summary",lambda:evaluate_release(root,status))
            else:
                status["stages"][name]="complete";atomic(path,status)
                for seed in EXAM_SEEDS:record(f"{name}-{seed}",lambda:exam(root,name,TARGET,seed))
                record(name+"-speeds",lambda:speed_panel(root,name,commit))
                record(name+"-summary",lambda:evaluate_release(root,status))
                continue
            status["stages"][name]="failed";status["failures"][name]=dict(message="A registered cold stage failed");atomic(path,status)
        record("qualification",lambda:evaluate_release(root,status))
        status["current"]="package";status["all_successful"]=not status["failures"];atomic(path,status);archive(root)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--parent-root",type=Path,default=Path.home()/"emu-data/studies"/HISTORICAL_STUDY)
    mode=p.add_mutually_exclusive_group();mode.add_argument("--plan",action="store_true");mode.add_argument("--preflight",action="store_true");mode.add_argument("--gpu-smoke",action="store_true")
    a=p.parse_args()
    if a.plan:
        print(json.dumps(dict(students=STUDENTS,stages=STAGES,practice_heights_mm=PRACTICE_HEIGHTS_MM,worlds=WORLDS,recipe=RECIPE,goals=GOALS,total_steps=TARGET*len(STUDENTS),historical_demo_sha256=HISTORICAL_DEMO),indent=2));return
    if a.preflight or a.gpu_smoke:
        os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
        os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
        root=root_checked(a.root);commit=source();verify_model()
        install_faculty(root,a.parent_root.expanduser().resolve())
        for name in STUDENTS:
            if not (root/"runs"/name/"training_config.json").is_file():call("-m","emu.cli","train","--check-resume-only",*args_for(root,name,STAGES[0]))
        if a.gpu_smoke:
            root.mkdir(parents=True,exist_ok=True)
            with locked(root):
                acceptance(root,commit,tall_school=True)
                from scripts.cold_retention_acceptance import protected_acceptance
                protected_acceptance(root,commit)
        print("CONSOLIDATED SCHOOL PREFLIGHT PASS");return
    go(a.root,a.parent_root)
if __name__=="__main__":main()
