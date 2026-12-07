"""Default consolidated cold school: six fresh learners, staged motion memory.

The same production trainer is used throughout. No inherited actor or optimizer.
Search is outside the training process, after a sealed completed stage; the
final held-out exam never supplies learning data. Earlier research stays intact.
"""
import argparse,csv,json,os,zipfile,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from emu.school import *
from scripts.ks150_abc_school import source,verify_model,root_checked,locked,call,write_new
from scripts.live_skill_pilot import publish_copy,require_files,preserve_unsealed,endpoint,live_coverage,_exam_cells,timed_stage
from scripts.school_runtime import logged_call,acceptance
from scripts.studio_bridge import legacy_eta_monitor

def atomic(path,value):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)
def plan(step,seed=EXAM_SEEDS[0]):
    return SimpleNamespace(name="scaffold",parent_step=0,target=step,profile="scaffold-transfer",exam_seed=seed)
def args_for(root,name,target):
    from emu.checkpoint_io import find_resume
    run=root/"runs"/name
    args=[*RECIPE,"--seed",name.split("-s")[1],"--steps",str(target),"--run-dir",str(run)]
    if find_resume(run) is not None:args+=["--resume","auto"]
    return args

def stage_memory(root,parent,name,target,commit):
    from emu.movement_memory import records
    arm=name.split("-")[0];i=STAGES.index(target);start=0 if i==0 else STAGES[i-1]
    folder=library_folder(root,name,target);seal=folder/"library.json"
    if seal.is_file():
        q=read(seal)
        if (q["student"]!=name or q["target"]!=target or q["source_commit"]!=commit
            or sha(folder/"demo.npz")!=q["sha256"]):raise RuntimeError("Memory receipt changed")
        return q
    preserve_unsealed(folder);folder.mkdir(parents=True)
    path=folder/"demo.npz";sources=[];external=False
    if arm=="B" and i:
        external=True
        publish_copy(parent/"discovery"/"faculty"/"demo.npz",path,HISTORICAL_DEMO)
        obs,act=load_memory(path)
        if len(obs)!=HISTORICAL_ROWS:raise RuntimeError("Historical row count mismatch")
        sources=[dict(kind="historical",sha256=HISTORICAL_DEMO,rows=len(obs))]
    else:
        obs=np.empty((0,360),np.float32);act=np.empty((0,6),np.float32)
        if arm=="C" and i:
            # Never import another student or an ancestral network. Each
            # student's earlier sealed library is the sole memory source.
            prev=library_folder(root,name,start)
            q=read(prev/"library.json")
            if q["student"]!=name or q["target"]!=start or q["external"] or sha(prev/"demo.npz")!=q["sha256"]:raise RuntimeError("Prior own memory changed")
            obs,act=load_memory(prev/"demo.npz")
            old=stage_folder(root,name,start);receipt=read(old/"training.json")
            if receipt["student"]!=name or receipt["step"]!=start or receipt["source_commit"]!=commit:raise RuntimeError("Foreign discovery actor")
            src=root/"discovery"/f"{name}-at-{start}"
            if not (src/"library.json").is_file():
                preserve_unsealed(src);src.parent.mkdir(parents=True,exist_ok=True)
                logged_call(root/"discovery"/f"{name}-at-{start}.log","-m","scripts.movement_lab_search",
                    "--actor",old/"actor.emupolicy","--seed",name.split("-s")[1],"--school-receipt",old/"training.json","--output",src)
            discovery=read(src/"library.json")
            if discovery["actor_sha256"]!=receipt["artifact_sha256"] or discovery["source"]!=commit:raise RuntimeError("Discovery source mismatch")
            require_files(src,discovery["files"])
            new=records(src)
            sources=[dict(kind="previous_own",sha256=q["sha256"],rows=len(obs)),
                dict(kind="own_search",actor_sha256=receipt["artifact_sha256"],step=start,trajectories=len(new))]
            if new:
                no=np.concatenate([x["obs"] for x in new]);na=np.concatenate([x["action"] for x in new])
                # Keep the older and new evidence represented, favoring
                # novel examples if the fixed memory budget is exceeded.
                new_cap=min(len(no),LIBRARY_CAP//2 if len(obs) else LIBRARY_CAP)
                old_cap=min(len(obs),LIBRARY_CAP-new_cap)
                oi=np.linspace(0,len(obs)-1,old_cap,dtype=int) if old_cap else np.empty(0,int)
                ni=np.linspace(0,len(no)-1,new_cap,dtype=int)
                obs=np.concatenate([obs[oi],no[ni]]);act=np.concatenate([act[oi],na[ni]])
                sources[-1]["selected_rows"]=new_cap
        np.savez_compressed(path,obs=obs,action=act)
    q=dict(schema=SCHEMA,source_commit=commit,student=name,start=start,target=target,kind=ARMS[arm],external=external,
        sha256=sha(path),rows=len(obs),sources=sources)
    write_new(seal,q);print("SCHOOL MEMORY",name,start,target,len(obs),"frames",flush=True);return q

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
        or t.get("library_sha256",{}).get("demo")!=mem["sha256"] or t.get("replay_rows",{}).get("demo")!=mem["rows"]):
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
    folder=root/("evidence" if seed==EXAM_SEEDS[0] else "secondary")/(name if step==TARGET else f"{name}-at-{step}")
    cfg=TrainingConfig.load(src/"training_config.json")
    return endpoint(folder,src/"actor.emupolicy",cfg,q["actor_source"],plan(step,seed))

def speed_panel(root,name,commit):
    src=stage_folder(root,name,TARGET);q=read(src/"training.json")
    folder=root/"speeds"/name
    if not (folder/"receipt.json").is_file():
        preserve_unsealed(folder);folder.parent.mkdir(parents=True,exist_ok=True)
        logged_call(root/"speeds"/(name+".log"),"-m","scripts.specialist_speed_exam","--actor",src/"actor.emupolicy",
            "--expected-hash",q["artifact_sha256"],"--output",folder,*sum((["--exam-seed",str(s)] for s in SPEED_SEEDS),[]))
    rec=read(folder/"receipt.json")
    if rec["actor_sha256"]!=q["artifact_sha256"] or rec["seeds"]!=list(SPEED_SEEDS):raise RuntimeError("Wrong speed panel")
    require_files(folder,rec["files"]);return rec

def evaluate_release(root,status):
    results={};rows=[]
    for name in STUDENTS:
        counts={}
        for i,seed in enumerate(EXAM_SEEDS):
            folder=root/("evidence" if i==0 else "secondary")/name
            if not (folder/"endpoint.json").is_file():continue
            q=read(folder/"endpoint.json");require_files(folder,q["files"])
            cells,_=_exam_cells(q,seed)
            # Qualification requires crossing AND full-horizon survival in
            # the same raw physical attempt, not two separate marginal counts.
            matrix=folder/f"stairs-{seed}"/"matrix_worlds.csv"
            with matrix.open(newline="") as fp:
                raw=list(csv.DictReader(fp))
            for h in (48,60,80):
                selected=[r for r in raw if r["kind"]=="step_up" and abs(float(r["exact_step_m"])*1000-h)<.001]
                if len(selected)!=10 or any(r[k] not in ("True","False") for r in selected for k in ("survived","traversed_5frame")):raise RuntimeError("Missing raw safe traversal evidence")
                cells[("signed_stairs",f"step_up/{float(h)}mm","safe_traversal")]=(sum(r["survived"]=="True" and r["traversed_5frame"]=="True" for r in selected),len(selected))
            counts[seed]=cells
            for key,(k,n) in sorted(cells.items()):
                rows.append(dict(student=name,exam_seed=seed,exam=key[0],task=key[1],gate=key[2],passes=k,attempts=n))
        if set(counts)==set(EXAM_SEEDS):results[name]=qualification(counts)
    if rows:
        with (root/"comparison.csv").open("w",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Self-discovery is the only candidate that has no inherited knowledge.
    self_students=[n for n in STUDENTS if n.startswith("C-")]
    passed=all(results.get(n,{}).get("pass_all",False) and status["stages"].get(n)=="complete"
        and status["stages"].get(n+"-speeds")=="complete"
        and read(library_folder(root,n,TARGET)/"library.json")["rows"]>0 for n in self_students)
    value=dict(qualification=results,self_discovery_qualifies=passed,automatic_promotion=False,
        note="Absolute simulated gates only; requires manual review against main and real hardware before promotion.")
    atomic(root/"qualification.json",value);return value

def archive(root):
    dest=root/RESULT;tmp=dest.with_suffix(".partial");preserve_unsealed(tmp)
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for n in ("study.json","campaign-status.json","qualification.json","comparison.csv"):
            if (root/n).is_file():z.write(root/n,n)
        for kind in ("acceptance","education","discovery","evidence","secondary","speeds"):
            for p in sorted((root/kind).rglob("*")):
                if p.is_file() and p.suffix not in (".pkl",".emupolicy") and not any(".unsealed-" in x or x.endswith(".partial") for x in p.relative_to(root).parts):
                    z.write(p,str(p.relative_to(root)))
        for n in STUDENTS:
            for rel in ("console.log","run_meta.json","training_config.json","metrics.csv","scaffold_abort.json"):
                p=root/"runs"/n/rel
                if p.is_file():z.write(p,str(p.relative_to(root)))
    os.replace(tmp,dest);print("UPLOAD READY:",dest,flush=True)

def go(root,parent):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
    commit=source();verify_model();root=root_checked(root);parent=Path(parent).expanduser().resolve()
    if root==parent or root in parent.parents or parent in root.parents:raise ValueError("Separate study root required")
    root.mkdir(parents=True,exist_ok=True)
    spec=dict(schema=SCHEMA,source_commit=commit,model_sha256=MODEL,recipe=list(RECIPE),stages=list(STAGES),students=list(STUDENTS),
        arms=ARMS,worlds=WORLDS,rollout=ROLLOUT,target=TARGET,parent_step=0,exam_seeds=list(EXAM_SEEDS),speed_seeds=list(SPEED_SEEDS),
        goals=GOALS,recipe_sha256=RECIPE_SHA256,mature_guard_start=MATURE_GUARD_START,historical_demo_sha256=HISTORICAL_DEMO,historical_root=str(parent),initialization="random",total_steps=TARGET*len(STUDENTS))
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
        # Authenticate optional historical library before expensive GPU checks.
        hist=parent/"discovery"/"faculty"/"demo.npz"
        historical_ok=hist.is_file() and sha(hist)==HISTORICAL_DEMO
        if not historical_ok:print("SCHOOL: historical library unavailable; B skipped, A and C require no ancestor",flush=True)
        # Verify every new cold CLI recipe before expensive GPU acceptance.
        for name in STUDENTS:
            if not (root/"runs"/name/"training_config.json").is_file():
                call("-m","emu.cli","train","--check-resume-only",*args_for(root,name,STAGES[0]))
        # Real 4096-world varied-clearance and replay smoke plus baseline.
        status["current"]="acceptance";atomic(path,status);acceptance(root,commit)
        for name in STUDENTS:
            if name.startswith("B-") and not historical_ok:
                status["stages"][name]="skipped";status["failures"][name]=dict(message="Missing authenticated historical library");atomic(path,status);continue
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
                # One independent development exam at 120M/200M. Never
                # used for curriculum selection or replay generation.
                if target in STAGES[1:-1]:
                    record(key+"-development",lambda:exam(root,name,target,EXAM_SEEDS[0]))
            else:
                status["stages"][name]="complete";atomic(path,status)
                for seed in EXAM_SEEDS:record(f"{name}-{seed}",lambda:exam(root,name,TARGET,seed))
                record(name+"-speeds",lambda:speed_panel(root,name,commit))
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
        print(json.dumps(dict(students=STUDENTS,stages=STAGES,worlds=WORLDS,recipe=RECIPE,goals=GOALS,total_steps=TARGET*len(STUDENTS),historical_demo_sha256=HISTORICAL_DEMO),indent=2));return
    if a.preflight or a.gpu_smoke:
        os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
        os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
        root=root_checked(a.root);commit=source();verify_model()
        for name in STUDENTS:
            if not (root/"runs"/name/"training_config.json").is_file():call("-m","emu.cli","train","--check-resume-only",*args_for(root,name,STAGES[0]))
        if a.gpu_smoke:
            root.mkdir(parents=True,exist_ok=True)
            with locked(root):acceptance(root,commit)
        print("CONSOLIDATED SCHOOL PREFLIGHT PASS");return
    with legacy_eta_monitor(a.root):go(a.root,a.parent_root)
if __name__=="__main__":main()
