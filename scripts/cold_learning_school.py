"""Cold-start research school. No prior run, actor, or teaching asset is required."""
import argparse,csv,json,os,zipfile,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from emu.cold_learning import *
from scripts.ks150_abc_school import source,verify_model,root_checked,locked,call,write_new
from scripts.live_skill_pilot import publish_copy,require_files,preserve_unsealed,endpoint,live_coverage,_exam_cells,timed_stage
from scripts.school_runtime import logged_call,acceptance

def atomic(path,value):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)
def plan(step,seed=EXAM_SEEDS[0]):
    return SimpleNamespace(name="scaffold",parent_step=0,target=step,profile="scaffold-transfer",exam_seed=seed,practice_at=practice_at,variable_speeds=True)
def args_for(root,name,target):
    from emu.checkpoint_io import find_resume
    run=root/"runs"/name
    args=[*RECIPE,"--seed",name.split("-s")[1],"--steps",str(target),"--run-dir",str(run)]
    if find_resume(run) is not None:args+=["--resume","auto"]
    elif name!=BASE and target==STAGES[2]:args+=["--resume",str(shared_checkpoint(root))]
    elif name!=BASE:raise RuntimeError("Treatment requires the common cold foundation")
    return args


def stage_memory(root,name,target,commit):
    i=STAGES.index(target);start=STAGES[i-1] if i else 0
    folder=library_folder(root,name,target);seal=folder/"library.json"
    if seal.is_file():
        q=read(seal)
        if q["student"]!=name or q["target"]!=target or q["source_commit"]!=commit or sha(folder/"demo.npz")!=q["sha256"] or sha(folder/"anchor.npz")!=q["anchor_sha256"]:raise RuntimeError("Earned memory receipt changed")
        return q
    preserve_unsealed(folder);folder.mkdir(parents=True)
    obs=np.empty((0,360),np.float32);act=np.empty((0,6),np.float32)
    ao=np.zeros((len(FAMILIES),ANCHOR_ROWS,360),np.float32);aa=np.zeros((len(FAMILIES),ANCHOR_ROWS,6),np.float32);mask=np.zeros(len(FAMILIES),np.float32)
    earned={};events=[]
    if i:
        prev=library_folder(root,shared_stage_name(name,start),start);p=read(prev/"library.json")
        if sha(prev/"demo.npz")!=p["sha256"] or sha(prev/"anchor.npz")!=p["anchor_sha256"]:raise RuntimeError("Previous memory changed")
        obs,act=load_memory(prev/"demo.npz");ao,aa,mask=anchors(prev/"anchor.npz");earned=dict(p["earned"])
    if start>=ANCHOR_START:
        teacher_name=shared_stage_name(name,start)
        prev=stage_folder(root,teacher_name,start);rec=read(prev/"training.json");actor=prev/"actor.emupolicy"
        if rec["student"]!=teacher_name or rec["step"]!=start or rec["source_commit"]!=commit or sha(actor)!=rec["artifact_sha256"]:raise RuntimeError("Foreign teaching actor")
        capture=root/"discovery"/f"{teacher_name}-at-{start}"/"anchors"
        if not (capture/"library.json").is_file():
            preserve_unsealed(capture)
            logged_call(capture.parent/"anchors.log","-m","scripts.retention_anchors","--actor",actor,"--hash",rec["artifact_sha256"],"--output",capture,"--source",commit,"--allow-partial")
        q=read(capture/"library.json")
        if q["source_commit"]!=commit or q["actor_sha256"]!=rec["artifact_sha256"] or q["sha256"]!=sha(capture/"anchor.npz") or q["worlds_sha256"]!=sha(capture/"anchor_worlds.csv"):raise RuntimeError("Unsealed capture")
        x,y,m=anchors(capture/"anchor.npz")
        for j,f in enumerate(FAMILIES):
            if m[j] and not mask[j]:
                ao[j]=x[j];aa[j]=y[j];mask[j]=1
                earned[f]=dict(step=start,actor_sha256=rec["artifact_sha256"],scenarios=q["coverage"][f])
        events.append(dict(kind="anchor_capture",step=start,active=m.tolist(),earned=list(earned)))
        if start>=SEARCH_START:
            search=capture.parent/"movement"
            try:
                if not (search/"receipt.json").is_file():
                    preserve_unsealed(search)
                    heights=discovery_heights(q["coverage"])
                    logged_call(search.parent/"movement.log","-m","scripts.momentum_school_exam","--actor",actor,"--hash",rec["artifact_sha256"],"--output",search,"--discover","--discovery-heights",*heights,"--targeted")
                r=read(search/"receipt.json")
                if r["actor_sha256"]!=rec["artifact_sha256"] or not r["zero_external_force"]:raise RuntimeError("Foreign movement search")
                require_files(search,r["files"])
                no,na=load_memory(search/"demo.npz")
                take=min(len(no),CAP-len(obs),CAP//2)
                if take:
                    ix=np.linspace(0,len(no)-1,take,dtype=int)
                    obs=np.concatenate((obs,no[ix]));act=np.concatenate((act,na[ix]))
                events.append(dict(kind="movement_search",step=start,heights_mm=list(discovery_heights(q["coverage"])),rows=take,validated_rows=len(no),sha256=r["files"]["demo.npz"]))
            except Exception as exc:
                traceback.print_exc()
                events.append(dict(kind="movement_search_failed",step=start,message=str(exc)))
    np.savez_compressed(folder/"demo.npz",obs=obs,action=act)
    np.savez_compressed(folder/"anchor.npz",obs=ao,mean=aa,active=mask)
    q=dict(schema=SCHEMA,source_commit=commit,student=name,start=start,target=target,sha256=sha(folder/"demo.npz"),rows=len(obs),
        anchor_sha256=sha(folder/"anchor.npz"),active=mask.tolist(),earned=earned,events=events,external=False)
    write_new(seal,q);print("EARNED MEMORY",name,target,len(obs),"climbing rows",list(earned),flush=True);return q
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
    if ancestor and Path(ancestor).resolve().parent!=(run/"checkpoints").resolve() and not (name!=BASE and target==STAGES[2] and Path(ancestor).resolve()==shared_checkpoint(root).resolve()):raise RuntimeError("Foreign learner ancestry")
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
        p=plan(target);p.parent_step=0 if name==BASE else FOUNDATION
        coverage=live_coverage(run,commit,p,"scaffold-transfer")
        if not any(g["start_step"]==p.parent_step for g in coverage["segments"]):raise RuntimeError("Missing initial observation lineage")
        if name!=BASE:coverage["shared_foundation"]=read(stage_folder(root,BASE,FOUNDATION)/"training.json")["checkpoint_sha256"]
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
    src=stage_folder(root,name,TARGET);q=read(src/"training.json");out=root/"speeds"/name
    if not (out/"receipt.json").is_file():
        preserve_unsealed(out)
        logged_call(out.parent/(name+".log"),"-m","scripts.momentum_school_exam","--actor",src/"actor.emupolicy","--hash",q["artifact_sha256"],"--output",out,"--exam-seeds",*SPEED_SEEDS)
    rec=read(out/"receipt.json")
    if rec["actor_sha256"]!=q["artifact_sha256"] or rec["seeds"]!=list(SPEED_SEEDS) or rec["worlds"]!=882:raise RuntimeError("Wrong speed panel")
    require_files(out,rec["files"])

def learning_history(root):
    # Reuse the same development seed across ages, never as faculty.
    rows=[]
    for name in STUDENTS:
        best={}
        for age,seed in zip(STAGES[:-1],DEV_SEEDS):
            folder=stage_folder(root,shared_stage_name(name,age),age);p=folder/"endpoint.json"
            if not p.is_file():continue
            rec=read(p);require_files(folder,rec["files"]);cells,_=_exam_cells(rec,seed)
            for family in ("command","control","transition","slope","step","resilience"):
                z=[v for k,v in cells.items() if k[0]=="pulse" and k[2]=="mission" and k[1].startswith(family+"/")]
                n=sum(v[1] for v in z);passed=sum(v[0] for v in z)
                if not n:raise RuntimeError("Missing development family: "+family)
                old=best.get(family,passed)
                rows.append(dict(student=name,step=age,exam_seed=seed,family=family,attempts=n,previous_best_pass=old,student_pass=passed,delta_pp=100*(passed-old)/n))
                best[family]=max(old,passed)
    if rows:
        p=root/"school-history.csv";tmp=p.with_suffix(".tmp")
        with tmp.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        os.replace(tmp,p)

def evaluate_release(root,status):
    from emu.school import qualification, EXAM_SEEDS as OLD_SEEDS
    results={};rows=[]
    for name in STUDENTS:
        counts={}
        for i,seed in enumerate(EXAM_SEEDS):
            folder=root/("evidence" if i==0 else "secondary")/name
            if not (folder/"endpoint.json").is_file():continue
            q=read(folder/"endpoint.json");require_files(folder,q["files"]);cells,_=_exam_cells(q,seed)
            with (folder/f"stairs-{seed}"/"matrix_worlds.csv").open(newline="") as fp:raw=list(csv.DictReader(fp))
            for h in (48,60,80):
                selected=[r for r in raw if r["kind"]=="step_up" and abs(float(r["exact_step_m"])*1000-h)<.001]
                if len(selected)!=10 or any(r[k] not in ("True","False") for r in selected for k in ("survived","traversed_5frame")):raise RuntimeError("Missing raw safe traversal")
                cells[("signed_stairs",f"step_up/{float(h)}mm","safe_traversal")]=(sum(r["survived"]=="True" and r["traversed_5frame"]=="True" for r in selected),len(selected))
            counts[OLD_SEEDS[i]]=cells
            for key,(k,n) in sorted(cells.items()):rows.append(dict(student=name,exam_seed=seed,exam=key[0],task=key[1],gate=key[2],passes=k,attempts=n))
        if set(counts)==set(OLD_SEEDS):
            r=qualification(counts)
            library=read(library_folder(root,name,TARGET)/"library.json")
            r.update(earned_families=library["earned"],demo_rows=library["rows"])
            tall={}
            p=root/"speeds"/name/"worlds.csv"
            if p.is_file() and status["stages"].get(name+"-speeds")=="complete":
                with p.open(newline="") as f:data=list(csv.DictReader(f))
                for h in (48,60,80,100):
                    z=[v for v in data if int(v["height_mm"])==h and float(v["vx_mps"])>=.25]
                    tall[str(h)]=dict(attempts=len(z),safe=sum(all(int(v[k]) for k in ("trace_safe","survived","traversed_5frame")) for v in z))
            r["athletic"]=tall;results[name]=r
    if rows:
        with (root/"comparison.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic(root/"qualification.json",dict(students=results,automatic_promotion=False,initialization="random_shared_foundation",note="One matched training seed; final independent exams compare whole-school outcomes, not proof across training seeds."))
def archive(root):
    dest=root/RESULT;tmp=dest.with_suffix(".partial");preserve_unsealed(tmp)
    from scripts.research_archive import AnalysisArchive
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        compact=AnalysisArchive(root,z)
        for n in ("study.json","campaign-status.json","qualification.json","comparison.csv","school-history.csv"):
            if (root/n).is_file():compact.add(root/n)
        for kind in ("acceptance","education","discovery","evidence","secondary","speeds","foundation"):
            for p in sorted((root/kind).rglob("*")):
                if p.is_file() and p.suffix not in (".pkl",".emupolicy") and not any(".unsealed-" in x or x.endswith(".partial") for x in p.relative_to(root).parts):
                    compact.add(p)
        for n in STUDENTS:
            for rel in ("console.log","run_meta.json","training_config.json","metrics.csv","scaffold_abort.json"):
                p=root/"runs"/n/rel
                if p.is_file():compact.add(p)
        compact.finish()
    os.replace(tmp,dest);print("UPLOAD READY:",dest,flush=True)


def go(root):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only";os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
    commit=source();verify_model();root=root_checked(root);root.mkdir(parents=True,exist_ok=True)
    spec=registration(commit)
    with locked(root):
        if (root/"study.json").is_file():
            if read(root/"study.json")!=spec:raise RuntimeError("Registration changed")
        else:write_new(root/"study.json",spec)
        if (root/RESULT).is_file():print("UPLOAD READY:",root/RESULT,flush=True);return
        path=root/"campaign-status.json";status=read(path) if path.is_file() else dict(stages={},failures={},current=None)
        def record(key,fn):
            status["current"]=key;atomic(path,status)
            if status["stages"].get(key)=="complete":return True
            try:fn()
            except Exception as e:
                traceback.print_exc();status["stages"][key]="failed";status["failures"][key]=str(e);atomic(path,status);return False
            status["stages"][key]="complete";status["failures"].pop(key,None);atomic(path,status);return True
        if not (root/"runs"/BASE/"training_config.json").is_file():call("-m","emu.cli","train","--check-resume-only",*args_for(root,BASE,STAGES[0]))
        status["current"]="acceptance";atomic(path,status);acceptance(root,commit,tall_school=True)
        if not record("retention-acceptance",lambda:protected_smoke(root,commit)):raise RuntimeError("Protected PPO acceptance failed")
        # Interleave stages so the same age of each school is observed before moving on.
        failed=set()
        for idx,target in enumerate(STAGES):
            for name in ((BASE,) if target<=FOUNDATION else STUDENTS):
                if name in failed:continue
                key=f"{name}-at-{target}"
                def train():
                    if completed_stage(root,name,target,commit):return
                    run=root/"runs"/name
                    if (run/"scaffold_abort.json").is_file():raise RuntimeError("Catastrophic stop requires review")
                    stage_memory(root,name,target,commit);args=args_for(root,name,target)
                    call("-m","emu.cli","train","--check-resume-only",*args)
                    with timed_stage("train",key):call("-m","emu.cli","train",*args)
                    seal_stage(root,name,target,commit)
                if not record(key,train):
                    failed.add(name);status["stages"][name]="failed";atomic(path,status);continue
                if target==FOUNDATION:
                    q=read(stage_folder(root,BASE,FOUNDATION)/"training.json")
                    if not shared_checkpoint(root).is_file():
                        publish_copy(root/"runs"/BASE/"checkpoints"/"final.pkl",shared_checkpoint(root),q["checkpoint_sha256"])
                    if sha(shared_checkpoint(root))!=q["checkpoint_sha256"]:raise RuntimeError("Foundation checkpoint changed")
                    publish_copy(stage_folder(root,BASE,FOUNDATION)/"training_config.json",shared_checkpoint(root).parent.parent/"training_config.json",q["files"]["training_config.json"])
                if target!=TARGET:
                    if record(key+"-development",lambda:exam(root,name,target,DEV_SEEDS[idx])):
                        record(key+"-history",lambda:learning_history(root))
                else:
                    ok=True
                    for seed in EXAM_SEEDS:
                        ok=record(f"{name}-{seed}",lambda:exam(root,name,target,seed)) and ok
                    ok=record(name+"-speeds",lambda:speed_panel(root,name,commit)) and ok
                    status["stages"][name]="complete" if ok else "failed";atomic(path,status)
            if target<=FOUNDATION and BASE in failed:
                break
            if target==REVIEW and not status.get("review_reached"):
                status["review_reached"]=True;status["current"]="review";atomic(path,status)
                print("REVIEW READY: first matched comparison or recorded failures. Download partial results; Resume to continue.",flush=True)
                return
        record("history",lambda:learning_history(root))
        record("qualification",lambda:evaluate_release(root,status))
        status["current"]="package";status["all_successful"]=not status["failures"];atomic(path,status);archive(root)
def protected_smoke(root,commit):
    path=root/"acceptance"/"retention.json"
    args=["-m","scripts.smoke_gpu_carpet","--worlds","4096","--device","cuda","--prisms","--ppo","--full-update","--stair-survival-curriculum","--live-recovery-smoke","--live-uphill-smoke","--benchmark-updates","12","--uphill-profile","scaffold-transfer","--recovery-reference-share",".50","--recovery-practice-share",".25","--movement-lab-smoke","--retention-smoke"]
    spec=dict(source_commit=commit,args=args)
    if path.is_file():
        if read(path)!=spec:raise RuntimeError("Protected acceptance changed")
    else:
        with timed_stage("acceptance","retention"):call(*args)
        write_new(path,spec)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--plan",action="store_true");a=p.parse_args()
    if a.plan:print(json.dumps(registration(source()),indent=2));return
    go(a.root)
if __name__=="__main__":main()
