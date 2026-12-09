"""Retention-first research: two historical B parents, three matched PPO treatments each."""
import argparse,csv,json,os,traceback,zipfile
from pathlib import Path
from types import SimpleNamespace
from emu.skill_retention import *
from scripts.ks150_abc_school import source,verify_model,root_checked,locked,call,write_new
from scripts.live_skill_pilot import publish_copy,require_files,preserve_unsealed,endpoint,_exam_cells
from scripts.school_runtime import acceptance,logged_call
from scripts.studio_eta import timed_stage
from scripts.research_archive import AnalysisArchive

def atomic(path,value):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)

def parent_pin(parent,seed):
    name=f"B-s{seed}";folder=parent/"evidence"/name;rec=read(folder/"training.json");ep=read(folder/"endpoint.json")
    src=rec["actor_source"]
    if (rec.get("source_commit")!=SOURCE or rec.get("step")!=PARENT_STEP or rec.get("seed")!=seed or rec.get("arm")!="B" or
        src.get("run_name")!=name or src.get("git_commit")!=SOURCE or src.get("step")!=PARENT_STEP or
        src.get("robot_model_sha256")!=MODEL or rec.get("treatment",{}).get("library_sha256",{}).get("demo")!=HISTORICAL_DEMO or
        ep.get("artifact_sha256")!=rec["artifact_sha256"] or ep.get("actor_source")!=src):
        raise RuntimeError("Historical B receipt mismatch: "+name)
    require_files(folder,ep["files"])
    return dict(checkpoint=rec["checkpoint_sha256"],actor=rec["artifact_sha256"],config=rec["files"]["training_config.json"],receipt=sha(folder/"training.json"))

def stage_parent(root,parent,seed,pin):
    name=f"B-s{seed}";ev=parent/"evidence"/name;run=parent/"runs"/name;dest=root/"parents"/name
    publish_copy(run/"checkpoints"/"final.pkl",dest/"checkpoints"/"parent.pkl",pin["checkpoint"])
    publish_copy(ev/"training_config.json",dest/"training_config.json",pin["config"])
    publish_copy(ev/"actor.emupolicy",dest/"actor.emupolicy",pin["actor"])
    publish_copy(ev/"training.json",dest/"training.json",pin["receipt"])
    from emu.training_config import TrainingConfig
    validate_recipe(TrainingConfig.load(dest/"training_config.json"))
    return dest

def train_args(root,name,parent,pin):
    from emu.checkpoint_io import find_resume
    seed=int(name.rsplit("s",1)[1]);run=root/"runs"/name
    args=[*RECIPE,"--steps",str(TARGET),"--seed",str(seed),"--run-dir",str(run)]
    if find_resume(run) is not None:args+=["--resume","auto"]
    else:args+=["--resume",str(parent/"checkpoints"/"parent.pkl"),"--research-parent-source",SOURCE,"--research-parent-sha256",pin["checkpoint"]]
    return args

def make_anchors(root,parent,commit,pin):
    folder=root/"education"/parent.name
    if not (folder/"library.json").is_file():
        preserve_unsealed(folder)
        logged_call(root/"education"/(parent.name+".log"),"-m","scripts.retention_anchors","--actor",parent/"actor.emupolicy","--hash",pin["actor"],"--output",folder,"--source",commit)
    seal=read(folder/"library.json")
    if (seal["source_commit"]!=commit or seal["actor_sha256"]!=pin["actor"] or seal["families"]!=list(FAMILIES)
        or seal["sha256"]!=sha(folder/"anchor.npz") or seal["worlds_sha256"]!=sha(folder/"anchor_worlds.csv")):raise RuntimeError("Anchor seal differs")
    anchor_arrays(folder/"anchor.npz")

def freeze(root,name,step,commit):
    from emu.checkpoint_io import load_checkpoint
    from emu.training_config import TrainingConfig,training_sensor_contract
    from emu.policy_export import build_bundle,write_bundle,load_exported_actor_for_exam
    run=root/"runs"/name;folder=root/"evidence"/(name if step==TARGET else name+"-mid")
    folder.mkdir(parents=True,exist_ok=True)
    cfg=TrainingConfig.load(run/"training_config.json");validate_recipe(cfg)
    ck=run/"checkpoints"/"final.pkl" if step==TARGET else run/"school_milestones"/f"step-{step}.pkl"
    payload=load_checkpoint(ck,expected_sensor_contract=training_sensor_contract(cfg));meta=payload["meta"];t=meta.get("movement_lab",{})
    seed=cfg.seed;seal=read(root/"education"/f"B-s{seed}"/"library.json")
    if (meta["step"]!=step or meta["run_name"]!=name or meta["source_provenance"]["git_commit"]!=commit or
        meta["robot_model_sha256"]!=MODEL or t.get("schema")!=SCHEMA or t.get("arm")!=name[0] or
        t.get("library_sha256")!={"old_demo":HISTORICAL_DEMO,"new_demo":NEW_DEMO,"anchor":seal["sha256"]} or
        any(t.get(k)!=v for k,v in ARMS[name[0]].items())):raise RuntimeError("Frozen retention student identity differs")
    path=folder/"actor.emupolicy";bundle=build_bundle(ck)
    if not path.exists():
        tmp=path.with_suffix(".partial");write_bundle(bundle,tmp);os.replace(tmp,path)
    if read(path)!=json.loads(json.dumps(bundle)):raise RuntimeError("Actor export differs")
    _,_,actor=load_exported_actor_for_exam(path)
    files={}
    if step==TARGET:
        for p in [*(run/"live_skills").glob("*.jsonl"),*(run/n for n in ("training_config.json","run_meta.json","metrics.csv","performance.json","results_data.json"))]:
            if p.is_file():
                rel=str(p.relative_to(run));publish_copy(p,folder/rel,sha(p));files[rel]=sha(folder/rel)
    q=dict(source_commit=commit,student=name,step=step,checkpoint_sha256=sha(ck),actor_source=actor["source"],artifact_sha256=actor["artifact_sha256"],treatment=t,files=files)
    if (folder/"training.json").exists():
        if read(folder/"training.json")!=q:raise RuntimeError("Frozen learner receipt changed")
    else:write_new(folder/"training.json",q)
    return folder,cfg,q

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
    # Each comparison uses the same parent, fixed physical exam and exam seed.
    rows=[]
    for name in STUDENTS:
        seed=int(name.rsplit("s",1)[1])
        for age,label,es in (("mid",name+"-mid",EXAM_SEEDS[:1]),("final",name,EXAM_SEEDS[1:])):
            for e in es:
                pp=root/"exam"/f"parent-s{seed}"/str(e)/"endpoint.json";cp=root/"exam"/label/str(e)/"endpoint.json"
                if not pp.is_file() or not cp.is_file():continue
                a,rt=_exam_cells(read(pp),e);b,rt2=_exam_cells(read(cp),e)
                if rt!=rt2 or set(a)!=set(b):raise RuntimeError("Unmatched retention exam")
                ap=root/"exam"/("A-s"+str(seed)+("-mid" if age=="mid" else ""))/str(e)/"endpoint.json"
                control={}
                if ap.is_file():
                    control,rt3=_exam_cells(read(ap),e)
                    if rt3!=rt or set(control)!=set(a):raise RuntimeError("Unmatched A exam")
                for k,(v,n) in sorted(a.items()):
                    w,m=b[k]
                    if n!=m:raise RuntimeError("Unmatched denominator")
                    ac=control.get(k)
                    if ac is not None and ac[1]!=n:raise RuntimeError("Unmatched A denominator")
                    rows.append(dict(student=name,age=age,exam_seed=e,exam=k[0],task=k[1],gate=k[2],attempts=n,parent_pass=v,student_pass=w,change_pp=100*(w-v)/n if n else 0.,A_pass="" if ac is None else ac[0],minus_A_pp="" if ac is None or not n else 100*(w-ac[0])/n))
    if rows:
        with (root/"comparison.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Report retention loss and acquisition independently, not an overall-only winner.
    summary=[]
    for name in STUDENTS:
        rr=[r for r in rows if r["student"]==name and r["age"]=="final"]
        if set(r["exam_seed"] for r in rr)!=set(EXAM_SEEDS[1:]):continue
        for family in ("command","control","resilience","slope","step","transition"):
            cells=[r for r in rr if r["exam"]=="pulse" and r["gate"]=="mission" and r["task"].startswith(family+"/")]
            n=sum(r["attempts"] for r in cells)
            if n:summary.append(dict(student=name,kind="retention",family=family,attempts=n,parent_pass=sum(r["parent_pass"] for r in cells),student_pass=sum(r["student_pass"] for r in cells),delta_pp=100*sum(r["student_pass"]-r["parent_pass"] for r in cells)/n))
        p=root/"speeds"/("parent-s"+name.rsplit("s",1)[1])/"worlds.csv";q=root/"speeds"/name/"worlds.csv"
        if p.is_file() and q.is_file():
            with p.open() as f:old=list(csv.DictReader(f))
            with q.open() as f:new=list(csv.DictReader(f))
            def key(r):return (r["seed"],r["batch"],r["world"],r["height_mm"],r["vx_mps"])
            if sorted(map(key,old))!=sorted(map(key,new)):raise RuntimeError("Unmatched athletic exam worlds")
            for h in (48,60,80,100):
                def counts(data):
                    z=[r for r in data if int(r["height_mm"])==h and float(r["vx_mps"])>=.25]
                    return sum(all(int(r[k]) for k in ("survived","trace_safe","traversed_5frame")) for r in z),len(z)
                a,n=counts(old);b,m=counts(new)
                if n!=m:raise RuntimeError("Unmatched athletic denominator")
                if n:summary.append(dict(student=name,kind="acquisition",family=f"{h}mm-safe-full",attempts=n,parent_pass=a,student_pass=b,delta_pp=100*(b-a)/n))
    if summary:
        dest=root/"retention-summary.csv";tmp=dest.with_suffix(".tmp")
        with tmp.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
        os.replace(tmp,dest)
    decisions={}
    for name in STUDENTS:
        retain=[r for r in summary if r["student"]==name and r["kind"]=="retention"]
        acquire=[r for r in summary if r["student"]==name and r["kind"]=="acquisition" and r["family"] in ("60mm-safe-full","80mm-safe-full","100mm-safe-full")]
        if len(retain)!=6 or len(acquire)!=3:continue
        gain=100*sum(r["student_pass"]-r["parent_pass"] for r in acquire)/sum(r["attempts"] for r in acquire)
        loss=sum(max(0.,-r["delta_pp"]) for r in retain)
        worst=min(r["delta_pp"] for r in retain)
        decisions[name]=dict(tall_gain_pp=gain,worst_family_pp=worst,total_negative_family_pp=loss,practical_gate=bool(worst>=-MAX_REGRESSION_PP and gain>=ACQUISITION_GAIN_PP))
    arms={}
    for arm in ARMS:
        names=[f"{arm}-s{s}" for s in SEEDS]
        if all(n in decisions for n in names):
            arms[arm]=dict(both_lineages_meet_gate=all(decisions[n]["practical_gate"] for n in names),less_forgetting_than_A_both=all(f"A-s{s}" in decisions and decisions[f"{arm}-s{s}"]["total_negative_family_pp"]<decisions[f"A-s{s}"]["total_negative_family_pp"] for s in SEEDS))
    atomic(root/"decision.json",dict(max_regression_pp=MAX_REGRESSION_PP,min_tall_gain_pp=ACQUISITION_GAIN_PP,students=decisions,arms=arms,interpretation="Practical screening thresholds, not a statistical proof or automatic promotion."))

def archive(root):
    result=root/RESULT;tmp=result.with_suffix(".partial");preserve_unsealed(tmp)
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        a=AnalysisArchive(root,z)
        for n in ("study.json","campaign-status.json","comparison.csv","retention-summary.csv","decision.json","hypotheses.md"):
            if (root/n).is_file():a.add(root/n)
        for folder in ("acceptance","education","parents","evidence","exam","speeds"):
            for p in sorted((root/folder).rglob("*")):
                if p.is_file() and p.suffix not in (".pkl",".emupolicy") and not any(".unsealed-" in x or x.endswith(".partial") for x in p.relative_to(root).parts):a.add(p)
        for name in STUDENTS:
            for rel in ("run_meta.json","training_config.json","metrics.csv","scaffold_abort.json"):
                p=root/"runs"/name/rel
                if p.is_file():a.add(p)
        a.finish()
    os.replace(tmp,result);print("UPLOAD READY:",result,flush=True)

def go(root,parent):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only";os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
    os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
    root=root_checked(root);parent=parent.resolve();commit=source();verify_model()
    if parent.name!=PARENT_STUDY or root==parent or root in parent.parents or parent in root.parents:raise RuntimeError("Wrong or overlapping historical study")
    root.mkdir(parents=True,exist_ok=True)
    with locked(root):
        pins={f"B-s{s}":parent_pin(parent,s) for s in SEEDS}
        spec=dict(schema=SCHEMA,source_commit=commit,parent_source=SOURCE,parent_step=PARENT_STEP,parents=pins,students=list(STUDENTS),
          arms=ARMS,target=TARGET,midpoint=MIDPOINT,worlds=WORLDS,rollout=ROLLOUT,exam_seeds=list(EXAM_SEEDS),speed_exam_seeds=list(SPEED_EXAM_SEEDS),max_regression_pp=MAX_REGRESSION_PP,acquisition_gain_pp=ACQUISITION_GAIN_PP,
          practice_heights_mm=list(HEIGHTS),practice_speeds_mps=list(SPEEDS),approach_m=list(APPROACHES),
          old_demo_sha256=HISTORICAL_DEMO,new_demo_sha256=NEW_DEMO,anchor_tolerance=ANCHOR_TOL,anchor_families=list(FAMILIES),
          total_additional_steps=(TARGET-PARENT_STEP)*len(STUDENTS))
        if (root/"study.json").exists():
            if read(root/"study.json")!=spec:raise RuntimeError("Study registration changed")
        else:write_new(root/"study.json",spec)
        if (root/RESULT).exists():print("UPLOAD READY:",root/RESULT,flush=True);return
        parents={s:stage_parent(root,parent,s,pins[f"B-s{s}"]) for s in SEEDS}
        publish_copy(parent/"discovery"/"faculty"/"demo.npz",root/"education"/"old-demo.npz",HISTORICAL_DEMO)
        # New demonstrations are from completed D discovery, not the unfinished transfer study.
        new=parent.parent/NEW_STUDY/"discovery"/"fresh-momentum"
        if read(new/"receipt.json").get("files",{}).get("demo.npz")!=NEW_DEMO:raise RuntimeError("New demo receipt differs")
        publish_copy(new/"demo.npz",root/"education"/"new-demo.npz",NEW_DEMO)
        if not (root/"hypotheses.md").exists():
            (root/"hypotheses.md").write_text("Same acquisition material and curriculum across treatments. A baseline PPO+faculty; B adds balanced old-parent mean rehearsal; C adds a soft penalty for family mean squared drift above .01. Primary evidence is matched held-out mission regression per family and safe tall-step progress; not anchor loss alone. No automatic promotion. Two parent lineages, not six independent initializations. Transition is evaluated but not directly anchored.\n")
        path=root/"campaign-status.json";status=read(path) if path.exists() else dict(current=None,stages={},failures={})
        def record(key,fn,fatal=False):
            if status["stages"].get(key)=="complete":return True
            status["current"]=key;atomic(path,status)
            try:fn()
            except Exception as e:
                traceback.print_exc();status["stages"][key]="failed";status["failures"][key]=str(e);atomic(path,status)
                if fatal:raise
                return False
            status["stages"][key]="complete";status["failures"].pop(key,None);atomic(path,status);return True
        for name in STUDENTS:
            seed=int(name.rsplit("s",1)[1]);pin=pins[f"B-s{seed}"]
            if not (root/"evidence"/name/"training.json").exists():call("-m","emu.cli","train","--check-resume-only",*train_args(root,name,parents[seed],pin))
        def accept():
            acceptance(root,commit,tall_school=False)
            q=root/"acceptance"/"retention.json"
            args=["-m","scripts.smoke_gpu_carpet","--worlds","4096","--device","cuda","--prisms","--ppo","--full-update","--stair-survival-curriculum","--live-recovery-smoke","--live-uphill-smoke","--benchmark-updates","12","--uphill-profile","scaffold-transfer","--recovery-reference-share",".50","--recovery-practice-share",".25","--movement-lab-smoke","--retention-smoke"]
            if not q.is_file():
                with timed_stage("acceptance","retention"):call(*args)
                write_new(q,dict(source_commit=commit,args=args))
            elif read(q)!=dict(source_commit=commit,args=args):raise RuntimeError("Protection smoke changed")
        record("acceptance",accept,True)
        for seed in SEEDS:
            parent=parents[seed];pin=pins[parent.name]
            record("anchors-"+str(seed),lambda:make_anchors(root,parent,commit,pin),True)
        os.environ["EMU_COLD_SCHOOL_MILESTONES"]=str(MIDPOINT)
        from emu.training_config import TrainingConfig
        for name in STUDENTS:
            seed=int(name.rsplit("s",1)[1]);parent=parents[seed];pin=pins[parent.name]
            def train():
                run=root/"runs"/name
                if (run/"scaffold_abort.json").exists():raise RuntimeError("Catastrophic stop requires review")
                if not (root/"evidence"/name/"training.json").exists():
                    with timed_stage("train",name):call("-m","emu.cli","train",*train_args(root,name,parent,pin))
                    freeze(root,name,TARGET,commit)
            if not record(name,train):continue
            # Baseline examination only after a real student has trained; no exam feedback to PPO.
            base=parents[seed];cfg=TrainingConfig.load(base/"training_config.json");q=read(base/"training.json")
            record(f"parent-s{seed}-exam",lambda:exam(root,f"parent-s{seed}",base,cfg,q,EXAM_SEEDS,speed=True))
            def exams():
                folder,cfg,q=freeze(root,name,MIDPOINT,commit);exam(root,name+"-mid",folder,cfg,q,EXAM_SEEDS[:1])
                folder,cfg,q=freeze(root,name,TARGET,commit);exam(root,name,folder,cfg,q,EXAM_SEEDS[1:],speed=True)
            if record(name+"-exam",exams):
                try:compare(root)
                except Exception as e:
                    traceback.print_exc();status["failures"]["comparison-preview"]=str(e);atomic(path,status)
        os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
        from emu.training_config import TrainingConfig
        for seed in SEEDS:
            folder=parents[seed];cfg=TrainingConfig.load(folder/"training_config.json");q=read(folder/"training.json")
            record(f"parent-s{seed}-exam",lambda:exam(root,f"parent-s{seed}",folder,cfg,q,EXAM_SEEDS,speed=True))
        if record("comparison",lambda:compare(root)):
            status["failures"].pop("comparison-preview",None)
        status["current"]="package";status["all_successful"]=not status["failures"];atomic(path,status);archive(root)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--parent-root",type=Path,required=True);a=p.parse_args();go(a.root,a.parent_root)
if __name__=="__main__":main()
