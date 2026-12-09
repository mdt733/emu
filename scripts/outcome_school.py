"""One bounded teaching experiment on the authenticated cold-school review student."""
import argparse,csv,json,os,traceback
from pathlib import Path
import numpy as np
from emu.outcome_school import *
from emu.outcome_teacher import decision,allocation,PROBE_SEED,PROBE_WORLDS,PROBE_HORIZON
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
    matches=[]
    for p in dict.fromkeys([preferred,*sorted(preferred.parent.glob("*"))]):
        q=p/"study.json";faculty=p/"education"/"shared"/"library.json"
        if q.is_file() and faculty.is_file() and sha(q)==FRONTIER_REGISTRATION and sha(faculty)==FACULTY_RECEIPT:
            matches.append(p.resolve())
    if len(set(matches))!=1:raise RuntimeError("Expected one authenticated completed frontier study under "+str(preferred.parent))
    return matches[0]
def parent_assets(root,parent):
    src=parent/"parents"/PARENT_NAME;dest=root/"parents"/PARENT_NAME
    for rel,digest in (("training.json",PARENT_RECEIPT),("training_config.json",PARENT_CONFIG),("actor.emupolicy",PARENT_ACTOR),("checkpoints/parent.pkl",PARENT_CHECKPOINT)):
        publish_copy(src/rel,dest/rel,digest)
    publish_copy(parent/"parents"/"demo.npz",root/"parents"/"demo.npz",OLD_DEMO)
    return dest,read(dest/"training.json")
def memory(root,commit,parent):
    src=parent/"education"/"shared";folder=root/"education"/"shared";q=read(src/"library.json")
    if sha(src/"library.json")!=FACULTY_RECEIPT or q["rows"]!=6008 or q["sha256"]!=FACULTY_DEMO or q["anchor_sha256"]!=FACULTY_ANCHOR:raise RuntimeError("Wrong sealed shared faculty")
    publish_copy(src/"demo.npz",folder/"demo.npz",FACULTY_DEMO);publish_copy(src/"anchor.npz",folder/"anchor.npz",FACULTY_ANCHOR)
    publish_copy(src/"library.json",folder/"source-library.json",FACULTY_RECEIPT)
    receipt=dict(source_commit=commit,actor_sha256=PARENT_ACTOR,source_library_sha256=FACULTY_RECEIPT,sha256=FACULTY_DEMO,anchor_sha256=FACULTY_ANCHOR,rows=6008,active=q["active"])
    if (folder/"library.json").exists():
        if read(folder/"library.json")!=receipt:raise RuntimeError("Outcome faculty receipt changed")
    else:write_new(folder/"library.json",receipt)
    atomic(root/"lesson-decision.json",dict(mode=TREATMENTS,heights_mm=list(FIXED),probe_seed=PROBE_SEED,probe_worlds=PROBE_WORLDS,probe_horizon=PROBE_HORIZON,faculty=FACULTY_DEMO))
    print("REUSED SHARED FACULTY",receipt["rows"],"rows",flush=True)

def self_test():
    from emu.capability_focus import birth_lesson_weights,COMMAND,RESILIENCE,SLOPE,STEP,CONTROL,TRANSITION
    w,_=birth_lesson_weights(schedule="terrain-early",step=PARENT_STEP,foundation_steps=20_000_000,retention_share=.30,academy_enabled=True,athletic_share=.15,academy_intro_steps=60_000_000,academy_start_steps=80_000_000,academy_ramp_steps=20_000_000,academy_intro_share=.10,academy_max_share=.28)
    for mode in TREATMENTS.values():
        d=decision(mode);r=decision(mode,d["boost"],[220,220],[170,180])
        assert r["boost"]==(d["boost"] if mode!="feedback" else .07)
        s=decision(mode,r["boost"],[220,220],[220,230])
        assert s["boost"]==(d["boost"] if mode!="feedback" else .05)
        changed=allocation(w,r["boost"])
        assert abs(sum(changed)-1)<1e-9 and all(changed[k]==w[k] for k in (STEP,CONTROL,TRANSITION))
        assert changed[RESILIENCE]>=w[RESILIENCE] and changed[COMMAND]>=w[COMMAND]*.5-1e-9 and changed[SLOPE]>=w[SLOPE]*.5-1e-9
    assert decision("feedback",.04,[220,220],[170,220])["boost"]==.04
    print("OUTCOME TEACHER SELF-TEST PASS",flush=True)

def probe(root,name,step,actor,artifact):
    import zipfile,io
    folder=probe_folder(root,name,step);p=folder/"recovery.zip";seal=folder/"receipt.json"
    folder.mkdir(parents=True,exist_ok=True)
    if not seal.is_file():
        preserve_unsealed(p)
        with timed_stage("development",name+"-"+str(step)):
            call("-m","scripts.examine_h40_specialties","--policy",actor,"--output",p,"--worlds",str(PROBE_WORLDS),"--horizon",str(PROBE_HORIZON),"--seed",str(PROBE_SEED),"--device","cuda","--recovery-only")
        with zipfile.ZipFile(p) as z:
            data=list(csv.DictReader(io.StringIO(z.read("worlds.csv").decode())))
        counts=[sum(r["physical_mission_pass"]=="True" for r in data if int(r["replicate"])//32==b) for b in (0,1)]
        write_new(seal,dict(artifact_sha256=artifact,step=step,sha256=sha(p),passes=counts))
    try:result=probe_counts(folder,artifact,step)
    except Exception:
        preserve_unsealed(seal);raise
    print("DEVELOPMENT RECOVERY",name,step,result,"/ [256,256]",flush=True)
    return result

def train_args(root,name,target):
    from emu.checkpoint_io import find_resume
    run=root/"runs"/name
    args=[*RECIPE,"--steps",str(target),"--seed",str(SEED),"--run-dir",str(run)]
    if find_resume(run) is not None:args+=["--resume","auto"]
    elif target==STAGES[0]:args+=["--resume",str(root/"parents"/PARENT_NAME/"checkpoints"/"parent.pkl"),"--research-parent-source",SOURCE,"--research-parent-sha256",PARENT_CHECKPOINT]
    else:raise RuntimeError("Missing prior sealed learner")
    return args

def prepare_lesson(root,name,target,commit):
    p=root/"lessons"/name/f"{target}.json";d=lesson_for(root,name,target,commit)
    if p.is_file():
        if read(p)!=d:raise RuntimeError("Teaching decision changed")
    else:write_new(p,d)
    print("OUTCOME LESSON",name,target,d["decision"],flush=True)

def completed(root,name,step,commit):
    folder=stage_folder(root,name,step);p=folder/"training.json"
    if not p.is_file():return False
    q=read(p)
    if q.get("student")!=name or q.get("step")!=step or q.get("source_commit")!=commit or sha(folder/"actor.emupolicy")!=q["artifact_sha256"]:raise RuntimeError("Sealed stage changed")
    require_files(folder,q["files"])
    return True

def freeze(root,name,step,commit):
    from emu.checkpoint_io import load_checkpoint
    from emu.training_config import TrainingConfig,training_sensor_contract
    from emu.policy_export import build_bundle,write_bundle,load_exported_actor_for_exam
    run=root/"runs"/name;folder=stage_folder(root,name,step);folder.mkdir(parents=True,exist_ok=True)
    cfg=TrainingConfig.load(run/"training_config.json");validate_recipe(cfg)
    ck=run/"checkpoints"/"final.pkl";payload=load_checkpoint(ck,expected_sensor_contract=training_sensor_contract(cfg));meta=payload["meta"]
    _,_,spec=identify(cfg);t=settings_for(root,run,spec,step)
    if (cfg.steps!=step or meta["step"]!=step or meta["run_name"]!=name or meta["source_provenance"]["git_commit"]!=commit or meta["robot_model_sha256"]!=MODEL or meta.get("movement_lab")!=t):
        raise RuntimeError("Frontier endpoint lineage mismatch")
    p=folder/"actor.emupolicy";bundle=build_bundle(ck)
    if not p.is_file():
        tmp=p.with_suffix(".partial");write_bundle(bundle,tmp);os.replace(tmp,p)
    if read(p)!=json.loads(json.dumps(bundle)):raise RuntimeError("Actor export differs")
    _,_,actor=load_exported_actor_for_exam(p)
    files={}
    for f in [*((run/"live_skills").glob("*.jsonl") if step==TARGET else []),*(run/n for n in ("training_config.json","run_meta.json","metrics.csv","performance.json","results_data.json"))]:
        if f.is_file():
            rel=str(f.relative_to(run));publish_copy(f,folder/rel,sha(f));files[rel]=sha(folder/rel)
    plan=SimpleNamespace(name="scaffold",parent_step=PARENT_STEP,target=step,profile="scaffold-transfer",practice_at=lambda step:tuple(h/1000 for h in t["practice_heights_mm"]),variable_speeds=True,unaided_evidence_start=PARENT_STEP)
    coverage=live_coverage(run,commit,plan,"scaffold-transfer") if step==TARGET else None
    q=dict(source_commit=commit,student=name,step=step,checkpoint_sha256=sha(ck),actor_source=actor["source"],artifact_sha256=actor["artifact_sha256"],treatment=t,live_coverage=coverage,lesson=read(root/"lessons"/name/f"{step}.json"),files=files)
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
        for folder in ("acceptance","education","parents","development","lessons","evidence","exam","speeds","runs"):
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
            parent_registration=PARENT_REGISTRATION,faculty_registration=FRONTIER_REGISTRATION,faculty_demo=FACULTY_DEMO,treatments=TREATMENTS,students=list(STUDENTS),stages=list(STAGES),target=TARGET,worlds=WORLDS,rollout=ROLLOUT,seed=SEED,exam_seeds=list(EXAM_SEEDS),speed_seeds=list(SPEED_EXAM_SEEDS),total_additional_steps=(TARGET-PARENT_STEP)*len(STUDENTS))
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
        self_test()
        record("acceptance",lambda:protected_smoke(root,commit),True)
        record("anchors-shared",lambda:memory(root,commit,parent),True)
        record("parent-development",lambda:probe(root,"parent",PARENT_STEP,dest/"actor.emupolicy",PARENT_ACTOR),True)
        from emu.training_config import TrainingConfig
        cfg=TrainingConfig.load(dest/"training_config.json")
        failed=set()
        for target in STAGES:
            for name in STUDENTS:
                if name in failed:continue
                key=f"{name}-at-{target}"
                def train():
                    if completed(root,name,target,commit):return
                    if (root/"runs"/name/"scaffold_abort.json").exists():raise RuntimeError("Catastrophic stop requires review")
                    prepare_lesson(root,name,target,commit)
                    args=train_args(root,name,target)
                    call("-m","emu.cli","train","--check-resume-only",*args)
                    with timed_stage("train",key):call("-m","emu.cli","train",*args)
                    freeze(root,name,target,commit)
                if not record(key,train):
                    failed.add(name);status["stages"][name]="failed";atomic(path,status);continue
                folder=stage_folder(root,name,target);r=read(folder/"training.json")
                if not record(key+"-development",lambda:probe(root,name,target,folder/"actor.emupolicy",r["artifact_sha256"]),False):
                    failed.add(name);status["stages"][name]="failed";atomic(path,status);continue
                if target==TARGET:
                    status["stages"][name]="complete";atomic(path,status)
                    cc=TrainingConfig.load(folder/"training_config.json")
                    record(name+"-exam",lambda:exam(root,name,folder,cc,r,EXAM_SEEDS,speed=True))
        record("parent-s9801-exam",lambda:exam(root,"parent-s9801",dest,cfg,q,EXAM_SEEDS,speed=True))
        record("comparison",lambda:compare(root))
        status["current"]="package";status["all_successful"]=not status["failures"];atomic(path,status);archive(root)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path);p.add_argument("--parent-root",type=Path);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.self_test:self_test();return
    if a.root is None or a.parent_root is None:p.error("Study and parent roots required")
    go(a.root,a.parent_root)
if __name__=="__main__":main()
