"""Read-only progress and evidence snapshots for EMU Studio.

All numbers are based on completed updates or persisted receipts. Older
pinned runners do not announce every acceptance update: show a lower bound,
never guess a completion percentage from elapsed time.
"""
from __future__ import annotations

import json
import re
import tempfile
import time
import zipfile
from pathlib import Path

MAX_FILE=16*1024*1024
MAX_TOTAL=64*1024*1024
MAX_LOG=8*1024*1024


def progress(focus,students,log,active,log_age=None):
    m=focus["manifest"]
    root=Path(focus["root"])
    if m.get("module")=="scripts.cold_learning_school":
        from scripts.cold_learning_progress import school_progress
        return school_progress(focus,students,log,active,log_age)
    if m.get("module")=="scripts.outcome_school":
        from scripts.outcome_progress import progress as outcome_progress
        return outcome_progress(focus,students,log,active,log_age)
    if m.get("module")=="scripts.frontier_school":
        from scripts.frontier_progress import progress as frontier_progress
        return frontier_progress(focus,students,log,active,log_age)
    if m.get("module")=="scripts.retention_school":
        from scripts.retention_progress import progress as retention_progress
        return retention_progress(focus,students,log,active,log_age)
    if m.get("module")=="scripts.momentum_transfer":
        from scripts.momentum_transfer_contract import progress as transfer_progress
        return transfer_progress(focus,students,log,active,log_age)
    if m.get("module")=="scripts.momentum_school":
        from scripts.momentum_school_progress import campaign_progress
        return campaign_progress(focus,students,log,active,log_age)
    if m.get("module")=="scripts.climbing_momentum":
        from scripts.momentum_progress import diagnostic_progress
        return diagnostic_progress(focus,active,log_age)
    if m.get("module")=="scripts.consolidated_school":
        from scripts.school_progress import school_progress
        return school_progress(focus,students,log,active,log_age)
    if m.get("module")=="scripts.specialist_lab":
        from scripts.specialist_lab_contract import lab_progress
        return lab_progress(focus,students,log,active,log_age)
    if m.get("module")=="scripts.movement_lab":
        from scripts.movement_lab_contract import lab_progress
        return lab_progress(focus,students,log,active,log_age)
    if m.get("module")=="scripts.nn_scaffold":
        from scripts.nn_scaffold_contract import diagnostic_progress
        return diagnostic_progress(focus,active,log_age)
    if m.get("module")=="scripts.support_transfer":
        from scripts.support_transfer_contract import diagnostic_progress
        return diagnostic_progress(focus,active,log_age)
    if m.get("module")=="scripts.physical_lab":
        from scripts.physical_lab_contract import diagnostic_progress
        return diagnostic_progress(focus,active,log_age)
    if m.get("module")=="scripts.cold_transfer":
        from scripts.cold_transfer_contract import diagnostic_progress
        return diagnostic_progress(focus,active,log_age)
    parent,target=m["parent_step"],m["target_step"]
    per_student=target-parent
    total=per_student*len(m["students"])
    # Only the latest process's incremental rollout notices count.
    log=log.rsplit("\n--- ",1)[-1]
    notices={name:int(step) for name,step in re.findall(r'^STUDIO TRAIN ([a-zA-Z0-9_-]+) (\d+)$',log,re.M)}
    completed=0
    steps={}
    for s in students:
        step=max(parent,s.get("last",{}).get("step") or parent,
                 (s.get("lesson") or {}).get("end_step") or parent)
        if s["name"] in notices:
            step=notices[s["name"]]
        if s.get("final_checkpoint") or s.get("endpoint"):
            step=target
        step=max(parent,min(target,int(step)))
        steps[s["name"]]=step
        completed+=step-parent
    sealed=sum(bool(s.get("endpoint")) for s in students)
    # Reset preflight counts across retries; historical log records are
    # not evidence of completed updates in the current process.
    smoke_done=(root/"acceptance"/"combined.json").is_file()
    current=None
    lower=False
    done=0
    count=0
    unit=""
    if m.get("module")=="scripts.gen2" and "--paired" in m["args"]:
        from emu.paired_school import RUNS, TOTAL, BASE, FINAL, ACTORS
        total=TOTAL
        sealed=sum((root/n/"pulse.json").is_file() for n in RUNS)
        completed=sum(max(0,min(limit,steps.get(n,0))-(BASE if limit==FINAL else 0))
                      for n,limit in RUNS.items())
        current=next((n for n in ("champion",*ACTORS,*RUNS) if not (root/n/"pulse.json").exists()),None)
        if current and (current=="champion" or current in ACTORS or (root/f"{current}.json").is_file()):
            phase="Champion exams" if current=="champion" else "Student exams"
            detail=f"Independent exams for {current}"
            done,count,unit=sum((root/current/f"{stage}.json").exists() for stage in ("panel","challenge","trails")),4,"panels"
        elif current:
            phase,detail="Student training",f"Paired school · {current}"
            done,count,unit=completed,total,"world steps"
        else:
            phase,detail="Packaging results","Checking both training pairs"
            try:
                if json.loads((root/"status.json").read_text()).get("complete") and (root/m["result"]).exists():
                    phase,detail="Complete","Paired results ready"
            except (OSError,ValueError):
                pass
            done,count,unit=int(phase=="Complete"),1,"archive"
    elif m.get("module")=="scripts.gen2":
        current=m["students"][0]
        if not (root/"champion/pulse.json").exists():
            phase,detail="Champion exams","Paired depth interventions and broad physical exam"
            done,count,unit=sum((root/"champion"/f"{stage}.json").exists() for stage in ("panel","challenge")),3,"panels"
        elif completed<total:
            phase,detail="Student training","Mixed terrain and balance practice"
            done,count,unit=completed,total,"world steps"
        elif not (root/"student/pulse.json").exists():
            phase,detail="Student exams","Repeating the frozen champion conditions"
            done,count,unit=sum((root/"student"/f"{stage}.json").exists() for stage in ("panel","challenge")),3,"panels"
        else:
            phase,detail="Packaging results","Building comparison and archive"
            if not (root/"specialists.json").exists():
                phase,detail="Historical exams","Checking the two earlier B specialists when available"
            try:
                if json.loads((root/"status.json").read_text()).get("complete") and (root/m["result"]).exists():
                    phase,detail="Complete","Paired results ready"
            except (OSError,ValueError):
                pass
            done,count,unit=int(phase=="Complete"),1,"archive"
    elif (root/m["result"]).is_file():
        phase,detail="Complete","Registered results archive exists"
        done,count,unit=1,1,"archive"
    elif not smoke_done:
        match=re.findall(r"PRECHECK: both mature lesson families, (\d+) updates",log)
        if match or "real batched PPO training update PASS" in log:
            phase="GPU acceptance"
            count=int(match[-1]) if match else 12
            notices=re.findall(r"STUDIO PREFLIGHT (\d+)/(\d+)",log)
            if notices:
                done=min(count,int(notices[-1][0]))
            elif "steady state PPO PASS:" in log:
                steady=re.findall(r"steady state PPO PASS: (\d+)",log)
                done=min(count,1+int(steady[-1]))
            elif "real batched PPO training update PASS" in log:
                done=1
                lower=True
            unit="updates"
            detail=("Older runner reports only the first and final acceptance updates."
                    if lower else "Real PPO acceptance updates; research students have not started.")
        else:
            phase,detail="Preflight setup",("Authenticating parents and checking fork configurations" if parent else "Checking random-initialization launch configurations")
            count=len(m["students"])
            done=min(count,log.count("RESUME VERIFICATION PASS:"))
            unit="fork checks"
            lower=bool("[earlier output omitted]" in log)
    else:
        from emu.scaffold_continuation import parent_exam_names
        parent_names=parent_exam_names(m)
        baselines=sum((root/"evidence"/name/"endpoint.json").is_file() for name in parent_names)
        if baselines<len(parent_names):
            phase,detail="Parent examinations","Frozen parent pulse and staircase exams"
            done,count,unit=baselines,len(parent_names),"parent endpoints"
        elif sealed<len(m["students"]):
            matches=re.findall(r"^STUDENT ([a-zA-Z0-9_-]+):",log,re.M)
            pending=[s for s in students if not s.get("endpoint")]
            chosen=next((s for s in pending if matches and s["name"]==matches[-1]),None)
            chosen=chosen or (pending[0] if pending else None)
            current=chosen["name"] if chosen else None
            if chosen and chosen.get("final_checkpoint"):
                phase,detail="Student examinations","Training finished; frozen endpoint exams"
                from emu.cold_school_contract import milestone_exam_names
                names=milestone_exam_names(current,parent,target)
                done=sum((root/"evidence"/name/n).is_file() for name in names
                         for n in ("pulse.json","matrix.json"))
                count,unit=2*len(names),"exam panels"
                if parent==0: detail="Training finished; frozen developmental and final exams"
            else:
                phase,detail="Student training","Completed world steps from live metrics and evidence"
                done=max(0,steps.get(current,parent)-parent)
                count,unit=per_student,"world steps"
        else:
            phase,detail="Packaging results","All endpoints sealed; assembling the evidence ZIP"
    if not active and phase!="Complete":
        detail="Last observed phase — "+detail
    return dict(phase=phase,detail=detail,student=current,done=done,total=count,unit=unit,
                lower_bound=lower,training_done=completed,training_total=total,student_steps=steps,
                sealed=sealed,students_total=len(m["students"]),log_age_seconds=log_age,
                active=active)


def partial_archive(focus,log_path,status):
    """Temporary diagnostic ZIP. Never includes checkpoints or actor binaries.

    Reads a bounded snapshot of each allowed file, reports omissions, and
    keeps unfinished JSONL tails intact. It is not a final sealed archive.
    """
    root=Path(focus["root"]).resolve()
    m=focus["manifest"]
    out=tempfile.TemporaryFile(mode="w+b")
    omitted=[]
    used=0
    try:
        with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            def copy(path,name,*,limit=MAX_FILE,last=False,scope=root):
                nonlocal used
                try:
                    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(scope):
                        return
                    with path.open("rb") as f:
                        size=path.stat().st_size
                        budget=min(limit,MAX_TOTAL-used)
                        if budget<=0 or (size>budget and not last):
                            omitted.append(dict(file=name,bytes=size,reason="size limit"))
                            return
                        if size>budget:
                            f.seek(size-budget)
                            omitted.append(dict(file=name,bytes=size,reason="earlier log truncated"))
                        data=f.read(min(size,budget))
                    z.writestr(name,data)
                    used+=len(data)
                except OSError as e:
                    omitted.append(dict(file=name,reason=str(e)))
            if log_path is not None:
                copy(log_path,"studio.log",limit=MAX_LOG,last=True,scope=log_path.parent.resolve())
            copy(root/"study.json","study.json")
            for p in sorted((root/"acceptance").glob("*.json")):
                copy(p,str(p.relative_to(root)))
            for name in m["students"]:
                folder=root/"runs"/name
                for n in ("training_config.json","run_meta.json","metrics.csv","fixed_eval.csv",
                          "performance.json","results_data.json"):
                    p=folder/n;copy(p,str(p.relative_to(root)))
                for p in sorted((folder/"live_skills").glob("*.jsonl")):
                    copy(p,str(p.relative_to(root)))
            if m.get("module") in ("scripts.cold_transfer","scripts.physical_lab","scripts.support_transfer","scripts.nn_scaffold"):
                copy(root/"diagnostic-progress.json","diagnostic-progress.json")
                for p in sorted((root/"cases").rglob("*")):
                    if p.is_file() and p.suffix in (".json",".csv",".npz"):
                        copy(p,str(p.relative_to(root)))
            if m.get("module")=="scripts.momentum_transfer":
                for n in ("transfer-status.json","regeneration.csv","capture-audit.json"):copy(root/n,n)
                for p in sorted((root/"transfer-development").rglob("*.csv")):
                    if not any(".interrupted-" in part for part in p.relative_to(root).parts):copy(p,str(p.relative_to(root)))
            if m.get("module")=="scripts.cold_learning_school":
                for n in ("campaign-status.json","qualification.json","comparison.csv","school-history.csv"):copy(root/n,n)
                for folder in ("education","discovery","evidence","secondary","speeds"):
                    for p in sorted((root/folder).rglob("*")):
                        if p.is_file() and p.suffix in (".json",".csv",".zip") and not any(".unsealed-" in x for x in p.relative_to(root).parts):copy(p,str(p.relative_to(root)))
            if m.get("module") in ("scripts.frontier_school","scripts.outcome_school"):
                for n in ("campaign-status.json","comparison.csv","retention-summary.csv","lesson-decision.json"):copy(root/n,n)
                for folder in ("education","discovery","exam","speeds","evidence","development","lessons"):
                    for p in sorted((root/folder).rglob("*")):
                        if p.is_file() and p.suffix in (".json",".csv",".zip") and not any(".unsealed-" in x for x in p.relative_to(root).parts):copy(p,str(p.relative_to(root)))
            if m.get("module")=="scripts.retention_school":
                for n in ("campaign-status.json","comparison.csv","retention-summary.csv","decision.json","hypotheses.md"):copy(root/n,n)
                for folder in ("education","exam","speeds"):
                    for p in sorted((root/folder).rglob("*")):
                        if p.is_file() and p.suffix in (".json",".csv",".zip") and not any(".unsealed-" in x for x in p.relative_to(root).parts):copy(p,str(p.relative_to(root)))
            if m.get("module")=="scripts.momentum_school":
                copy(root/"campaign-status.json","campaign-status.json")
                for p in sorted((root/"education").glob("*/library.json")):copy(p,str(p.relative_to(root)))
                for p in sorted((root/"speeds").rglob("*.csv")):copy(p,str(p.relative_to(root)))
                for p in sorted((root/"speeds").glob("*/receipt.json")):copy(p,str(p.relative_to(root)))
            if m.get("module")=="scripts.climbing_momentum":
                for name in ("plan.json","diagnostic-progress.json","worlds.csv","receipt.json"):
                    copy(root/name,name)
                for name in m["students"]:
                    for p in sorted((root/name).glob("*")):
                        if p.suffix in (".csv",".json",".npz"):
                            copy(p,str(p.relative_to(root)))
            # Only receipt and raw exam/evidence files; never binary policies.
            for p in sorted((root/"evidence").rglob("*")):
                if p.is_file() and p.suffix in (".json",".jsonl",".csv",".zip"):
                    copy(p,str(p.relative_to(root)))
            z.writestr("snapshot.json",json.dumps(dict(schema="emu.studio.partial.v1",
                created_unix=time.time(),complete=False,source_commit=focus["commit"],
                manifest=m,progress=status,omitted=omitted,
                note="Partial diagnostic snapshot; active files can change. Not a sealed final result."),
                indent=2,allow_nan=False))
        size=out.tell()
        out.seek(0)
        return out,size
    except BaseException:
        out.close()
        raise
