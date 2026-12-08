"""Unattended matched 4096-world Live Skill School pilot.

One command: authenticate parents, register source, GPU acceptance,
matched endpoint exams and six sequential 40-update forks, sealed ZIP.
No interactive teacher approvals; no routine external exam during learning.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import csv
import io
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

from scripts.ks150_abc_school import (
    call, locked, read, root_checked, sha, source, verify_model, write_new,
    _exam_cells,
)
from scripts.live_skill_pilot_plan import (
    ARMS, COMMON, MODEL, PARENTS, PARENT_SOURCE, PARENT_STEP, TARGET,
    WORLDS, ROLLOUT, UPDATES, registration, verify_parent,
)

from scripts.studio_eta import timed_stage

EXAM_SEED=9861
SCHEMA="ks150_live_skill_pilot_run_v1"

@dataclass(frozen=True)
class StudyPlan:
    name: str
    profile: str
    arms: tuple
    common: tuple
    updates: int
    exam_seed: int
    uphill_share: float
    result: str
    cold: bool = False
    seeds: tuple = tuple(PARENTS)
    milestones: tuple = ()
    continuation: bool = False

    @property
    def parent_step(self):
        if self.continuation:
            from emu.scaffold_continuation import PARENT_STEP as prior_step
            return prior_step
        return 0 if self.cold else PARENT_STEP

    @property
    def target(self):
        return self.parent_step+self.updates*WORLDS*ROLLOUT

    def profile_for(self,arm):
        flags=(*self.common,*dict(self.arms)[arm])
        return flags[flags.index("--skill-uphill-profile")+1] if "--skill-uphill-profile" in flags else self.profile

    def spec(self,parent_root):
        base=(dict(model_sha256=MODEL,worlds=WORLDS,rollout=ROLLOUT,
                   parent_step=0,initialization="random",training_seeds=list(self.seeds),
                   milestones=list(self.milestones),parents={})
              if self.cold else registration(parent_root))
        if self.continuation:
            from emu.scaffold_continuation import SOURCE, PARENTS as prior_parents, parent_name
            base=dict(model_sha256=MODEL,worlds=WORLDS,rollout=ROLLOUT,parent_root=str(parent_root),
                      parent_source=SOURCE,parent_step=self.parent_step,parents=prior_parents,
                      milestones=list(self.milestones),continuation=True,
                      parent_students={n:parent_name(n) for n in prior_parents})
        base.update(schema=SCHEMA,study_kind=self.name,uphill_profile=self.profile,
                    arms={k:list(v) for k,v in self.arms},common=list(self.common),
                    updates=self.updates,target=self.target,exam_seed=self.exam_seed,
                    total_additional_steps=len(self.seeds)*len(self.arms)*self.updates*WORLDS*ROLLOUT,
                    uphill_share=self.uphill_share,result=self.result)
        if self.name in ("discovery","movement","scaffold"):
            from emu.live_skill_uphill import uphill_heights,practice_heights,UP_DISCOVERY_SPEEDS
            base["sentinel_reference_heights_m"]=list(uphill_heights(self.profile))
            base["practice_contract"]={a:dict(heights_m=list(practice_heights(self.profile_for(a))),
                speeds_mps=list(UP_DISCOVERY_SPEEDS if self.profile_for(a) in ("discovery","lift-discovery","style-discovery","scaffold-control","scaffold-train","scaffold-adaptive","scaffold-transfer") else (.16,)))
                for a,_ in self.arms}
            if self.name=="movement":
                from emu.live_skill_uphill import UP_LIFT_TARGETS_M
                for a in base["practice_contract"]:
                    profile=self.profile_for(a)
                    base["practice_contract"][a].update(
                        lift_commands_m=list(UP_LIFT_TARGETS_M if profile=="lift-discovery" else (.012,)),
                        remove_direct_style_payments=profile=="style-discovery")
        if self.name=="scaffold":
            from emu.scaffold_school import FINAL_STEP,UP_BW,FORWARD_BW,RELEASE_AGE
            from emu.adaptive_scaffold import MIN_ATTEMPTS,PASS_RATE,RELATIVE_RATE,CONFIRMATIONS,REPAIR_RATE
            from emu.scaffold_continuation import TARGET as CONTINUATION_TARGET
            if self.target!=(CONTINUATION_TARGET if self.continuation else FINAL_STEP):raise ValueError("Scaffold budget mismatch")
            base["scaffold_contract"]=dict(final_step=self.target,
                up_bw=UP_BW,forward_bw=FORWARD_BW,release_age=RELEASE_AGE,
                teacher_only=True,control="A" if self.continuation else "W",assisted="B" if self.continuation else "A",birth_locked=True,
                gain_levels=[0,.25,.50,.75,1.],birth_shares=[.35,.15,.15,.35],
                spatial_envelope=dict(ramp_start_m=.70,full_start_m=.82,full_end_m=1.08,release_m=1.18),
                minimum_attempts_per_dose=MIN_ATTEMPTS,mission_rate=PASS_RATE,
                relative_mission_rate=RELATIVE_RATE,confirmations=CONFIRMATIONS,
                repair_rate=REPAIR_RATE,forced_global_fade=False,
                nominal_weight="torso subtree only, independently verified against source XML",
                absolute_weight_bounds_kg=[.40,.65],early_abort="easy practice or reference catastrophic")
        if self.continuation:
            from emu.scaffold_transfer import CONTRACT
            base["transfer_contract"]=dict(CONTRACT,arm="B",control="A",teacher_migration="retain doses and repair history; clear pending evidence and confirmations; increment generations")
        return base

DEFAULT=StudyPlan("original","ladder",tuple(ARMS.items()),tuple(COMMON),
                  UPDATES,EXAM_SEED,.15,"results-live-skill-pilot.zip")
def cliff_plan():
    common=list(COMMON)
    for flag in ("--skill-uphill-reference-share","--skill-uphill-practice-share"):
        common[common.index(flag)+1]=".25"
    common+=["--skill-uphill-profile","cliff"]
    return StudyPlan("cliff","cliff",(("U",()),("H",("--skill-adaptive-uphill",))),
                     tuple(common),100,9862,.25,"results-live-skill-cliff.zip")


def engagement_plan():
    base=cliff_plan()
    common=list(base.common)
    common[common.index("--skill-uphill-profile")+1]="engagement"
    return StudyPlan("engagement","engagement",base.arms,tuple(common),
                     160,9863,.25,"results-live-skill-engagement.zip")


def freedom_plan():
    base=engagement_plan()
    return StudyPlan("freedom","engagement",(*base.arms,
        ("F",("--skill-adaptive-uphill","--skill-novice-fall-relief"))),
        base.common,160,9864,.25,"results-live-skill-freedom.zip")


def retention_plan():
    # F = exact previous Freedom recipe, B = more uniform recovery
    # practice/reference, T = same budget plus adaptive recovery teacher.
    base=freedom_plan()
    common=list(base.common)
    for flag in ("--skill-reference-recovery-share","--skill-practice-recovery-share"):
        i=common.index(flag)
        del common[i:i+2]
    freedom=dict(base.arms)["F"]
    def shares(r,p):
        return ("--skill-reference-recovery-share",r,"--skill-practice-recovery-share",p)
    return StudyPlan("retention","engagement",(
        ("F",(*freedom,*shares(".15",".15"))),
        ("B",(*freedom,*shares(".50",".25"))),
        ("T",(*freedom,*shares(".50",".25"),"--skill-adaptive-recovery"))),
        tuple(common),240,9865,.25,"results-live-skill-retention.zip")


def simplicity_plan():
    # Same dense recovery budget and terrain distribution in every arm.
    # U -> H isolates adaptive uphill teaching; H -> B adds fall relief.
    base=retention_plan()
    broad=dict(base.arms)["B"]
    uniform=tuple(x for x in broad if x not in
                  ("--skill-adaptive-uphill","--skill-novice-fall-relief"))
    return StudyPlan("simplicity","engagement",(
        ("U",uniform),
        ("H",("--skill-adaptive-uphill",*uniform)),
        ("B",broad)),base.common,240,9866,.25,
        "results-live-skill-simplicity.zip")


def cold_plan():
    from emu.cold_school_contract import MILESTONES, FINAL_STEP
    base=simplicity_plan()
    arms=dict(base.arms)
    return StudyPlan("cold","engagement",(("U",arms["U"]),("H",arms["H"])),
                     base.common,FINAL_STEP//(WORLDS*ROLLOUT),9867,.25,
                     "results-live-skill-cold.zip",True,(9601,9602,9603),MILESTONES)


def discovery_plan():
    # Same sentinel reference tests, same episode and overall budget.
    # Uniform teaching in both arms deliberately isolates practice distribution.
    base=simplicity_plan()
    common=list(base.common)
    idx=common.index("--skill-uphill-profile")
    del common[idx:idx+2]
    uniform=dict(base.arms)["U"]
    return StudyPlan("discovery","engagement",(
        ("U",(*uniform,"--skill-uphill-profile","engagement")),
        ("W",(*uniform,"--skill-uphill-profile","discovery"))),
        tuple(common),240,9868,.25,"results-live-skill-discovery.zip")


def movement_plan():
    base=discovery_plan()
    wide=dict(base.arms)["W"]
    return StudyPlan("movement","engagement",(
        ("W",wide),
        ("L",(*wide[:-1],"lift-discovery")),
        ("O",(*wide[:-1],"style-discovery"))),
        base.common,240,9869,.25,"results-live-skill-movement.zip")


def scaffold_plan():
    base=discovery_plan()
    wide=dict(base.arms)["W"]
    return StudyPlan("scaffold","engagement",(
        ("W",(*wide[:-1],"scaffold-control")),
        ("A",(*wide[:-1],"scaffold-adaptive"))),
        base.common,320,9874,.25,"results-live-skill-scaffold-v4.zip")


def continuation_plan():
    from dataclasses import replace
    from emu.scaffold_continuation import MILESTONES, RESULT
    base=scaffold_plan()
    flags=dict(base.arms)["A"]
    return replace(base,arms=(("A",flags),("B",(*flags[:-1],"scaffold-transfer"))),
                   exam_seed=9876,result=RESULT,continuation=True,milestones=MILESTONES)


def stage_continuation_parent(root,parent_root,arm,seed):
    from emu.scaffold_continuation import SOURCE,PARENT_STEP,STUDY,PARENTS as prior_parents,PARENT_RESULT,parent_name
    name=f"{arm}-s{seed}"
    expected=prior_parents[name]
    if parent_root.name!=STUDY:
        raise RuntimeError("V6 requires the exact completed V5 study root")
    spec=read(parent_root/"study.json")
    if spec.get("source_commit")!=SOURCE or spec.get("target")!=PARENT_STEP or spec.get("result")!=PARENT_RESULT or not (parent_root/spec["result"]).is_file():
        raise RuntimeError("V5 parent study not sealed")
    ancestor=parent_name(name)
    old=parent_root/"runs"/ancestor
    evidence=parent_root/"evidence"/ancestor
    receipt=read(evidence/"training.json")
    end=read(evidence/"endpoint.json")
    if (receipt.get("source_commit")!=SOURCE or receipt.get("step")!=PARENT_STEP or receipt.get("arm")!="A" or receipt.get("seed")!=seed
        or receipt.get("checkpoint_sha256")!=expected["checkpoint"] or receipt.get("artifact_sha256")!=expected["actor"]
        or receipt["files"].get("training_config.json")!=expected["config"]
        or end.get("artifact_sha256")!=expected["actor"] or end.get("actor_source")!=receipt.get("actor_source")):
        raise RuntimeError("V5 sealed parent identity mismatch")
    dest=root/"parents"/name
    publish_copy(old/"checkpoints"/"final.pkl",dest/"checkpoints"/"parent.pkl",expected["checkpoint"])
    publish_copy(old/"training_config.json",dest/"training_config.json",expected["config"])
    publish_copy(evidence/"actor.emupolicy",dest/"actor.emupolicy",expected["actor"])
    publish_copy(evidence/"training.json",dest/"stage.json",sha(evidence/"training.json"))
    return dest


def publish_copy(src,dst,digest):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        if sha(dst)!=digest:
            raise RuntimeError(f"Registered file changed: {dst}")
        return
    tmp=dst.with_name(dst.name+".partial")
    shutil.copyfile(src,tmp)
    if sha(tmp)!=digest:
        raise RuntimeError(f"Copy failed digest check: {src}")
    os.replace(tmp,dst)


def require_files(folder,files):
    for name,digest in files.items():
        p=folder/name
        if not p.is_file() or sha(p)!=digest:
            raise RuntimeError(f"Sealed file missing or changed: {p}")


def stage_parent(root,parent_root,seed):
    old=verify_parent(parent_root,seed)
    dest=root/"parents"/f"s{seed}"
    p=PARENTS[seed]
    publish_copy(old/"checkpoint.pkl",dest/"checkpoints"/"parent.pkl",p["checkpoint"])
    publish_copy(old/"training_config.json",dest/"training_config.json",p["config"])
    publish_copy(old/"actor.emupolicy",dest/"actor.emupolicy",p["actor"])
    publish_copy(old/"stage.json",dest/"stage.json",sha(old/"stage.json"))
    return dest


def student(root,arm,seed):
    return root/"runs"/f"{arm}-s{seed}"


def train_args(root,arm,seed,parent,plan=DEFAULT):
    from emu.checkpoint_io import find_resume
    run=student(root,arm,seed)
    args=[*plan.common,*dict(plan.arms)[arm],"--seed",str(seed),"--steps",str(plan.target),
          "--run-dir",str(run)]
    if find_resume(run) is not None:
        args+=["--resume","auto"]
    elif not plan.cold:
        if plan.continuation:
            from emu.scaffold_continuation import SOURCE,PARENTS as prior_parents
            parent_source,digest=SOURCE,prior_parents[f"{arm}-s{seed}"]["checkpoint"]
        else: parent_source,digest=PARENT_SOURCE,PARENTS[seed]["checkpoint"]
        args+=["--resume",str(parent/"checkpoints"/"parent.pkl"),
               "--research-parent-source",parent_source,
               "--research-parent-sha256",digest]
    return args


def smoke(root,commit,plan=DEFAULT):
    """Bounded mature physics checks; no random-actor mastery requirement."""
    out=root/"acceptance"
    out.mkdir(exist_ok=True)
    receipt=out/"combined.json"
    args=["-m","scripts.smoke_gpu_carpet","--worlds",str(WORLDS),
          "--device","cuda","--prisms","--ppo","--full-update",
          "--stair-survival-curriculum","--live-recovery-smoke","--live-uphill-smoke",
          "--benchmark-updates","12"]
    smoke_profile="discovery" if plan.name in ("discovery","movement","scaffold") else plan.profile
    if smoke_profile!="ladder": args+=["--uphill-profile",smoke_profile]
    if plan.name in ("freedom","retention","simplicity"): args+=["--novice-fall-relief"]
    if plan.name in ("retention","simplicity","cold","discovery","movement","scaffold"):
        args+=["--recovery-reference-share",".50","--recovery-practice-share",".25"]
    variants=[args]
    if plan.name in ("movement","scaffold"):
        variants=[]
        for profile in (tuple(plan.profile_for(a) for a,_ in plan.arms) if plan.name=="scaffold" else ("discovery","lift-discovery","style-discovery")):
            variant=list(args)
            variant[variant.index("--uphill-profile")+1]=profile
            variants.append(variant)
    expected=dict(source_commit=commit,args=args)
    if plan.name in ("movement","scaffold"): expected["variants"]=variants
    if receipt.exists():
        if read(receipt)!=expected:
            raise RuntimeError("Acceptance receipt identity mismatch")
        return
    print(f"PRECHECK: {len(variants)} profile(s), 12 updates each",flush=True)
    with timed_stage("acceptance","study"):
        for variant in variants: call(*variant)
        write_new(receipt,expected)


def preserve_unsealed(path):
    """Never trust half-published exam output; keep it for diagnosis."""
    if path.exists():
        os.replace(path,path.with_name(path.name+f".unsealed-{time.time_ns()}"))


def endpoint(folder,policy,cfg,expected_actor,plan=DEFAULT):
    """One matched independent seed at start/end; raw exams sealed by hash."""
    from emu.policy_export import load_exported_actor_for_exam
    from emu.training_config import training_sensor_contract
    from scripts.mission_refresher_review import read_pulse,source_hashes
    from scripts.v5053_matrix_exam import exam_source_fingerprint
    folder.mkdir(parents=True,exist_ok=True)
    _,_,actor=load_exported_actor_for_exam(policy)
    src=actor["source"]
    if any(src.get(k)!=v for k,v in expected_actor.items()):
        raise RuntimeError("Endpoint actor lineage mismatch")
    artifact=actor["artifact_sha256"]
    sensor=training_sensor_contract(cfg)["sha256"]
    seed=plan.exam_seed
    pulse=folder/f"pulse-{seed}.zip"
    matrix=folder/f"stairs-{seed}"
    seal=folder/"endpoint.json"
    if seal.exists():
        receipt=read(seal)
        if (receipt["actor_source"]!=src or receipt["artifact_sha256"]!=artifact
                or receipt["exam_seed"]!=seed):
            raise RuntimeError("Endpoint receipt actor mismatch")
        require_files(folder,receipt["files"])
        return receipt
    pulse_seal=folder/"pulse.json"
    if not pulse_seal.exists():
        preserve_unsealed(pulse)
        with timed_stage("pulse",folder.name):
            call("-m","scripts.examine_h40_specialties","--policy",policy,
                 "--output",pulse,"--worlds","2048","--horizon","600",
                 "--seed",seed,"--device","cuda")
            digest=sha(pulse)
            read_pulse(pulse,archive_sha256=digest,actor_source=src,
                       artifact_sha256=artifact,seed=seed,model_sha256=MODEL,
                       sensor_sha256=sensor,expected_sources=source_hashes())
            write_new(pulse_seal,dict(sha256=digest,artifact_sha256=artifact))
    ps=read(pulse_seal)
    if ps["artifact_sha256"]!=artifact:
        raise RuntimeError("Pulse actor changed")
    counts,manifest=read_pulse(pulse,archive_sha256=ps["sha256"],actor_source=src,
                   artifact_sha256=artifact,seed=seed,model_sha256=MODEL,
                   sensor_sha256=sensor,expected_sources=source_hashes())
    matrix_seal=folder/"matrix.json"
    if not matrix_seal.exists():
        preserve_unsealed(matrix)
        with timed_stage("matrix",folder.name):
            call("-m","scripts.v5053_matrix_exam","--policy",policy,
                 "--output",matrix,"--mode","stairs","--worlds","512",
                 "--levels","20","--trials-per-level","10","--horizon","350",
                 "--seed",seed,"--device","cuda")
            m=read(matrix/"matrix_summary.json")["manifest"]
            expected=dict(actor_training_source=src,policy_sha256=artifact,
                          robot_model_sha256=MODEL,exam_source_sha256=exam_source_fingerprint(),
                          seed=seed,worlds=512,assigned_worlds=400,horizon=350,
                          mode="stairs",levels=20,trials_per_level=10,device="gpu",
                          zero_optimizer_updates=True,first_life_only=True)
            if any(m.get(k)!=v for k,v in expected.items()):
                raise RuntimeError("Signed matrix provenance mismatch")
            write_new(matrix_seal,dict(artifact_sha256=artifact,files={
                str((matrix/n).relative_to(folder)):sha(matrix/n)
                for n in ("matrix_summary.json","matrix_worlds.csv","matrix_curve.csv")}))
    ms=read(matrix_seal)
    if ms["artifact_sha256"]!=artifact:
        raise RuntimeError("Matrix actor changed")
    require_files(folder,ms["files"])
    files={pulse.name:ps["sha256"],pulse_seal.name:sha(pulse_seal),
           matrix_seal.name:sha(matrix_seal),**ms["files"]}
    receipt=dict(actor_source=src,artifact_sha256=artifact,exam_seed=seed,
        files=files,exams=[dict(seed=seed,path=str(pulse),sha256=ps["sha256"])])
    # Reuse established raw pulse and matrix evidence checks before sealing.
    with timed_stage("seal",folder.name):
        cells,_=_exam_cells(receipt,seed)
        if len(cells)!=292:
            raise RuntimeError("Incomplete endpoint cells")
        write_new(seal,receipt)
    return receipt


def live_coverage(run,commit,plan=DEFAULT,profile=None):
    """Validate raw windows; preserve abandoned epochs and interrupted tails.

    Counts are per segment/epoch, never pooled across a rollback or retry.
    A torn final JSONL record can exist after power loss; ignore only an
    unterminated, unparsable final line, preserving its exact original bytes.
    """
    from emu.live_skill_uphill import uphill_heights,practice_heights
    profile=plan.profile if profile is None else profile
    groups={}
    last=[]
    torn=[]
    assisted_frames=0
    late_unaided_frames=0
    for p in sorted((run/"live_skills").glob("segment-*.jsonl")):
        data=p.read_bytes()
        lines=data.splitlines(keepends=True)
        previous=None
        for i,line in enumerate(lines):
            try:
                row=json.loads(line)
            except (UnicodeError,json.JSONDecodeError):
                if i==len(lines)-1 and not line.endswith(b"\n"):
                    torn.append(p.name)
                    break
                raise
            expected_practice=(plan.practice_at(row["start_step"]) if hasattr(plan,"practice_at") else practice_heights(profile))
            if (row["source_commit"]!=commit or row["worlds"]!=WORLDS
                    or not plan.parent_step<=row["start_step"]<row["end_step"]<=plan.target
                    or (profile!="ladder" and row.get("uphill_heights_m")!=list(uphill_heights(profile)))
                    or (profile in ("engagement","discovery","lift-discovery","style-discovery","scaffold-control","scaffold-train","scaffold-adaptive","scaffold-transfer") and (row.get("uphill_profile")!=profile
                         or not isinstance(row.get("uphill_motion_reward_sums"),dict)))
                    or (profile in ("discovery","lift-discovery","style-discovery","scaffold-control","scaffold-train","scaffold-adaptive","scaffold-transfer") and row.get("uphill_practice_heights_m")!=list(expected_practice))
                    or (plan.name in ("freedom","retention","simplicity") and not isinstance(row.get("uphill_fall_cost_sums"),dict))
                    or row["world_frames"]!=row["end_step"]-row["start_step"]
                    or (previous is not None and row["start_step"]!=previous)):
                raise RuntimeError("Live observer lineage/window mismatch")
            previous=row["end_step"]
            for cell in row["cells"].values():
                n,k=cell["attempts"],cell["passes"]
                if type(n) is not int or type(k) is not int or not 0<=k<=n:
                    raise RuntimeError("Invalid live observer counts")
            if plan.name=="scaffold":
                from emu.scaffold_school import ZERO_STEP
                from emu.robot_weight import check_audit
                audit=row["scaffold_weight_audit"]
                check_audit(audit)
                if not abs(audit["source_robot_mass_kg"]-audit["robot_mass_kg"])<=1e-7:
                    raise RuntimeError("Robot source weight audit differs")
                for j in range(6):
                    n=row["uphill_practice_frames_by_case"][j]
                    cells=row["cells"]
                    for gate in ("assisted","zero_gain","post_episode_release","new_traversal",
                                 "new_traversal_after_episode_release","new_traversal_zero_gain"):
                        cell=cells.get(f"scaffold_frame/{gate}/{j}",{})
                        if cell.get("attempts",0)!=n:raise RuntimeError("Scaffold frame denominator mismatch")
                    a=cells.get(f"scaffold_frame/assisted/{j}",{}).get("passes",0)
                    zero=cells.get(f"scaffold_frame/zero_gain/{j}",{}).get("passes",0)
                    if (profile=="scaffold-control" or (profile=="scaffold-train" and row["start_step"]>=ZERO_STEP)) and (a or zero!=n):
                        raise RuntimeError("Scaffold assistance outside registered age")
                    assisted_frames+=a
                    if row["start_step"]>=getattr(plan,"unaided_evidence_start",ZERO_STEP):late_unaided_frames+=zero
                    if profile in ("scaffold-adaptive","scaffold-transfer"):
                        from emu.adaptive_scaffold import GATES
                        if profile=="scaffold-transfer":
                            from emu.scaffold_transfer import CONTRACT
                            expected_contract=CONTRACT if not getattr(plan,'variable_speeds',False) else {**CONTRACT,'approach_m':[.18,.22,.28],'speed':'registered practice speed grid'}
                            if row.get("transfer_birth_contract")!=expected_contract:
                                raise RuntimeError("Transfer geometry contract mismatch")
                            cells2=[cells.get(f"transfer_mission/{cohort}/{support}/{j}",{}) for cohort in ("nominal","varied") for support in ("zero","supported")]
                            mission=cells.get(f"practice_uphill/mission/{j}",{})
                            if any(sum(v.get(k,0) for v in cells2)!=mission.get(k,0) for k in ("attempts","passes")):
                                raise RuntimeError("Transfer terminal counts do not reconcile")
                        for gate in GATES:
                            prefix=f"scaffold_dose/{j}/"
                            matching=[v for k,v in cells.items() if k.startswith(prefix) and k.endswith("/"+gate)]
                            original=cells.get(f"practice_uphill/{gate}/{j}",{})
                            if any(sum(v[key] for v in matching)!=original.get(key,0) for key in ("attempts","passes")):
                                raise RuntimeError("Adaptive dose terminal totals differ from practice")
            key=(p.name,row["policy_epoch"])
            g=groups.setdefault(key,dict(segment=p.name,policy_epoch=row["policy_epoch"],
                start_step=row["start_step"],end_step=row["end_step"],world_frames=0,
                practice_heights_m=list(expected_practice),reference_recovery_attempts=[0]*6,reference_uphill_attempts=[0]*6,
                recovery_reference_frames=[0]*6,uphill_reference_frames=[0]*6,
                recovery_practice_frames=[0]*6,uphill_practice_frames=[0]*6))
            g["end_step"]=row["end_step"]
            g["world_frames"]+=row["world_frames"]
            for j in range(6):
                for family in ("recovery","uphill"):
                    cell=row["cells"].get(f"reference_{family}/mission/{j}",{"attempts":0})
                    g[f"reference_{family}_attempts"][j]+=cell["attempts"]
                g["recovery_practice_frames"][j]+=row["practice_frames_by_case"][j]
                g["uphill_practice_frames"][j]+=row["uphill_practice_frames_by_case"][j]
                g["recovery_reference_frames"][j]+=row.get("reference_frames_by_case",[0]*6)[j]
                g["uphill_reference_frames"][j]+=row.get("uphill_reference_frames_by_case",[0]*6)[j]
            last.append(row["end_step"])
    if plan.target not in last:
        raise RuntimeError("Missing final live observer window")
    if plan.name=="scaffold" and (not late_unaided_frames or (profile in ("scaffold-train","scaffold-adaptive","scaffold-transfer") and not assisted_frames)):
        raise RuntimeError("Missing assisted or final unaided practice evidence")
    return dict(segments=list(groups.values()),unparsed_interrupted_tails=torn,
                note="Counts from different segments/epochs may overlap and must not be pooled blindly.")


def verify_final(root,arm,seed,commit,plan=DEFAULT):
    from emu.training_config import TrainingConfig,training_sensor_contract
    from emu.checkpoint_io import load_checkpoint
    from emu.live_skill_teacher import RecoveryTeacher
    from emu.live_skill_uphill_teacher import UphillTeacher
    from emu.policy_export import build_bundle,write_bundle,load_exported_actor_for_exam
    run=student(root,arm,seed)
    cfg=TrainingConfig.load(run/"training_config.json")
    ck=run/"checkpoints"/"final.pkl"
    payload=load_checkpoint(ck,expected_sensor_contract=training_sensor_contract(cfg))
    meta=payload["meta"]
    treatment=(*plan.common,*dict(plan.arms)[arm])
    adaptive_recovery="--skill-adaptive-recovery" in treatment
    adaptive_uphill="--skill-adaptive-uphill" in treatment
    relief="--skill-novice-fall-relief" in treatment
    def share(flag): return float(treatment[treatment.index(flag)+1])
    if (cfg.envs!=WORLDS or cfg.steps!=plan.target or cfg.seed!=seed
            or not cfg.live_skill_observer or cfg.fixed_eval_every_steps!=0 or cfg.physical_profile!="h40-spring-only"
            or cfg.skill_adaptive_recovery!=adaptive_recovery or cfg.skill_adaptive_uphill!=adaptive_uphill
            or cfg.skill_novice_fall_relief!=relief
            or cfg.skill_uphill_stage!="none" or cfg.mission_refreshers or cfg.cross_specialty_stairs
            or cfg.skill_uphill_profile!=plan.profile_for(arm)
            or cfg.skill_reference_recovery_share!=share("--skill-reference-recovery-share")
            or cfg.skill_practice_recovery_share!=share("--skill-practice-recovery-share")
            or any(getattr(cfg,k)!=plan.uphill_share for k in ("skill_uphill_reference_share","skill_uphill_practice_share"))
            or meta["step"]!=plan.target or meta["run_name"]!=run.name
            or meta["source_provenance"]["git_commit"]!=commit or meta["robot_model_sha256"]!=MODEL):
        raise RuntimeError("Final learner differs from registered treatment")
    teacher={}
    for key,active,cls in (("live_recovery_teacher",adaptive_recovery,RecoveryTeacher),
                           ("live_uphill_teacher",adaptive_uphill,UphillTeacher)):
        if active:
            restored=(cls.from_state_dict(meta.get(key),plan.target,plan.profile) if cls is UphillTeacher else
                      cls.from_state_dict(meta.get(key),plan.target))
            teacher[key]=restored.state_dict(plan.target)
            if teacher[key]["clock"]>plan.updates*WORLDS*ROLLOUT:
                raise RuntimeError("Teacher observed more than registered budget")
        elif key in meta:
            raise RuntimeError("Unexpected active teacher")
    if plan.name=="scaffold" and plan.profile_for(arm) in ("scaffold-adaptive","scaffold-transfer"):
        from emu.adaptive_scaffold import AdaptiveScaffold
        teacher["adaptive_scaffold_teacher"]=AdaptiveScaffold.from_state_dict(meta.get("adaptive_scaffold_teacher"),plan.target).state_dict(plan.target)
    elif "adaptive_scaffold_teacher" in meta:
        raise RuntimeError("Unexpected scaffold teacher")
    rm=read(run/"run_meta.json")
    if plan.cold or plan.continuation:
        for step in plan.milestones:
            if not (run/"school_milestones"/f"step-{step}.pkl").is_file():
                raise RuntimeError("Missing frozen study milestone")
    if plan.cold:
        for step in plan.milestones:
            frozen=run/"school_milestones"/f"step-{step}.pkl"
            if not frozen.is_file(): raise RuntimeError("Missing cold developmental snapshot")
        ancestor=rm.get("ancestor_checkpoint_path")
        if ancestor and Path(ancestor).resolve().parent!=(run/"checkpoints").resolve():
            raise RuntimeError("Cold student resumed from outside its own lineage")
        if rm.get("ancestor_checkpoint_source") not in (None,commit):
            raise RuntimeError("Cold student has foreign ancestor source")
    if rm["effective_ppo_minibatches"]!=16:
        raise RuntimeError("Wrong effective minibatch count")
    out=root/"evidence"/run.name
    out.mkdir(parents=True,exist_ok=True)
    export=out/"actor.emupolicy"
    bundle=build_bundle(ck)
    if not export.exists():
        tmp=export.with_suffix(".partial")
        write_bundle(bundle,tmp)
        os.replace(tmp,export)
    if read(export)!=json.loads(json.dumps(bundle)):
        raise RuntimeError("Final export differs from checkpoint")
    _,_,actor=load_exported_actor_for_exam(export)
    coverage=live_coverage(run,commit,plan,plan.profile_for(arm))
    if (plan.cold or plan.continuation) and not any(g["start_step"]==plan.parent_step for g in coverage["segments"]):
        raise RuntimeError("Student lacks registered starting-age observation lineage")
    # Preserve raw restart/rollback segments rather than silently pooling.
    files={}
    for p in sorted((run/"live_skills").glob("*.jsonl")):
        name="live_skills/"+p.name
        publish_copy(p,out/name,sha(p))
        files[name]=sha(out/name)
    for name in ("training_config.json","run_meta.json","metrics.csv",
                 "fixed_eval.csv","performance.json","results_data.json"):
        if (run/name).is_file():
            publish_copy(run/name,out/name,sha(run/name))
            files[name]=sha(out/name)
    receipt=dict(arm=arm,seed=seed,step=plan.target,source_commit=commit,
                 parent_sha256=None if plan.cold else PARENTS[seed]["checkpoint"],checkpoint_sha256=sha(ck),
                 actor_source=actor["source"],artifact_sha256=actor["artifact_sha256"],
                 teacher=teacher,live_coverage=coverage,files=files)
    if plan.cold:
        receipt["initialization"]="random"
    if plan.continuation:
        from emu.scaffold_continuation import PARENTS as prior_parents
        receipt["parent_sha256"]=prior_parents[run.name]["checkpoint"]
        receipt["initialization"]="v5_paired_transfer_fork"
        from emu.scaffold_continuation import validate_parent
        parent_ck=root/"parents"/run.name/"checkpoints"/"parent.pkl"
        prior=load_checkpoint(parent_ck,expected_sensor_contract=training_sensor_contract(cfg))
        prior_teacher=validate_parent(cfg,parent_ck,prior["meta"])
        receipt["initial_teacher"]=prior_teacher.state_dict(plan.parent_step)
        receipt["parent_teacher"]=prior["meta"]["adaptive_scaffold_teacher"]
    if plan.cold or plan.continuation:
        receipt["milestone_sha256"]={str(step):sha(run/"school_milestones"/f"step-{step}.pkl")
                                     for step in plan.milestones}
    seal=out/"training.json"
    if seal.exists():
        if read(seal)!=receipt:
            raise RuntimeError("Final training receipt changed")
    else:
        write_new(seal,receipt)
    return out,cfg,receipt


def milestone_endpoint(root,arm,seed,step,commit,cfg,plan):
    from emu.checkpoint_io import load_checkpoint
    from emu.training_config import training_sensor_contract
    from emu.policy_export import build_bundle,write_bundle,load_exported_actor_for_exam
    run=student(root,arm,seed)
    ck=run/"school_milestones"/f"step-{step}.pkl"
    sealed=read(root/"evidence"/run.name/"training.json")
    if sha(ck)!=sealed["milestone_sha256"][str(step)]:
        raise RuntimeError("Cold milestone bytes differ from sealed training receipt")
    payload=load_checkpoint(ck,expected_sensor_contract=training_sensor_contract(cfg))
    meta=payload["meta"]
    if (meta["step"]!=step or meta["run_name"]!=run.name
            or meta["source_provenance"]["git_commit"]!=commit
            or meta["robot_model_sha256"]!=MODEL):
        raise RuntimeError("Cold milestone checkpoint differs from registration")
    out=root/"evidence"/f"{run.name}-at-{step}"
    out.mkdir(parents=True,exist_ok=True)
    policy=out/"actor.emupolicy"
    bundle=build_bundle(ck)
    if not policy.exists():
        tmp=policy.with_suffix(".partial")
        write_bundle(bundle,tmp)
        os.replace(tmp,policy)
    if read(policy)!=json.loads(json.dumps(bundle)):
        raise RuntimeError("Frozen milestone policy differs from checkpoint")
    _,_,actor=load_exported_actor_for_exam(policy)
    receipt=dict(step=step,student=run.name,source_commit=commit,
                 checkpoint_sha256=sha(ck),artifact_sha256=actor["artifact_sha256"])
    seal=out/"milestone.json"
    if seal.exists():
        if read(seal)!=receipt: raise RuntimeError("Cold milestone receipt changed")
    else: write_new(seal,receipt)
    return endpoint(out,policy,cfg,dict(git_commit=commit,step=step,seed=seed,
                  robot_model_sha256=MODEL,run_name=run.name),plan)


def compare_cold(root,plan):
    rows=[]
    for seed in plan.seeds:
        for step in (*plan.milestones,plan.target):
            paths={a:root/"evidence"/(f"{a}-s{seed}" if step==plan.target
                      else f"{a}-s{seed}-at-{step}") for a,_ in plan.arms}
            data={a:_exam_cells(read(folder/"endpoint.json"),plan.exam_seed)
                  for a,folder in paths.items()}
            base,runtime=data["U"]
            if any(rt!=runtime or set(c)!=set(base) for c,rt in data.values()):
                raise RuntimeError("Unmatched cold exam contract")
            for key,(u,n) in sorted(base.items()):
                h,hn=data["H"][0][key]
                if hn!=n: raise RuntimeError("Unmatched cold exam denominator")
                rows.append(dict(training_seed=seed,step=step,exam_seed=plan.exam_seed,
                                 exam=key[0],task=key[1],gate=key[2],attempts_each=n,
                                 U_pass=u,H_pass=h,H_minus_U_pp=round(100*(h-u)/n,6)))
    return rows


def compare(root,plan=DEFAULT):
    if plan.cold: return compare_cold(root,plan)
    if plan.continuation: return compare_continuation(root,plan)
    arms=dict(plan.arms)
    rows=[]
    for seed in plan.seeds:
        paths={"parent":root/"evidence"/f"parent-s{seed}",
               **{a:root/"evidence"/f"{a}-s{seed}" for a in arms}}
        data={a:_exam_cells(read(p/"endpoint.json"),plan.exam_seed) for a,p in paths.items()}
        base,runtime=data["parent"]
        if any(rt!=runtime or set(c)!=set(base) for c,rt in data.values()):
            raise RuntimeError("Endpoint runtime/tasks differ")
        for key,(p,n) in sorted(base.items()):
            k={a:data[a][0][key][0] for a in arms}
            if any(data[a][0][key][1]!=n for a in arms):
                raise RuntimeError("Unmatched endpoint denominator")
            row=dict(training_seed=seed,exam_seed=plan.exam_seed,exam=key[0],
                task=key[1],gate=key[2],attempts_each=n,parent_pass=p)
            row.update({f"{a}_pass":v for a,v in k.items()})
            baseline="U" if "U" in k else "W" if "W" in k else "F"
            row.update({f"{a}_minus_{baseline}_pp":round(100*(v-k[baseline])/n,6)
                        for a,v in k.items() if a!=baseline})
            if "F" in k and "H" in k: row["F_minus_H_pp"]=round(100*(k["F"]-k["H"])/n,6)
            if "T" in k and "B" in k: row["T_minus_B_pp"]=round(100*(k["T"]-k["B"])/n,6)
            if "B" in k and "H" in k: row["B_minus_H_pp"]=round(100*(k["B"]-k["H"])/n,6)
            rows.append(row)
    return rows


def compare_continuation(root,plan):
    rows=[]
    for seed in plan.seeds:
        data={}
        for arm,_ in plan.arms:
            name=f"{arm}-s{seed}"
            for age in (plan.parent_step,*plan.milestones,plan.target):
                folder=("parent-"+name if age==plan.parent_step else name if age==plan.target else f"{name}-at-{age}")
                data[arm,age]=_exam_cells(read(root/"evidence"/folder/"endpoint.json"),plan.exam_seed)
        control,treatment=[a for a,_ in plan.arms]
        base,runtime=data[control,plan.parent_step]
        if any(rt!=runtime or set(c)!=set(base) for c,rt in data.values()):
            raise RuntimeError("Continuation exam runtime/tasks differ")
        for key,(_,n) in sorted(base.items()):
            if any(c[key][1]!=n for c,rt in data.values()):
                raise RuntimeError("Unmatched continuation denominator")
            row=dict(training_seed=seed,exam_seed=plan.exam_seed,exam=key[0],task=key[1],gate=key[2],attempts_each=n)
            for arm,_ in plan.arms:
                before=data[arm,plan.parent_step][0][key][0]
                row[f"{arm}_parent_pass"]=before
                for age in plan.milestones:row[f"{arm}_at_{age}_pass"]=data[arm,age][0][key][0]
                final=data[arm,plan.target][0][key][0]
                row[f"{arm}_pass"]=final
                row[f"{arm}_change_pp"]=round(100*(final-before)/n,6)
            row[f"{treatment}_minus_{control}_pp"]=round(100*(row[f"{treatment}_pass"]-row[f"{control}_pass"])/n,6)
            row[f"{treatment}_minus_{control}_change_pp"]=round(row[f"{treatment}_change_pp"]-row[f"{control}_change_pp"],6)
            rows.append(row)
    return rows


def cliff_windows(root,plan):
    """One row per physical height, cohort and raw window. Do not merge
    overlapping restart/rollback epochs into fictitious extra evidence."""
    from emu.live_skill_uphill import uphill_heights,practice_heights
    gates=("approach","first_contact","first_support","each_foot_five","traversed","mission","survived")
    frame_gates=("forward_gt_005","reverse_lt_minus005","slow_abs_le_005",
                 "heading_aligned","command_016")
    rows=[]
    for seed in plan.seeds:
        for arm,_ in plan.arms:
            name=f"{arm}-s{seed}"
            folder=root/"evidence"/name
            for path in sorted((folder/"live_skills").glob("segment-*.jsonl")):
                lines=path.read_bytes().splitlines(keepends=True)
                for j,line in enumerate(lines):
                    try: raw=json.loads(line)
                    except (UnicodeError,json.JSONDecodeError):
                        if j==len(lines)-1 and not line.endswith(b"\n"): break
                        raise
                    profile=plan.profile_for(arm)
                    for i,h in enumerate(uphill_heights(profile)):
                        for cohort in ("reference","practice"):
                            if cohort=="practice": h=practice_heights(profile)[i]
                            prefix=f"{cohort}_uphill"
                            cells=raw["cells"]
                            row=dict(student=name,segment=path.name,epoch=raw["policy_epoch"],
                                start_step=raw["start_step"],end_step=raw["end_step"],
                                world_frames=raw["world_frames"],height_mm=round(h*1000),cohort=cohort,
                                case_frames=raw[f"uphill_{cohort}_frames_by_case"][i])
                            row["world_frame_share"]=row["case_frames"]/row["world_frames"]
                            for gate in gates:
                                cell=cells.get(f"{prefix}/{gate}/{i}",{"attempts":0,"passes":0})
                                row[gate+"_attempts"]=cell["attempts"]
                                row[gate+"_passes"]=cell["passes"]
                            for gate in frame_gates:
                                cell=cells.get(f"reference_uphill_before_approach_frame/{gate}/{i}",{}) if cohort=="reference" else {}
                                row[gate+"_frames"]=cell.get("attempts","")
                                row[gate+"_pass_frames"]=cell.get("passes","")
                            if profile in ("engagement","discovery","lift-discovery","style-discovery","scaffold-control","scaffold-train","scaffold-adaptive","scaffold-transfer"):
                                for s in range(6):
                                    key=f"practice_uphill_stage_{s}"
                                    credit=cells.get(f"{key}_frames/{i}",{})
                                    birth=cells.get(f"{key}_births/{i}",{})
                                    row[f"stage_{s}_frames"]=credit.get("attempts",0) if cohort=="practice" else ""
                                    row[f"stage_{s}_payments"]=credit.get("passes",0) if cohort=="practice" else ""
                                    row[f"stage_{s}_births"]=birth.get("attempts",0) if cohort=="practice" else ""
                                    row[f"stage_{s}_reward_sum"]=sum(
                                        a*cells.get(f"{key}_bonus_{a}/{i}",{}).get("passes",0) for a in range(1,5)
                                    ) if cohort=="practice" else ""
                                for motion in ("forward","reverse","slow"):
                                    n,total,loc=raw.get("uphill_motion_reward_sums",{}).get(f"{motion}/{i}",[0,0.,0.])
                                    row[motion+"_reward_frames"]=n if cohort=="reference" else ""
                                    row[motion+"_mean_total_reward"]=total/n if cohort=="reference" and n else ""
                                    row[motion+"_mean_locomotion_reward"]=loc/n if cohort=="reference" and n else ""
                            if plan.name in ("freedom","retention","simplicity"):
                                for s in range(6):
                                    n,relieved,full,actual,age,diverged=raw["uphill_fall_cost_sums"].get(
                                        f"{cohort}/{s}/{i}",[0,0,0.,0.,0.,0])
                                    if (type(n) is not int or type(relieved) is not int or
                                        type(diverged) is not int or not 0<=relieved<=n or
                                        not 0<=diverged<=n or not full<=actual<=0. or
                                        not 0<=age or (not relieved and abs(full-actual)>1e-5)):
                                        raise RuntimeError("Invalid fall-cost evidence")
                                    if relieved and ("--skill-novice-fall-relief" not in dict(plan.arms)[arm]
                                                     or cohort!="practice" or s==0):
                                        raise RuntimeError("Relief escaped registered treatment")
                                    row[f"stage_{s}_falls"]=n
                                    row[f"stage_{s}_relieved_falls"]=relieved
                                    row[f"stage_{s}_full_fall_cost"]=-full
                                    row[f"stage_{s}_actual_fall_cost"]=-actual
                                    row[f"stage_{s}_fall_age_sum"]=age
                                    row[f"stage_{s}_diverged_falls"]=diverged
                            if plan.name in ("discovery","movement","scaffold"):
                                for speed in (10,16,25):
                                    for gate in gates:
                                        cell=cells.get(f"{prefix}_speed_{speed}/{gate}/{i}",{})
                                        if profile not in ("discovery","lift-discovery","style-discovery","scaffold-control","scaffold-train","scaffold-adaptive","scaffold-transfer") and speed==16:
                                            cell=cells.get(f"{prefix}/{gate}/{i}",{})
                                        row[f"speed_{speed}_{gate}_attempts"]=cell.get("attempts",0)
                                        row[f"speed_{speed}_{gate}_passes"]=cell.get("passes",0)
                                for gate in gates:
                                    for count in ("attempts","passes"):
                                        if sum(row[f"speed_{speed}_{gate}_{count}"] for speed in (10,16,25))!=row[f"{gate}_{count}"]:
                                            raise RuntimeError("Discovery speed stratification differs from totals")
                            if plan.name=="scaffold":
                                for gate in ("assisted","zero_gain","post_episode_release","new_traversal",
                                             "new_traversal_after_episode_release","new_traversal_zero_gain"):
                                    cell=cells.get(f"scaffold_frame/{gate}/{i}",{}) if cohort=="practice" else {}
                                    row[f"scaffold_{gate}_frames"]=cell.get("passes",0)
                                row["scaffold_practice_frame_denominator"]=cells.get(f"scaffold_frame/assisted/{i}",{}).get("attempts",0) if cohort=="practice" else 0
                            rows.append(row)
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue()


def recovery_windows(root,plan):
    """Raw recovery counts and cumulative supported evidence per segment/epoch."""
    from emu.live_skill_ledger import summarize_segment
    from emu.live_skill_reference import REFERENCE_KICKS_MPS
    rows=[]
    for seed in plan.seeds:
        for arm,_ in plan.arms:
            name=f"{arm}-s{seed}"
            for path in sorted((root/"evidence"/name/"live_skills").glob("segment-*.jsonl")):
                epoch=None
                history=[]
                lines=path.read_bytes().splitlines(keepends=True)
                for j,line in enumerate(lines):
                    try: raw=json.loads(line)
                    except (UnicodeError,json.JSONDecodeError):
                        if j==len(lines)-1 and not line.endswith(b"\n"): break
                        raise
                    if epoch!=raw["policy_epoch"]:
                        history=[]
                        epoch=raw["policy_epoch"]
                    history.append(raw)
                    info=summarize_segment(history)
                    for i,kick in enumerate(REFERENCE_KICKS_MPS):
                        status=info[i]
                        row=dict(student=name,segment=path.name,epoch=epoch,
                            start_step=raw["start_step"],end_step=raw["end_step"],
                            world_frames=raw["world_frames"],kick_mps=kick,
                            closed_blocks=len(status["blocks"]),pending_trials=status["pending"]["attempts"],
                            status=status["status"],repeated_regression_blocks=status["repeated_regression_blocks"],
                            mastery_anchor_attempts=(status["anchor"] or {}).get("attempts",0),
                            mastery_anchor_passes=(status["anchor"] or {}).get("passes",0))
                        for cohort,field in (("reference","reference_frames_by_case"),("practice","practice_frames_by_case")):
                            cell=raw["cells"].get(f"{cohort}_recovery/mission/{i}",{})
                            row[f"{cohort}_attempts"]=cell.get("attempts",0)
                            row[f"{cohort}_passes"]=cell.get("passes",0)
                            row[f"{cohort}_frames"]=raw[field][i]
                        rows.append(row)
    if not rows: raise RuntimeError("No recovery reference windows")
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue()


def movement_windows(root,plan):
    """Decode actual frame and episode cells; never merge restart epochs."""
    from emu.live_skill_uphill import uphill_heights,practice_heights,UP_DISCOVERY_SPEEDS,UP_LIFT_TARGETS_M
    rows=[]
    for seed in plan.seeds:
        for arm,_ in plan.arms:
            profile=plan.profile_for(arm)
            name=f"{arm}-s{seed}"
            folder=root/"evidence"/name/"live_skills"
            for path in sorted(folder.glob("segment-*.jsonl")):
                lines=path.read_bytes().splitlines(keepends=True)
                for j,line in enumerate(lines):
                    try: raw=json.loads(line)
                    except (UnicodeError,json.JSONDecodeError):
                        if j==len(lines)-1 and not line.endswith(b"\n"): break
                        raise
                    cells=raw["cells"]
                    for prefix in ("reference_uphill","practice_uphill"):
                        for i in range(6):
                            for gate in ("approach","first_contact","first_support","each_foot_five","traversed","survived","mission"):
                                total=cells.get(f"{prefix}/{gate}/{i}",{})
                                strata=[cells.get(f"{prefix}_movement/{gate}/{i*9+k}",{}) for k in range(9)]
                                for count in ("attempts","passes"):
                                    if sum(cell.get(count,0) for cell in strata)!=total.get(count,0):
                                        raise RuntimeError("Movement stratification differs from episode totals")
                    for key,cell in sorted(cells.items()):
                        if not key.startswith(("movement_approach_frame/","reference_uphill_movement/","practice_uphill_movement/")): continue
                        prefix,gate,index=key.split("/")
                        index=int(index)
                        frame=prefix=="movement_approach_frame"
                        case,rem=divmod(index,9)
                        si,li=divmod(rem,3)
                        practice=case>=6 if frame else prefix=="practice_uphill_movement"
                        i=case%6
                        if not 0<=case<(12 if frame else 6): raise RuntimeError("Invalid movement cell")
                        if (not practice and (si!=1 or li!=0)) or (profile!="lift-discovery" and li!=0):
                            raise RuntimeError("Unexpected movement command stratum")
                        heights=practice_heights(profile) if practice else uphill_heights(profile)
                        rows.append(dict(student=name,segment=path.name,epoch=raw["policy_epoch"],
                            start_step=raw["start_step"],end_step=raw["end_step"],
                            cohort="practice" if practice else "reference",
                            height_mm=round(heights[i]*1000),speed_mps=UP_DISCOVERY_SPEEDS[si],
                            lift_mm=round(UP_LIFT_TARGETS_M[li]*1000),
                            denominator="approach_frames" if frame else "completed_episodes",
                            gate=gate,attempts=cell["attempts"],passes=cell["passes"]))
    if not rows: raise RuntimeError("No movement diagnostic cells")
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue()


def scaffold_dose_windows(root,plan):
    """Actual terminal counts by birth dose/generation, never pooled across epochs."""
    from emu.adaptive_scaffold import CODES,GATES
    from emu.live_skill_uphill import practice_heights
    rows=[]
    for seed in plan.seeds:
        for arm,_ in plan.arms:
            if plan.profile_for(arm) not in ("scaffold-adaptive","scaffold-transfer"):continue
            name=f"{arm}-s{seed}"
            for path in sorted((root/"evidence"/name/"live_skills").glob("segment-*.jsonl")):
                for line in path.read_bytes().splitlines(keepends=True):
                    try: raw=json.loads(line)
                    except ValueError:
                        if line.endswith(b"\n"):raise
                        continue
                    for key,cell in sorted(raw["cells"].items()):
                        if not key.startswith("scaffold_dose/"):continue
                        _,case,code,gate=key.split("/")
                        case,code=int(case),int(code)
                        if not 0<=case<6 or not 0<=code<=25024 or gate not in GATES:
                            raise RuntimeError("Invalid dose export identity")
                        rows.append(dict(student=name,segment=path.name,policy_epoch=raw["policy_epoch"],
                            start_step=raw["start_step"],end_step=raw["end_step"],
                            height_mm=round(1000*practice_heights(plan.profile_for(arm))[case]),generation=code//CODES,
                            upward_gain=(code%CODES//5)/4,forward_gain=(code%5)/4,
                            gate=gate,attempts=cell["attempts"],passes=cell["passes"]))
    if not rows:raise RuntimeError("Missing adaptive scaffold terminal evidence")
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue()


def transfer_windows(root,plan):
    from emu.live_skill_uphill import practice_heights
    rows=[]
    for seed in plan.seeds:
        for path in sorted((root/"evidence"/f"B-s{seed}"/"live_skills").glob("segment-*.jsonl")):
            for line in path.read_bytes().splitlines(keepends=True):
                try: raw=json.loads(line)
                except (UnicodeError,json.JSONDecodeError):
                    if line.endswith(b"\n"):raise
                    continue
                for case,h in enumerate(practice_heights("scaffold-transfer")):
                    for cohort in ("nominal","varied"):
                        for support in ("zero","supported"):
                            cell=raw["cells"].get(f"transfer_mission/{cohort}/{support}/{case}",{})
                            rows.append(dict(student=f"B-s{seed}",segment=path.name,epoch=raw["policy_epoch"],
                                start_step=raw["start_step"],end_step=raw["end_step"],height_mm=round(1000*h),
                                birth_cohort=cohort,support=support,attempts=cell.get("attempts",0),passes=cell.get("passes",0)))
    if not rows:raise RuntimeError("Missing transfer evidence")
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue()


def report(root,plan=DEFAULT):
    rows=compare(root,plan)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    cliff=cliff_windows(root,plan) if plan.profile in ("cliff","engagement") else None
    recovery=recovery_windows(root,plan) if plan.name in ("retention","simplicity","cold","discovery","movement","scaffold") else None
    movement=movement_windows(root,plan) if plan.name=="movement" else None
    doses=scaffold_dose_windows(root,plan) if plan.name=="scaffold" else None
    transfer=transfer_windows(root,plan) if plan.continuation else None
    out=root/plan.result
    tmp=out.with_suffix(".zip.partial")
    if out.exists():
        with zipfile.ZipFile(out) as z:
            if (json.loads(z.read("study.json"))!=read(root/"study.json")
                    or z.read("comparison.csv").decode()!=buf.getvalue()
                    or (cliff is not None and z.read("cliff_windows.csv").decode()!=cliff)
                    or (recovery is not None and z.read("recovery_windows.csv").decode()!=recovery)
                    or (movement is not None and z.read("movement_windows.csv").decode()!=movement)
                    or (doses is not None and z.read("scaffold_doses.csv").decode()!=doses)
                    or (transfer is not None and z.read("transfer_windows.csv").decode()!=transfer)
                    or z.testzip() is not None):
                raise RuntimeError("Existing results archive differs")
        return out
    preserve_unsealed(tmp)
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED) as z:
        z.write(root/"study.json","study.json")
        z.writestr("comparison.csv",buf.getvalue())
        if cliff is not None: z.writestr("cliff_windows.csv",cliff)
        if recovery is not None: z.writestr("recovery_windows.csv",recovery)
        if movement is not None: z.writestr("movement_windows.csv",movement)
        if doses is not None: z.writestr("scaffold_doses.csv",doses)
        if transfer is not None: z.writestr("transfer_windows.csv",transfer)
        z.writestr("README.md","Matched "+plan.name+" pilot. Raw live windows and teacher decisions "
          "are training evidence, not independent trials. Exams use the same registered "
          "seed across matched students and ages. Do not pool restart/rollback epochs blindly. "
          +("Three random-initialization pairs; frozen intermediate policies examined after training. "
            if plan.cold else "Two V5 adaptive parents; paired unchanged and mixed-geometry learners with frozen midpoint. " if plan.continuation else "Two independent parent learners. ")
          +"No automatic promotion. No actor/checkpoint binaries.\n")
        for p in sorted((root/"acceptance").glob("*.json")):
            z.write(p,str(p.relative_to(root)))
        for seed in plan.seeds:
            if not plan.cold:
                parents=([root/"parents"/f"{a}-s{seed}" for a,_ in plan.arms] if plan.continuation else [root/"parents"/f"s{seed}"])
                for parent in parents:
                    for name in ("stage.json","training_config.json"):
                        z.write(parent/name,str((parent/name).relative_to(root)))
            names=[f"{a}-s{seed}" for a,_ in plan.arms]
            if plan.continuation: names.extend(f"parent-{a}-s{seed}" for a,_ in plan.arms)
            elif not plan.cold: names.insert(0,f"parent-s{seed}")
            if plan.cold or plan.continuation: names.extend(f"{a}-s{seed}-at-{step}" for a,_ in plan.arms
                               for step in plan.milestones)
            for name in names:
                folder=root/"evidence"/name
                kinds=("endpoint",) if name.startswith("parent-") or "-at-" in name else ("endpoint","training")
                if "-at-" in name:
                    z.write(folder/"milestone.json",str((folder/"milestone.json").relative_to(root)))
                for kind in kinds:
                    seal=folder/(kind+".json")
                    r=read(seal)
                    require_files(folder,r["files"])
                    z.write(seal,str(seal.relative_to(root)))
                    for rel in r["files"]:
                        p=folder/rel
                        z.write(p,str(p.relative_to(root)))
    os.replace(tmp,out)
    return out


def go(root,parent_root,plan=DEFAULT):
    os.environ["EMU_PHYSICAL_PROFILE"]="h40-spring-only"
    os.environ.pop("EMU_COLD_SCHOOL_MILESTONES",None)
    commit=source()
    verify_model()
    root=root_checked(root)
    parent_root=Path(parent_root).expanduser().resolve()
    if root==parent_root or parent_root in root.parents or root in parent_root.parents:
        raise ValueError("Pilot must use a separate study root")
    root.mkdir(parents=True,exist_ok=True)
    with locked(root):
        spec=plan.spec(parent_root)
        spec.update(status="registered_unattended",source_commit=commit,
                    exam_policy=("frozen 40/80/120/160M after training, matched single seed"
                                 if plan.cold else "matched V5 parent, frozen midpoint and final; new matched seed" if plan.continuation else "parent and final only, matched single seed"))
        spec=json.loads(json.dumps(spec))
        lock=root/"study.json"
        if lock.exists():
            if read(lock)!=spec:
                raise RuntimeError("Study source/recipe registration differs")
        else:
            write_new(lock,spec)
        if plan.name=="scaffold":
            aborts=sorted((root/"runs").glob("*/scaffold_abort.json"))
            if aborts:
                raise RuntimeError("Catastrophic scaffold abort recorded; inspect evidence before a new registered experiment: "+str(aborts[0]))
        with timed_stage("setup","study"):
            if plan.continuation:
                parents={(a,s):stage_continuation_parent(root,parent_root,a,s) for s in plan.seeds for a,_ in plan.arms}
            else:
                shared={s:None if plan.cold else stage_parent(root,parent_root,s) for s in plan.seeds}
                parents={(a,s):shared[s] for s in plan.seeds for a,_ in plan.arms}
            # Verify each actual launch using production CLI before expensive GPU work.
            for (arm,seed),p in parents.items():
                call("-m","emu.cli","train","--check-resume-only",*train_args(root,arm,seed,p,plan))
        smoke(root,commit,plan)
        from emu.training_config import TrainingConfig
        if plan.continuation:
            from emu.scaffold_continuation import SOURCE,parent_name
            for (arm,seed),p in parents.items():
                cfg=TrainingConfig.load(p/"training_config.json")
                endpoint(root/"evidence"/f"parent-{arm}-s{seed}",p/"actor.emupolicy",cfg,
                         dict(git_commit=SOURCE,step=plan.parent_step,seed=seed,
                              robot_model_sha256=MODEL,run_name=parent_name(f"{arm}-s{seed}")),plan)
        elif not plan.cold:
            for seed in plan.seeds:
                p=parents[(plan.arms[0][0],seed)]
                cfg=TrainingConfig.load_research_ancestor(p/"training_config.json")
                endpoint(root/"evidence"/f"parent-s{seed}",p/"actor.emupolicy",cfg,
                         dict(git_commit=PARENT_SOURCE,step=PARENT_STEP,seed=seed,
                              robot_model_sha256=MODEL,run_name=f"A-s{seed}"),plan)
        if plan.cold or plan.continuation:
            os.environ["EMU_COLD_SCHOOL_MILESTONES"]=",".join(map(str,plan.milestones))
        # Rotate treatment order across parents to reduce systematic time bias.
        order=tuple(a for a,_ in plan.arms)
        for i,seed in enumerate(plan.seeds):
            for arm in (order if i%2==0 else order[::-1]):
                print(f"STUDENT {arm}-s{seed}: {plan.parent_step:,} -> {plan.target:,}",flush=True)
                with timed_stage("train",f"{arm}-s{seed}"):
                    call("-m","emu.cli","train",*train_args(root,arm,seed,parents[(arm,seed)],plan))
                    out,cfg,r=verify_final(root,arm,seed,commit,plan)
                if plan.cold or plan.continuation:
                    for step in plan.milestones:
                        milestone_endpoint(root,arm,seed,step,commit,cfg,plan)
                endpoint(out,out/"actor.emupolicy",cfg,dict(git_commit=commit,
                         step=plan.target,seed=seed,robot_model_sha256=MODEL,run_name=f"{arm}-s{seed}"),plan)
        with timed_stage("package","study"):
            result=report(root,plan)
        print("UPLOAD READY:",result,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--parent-root",type=Path,
        default=Path.home()/"emu-data/studies/ks150-abc-unattended-v2")
    p.add_argument("--classroom",choices=("original","cliff","engagement","freedom","retention","simplicity","cold","discovery","movement","scaffold","continuation"),default="original")
    a=p.parse_args(argv)
    from scripts.studio_bridge import legacy_eta_monitor
    plan={"original":DEFAULT,"cliff":cliff_plan(),"engagement":engagement_plan(),
          "freedom":freedom_plan(),"retention":retention_plan(),
          "simplicity":simplicity_plan(),"cold":cold_plan(),"discovery":discovery_plan(),"movement":movement_plan(),"scaffold":scaffold_plan(),"continuation":continuation_plan()}[a.classroom]
    with legacy_eta_monitor(a.root):
        go(a.root,a.parent_root,plan)


if __name__=="__main__":
    main()
