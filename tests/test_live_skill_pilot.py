"""Offline watchdog for live-school pilot orchestration and raw window coverage."""
from pathlib import Path
import json
from contextlib import nullcontext

import pytest

from scripts import live_skill_pilot as p


def test_pilot_unattended_resume(tmp_path,monkeypatch):
    from emu import checkpoint_io
    from emu.training_config import TrainingConfig
    root=tmp_path/"pilot"
    parent_root=tmp_path/"parents"
    complete=set()
    events=[]
    interrupt=[True]
    monkeypatch.setattr(p,"source",lambda:"commit")
    monkeypatch.setattr(p,"verify_model",lambda:None)
    monkeypatch.setattr(p,"root_checked",lambda root:root.resolve())
    monkeypatch.setattr(p,"locked",lambda root:nullcontext())
    monkeypatch.setattr(p,"stage_parent",lambda root,old,seed:root/"parents"/str(seed))
    monkeypatch.setattr(checkpoint_io,"find_resume",lambda run:
        run/"checkpoints"/"latest.pkl" if run.name in complete else None)
    monkeypatch.setattr(TrainingConfig,"load_research_ancestor",lambda path:None)
    def call(*args):
        if args[1]=="scripts.smoke_gpu_carpet":
            assert "--live-recovery-smoke" in args and "--live-uphill-smoke" in args
            events.append("smoke")
            return
        n=Path(args[args.index("--run-dir")+1]).name
        mode=args[args.index("--resume")+1]
        if "--check-resume-only" in args:
            events.append(("check",n,mode))
            return
        events.append(("train",n,mode))
        if n=="R-s9501" and interrupt[0]:
            interrupt[0]=False
            complete.add(n)
            raise RuntimeError("interrupted")
        complete.add(n)
    monkeypatch.setattr(p,"call",call)
    monkeypatch.setattr(p,"endpoint",lambda folder,policy,cfg,expected,plan:
        events.append(("endpoint",expected["run_name"])))
    monkeypatch.setattr(p,"verify_final",lambda root,arm,seed,commit,plan:
        (root/"evidence"/f"{arm}-s{seed}",None,None))
    monkeypatch.setattr(p,"report",lambda root,plan:events.append("archive") or root/"results.zip")
    with pytest.raises(RuntimeError,match="interrupted"):
        p.go(root,parent_root)
    assert events.count("smoke")==1 and "archive" not in events
    p.go(root,parent_root)
    assert events.count("smoke")==1 and events[-1]=="archive"
    train=[x for x in events if isinstance(x,tuple) and x[0]=="train"]
    assert [x[1] for x in train[-6:]]==[
        "U-s9501","R-s9501","H-s9501","H-s9502","R-s9502","U-s9502"]
    assert train[-6][2]==train[-5][2]=="auto"
    assert train[-4][2].endswith("/checkpoints/parent.pkl")
    with pytest.raises(RuntimeError,match="registration differs"):
        p.go(root,tmp_path/"wrong-parent")


def test_live_coverage_preserves_torn_tail_and_separates_epochs(tmp_path):
    d=tmp_path/"live_skills"
    d.mkdir()
    def window(start,end,epoch):
        return dict(source_commit="commit",worlds=p.WORLDS,
            start_step=start,end_step=end,world_frames=end-start,policy_epoch=epoch,
            cells={"reference_recovery/mission/0":dict(attempts=41,passes=31),
                   "reference_uphill/mission/5":dict(attempts=42,passes=8)},
            practice_frames_by_case=[100]*6,uphill_practice_frames_by_case=[200]*6)
    start=p.PARENT_STEP
    mid=start+131072
    first=d/"segment-a.jsonl"
    first.write_text(json.dumps(window(start,mid,0))+'\n{"torn":')
    second=d/"segment-b.jsonl"
    second.write_text(json.dumps(window(start,mid,0))+"\n"+
                      json.dumps(window(mid,p.TARGET,1))+"\n")
    r=p.live_coverage(tmp_path,"commit")
    assert len(r["segments"])==3 and r["unparsed_interrupted_tails"]==[first.name]
    assert r["segments"][-1]["reference_uphill_attempts"][5]==42
    assert first.read_text().endswith('{"torn":')
    second.write_text(second.read_text()+"not json\n")
    with pytest.raises(json.JSONDecodeError):
        p.live_coverage(tmp_path,"commit")


def test_cliff_plan_equal_budget_and_distinct_result(tmp_path):
    q=p.cliff_plan()
    assert q.profile=="cliff" and q.updates==100
    assert q.target==133169152
    assert tuple(dict(q.arms))==("U","H")
    assert q.spec(tmp_path)["total_additional_steps"]==52428800
    assert q.exam_seed!=p.DEFAULT.exam_seed
    assert q.result!=p.DEFAULT.result
    for flag in ("--skill-uphill-reference-share","--skill-uphill-practice-share"):
        assert q.common[q.common.index(flag)+1]==".25"
    assert q.common[q.common.index("--skill-uphill-profile")+1]=="cliff"
    assert p.DEFAULT.uphill_share==.15 and p.DEFAULT.target==p.TARGET


def test_engagement_plan_preserves_matched_control_and_old_profile():
    q=p.engagement_plan()
    assert q.profile=="engagement" and q.updates==160
    assert q.target==141033472
    assert q.spec(Path("/tmp/parent"))["total_additional_steps"]==83886080
    assert dict(q.arms)=={"U":(),"H":("--skill-adaptive-uphill",)}
    assert q.exam_seed==9863 and q.result=="results-live-skill-engagement.zip"
    assert p.cliff_plan().profile=="cliff" and p.cliff_plan().updates==100


def test_freedom_plan_matches_engagement_and_isolates_treatment():
    q=p.freedom_plan()
    assert q.profile=="engagement" and q.updates==160
    assert q.common==p.engagement_plan().common
    assert q.target==141033472
    assert q.spec(Path("/tmp/parent"))["total_additional_steps"]==125829120
    assert dict(q.arms)=={"U":(),"H":("--skill-adaptive-uphill",),
        "F":("--skill-adaptive-uphill","--skill-novice-fall-relief")}
    assert q.exam_seed==9864 and q.result=="results-live-skill-freedom.zip"


def test_retention_plan_distinguishes_coverage_and_adaptation():
    q=p.retention_plan()
    assert q.profile=="engagement" and q.updates==240 and q.target==151519232
    assert q.spec(Path("/tmp/parent"))["total_additional_steps"]==188743680
    arms=dict(q.arms)
    assert tuple(arms)==("F","B","T")
    assert arms["T"]==(*arms["B"],"--skill-adaptive-recovery")
    for a,r,pr in (("F",".15",".15"),("B",".50",".25"),("T",".50",".25")):
        flags=(*q.common,*arms[a])
        for flag,value in (("--skill-reference-recovery-share",r),("--skill-practice-recovery-share",pr)):
            assert flags.count(flag)==1 and flags[flags.index(flag)+1]==value
        assert "--skill-adaptive-uphill" in flags and "--skill-novice-fall-relief" in flags
    assert q.result=="results-live-skill-retention.zip"
    assert p.freedom_plan().updates==160


def test_simplicity_plan_is_matched_ablation():
    q=p.simplicity_plan()
    assert q.common==p.retention_plan().common
    assert q.updates==240 and q.target==151519232 and q.exam_seed==9866
    a=dict(q.arms)
    assert tuple(a)==("U","H","B")
    assert a["H"]==("--skill-adaptive-uphill",*a["U"])
    assert a["B"]==p.retention_plan().arms[1][1]
    assert tuple(x for x in a["B"] if x!="--skill-novice-fall-relief")==a["H"]
    assert "--skill-adaptive-recovery" not in (*q.common,*a["B"])
    assert q.spec(Path("/tmp/parent"))["total_additional_steps"]==188743680


def test_cold_plan_random_init_and_matched_budget():
    from emu.cold_school_contract import MILESTONES, FINAL_STEP
    q=p.cold_plan()
    assert q.cold and q.parent_step==0 and q.target==FINAL_STEP==160038912
    assert q.seeds==(9601,9602,9603) and q.milestones==MILESTONES
    assert q.spec(Path("/tmp/ignored"))["parents"]=={}
    assert q.spec(Path("/tmp/ignored"))["total_additional_steps"]==960233472
    assert q.spec(Path("/tmp/ignored"))["initialization"]=="random"
    assert dict(q.arms)["H"]==("--skill-adaptive-uphill",*dict(q.arms)["U"])
    assert "--skill-novice-fall-relief" not in dict(q.arms)["H"]
    assert "--skill-adaptive-recovery" not in dict(q.arms)["H"]


def test_discovery_plan_only_changes_practice_profile():
    q=p.discovery_plan()
    assert q.target==151519232 and q.updates==240 and q.exam_seed==9868
    assert q.seeds==(9501,9502) and q.uphill_share==.25
    assert q.profile_for("U")=="engagement" and q.profile_for("W")=="discovery"
    a=dict(q.arms)
    assert a["U"][:-1]==a["W"][:-1]
    for name,flags in q.arms:
        complete=(*q.common,*flags)
        assert complete.count("--skill-uphill-profile")==1
        assert "--skill-adaptive-uphill" not in complete
        assert "--skill-novice-fall-relief" not in complete
        assert "--skill-adaptive-recovery" not in complete
        for flag in ("--terrain-step-max-m","--academy-height-cap-m"):
            assert complete[complete.index(flag)+1]==".055"


def test_movement_plan_matched_arms():
    q=p.movement_plan()
    assert q.target==151519232 and q.updates==240 and q.exam_seed==9869
    a=dict(q.arms)
    assert tuple(a)==("W","L","O")
    assert a["W"][:-1]==a["L"][:-1]==a["O"][:-1]
    assert [q.profile_for(n) for n in a]==["discovery","lift-discovery","style-discovery"]
    assert q.common==p.discovery_plan().common
    assert "--skill-adaptive-uphill" not in a["W"]


def test_scaffold_plan_matched_arms():
    q=p.scaffold_plan()
    assert q.target==162004992 and q.updates==320 and q.exam_seed==9874
    a=dict(q.arms)
    assert tuple(a)==("W","A") and a["W"][:-1]==a["A"][:-1]
    assert [q.profile_for(n) for n in a]==["scaffold-control","scaffold-adaptive"]
    assert q.common==p.discovery_plan().common


def test_scaffold_manifest_real_cli_config(tmp_path, monkeypatch):
    """Exercise the real parser AND one_run_config for every registered student.

    Merely checking profile strings in the study plan missed the V3 setup
    failure. Never launch training, write checkpoints or require a GPU here.
    """
    from emu import checkpoint_io, run
    from emu.cli import main
    plan=p.continuation_plan()
    manifest=json.loads((Path(__file__).resolve().parent/"fixtures"/"scaffold-v6.json").read_text())
    assert manifest["id"]=="ks150-live-skill-scaffold-v6"
    assert manifest["parent_step"]==plan.parent_step and manifest["target_step"]==plan.target
    assert manifest["result"]==plan.result
    monkeypatch.setattr(checkpoint_io,"find_resume",lambda _:None)
    configs=[]
    def capture(ns):
        configs.append(run.one_run_config(ns))
        return 0
    monkeypatch.setattr(run,"train_one",capture)
    for seed in plan.seeds:
        for arm,_ in plan.arms:
            from emu.scaffold_continuation import PARENTS as prior_parents, SOURCE
            args=p.train_args(tmp_path,arm,seed,tmp_path/"parents"/f"{arm}-s{seed}",plan)
            assert args[args.index("--research-parent-source")+1]==SOURCE
            assert args[args.index("--research-parent-sha256")+1]==prior_parents[f"{arm}-s{seed}"]["checkpoint"]
            assert main(["train","--check-resume-only",*args])==0
            cfg=configs[-1]
            assert cfg.skill_uphill_profile==plan.profile_for(arm)
            assert cfg.skill_uphill_reference_share==cfg.skill_uphill_practice_share==.25
            assert cfg.live_skill_observer and not cfg.skill_adaptive_uphill
            assert cfg.envs==4096 and cfg.steps==plan.target and cfg.seed==seed
    assert len(configs)==4
    args=p.train_args(tmp_path,"A",plan.seeds[0],tmp_path/"parent",plan)
    for flag,bad in (("--skill-uphill-reference-share",".251"),
                     ("--skill-uphill-practice-share",".251"),
                     ("--skill-uphill-practice-share","0")):
        invalid=list(args)
        invalid[invalid.index(flag)+1]=bad
        with pytest.raises(ValueError,match="uphill reference/practice|Scaffold school requires"):
            main(["train","--check-resume-only",*invalid])
    with pytest.raises(ValueError,match="Discovery uses uniform practice"):
        main(["train","--check-resume-only",*args,"--skill-adaptive-uphill"])
    with pytest.raises(ValueError,match="Discovery uses uniform practice"):
        main(["train","--check-resume-only",*args,"--skill-uphill-stage","first_support"])


def test_uphill_profile_budget_registry():
    from emu.live_skill_uphill import UPHILL_PROFILES, DISCOVERY_PROFILES, uphill_share_cap
    from emu.scaffold_school import PROFILES
    assert len(set(UPHILL_PROFILES))==len(UPHILL_PROFILES)
    assert set(PROFILES)<=set(DISCOVERY_PROFILES)<=set(UPHILL_PROFILES)
    assert uphill_share_cap("ladder")==.15
    assert all(uphill_share_cap(profile)==.25 for profile in UPHILL_PROFILES if profile!="ladder")
    with pytest.raises(ValueError,match="Unknown uphill"):
        uphill_share_cap("unregistered")


def test_v4_focus_registered():
    from emu.live_skill_uphill import practice_heights
    q=p.scaffold_plan()
    assert all(practice_heights(q.profile_for(a))==(.028,.030,.032,.034,.038,.048) for a,_ in q.arms)

def test_continuation_exact_budget_and_recipe(tmp_path):
    from emu.scaffold_continuation import PARENT_STEP,TARGET,MIDPOINT,PARENTS,SOURCE,STUDY,parent_exam_names
    from emu.cold_school_contract import requested_milestones,milestone_exam_names
    q=p.continuation_plan()
    v4=p.scaffold_plan()
    assert q.parent_step==PARENT_STEP and q.target==TARGET and q.milestones==(MIDPOINT,)
    assert q.common==v4.common and q.seeds==v4.seeds
    assert dict(q.arms)['A']==dict(v4.arms)['A'] and q.profile_for('B')=='scaffold-transfer'
    assert q.updates==320 and q.exam_seed!=v4.exam_seed
    spec=q.spec(tmp_path)
    assert spec["parents"]==PARENTS and spec["parent_source"]==SOURCE
    assert spec["total_additional_steps"]==167772160 and spec["scaffold_contract"]["final_step"]==TARGET
    assert requested_milestones(str(MIDPOINT),4096,TARGET,True)==(MIDPOINT,)
    assert milestone_exam_names("A-s9501",PARENT_STEP,TARGET)==(f"A-s9501-at-{MIDPOINT}","A-s9501")
    assert parent_exam_names(dict(id="ks150-live-skill-scaffold-v6",students=list(PARENTS),parent_step=PARENT_STEP))==tuple("parent-"+s for s in PARENTS)


def test_continuation_comparison_uses_own_parent(tmp_path,monkeypatch):
    q=p.continuation_plan()
    key=("pulse","step/test/0","mission")
    for seed in q.seeds:
        for arm,_ in q.arms:
            name=f"{arm}-s{seed}"
            counts=(2,4,5) if arm=="A" else (2,6,6)
            for folder,k in zip(("parent-"+name,f"{name}-at-{q.milestones[0]}",name),counts):
                path=tmp_path/"evidence"/folder/"endpoint.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(dict(k=k)))
    monkeypatch.setattr(p,"_exam_cells",lambda r,seed:({key:(r["k"],10)},"same"))
    rows=p.compare(tmp_path,q)
    assert len(rows)==2
    assert all(r["A_parent_pass"]==2 and r["B_parent_pass"]==2 and r["B_minus_A_change_pp"]==10 for r in rows)
