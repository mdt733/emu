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
    assert q.target==162004992 and q.updates==320 and q.exam_seed==9873
    a=dict(q.arms)
    assert tuple(a)==("W","A") and a["W"][:-1]==a["A"][:-1]
    assert [q.profile_for(n) for n in a]==["scaffold-control","scaffold-adaptive"]
    assert q.common==p.discovery_plan().common
