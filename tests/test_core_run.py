"""Four maintained run contracts: held-out physics, source-locked forks and checkpoint safety.

The 140M / 20M / eight-arm tournament launch scripts were disposable.
Test the *one training CLI and checkpoint contract* they exercised rather
than retaining obsolete campaign code just to keep its tests green.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import patch

import numpy as np
import pytest

from scripts.smoke_training_lifecycle import configs
from emu.training_config import training_sensor_contract
from emu.contracts import OBS_SCHEMA_TERRAIN
from emu.run import one_run_config

EXAMPLE_STEPS=50_000_000
ENVS=2048

def training_flags(run_dir: Path, seed: int = 735) -> list[str]:
    """Representative modern training CLI, NOT a second experiment launcher."""
    return [
        "train", "--run-dir", str(run_dir),
        "--steps", str(EXAMPLE_STEPS), "--envs", str(ENVS),
        "--seed", str(seed), "--device", "cuda", "--profile", "sim2real",
        "--pitch-deg", "8", "--terrain-actor",
        "--terrain-step-max-m", ".08", "--unified-capabilities",
        "--terrain-carpet", "--carpet-prisms",
        "--carpet-transition-cap-deg", "3",
        "--foundation-steps", "10000000", "--foundation-mix", "main",
        "--growth-recipe", "main-mature", "--teaching-schedule", "terrain-early",
        "--terrain-lesson", "coherent-careful", "--force-program", "gentle",
        "--athletic-rehearsal-share", ".10", "--retention-share", ".15",
        "--academy-stream", "--academy-intro-steps", "600000000",
        "--academy-start-steps", "800000000",
        "--academy-intro-share", ".10", "--academy-ramp-steps", "10000000",
        "--academy-max-share", ".40", "--academy-height-cap-m", ".15",
        "--academy-course-episode-frames", "1200",
        "--fixed-eval-every-steps", "50000000",
        "--solver-iterations", "2", "--solver-ls-iterations", "4",
    ]


def test_current_cli_forks_preserve_sensor_and_reward_economics(tmp_path):
    _verify_dev_birth_ramp()
    _verify_mission_refresher()
    _verify_refresher_replay()
    _verify_refresher_budget_properties()
    _verify_refresher_pin(tmp_path)
    _verify_abc_campaign_contract(tmp_path)
    _verify_abc_go_state_machine(tmp_path)
    _verify_abc_unattended_review(tmp_path)
    _verify_dev_real_height_limits()
    _verify_dev_cli_contract(tmp_path)
    from emu.cli import main as emu_cli_main
    cli_args=training_flags(tmp_path/"run")
    seen=[]
    def capture(ns):
        seen.append(one_run_config(ns))
        return 0
    with patch("emu.run.train_one",side_effect=capture):
        assert emu_cli_main(cli_args)==0
    cfg=seen[0]
    assert cfg.terrain_lesson=="coherent-careful"
    assert cfg.teaching_schedule=="terrain-early"
    assert cfg.fixed_eval_every_steps==50_000_000
    assert cfg.difficulty_base_step==pytest.approx(.0024)
    assert cfg.fall_target==pytest.approx(.34)
    assert (cfg.vx_hi_max,cfg.vx_lo_min,cfg.vy_max_mps,cfg.yaw_max_rad_s)==pytest.approx(
        (.60,-.20,.22,1.50))
    assert (cfg.combo_probe_frac,cfg.phase_speed_gain,cfg.regime_command_frac,
            cfg.combo_mix_frac)==pytest.approx((.12,1.25,.85,.88))
    assert cfg.frontier_push_safety_n==pytest.approx(.70)
    assert cfg.push_max_force_n==pytest.approx(4.)
    assert cfg.capability_field_mode=="shadow"
    assert cfg.freeze_obs_norm_after_steps==0
    assert cfg.stillness_birth_frac==0.
    assert cfg.science_step_finish_on_transfer is False

    # Final and intermediate training reports must describe the identical
    # resolved next-birth allocation; this helper never changes the teacher.
    from emu.training import _annotate_teaching_report
    from emu.capability_focus import FOCUS_NAMES, teaching_profile
    expected_params = {
        'regime_frac_steady': .4,
        'regime_frac_transition': .35,
        'regime_frac_resilience': .25,
        'foundation_control_mix': .12,
        'athletic_rehearsal_frac': .10,
        'specialist_mix': .8,
        'focus_weight_step': .25,
        'academy_episode_probability': .3,
        **{'focus_weight_' + name: .25 for name in FOCUS_NAMES},
    }
    report = {'already_measured': 7}
    _annotate_teaching_report(
        report, expected_params, step=cfg.foundation_steps+1,
        args=cfg, steady_difficulty=.2)
    assert report['already_measured'] == 7
    assert tuple(report['regime_frac_'+r] for r in (
        'steady','transition','resilience')) == (.4,.35,.25)
    assert report['academy_expected_birth_fraction'] == pytest.approx(
        (1.-.10)*.8*.25*.3)
    assert report['foundation_control_mix'] == .12
    assert all(report['focus_alloc_'+name] == .25 for name in FOCUS_NAMES)
    assert report['teaching_profile'] == teaching_profile(
        step=cfg.foundation_steps+1, foundation_steps=cfg.foundation_steps,
        foundation_mix=cfg.foundation_mix, steady_difficulty=.2).name
    plain={'already_measured': 7}
    _annotate_teaching_report(
        plain, expected_params, step=cfg.foundation_steps+1,
        args=replace(cfg, unified_capability_focus=False),
        steady_difficulty=.2)
    assert plain == {'already_measured': 7}

    with patch("emu.run.train_one",side_effect=capture):
        assert emu_cli_main(cli_args+["--science-step-finish-on-transfer"])==0
    assert seen[-1].science_step_finish_on_transfer is True
    with patch("emu.run.train_one",side_effect=capture):
        assert emu_cli_main(cli_args+[
            "--stair-survival-curriculum","--science-step-goal-weight",".12"])==0
    assert seen[-1].stair_survival_curriculum is True
    # Teacher method and checkpoint origin are independent. A real fork
    # is authenticated later by inspect_run using physical/model/source
    # SHA and the *actual* checkpoint bytes.
    with patch("emu.run.train_one",side_effect=capture):
        assert emu_cli_main(cli_args+[
            "--stair-survival-curriculum",
            "--resume","/tmp/research-parent/checkpoints/milestone_140m.pkl"])==0
        assert emu_cli_main(cli_args+["--stair-survival-curriculum"])==0
    assert seen[-2].stair_survival_curriculum
    assert seen[-1].stair_survival_curriculum
    # An optional goal-position reward is not required just to gather
    # real first-lip support and full first-life survival evidence.
    with pytest.raises(ValueError,match="full first-life"):
        emu_cli_main(cli_args+[
            "--stair-survival-curriculum","--science-step-goal-weight",".12",
            "--science-step-finish-on-transfer"])
    assert cfg.stair_survival_curriculum is False
    # Catch the real bug found during this review: public --resume auto
    # becomes a CONCRETE checkpoint path before the trainer is called.
    from emu.training import is_external_research_checkpoint
    root=tmp_path/"student"
    own=root/"checkpoints"/"latest.pkl"
    other=tmp_path/"parent"/"checkpoints"/"milestone_140m.pkl"
    assert not is_external_research_checkpoint("",root)
    assert not is_external_research_checkpoint("auto",root)
    assert not is_external_research_checkpoint(str(own),root)
    assert is_external_research_checkpoint(str(other),root)
    # Cross-source authentic research may use ANY full checkpoint with
    # source+exact bytes, not only one awkwardly named final.pkl.
    import hashlib
    from emu.run import _validate_cross_source_research_parent
    other.parent.mkdir(parents=True)
    other.write_bytes(b"frozen PPO checkpoint fixture: 140M")
    parent_source="a"*40
    new_source="b"*40
    parent_sha=hashlib.sha256(other.read_bytes()).hexdigest()
    payload={"meta":{"source_provenance":{"git_commit":parent_source}}}
    _validate_cross_source_research_parent(
        other,payload=payload,expected_source=parent_source,
        expected_sha256=parent_sha,provenance={"commit":new_source})
    with pytest.raises(RuntimeError,match="SHA256 changed"):
        _validate_cross_source_research_parent(
            other,payload=payload,expected_source=parent_source,
            expected_sha256="0"*64,provenance={"commit":new_source})
    with pytest.raises(RuntimeError,match="exact declared earlier source"):
        _validate_cross_source_research_parent(
            other,payload=payload,expected_source="c"*40,
            expected_sha256=parent_sha,provenance={"commit":new_source})
    # Historical checkpoint config did not know about this NEW school.
    # Only deliberate ancestor reads may default exactly that one flag.
    from emu.training_config import TrainingConfig
    import json
    original=asdict(cfg)
    parent_recipe=tmp_path/"old-parent-config.json"
    parent_recipe.write_text(json.dumps({
        k:v for k,v in original.items() if k!="stair_survival_curriculum"}))
    with pytest.raises(ValueError,match="training config keys mismatch"):
        TrainingConfig.load(parent_recipe)
    recovered=TrainingConfig.load_research_ancestor(parent_recipe)
    assert recovered.stair_survival_curriculum is False
    assert asdict(recovered)==original
    # A second missing field is NOT silently filled in.
    parent_recipe.write_text(json.dumps({
        k:v for k,v in original.items()
        if k not in ("stair_survival_curriculum","retention_share")}))
    with pytest.raises(ValueError,match="research ancestor config keys mismatch"):
        TrainingConfig.load_research_ancestor(parent_recipe)
    # Real research forks may change teacher and solver, but not the
    # 360-input actor geometry, physical robot or sensor history.
    from emu.run import verify_experiment_fork
    fork=replace(cfg,steps=100_000_000,academy_intro_steps=50_000_000,
                 academy_start_steps=50_000_000,stillness_birth_frac=.10)
    verify_experiment_fork(cfg,fork)
    with pytest.raises(RuntimeError,match="observation_schema"):
        verify_experiment_fork(cfg,replace(fork,observation_schema="sim2real_232"))
    with patch("emu.run.train_one",side_effect=capture):
        assert emu_cli_main(cli_args+["--stillness-birth-frac",".12"])==0
    assert seen[-1].stillness_birth_frac==pytest.approx(.12)
    with patch("emu.run.train_one",side_effect=lambda ns:one_run_config(ns)):
        with pytest.raises(ValueError,match="stillness-birth-frac"):
            emu_cli_main(cli_args+["--stillness-birth-frac",".4"])
    from emu.rewards import _gait_maturity
    m=dict(age_s=np.asarray([2.],np.float32),
           stepping_activity_so_far=np.asarray([0.],np.float32),
           cmd_vx=np.asarray([0.],np.float32),
           cmd_vy=np.asarray([0.],np.float32),
           cmd_yaw=np.asarray([0.],np.float32))
    assert float(_gait_maturity(m,np)[1][0])==pytest.approx(.30)
    assert float(_gait_maturity(m,np,allow_zero_command_balance=True)[1][0])==pytest.approx(1.)
    m["cmd_vx"]=np.asarray([.12],np.float32)
    assert float(_gait_maturity(m,np,allow_zero_command_balance=True)[1][0])==pytest.approx(.30)
    assert cfg.physical_profile=="h40"
    _check_spring_only_changes_nothing_except_knee_tendons()
    _check_one_birth_allocation()
    _check_school_teacher_gates()
    _check_signed_prism_exam_height_grid()
    assert not {"cloud_probes_per_eval","cloud_final_probes",
                "science_reset_step_evidence_on_fork"} & asdict(cfg).keys()
    assert training_sensor_contract(cfg) is not None
    # Keep 24 core tests: this UI is another assertion of the *existing*
    # public CLI contract, not a new training experiment/test family.
    _check_readonly_dashboard(tmp_path)
    _check_readonly_school_evidence_funnel(tmp_path)


def _check_one_birth_allocation():
    """Pure birth planner equals pre-cleanup 4-stage arithmetic exactly.

    No extra source files, new test family, teacher state or GPU tensors.
    Keep the existing 24-test CI budget while proving this code reduction
    didn't quietly starve a cohort or change the Academy share.
    """
    from emu.capability_focus import (
        birth_lesson_weights, attention_weights, STEP, CONTROL)
    for schedule in ('balanced','staged','terrain-early','steering'):
        for step in (0,20_000_000,20_000_001,60_000_000,
                     70_000_000,80_000_000,90_000_000,
                     100_000_000,120_000_000):
            for retention in (0.,.30,.50):
                for athletic in (0.,.15,.35,.75):
                    for enabled in (False,True):
                        weights,probability=birth_lesson_weights(
                            schedule=schedule,step=step,
                            foundation_steps=20_000_000,
                            retention_share=retention,
                            academy_enabled=enabled,
                            athletic_share=athletic,
                            academy_intro_steps=60_000_000,
                            academy_start_steps=80_000_000,
                            academy_ramp_steps=20_000_000,
                            academy_intro_share=.10,
                            academy_max_share=.28)
                        # Historical arithmetic, written independently to
                        # make exact equivalence check meaningful.
                        old=list(attention_weights(
                            schedule=schedule,step=step,
                            foundation_steps=20_000_000))
                        if step>20_000_000 and retention>0.:
                            target=max(old[CONTROL],retention)
                            old=[v*(1.-target)/(1.-old[CONTROL])
                                 for v in old[:-1]]+[target]
                        old_probability=0.
                        requested=0.
                        if enabled:
                            if step < 60_000_000:
                                requested=0.
                            elif step < 80_000_000:
                                requested=.10*min(
                                    1.,(step-60_000_000)/20_000_000)
                            else:
                                requested=.10+(.28-.10)*min(
                                    1.,(step-80_000_000)/20_000_000)
                            conditional=min(
                                requested,max(0.,1.-athletic-.15))/(1.-athletic)
                            old=[v*(1.-conditional) for v in old]
                            old[STEP]+=conditional
                            old_probability=(
                                conditional/old[STEP] if old[STEP]>0. else 0.)
                        assert tuple(weights)==pytest.approx(tuple(old),abs=1e-14)
                        assert probability==pytest.approx(
                            old_probability,abs=1e-14)
                        assert sum(weights)==pytest.approx(1.,abs=1e-14)
                        assert all(0.<=v<=1. for v in weights)
                        assert 0.<=probability<=1.
                        actual=(1.-athletic)*weights[STEP]*probability
                        expected=min(
                            requested,max(0.,1.-athletic-.15))
                        assert actual==pytest.approx(expected,abs=1e-14)
    # Shadow is only a competence ledger: it must not waste CPU cycles
    # choosing dormant lessons or silently influence PPO observations.
    from emu.capability_field import CapabilityField
    from emu.contracts import FIELD_NODE_ANCHORS, FIELD_EDGE_ANCHORS
    shadow=CapabilityField()
    with patch.object(
            shadow,'node_anchor_packet',
            side_effect=AssertionError('shadow selected node lessons')), \
         patch.object(
            shadow,'edge_anchor_packet',
            side_effect=AssertionError('shadow selected edge lessons')):
        packet=shadow.teaching_packet(
            step=60_000_000,mode='shadow',
            start=20_000_000,full=30_000_000,maximum=.40)
        assert packet['field_node_frac']==0.
        assert packet['field_edge_frac']==0.
        assert packet['field_node_anchors'].shape==(FIELD_NODE_ANCHORS,5)
        assert packet['field_edge_anchors'].shape==(FIELD_EDGE_ANCHORS,7)
        assert np.count_nonzero(packet['field_node_anchors'])==0
        assert np.count_nonzero(packet['field_edge_anchors'])==0
    # Capability evidence and saved state remain present, even when it
    # contributes no actual teaching selection.
    assert 'node_success' in shadow.state_dict()
    with pytest.raises(ValueError,match="invalid retention"):
        birth_lesson_weights(
            schedule='balanced',step=1,foundation_steps=0,
            retention_share=1.1,academy_enabled=False,
            athletic_share=0.,academy_intro_steps=0,
            academy_start_steps=0,academy_ramp_steps=1,
            academy_intro_share=.1,academy_max_share=.5)


def _check_spring_only_changes_nothing_except_knee_tendons():
    """Research variant must not silently carry Spring V1 ROM/actuation changes."""
    import hashlib
    import math
    from xml.etree import ElementTree as ET

    import mujoco
    from emu.contracts import PACKAGE_ROOT
    from emu.physical_variants import (
        SPRING_ONLY_PROFILE, generate_xml, profile_numbers)

    source = (PACKAGE_ROOT / "robot.xml").read_text(encoding="utf-8")
    baseline = generate_xml(source, "h40")
    candidate = generate_xml(source, SPRING_ONLY_PROFILE)
    # Frozen original champion model bytes remain intact.
    assert hashlib.sha256(baseline.encode()).hexdigest() == (
        "b513bb3326a73d9ca661f761f1352b22c36d0f1b6d51be72c2eca15d8712ef5b")
    assert profile_numbers(SPRING_ONLY_PROFILE)["knee_strut_k_n_m"] == 150.
    assert baseline != candidate

    original = ET.fromstring(baseline)
    modified = ET.fromstring(candidate)
    original.set("model", modified.get("model"))
    for side in "rl":
        for tag, name, attr in (
            ("site", f"{side}_knee_strut_thigh", "pos"),
            ("site", f"{side}_knee_strut_shin", "pos"),
            ("spatial", f"{side}_knee_support", "stiffness"),
            ("spatial", f"{side}_knee_support", "springlength"),
        ):
            left = original.find(f".//{tag}[@name='{name}']")
            right = modified.find(f".//{tag}[@name='{name}']")
            assert left is not None and right is not None
            left.set(attr, right.get(attr))
    assert ET.tostring(original) == ET.tostring(modified), (
        "Spring-only candidate changed non-spring H40 XML or actuator limits")

    a = mujoco.MjModel.from_xml_string(baseline)
    c = mujoco.MjModel.from_xml_string(candidate)
    np.testing.assert_array_equal(a.jnt_range, c.jnt_range)
    np.testing.assert_array_equal(a.actuator_ctrlrange, c.actuator_ctrlrange)
    np.testing.assert_array_equal(a.actuator_forcerange, c.actuator_forcerange)
    np.testing.assert_allclose(c.tendon_stiffness, [150., 150.])
    for side in "rl":
        torques = []
        for model in (a, c):
            jid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_knee")
            assert jid >= 0
            data = mujoco.MjData(model)
            data.qpos[model.jnt_qposadr[jid]] = math.radians(-55.)
            mujoco.mj_forward(model, data)
            torques.append(float(data.qfrc_passive[model.jnt_dofadr[jid]]))
        assert torques[0] > torques[1] > 0.0, torques
        assert torques[1] < .980665, torques



def _check_signed_prism_exam_height_grid():
    """No old 5cm fixture masquerading as a tested 8cm target."""
    from scripts.v5053_matrix_exam import assignments
    trials=[t for t in assignments(2048,mode="stairs",
                                  levels=20,trials_per_level=50)
            if t.kind != "padding"]
    assert len(trials)==2000
    for direction,sign in (("step_up",1),("step_down",-1)):
        items=[t for t in trials if t.kind==direction]
        assert len(items)==1000
        assert sorted({round(t.exact_step_m*sign*1000,4) for t in items})==[
            float(4*i) for i in range(1,21)]


def _check_school_teacher_gates():
    """The same teacher grows difficulty from first-life physical proof."""
    from emu.curriculum import RegimeGovernor
    from emu.training_config import SCHOOL_ORDINARY_STEP_CAP_M
    assert SCHOOL_ORDINARY_STEP_CAP_M==.04
    from emu.environment import school_step_envelope
    base_up=np.array([.055,.055])
    base_down=np.array([.055,.055])
    ordinary=np.array([False,True])
    up,down=school_step_envelope(
        np,ordinary,base_up,base_down,SCHOOL_ORDINARY_STEP_CAP_M)
    np.testing.assert_allclose(up,[.04,.055])
    np.testing.assert_allclose(down,[.04,.055])
    up,down=school_step_envelope(np,ordinary,base_up,base_down,None)
    np.testing.assert_allclose(up,base_up)
    np.testing.assert_allclose(down,base_down)
    def school():
        return RegimeGovernor(
            unified_capability_focus=True,safe_ascent_enabled=True)
    from emu.training import clamp_external_research_frontiers
    high=school()
    high.params.terrain_height_m=.075
    high.params.academy_height_up_m=.068
    high.params.academy_height_down_m=.078
    high.safe_ascent_evidence["near_attempts"]=12.
    high.safe_ascent_evidence["near_survived"]=12.
    limited=clamp_external_research_frontiers(
        high,terrain_cap_m=.055,academy_cap_m=.055,
        ordinary_school_cap_m=.040)
    assert set(limited)=={
        "terrain_height_m","academy_height_up_m","academy_height_down_m"}
    assert (high.params.terrain_height_m,high.params.academy_height_up_m,
            high.params.academy_height_down_m)==pytest.approx(
                (.040,.055,.055))
    assert high.safe_ascent_evidence==high._empty_safe_ascent_evidence()
    assert clamp_external_research_frontiers(
        high,terrain_cap_m=.055,academy_cap_m=.055,
        ordinary_school_cap_m=.040)=={}
    def evidence(attempts=24,survived=24,crossed=18,safe_crossed=None):
        return dict(academy_active_fraction=.2,
                    academy_near_attempts_up=12,
                    academy_near_successes_up=12,
                    safe_ascent_near_attempts_up=attempts,
                    safe_ascent_near_survived_up=survived,
                    safe_ascent_near_crossed_up=crossed,
                    safe_ascent_near_safe_crossed_up=(
                        min(attempts,survived,crossed)
                        if safe_crossed is None else safe_crossed))
    tutor=school()
    tutor.params.academy_height_up_m=.04
    tutor.params.academy_height_down_m=.04
    assert "up:expand_survival_and_cross" in tutor.advance_academy(
        evidence(),max_height_m=.055,enabled=True)
    assert tutor.params.academy_height_up_m==pytest.approx(.0405)
    assert tutor.params.academy_height_down_m==.04
    assert tutor.safe_ascent_evidence==tutor._empty_safe_ascent_evidence()
    # A frontier move invalidates the old EASY height too, even if it
    # did not yet reach its minimum sample count.
    old_height=school()
    old_height.params.academy_height_up_m=.04
    old_height.safe_ascent_evidence["easy_attempts"]=12.
    old_height.safe_ascent_evidence["easy_survived"]=12.
    old_height.advance_academy(
        evidence(),max_height_m=.055,enabled=True)
    assert old_height.safe_ascent_evidence==old_height._empty_safe_ascent_evidence()
    # A success-only lesson is NOT sufficient for promotion.
    no_survival=school()
    no_survival.params.academy_height_up_m=.04
    events=no_survival.advance_academy(
        evidence(survived=21),max_height_m=.055,enabled=True)
    assert "up:hold_survival_or_cross" in events
    assert no_survival.params.academy_height_up_m==.04
    no_crossing=school()
    no_crossing.params.academy_height_up_m=.04
    events=no_crossing.advance_academy(
        evidence(crossed=0),max_height_m=.055,enabled=True)
    assert "up:hold_survival_or_cross" in events
    assert no_crossing.params.academy_height_up_m==.04
    disconnected=school()
    disconnected.params.academy_height_up_m=.04
    events=disconnected.advance_academy(
        evidence(survived=24,crossed=18,safe_crossed=4),
        max_height_m=.055,enabled=True)
    assert "up:hold_survival_or_cross" in events
    assert disconnected.params.academy_height_up_m==.04
    # A fall-prone cohort actively retreats, however impressive its
    # supported-crossing or foothold-only payment may look.
    danger=school()
    danger.params.academy_height_up_m=.045
    assert "up:survival_retreat_near" in danger.advance_academy(
        evidence(survived=13,crossed=24),max_height_m=.055,enabled=True)
    assert danger.params.academy_height_up_m==pytest.approx(.0445)
    assert danger.params.academy_height_down_m==.003
    # First-life evidence is stored in the same checkpoint as PPO and
    # restored without losing a difficult, partially sampled cohort.
    partially=school()
    partial=evidence(attempts=12,survived=11,crossed=8)
    events=partially.advance_academy(
        partial,max_height_m=.055,enabled=True)
    assert "up:collect_first_life" in events
    full=partially.state_dict()
    restart=school()
    restart.load_state_dict(full)
    assert restart.state_dict()==full
    with pytest.raises(ValueError,match="curriculum state keys mismatch"):
        restart.load_state_dict(
            RegimeGovernor(unified_capability_focus=True).state_dict())
    # The identical actor architecture may be used with either teacher
    # in a NEW research fork. The old checkpoint's PPO state is restored
    # by the trainer; only the added/removed teacher evidence changes.
    legacy=RegimeGovernor(unified_capability_focus=True)
    classic_state=legacy.state_dict()
    migrated=school()
    migrated.load_state_dict(classic_state,allow_teacher_fork=True)
    assert migrated.safe_ascent_evidence==migrated._empty_safe_ascent_evidence()
    legacy.load_state_dict(migrated.state_dict(),allow_teacher_fork=True)
    assert legacy.state_dict()==classic_state
    # Earlier V2 carried six crossing/survival counters, but its
    # 'crossed' was NOT joint two-foot+same-life survival. A signed
    # external research fork must retain PPO/other teacher state while
    # discarding those stale 6 fields.
    old_v2=school().state_dict()
    old_v2["safe_ascent_evidence"]={
        k:v for k,v in old_v2["safe_ascent_evidence"].items()
        if not k.endswith("_safe_crossed")}
    old_v2["safe_ascent_evidence"]["near_attempts"]=24.
    old_v2["safe_ascent_evidence"]["near_crossed"]=16.
    old_v2["safe_ascent_evidence"]["near_survived"]=18.
    historical=school()
    with pytest.raises(ValueError,match="school survival window"):
        historical.load_state_dict(old_v2)
    historical.load_state_dict(old_v2,allow_teacher_fork=True)
    assert historical.safe_ascent_evidence==historical._empty_safe_ascent_evidence()
    with pytest.raises(ValueError,match="curriculum state keys mismatch"):
        school().load_state_dict(classic_state)
    with pytest.raises(ValueError,match="school episode outcomes"):
        broken=restart.state_dict()
        broken["safe_ascent_evidence"]["near_survived"]=40.
        restart.load_state_dict(broken)
    with pytest.raises(ValueError,match="school episode outcomes"):
        broken=restart.state_dict()
        broken["safe_ascent_evidence"]["near_safe_crossed"]=12.
        broken["safe_ascent_evidence"]["near_crossed"]=8.
        restart.load_state_dict(broken)


def _check_readonly_dashboard(tmp_path):
    import csv
    import json
    from emu.console_dashboard import (
        read_history, render, sampled_window, delta, target_from_config)
    from emu.cli import main as cli_main
    directory = tmp_path / "dashboard-run"
    directory.mkdir()
    (directory/"training_config.json").write_text(
        json.dumps({"steps":120000000}),encoding="utf-8")
    assert target_from_config(directory)==120000000
    rows=[
        dict(step=95000000,reward_mean=2.0,fall_rate=.2,
             height=.345,height_error_m=-.005,
             academy_near_attempts_up=10,academy_near_successes_up=1),
        dict(step=100000000,reward_mean=2.5,fall_rate=.1,
             height=.340,height_error_m=-.010,
             academy_near_attempts_up=8,academy_near_successes_up=1),
    ]
    source=directory/"metrics.csv"
    with source.open("w",newline="",encoding="utf-8") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    before=source.read_bytes()
    history=read_history(source)
    assert delta(history,"reward_mean",precision=1)=="+0.5"
    assert sampled_window(history,"academy_near_attempts_up",
                          "academy_near_successes_up")=="1/8 (12.5%)"
    screen=render(history,run_name=directory.name,
                  target=120000000,width=100,height=27)
    assert "100.0M / 120.0M" in screen
    assert "STAIRS" in screen and "NOT all-episode counts" in screen
    assert "not yet evaluated" in screen
    assert cli_main(["dashboard","--run-dir",str(directory),
                     "--once","--plain"]) == 0
    # This is another ACTIVE public CLI consumer of results.py; don't
    # incorrectly prune the posture reporter as orphaned code.
    assert cli_main(["posture-report","--root",str(directory)]) == 0
    assert source.read_bytes()==before

    # Switching Git branches must never leave a stale compiled Meadow visible.
    # This is a pure stdlib fingerprint check, not a Node build or PPO update.
    from emu.viewer_server import (
        VIEWER_SOURCE_STAMP, viewer_source_fingerprint,
        viewer_build_is_current)
    viewer_src=tmp_path/"viewer-source"
    viewer_src.mkdir()
    (viewer_src/"main.js").write_text("old Meadow", encoding="utf-8")
    viewer_dist=tmp_path/"viewer-dist"
    viewer_dist.mkdir()
    (viewer_dist/"index.html").write_text("<html/>", encoding="utf-8")
    assert not viewer_build_is_current(viewer_dist, viewer_src)
    (viewer_dist/VIEWER_SOURCE_STAMP).write_text(
        viewer_source_fingerprint(viewer_src)+"\n", encoding="ascii")
    assert viewer_build_is_current(viewer_dist, viewer_src)
    # Generated build content and installed npm dependencies are excluded.
    (viewer_src/"dist").mkdir()
    (viewer_src/"dist"/"app.js").write_text("built JS")
    (viewer_src/"node_modules").mkdir()
    (viewer_src/"node_modules"/"test.js").write_text("dependency")
    assert viewer_build_is_current(viewer_dist, viewer_src)
    # The actual source changes across branch checkouts, so the stamp expires.
    (viewer_src/"main.js").write_text("new Meadow", encoding="utf-8")
    assert not viewer_build_is_current(viewer_dist, viewer_src)



def test_actual_evaluator_uses_prisms_not_boxes(tmp_path, monkeypatch):
    import emu.evaluation as evaluate
    cli_args = training_flags(tmp_path / "run")
    config = []

    with patch("emu.run.train_one", side_effect=lambda ns: (config.append(one_run_config(ns)), 0)[1]):
        from emu.cli import main as emu_cli_main
        emu_cli_main(cli_args)
    cfg = config[0]
    call = {}

    class FakeEnv:
        def __init__(self, *args, **kwargs):
            call.update(kwargs)
            self.sensor_contract = training_sensor_contract(cfg)

    monkeypatch.setattr(evaluate, "EmuMJXEnv", FakeEnv)
    monkeypatch.setattr(evaluate, "make_trainer", lambda env, **kwargs: None)
    env, trainer = evaluate._world(cfg, seed_offset=0,
                                   limits=(.60, -.20, .22, 1.50))
    assert env is not None and trainer is None
    assert call["terrain_carpet"] is True
    assert call["terrain_carpet_prisms"] is True
    assert call["observation_schema"] == OBS_SCHEMA_TERRAIN
    assert call["solver_iterations"] == 2
    assert call["solver_ls_iterations"] == 4
    # Frozen panels must use the actor's actual trained physics,
    # including a changed 4/4 treatment rather than XML defaults.
    from dataclasses import replace
    evaluate._world(replace(cfg, solver_iterations=4, solver_ls_iterations=4),
                    seed_offset=0, limits=(.60,-.20,.22,1.50))
    assert call["solver_iterations"] == 4
    assert call["solver_ls_iterations"] == 4
    # A frozen exam may never fall back to old nine-box or slab contact
    # because it happens to request a flat lesson.
    from dataclasses import replace
    with pytest.raises(ValueError, match="real unified prism world"):
        evaluate._world(replace(cfg, terrain_carpet_prisms=False),
                        seed_offset=0, limits=(.60, -.20, .22, 1.50))


def test_prism_two_update_checkpoint_lifecycle_recipe(tmp_path):
    first, second = configs(tmp_path, unified=True, carpet=True,
                            prisms=True, envs=8, seed=735)
    assert first.terrain_carpet_prisms and second.terrain_carpet_prisms
    assert first.terrain_carpet and first.academy_stream
    assert first.observation_schema == OBS_SCHEMA_TERRAIN
    assert first.steps == 256 and second.steps == 512
    # A source-locked training config cannot silently rebuild missing 5045
    # physical fields using a pre-prism checkpoint's defaults.
    import json
    from emu.training_config import TrainingConfig
    cfg_path = tmp_path / "training_config.json"
    first.save(cfg_path)
    assert TrainingConfig.load(cfg_path) == first
    partial = json.loads(cfg_path.read_text(encoding="utf-8"))
    # The new physical lineage has no pre-v5054 migration exceptions.
    # A missing teaching field is a different recipe, not a compatible run.
    partial.pop("science_step_finish_on_transfer")
    cfg_path.write_text(json.dumps(partial), encoding="utf-8")
    with pytest.raises(ValueError,match="training config keys mismatch"):
        TrainingConfig.load(cfg_path)
    partial = asdict(first)
    partial.pop("terrain_carpet_prisms")
    cfg_path.write_text(json.dumps(partial), encoding="utf-8")
    with pytest.raises(ValueError,match="training config keys mismatch"):
        TrainingConfig.load(cfg_path)
    with pytest.raises(ValueError,match="prisms"):
        configs(tmp_path, unified=True, carpet=True, envs=8, seed=735)
    # Old synthetic terrain randomization is not an alternative collider.
    from emu.domain_randomization import DomainRandomizationConfig
    manufacturing = DomainRandomizationConfig(
        enabled=True, robot_radius=.6, hardware_radius=.6).normalized()
    assert manufacturing.robot_radius == .6 and manufacturing.hardware_radius == .6
    assert not hasattr(manufacturing, 'terrain_radius')
    assert not hasattr(first, 'domain_terrain_radius')
    with pytest.raises(TypeError):
        DomainRandomizationConfig(terrain_radius=.3)
    with pytest.raises(ValueError):
        configs(tmp_path, prisms=True, envs=8, seed=735)

    # Exact-current-source curriculum state is part of the same checkpoint
    # contract. Older pooled evidence cannot quietly become v5045 progress.
    from copy import deepcopy
    from emu.curriculum import RegimeGovernor
    gov = RegimeGovernor(unified_capability_focus=True)
    gov.terrain_evidence['up_near_attempts'] = 5.
    gov.terrain_evidence['up_near_successes'] = 3.
    gov.academy_evidence['up_near_attempts'] = 2.
    original = gov.state_dict()
    restored = RegimeGovernor(unified_capability_focus=True)
    restored.load_state_dict(original)
    assert restored.state_dict() == original
    # A successful instant stair finish is NOT a 40-frame fall. The
    # 350-frame equivalent is used solely for governor competence, while
    # truthful episode lengths remain available in the report.
    succeeded = RegimeGovernor(unified_capability_focus=True)
    corrected=succeeded.update(dict(
        fall_rate=0.,episodes=1.,ep_len_mean=40.,
        core_fall_rate=0.,core_ep_len_mean=40.,
        core_ep_len_competence_mean=350.))
    assert corrected["core_competence"]==pytest.approx(1.)
    uncorrected=RegimeGovernor(unified_capability_focus=True)
    old=uncorrected.update(dict(
        fall_rate=0.,episodes=1.,ep_len_mean=40.,
        core_fall_rate=0.,core_ep_len_mean=40.))
    assert old["core_competence"]<.12
    for remove in ('academy_evidence', 'terrain_evidence', 'command_evidence'):
        corrupt = deepcopy(original)
        del corrupt[remove]
        with pytest.raises(ValueError, match='curriculum state keys mismatch'):
            restored.load_state_dict(corrupt)
    corrupt = deepcopy(original)
    del corrupt['params']['academy_height_up_m']
    with pytest.raises(ValueError, match='curriculum parameter keys mismatch'):
        restored.load_state_dict(corrupt)
    corrupt = deepcopy(original)
    del corrupt['command_evidence']['vx_hi']['easy_attempts']
    with pytest.raises(ValueError, match='bad command frontier evidence'):
        restored.load_state_dict(corrupt)
    corrupt = deepcopy(original)
    corrupt['academy_evidence']['updates'] = 2.
    with pytest.raises(ValueError, match='Academy evidence checkpoint mismatch'):
        restored.load_state_dict(corrupt)
    # A STEP teacher advances only when both signs have independently
    # demonstrated supported near-frontier crossing.
    step_gov = RegimeGovernor(unified_capability_focus=True)
    assert step_gov.advance_terrain({}, max_height_m=.08) == 'terrain_unified_seed_4mm'
    before = step_gov.params.terrain_height_m
    near = {f'terrain_near_{kind}_{direction}': val
            for direction in ('up','down')
            for kind,val in (('attempts',4.),('successes',3.))}
    assert step_gov.advance_terrain(near,max_height_m=.08) == 'terrain_height_expand_real_cross'
    assert step_gov.params.terrain_height_m > before
    # An easy failed encounter has priority over near successes; this is
    # an actual retreat, not an academic metric-only diagnostic.
    easy = {f'terrain_easy_{kind}_up': val
            for kind,val in (('attempts',4.),('successes',0.))}
    assert step_gov.advance_terrain(easy,max_height_m=.08) == 'terrain_retreat_easy_failure'
    assert step_gov.params.terrain_height_m < before + .0011
    # The unified controller's generic frontier helper must NOT independently
    # promote signed command axes: six specialist proof cohorts own those.
    g = RegimeGovernor(unified_capability_focus=True, open_frontier=True)
    g.fall_ema['resilience'] = .20
    g.competence['resilience'] = .60
    old_vx = g.params.frontier_vx_hi
    old_push = g.params.frontier_push_n
    ev = g._advance_physical_frontiers(
        {},global_fall=.20,global_retreat=False,specialist_growth_enabled=True)
    assert ev['push_n'] == 'expand' and g.params.frontier_push_n > old_push
    assert ev['combo'] == 'no_edge_data'
    assert g.params.frontier_vx_hi == old_vx
    assert g._advance_physical_frontiers(
        {},global_fall=.20,global_retreat=False,specialist_growth_enabled=False) == {}




def _check_readonly_school_evidence_funnel(tmp_path):
    """One evidence ZIP and an extracted run must yield the same safe audit."""
    import csv
    import io
    import json
    import zipfile
    from contextlib import redirect_stdout
    from emu.results import audit_school_evidence, main as results_main

    root=tmp_path/'school'
    (root/'exam'/'stairs').mkdir(parents=True)
    config=dict(stair_survival_curriculum=True,
                science_step_finish_on_transfer=False,
                academy_course_episode_frames=1200,seed=736,
                physical_profile='h40-spring-only')
    meta=dict(source_provenance={'git_commit':'fixed-source'},
              doctrine={'LOG_EVERY_UPDATES':10})
    (root/'training_config.json').write_text(json.dumps(config))
    (root/'run_meta.json').write_text(json.dumps(meta))
    rows=[
        dict(step=65536,academy_event='up:collect',
             academy_height_up_m=.003,academy_height_down_m=.01,
             academy_actual_cmd_vx_mps=.10,
             academy_near_attempts_up=8,academy_near_successes_up=8,
             safe_ascent_near_attempts_up=4,safe_ascent_near_survived_up=3,
             safe_ascent_near_crossed_up=2,safe_ascent_near_safe_crossed_up=2),
        dict(step=131072,academy_event='up:survival_retreat_near',
             academy_height_up_m=.0035,academy_height_down_m=.055,
             academy_actual_cmd_vx_mps=.11,
             academy_near_attempts_up=10,academy_near_successes_up=9,
             safe_ascent_near_attempts_up=6,safe_ascent_near_survived_up=4,
             safe_ascent_near_crossed_up=3,safe_ascent_near_safe_crossed_up=2),
    ]
    with (root/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    curve=[
        dict(kind='step_up',requested_step_mm=4.,worlds=50,leading_top=50,
             each_foot_top_five=25,traversed_5frame=11),
        dict(kind='step_up',requested_step_mm=32.,worlds=50,leading_top=1,
             each_foot_top_five=1,traversed_5frame=0),
    ]
    with (root/'exam'/'stairs'/'matrix_curve.csv').open(
            'w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    (root/'exam'/'stairs'/'matrix_summary.json').write_text(
        json.dumps({'manifest':{'seed':5701,'horizon':350,
               'actor_training_source':{'git_commit':'fixed-source'}}}))
    metric_bytes=(root/'metrics.csv').read_bytes()
    audit=audit_school_evidence(root)
    counts=audit['sampled_training_rollouts_only']
    assert counts['raw_near_lip_successes']==17
    assert counts['first_life_near_births']==10
    assert counts['first_life_survived']==7
    assert counts['first_life_two_foot_transfer']==5
    assert counts['first_life_transfer_and_survived']==4
    assert audit['sampled_first_life_safe_transfer_fraction']==.4
    assert audit['short_climb_completion_enabled'] is False
    assert audit['latest_up_frontier_mm']==3.5
    assert audit['independent_exam']['up_4_to_28_mm'] == {
        'worlds':50,'leading_foot_on_destination_top':50,
        'both_feet_five_frame_support':25,
        'controlled_five_frame_traversal':11}
    assert audit['independent_exam']['up_32_to_80_mm'][
        'controlled_five_frame_traversal']==0
    zip_path=tmp_path/'school-evidence.zip'
    with zipfile.ZipFile(zip_path,'w') as archive:
        for name in ('training_config.json','run_meta.json','metrics.csv',
                     'exam/stairs/matrix_curve.csv',
                     'exam/stairs/matrix_summary.json'):
            archive.write(root/name,arcname=name)
    assert audit_school_evidence(zip_path)==audit
    captured=io.StringIO()
    with redirect_stdout(captured):
        assert results_main(['--school-audit',str(zip_path)])==0
    assert json.loads(captured.getvalue())==audit
    assert (root/'metrics.csv').read_bytes()==metric_bytes
    with pytest.raises(ValueError,match='Exam actor source'):
        (root/'exam'/'stairs'/'matrix_summary.json').write_text(
            json.dumps({'manifest':{
                'actor_training_source':{'git_commit':'different-source'}}}))
        audit_school_evidence(root)


class _SavedLearner(NamedTuple):
    params: Any
    opt_state: Any


def test_current_360_checkpoint_roundtrip_rejects_sensor_drift(tmp_path):
    """A real 360-input contract must survive a saved optimizer+normalizer."""
    from emu.contracts import TERRAIN_OBS_DIM
    from emu.training_config import TrainingConfig
    from emu.checkpoint_io import (
        save_checkpoint, load_checkpoint, payload_train_state_is_finite,
        TERRAIN_CHECKPOINT_SCHEMA)
    from emu.ppo import expected_param_shapes

    cfg=TrainingConfig(observation_schema=OBS_SCHEMA_TERRAIN,
                       unified_capability_focus=True)
    contract=training_sensor_contract(cfg)
    def build(spec):
        if isinstance(spec, dict):
            return {k:build(v) for k,v in spec.items()}
        if isinstance(spec, list):
            return [build(v) for v in spec]
        return np.zeros(spec,dtype=np.float32)
    params=build(expected_param_shapes())
    for family in ('pi','vf'):
        old=params[family][0]['w']
        params[family][0]['w']=np.zeros((TERRAIN_OBS_DIM,old.shape[1]),np.float32)
    state=_SavedLearner(params,{'count':np.asarray(1,np.int32)})
    norm={'mean':np.zeros(TERRAIN_OBS_DIM,np.float32),
          'var':np.ones(TERRAIN_OBS_DIM,np.float32),'count':8.0}
    meta=dict(step=256,lr_scale=.25,
              checkpoint_schema=TERRAIN_CHECKPOINT_SCHEMA,
              observation_schema=OBS_SCHEMA_TERRAIN,
              obs_dim=TERRAIN_OBS_DIM,sensor_contract=contract)
    file=tmp_path/'current_360.pkl'
    save_checkpoint(file,state,meta,norm,
                    curriculum_state={'params':{}},health_state={},field_state={})
    restored=load_checkpoint(file,validate=True,
                expected_observation_schema=OBS_SCHEMA_TERRAIN,
                expected_sensor_contract=contract)
    assert restored['meta']['step']==256
    np.testing.assert_array_equal(restored['state']['params']['pi'][0]['w'],
                                  params['pi'][0]['w'])
    corrupted={**contract,'sensor_model_revision':'tripod_tof_flow_async_v1'}
    with pytest.raises(ValueError):
        load_checkpoint(file,expected_observation_schema=OBS_SCHEMA_TERRAIN,
                        expected_sensor_contract=corrupted)

    # The same policy/optimizer finite check must protect BOTH the saved
    # bytes and the full validated rewind. A failed save is not allowed
    # to replace an existing good, fully source-pinned checkpoint.
    good_bytes=file.read_bytes()
    assert payload_train_state_is_finite(restored)
    from copy import deepcopy
    bad_params=deepcopy(params)
    bad_params['pi'][0]['w'][0,0]=np.nan
    poisoned=_SavedLearner(bad_params,state.opt_state)
    assert not payload_train_state_is_finite({
        'state': {'params': bad_params, 'opt_state': state.opt_state}})
    aborted=save_checkpoint(
        file,poisoned,meta,norm,
        curriculum_state={'params':{}},health_state={},field_state={},
        require_finite_state=True)
    assert aborted['saved']==0.0 and aborted['bytes']==0.0
    assert file.read_bytes()==good_bytes
    assert load_checkpoint(
        file,expected_observation_schema=OBS_SCHEMA_TERRAIN,
        expected_sensor_contract=contract)['meta']['step']==256

    # A newer but corrupt latest.pkl must never eclipse a valid final.pkl.
    # The selected validated payload is reused by the trainer and run guard,
    # rather than unpickled a second time merely to obtain its step.
    import os
    from emu.checkpoint_io import (
        find_resume, find_valid_resume, resume_training_lineage,
        resolve_target_checkpoint)
    ck=tmp_path/'fallback-run'/'checkpoints'
    ck.mkdir(parents=True)
    final=ck/'final.pkl'
    latest=ck/'latest.pkl'
    final.write_bytes(good_bytes)
    latest.write_bytes(b'corrupt checkpoint')
    stamp=final.stat().st_mtime_ns+1_000_000_000
    os.utime(latest,ns=(stamp,stamp))
    run_dir=ck.parent
    assert find_resume(run_dir)==latest
    assert find_valid_resume(
        run_dir,expected_sensor_contract=contract)==final
    with patch('emu.checkpoint_io.load_checkpoint',wraps=load_checkpoint) as loads:
        payload,step,complete=resume_training_lineage(
            run_dir,resume='auto',target_steps=512,envs=8,
            expected_sensor_contract=contract)
        assert loads.call_count==2  # corrupt latest, then valid final
    assert step==256 and not complete
    assert payload['meta']['step']==256
    with patch('emu.checkpoint_io.load_checkpoint',wraps=load_checkpoint) as loads:
        completed,partial,boundary=resolve_target_checkpoint(
            run_dir,target_steps=512,envs=8,label='fallback-run',
            expected_sensor_contract=contract)
        assert loads.call_count==2
    assert completed is None and partial==final and boundary==512

    # A corrupt latest may also fall back to a valid rotating snapshot.
    # At the exact PPO boundary, publish final.pkl without another update.
    ck2=tmp_path/'snapshot-run'/'checkpoints'
    ck2.mkdir(parents=True)
    snapshot=ck2/'snapshot_step_000000000256.pkl'
    snapshot.write_bytes(good_bytes)
    (ck2/'latest.pkl').write_bytes(b'incomplete pickle')
    with patch('emu.checkpoint_io.load_checkpoint',wraps=load_checkpoint) as loads:
        completed,partial,boundary=resolve_target_checkpoint(
            ck2.parent,target_steps=256,envs=8,label='snapshot-run',
            expected_sensor_contract=contract)
        assert loads.call_count==2  # corrupt latest, then valid snapshot
    assert completed==ck2/'final.pkl' and partial is None and boundary==256
    assert completed.read_bytes()==good_bytes

    # Fail closed rather than treating an all-corrupt directory as cold start.
    ck3=tmp_path/'broken-run'/'checkpoints'
    ck3.mkdir(parents=True)
    (ck3/'latest.pkl').write_bytes(b'broken')
    with pytest.raises(RuntimeError,match='none are valid'):
        resolve_target_checkpoint(
            ck3.parent,target_steps=512,envs=8,label='broken-run',
            expected_sensor_contract=contract)



# Next-generation shared-stair teacher assertions are part of the EXISTING
# core training contract, not another permanently counted experiment test.
from emu.capability_focus import FOCUS_NAMES
from emu.contracts import P, TERRAIN_TASK_PARAM_DIM, UNIFIED_TERRAIN_FIELDS
from emu.developmental_school import (
    CROSS_STAIR_ROLE_CAP_M,CROSS_STAIR_ROLE_PROBABILITIES,
    cross_stair_exposure_blend,cross_stair_plan)
from emu.terrain_carpet_mjx import cross_stair_assignment, role_envelope

def _verify_dev_birth_ramp():
    assert len(CROSS_STAIR_ROLE_PROBABILITIES)==len(FOCUS_NAMES)==6
    assert CROSS_STAIR_ROLE_PROBABILITIES[FOCUS_NAMES.index("step")]==0.
    assert cross_stair_exposure_blend(step=0,enabled=True)==0.
    assert cross_stair_exposure_blend(step=90_000_000,enabled=True)==0.
    assert cross_stair_exposure_blend(step=100_000_000,enabled=True)==.5
    assert cross_stair_exposure_blend(step=110_000_000,enabled=True)==1.
    assert cross_stair_exposure_blend(step=150_000_000,enabled=True)==1.
    assert cross_stair_exposure_blend(step=140_000_000,enabled=False)==0.
    assert cross_stair_plan(.5)["slope"]==pytest.approx(.075)
    assert cross_stair_plan(1.)["control"]==pytest.approx(.06)
    with pytest.raises(ValueError):
        cross_stair_exposure_blend(step=-1,enabled=True)
    with pytest.raises(ValueError):
        cross_stair_exposure_blend(step=110_000_000,enabled=True,ramp_steps=0)
    assert UNIFIED_TERRAIN_FIELDS[18]==("cross_stair_blend",0.)
    assert UNIFIED_TERRAIN_FIELDS[19:25]==tuple(
        ("clean_refresher_prob_"+r,0.) for r in FOCUS_NAMES)
    assert P.clean_refresher_prob_command==TERRAIN_TASK_PARAM_DIM+19
    assert P.clean_refresher_prob_control==TERRAIN_TASK_PARAM_DIM+24
    assert P.cross_stair_blend==TERRAIN_TASK_PARAM_DIM+18


def _verify_dev_real_height_limits():
    n=8192
    seeds=np.arange(1,n+1,dtype=np.int32)
    roles=np.arange(n,dtype=np.int32)%6
    specialist=np.ones(n,dtype=bool)
    athletic=np.zeros(n,dtype=np.float32)
    academy=np.zeros(n,dtype=bool)
    zeros=np.zeros(n,dtype=np.float32)
    up=np.full(n,.003,dtype=np.float32)   # uphill Academy never earned >3mm
    down=np.full(n,.040,dtype=np.float32) # downhill already strong: do NOT copy 40mm
    old=role_envelope(np,roles,specialist,athletic,
                      np.full(n,3.,np.float32),up,down,academy,
                      0.,0.,seeds)
    assert all(np.array_equal(a,zeros) for a in old)
    assigned=cross_stair_assignment(np,roles,specialist,athletic,seeds,1.)
    newer=role_envelope(np,roles,specialist,athletic,
                        np.full(n,3.,np.float32),up,down,academy,
                        0.,0.,seeds,cross_stair_blend=1.)
    assert np.array_equal(newer[0],zeros) # mixed stair never adds unearned slope
    assert assigned.any()
    assert not assigned[roles==FOCUS_NAMES.index("step")].any()
    assert np.array_equal(newer[1]>0.,assigned)
    assert np.array_equal(newer[2]>0.,assigned)
    caps=np.asarray(CROSS_STAIR_ROLE_CAP_M,np.float32)[roles]
    assert np.all(newer[1]<=up+1e-7)
    assert np.all(newer[2]<=caps+1e-7)
    assert np.allclose(newer[1][assigned],.003,atol=1e-7)
    for focus,name in enumerate(FOCUS_NAMES):
        mask=roles==focus
        actual=assigned[mask].mean()
        budget=CROSS_STAIR_ROLE_PROBABILITIES[focus]
        if focus==FOCUS_NAMES.index("step"):
            assert actual==0.
        else:
            assert abs(actual-budget)<.03,(name,actual,budget)
    assert not cross_stair_assignment(
        np,roles,specialist,athletic,seeds,0.).any()
    assert not cross_stair_assignment(
        np,roles,np.zeros(n,dtype=bool),athletic,seeds,1.).any()
    assert not cross_stair_assignment(
        np,roles,specialist,np.ones(n,dtype=np.float32),seeds,1.).any()


def _verify_dev_cli_contract(tmp_path):
    from emu.cli import main
    from emu.run import one_run_config
    argv=["train","--run-dir",str(tmp_path/"nursery"),
          "--steps","120000000","--envs","16","--seed","9501",
          "--device","cpu","--profile","sim2real",
          "--terrain-actor","--terrain-step-max-m",".055",
          "--unified-capabilities","--terrain-carpet","--carpet-prisms",
          "--academy-stream","--terrain-lesson","coherent-careful",
          "--growth-recipe","main-mature"]
    recorded=[]
    def validate(ns):
        recorded.append(one_run_config(ns))
        return 0
    with patch("emu.run.train_one",side_effect=validate):
        assert main(argv)==0
        assert recorded[-1].cross_specialty_stairs is False
        assert main(argv+["--stair-survival-curriculum",
                          "--cross-specialty-stairs"])==0
        cfg=recorded[-1]
        assert cfg.cross_specialty_stairs is True
        assert cfg.cross_specialty_stairs_start_steps==90_000_000
        assert cfg.cross_specialty_stairs_ramp_steps==20_000_000
        assert cfg.mission_refreshers is False
        assert main(argv+["--stair-survival-curriculum",
                          "--cross-specialty-stairs","--mission-refreshers"])==0
        assert recorded[-1].mission_refreshers is True
        with pytest.raises(ValueError,match="requires --cross-specialty-stairs"):
            main(argv+["--mission-refreshers"])
        with pytest.raises(ValueError,match="stair-survival-curriculum"):
            main(argv+["--cross-specialty-stairs"])
        with pytest.raises(ValueError,match="mature foundation"):
            main(argv+["--cross-specialty-stairs",
                       "--stair-survival-curriculum",
                       "--cross-specialty-stairs-start-steps","10000000"])
    assert len(recorded)==3


def _verify_mission_refresher():
    from copy import deepcopy
    from emu.developmental_school import mission_refresher_plan
    base = (.20,.20,.20,.20,.10,.10)
    roles = [r for r in FOCUS_NAMES if r != "step"]
    reference = {r: {"mission": {6901:(9,10),6902:(9,10)}}
                 for r in roles}
    reference["slope"]["downhill"] = {6901:(9,10),6902:(9,10)}
    current = deepcopy(reference)
    current["resilience"]["mission"] = {6901:(6,10),6902:(7,10)}
    current["slope"]["mission"] = {6901:(6,10),6902:(6,10)}
    current["slope"]["downhill"] = {6901:(10,10),6902:(10,10)}
    current["command"]["mission"] = {6901:(8,10),6902:(9,10)}
    off = mission_refresher_plan(base_weights=base,reference={},current={})
    assert tuple(off["ordinary"].values()) == base
    assert not any(off["extra_clean"].values())
    plan = mission_refresher_plan(base_weights=base,reference=reference,
                                  current=current,enabled=True)
    ordinary, clean = plan["ordinary"], plan["extra_clean"]
    assert set(plan["confirmed"]) == {"resilience","slope"}
    assert set(plan["warnings"]) == {"resilience","slope","command"}
    assert clean["command"] == clean["step"] == 0.
    assert clean["slope"] > clean["resilience"] > 0.
    assert ordinary["step"] == ordinary["command"] == .20
    assert sum(clean.values()) == pytest.approx(.02)
    assert sum(ordinary.values()) + sum(clean.values()) == pytest.approx(1.)
    assert all(ordinary[r] >= w*.90-1e-12
               for r,w in zip(FOCUS_NAMES,base))
    all_bad = {r:{task:{6901:(3,10),6902:(3,10)}
                  for task in reference[r]} for r in roles}
    no_donors = mission_refresher_plan(base_weights=base,
                    reference=reference,current=all_bad,enabled=True)
    assert set(no_donors["confirmed"]) == set(roles)
    assert not any(no_donors["extra_clean"].values())
    assert tuple(no_donors["ordinary"].values()) == base
    incomplete = deepcopy(current)
    del incomplete["slope"]["mission"][6902]
    with pytest.raises(ValueError,match="distinct exam seeds"):
        mission_refresher_plan(base_weights=base,reference=reference,
                               current=incomplete,enabled=True)
    unmatched = deepcopy(current)
    unmatched["control"]["mission"][6901] = (9,11)
    with pytest.raises(ValueError,match="unmatched mission counts"):
        mission_refresher_plan(base_weights=base,reference=reference,
                               current=unmatched,enabled=True)


def _verify_refresher_replay():
    import hashlib
    import json
    from emu.developmental_school import (
        refresher_birth_parameters, replay_refresher_schedule,
        clean_refresher_assignment, clean_refresher_terrain)
    from emu.capability_focus import FOCUS_NAMES, STEP, SLOPE, RESILIENCE
    base = (.20,.20,.20,.20,.10,.10)
    ordinary = dict(zip(FOCUS_NAMES,(.19,.20,.19,.20,.095,.095)))
    clean = dict.fromkeys(FOCUS_NAMES,0.)
    clean["resilience"] = .03
    plan = dict(ordinary=ordinary,extra_clean=clean)
    lineage = dict(run_name="student",training_seed=736,
        source_commit="a"*40,training_config_sha256="b"*64,
        activation_checkpoint_sha256="c"*64)
    receipt = dict(schema="emu_mission_refresher_schedule_v1",
        **lineage,start_step=100_007_936,until_step=110_000_000,
        base_weights=base,academy_probability=.6,applied=False,
        advisory=dict(schema="emu_mission_refresher_advisory_v1",
            current_step=100_007_936,applied=False,plan=plan))
    data = json.dumps(receipt,sort_keys=True).encode()
    digest = hashlib.sha256(data).hexdigest()
    args = dict(enabled=True,receipt_bytes=data,receipt_sha256=digest,
        lineage=lineage,step=100_007_936,base_weights=base,
        academy_probability=.6)
    result = replay_refresher_schedule(**args)
    w, academy, conditional = result
    assert sum(w) == pytest.approx(1.)
    assert w[STEP] == base[STEP] and academy == .6
    assert w[RESILIENCE] == pytest.approx(.23)
    assert w[RESILIENCE]*conditional[RESILIENCE] == pytest.approx(.03)
    assert all(p==0. for i,p in enumerate(conditional) if i!=RESILIENCE)
    assert replay_refresher_schedule(**dict(args,step=105_000_000)) == result
    baseline = (base,.6,(0.,)*6)
    assert replay_refresher_schedule(**dict(args,step=110_000_000)) == baseline
    assert replay_refresher_schedule(**dict(args,enabled=False,
        receipt_bytes=None,receipt_sha256=None,lineage={})) == baseline
    with pytest.raises(ValueError,match="digest"):
        replay_refresher_schedule(**dict(args,receipt_bytes=data+b" "))
    with pytest.raises(ValueError,match="lineage"):
        replay_refresher_schedule(**dict(args,lineage=dict(lineage,
            training_seed=737)))
    with pytest.raises(ValueError,match="activation"):
        replay_refresher_schedule(**dict(args,step=100_000_000))
    with pytest.raises(ValueError,match="allocation changed"):
        replay_refresher_schedule(**dict(args,academy_probability=.7))
    broken = dict(plan,ordinary=dict(ordinary,step=.19),
                  extra_clean=dict(clean,resilience=.04))
    with pytest.raises(ValueError,match="STEP"):
        refresher_birth_parameters(base_weights=base,
            academy_probability=.6,plan=broken)
    focus = np.array([RESILIENCE,RESILIENCE,RESILIENCE,RESILIENCE,STEP,SLOPE])
    active = np.array([True,False,True,True,True,True])
    athletic = np.array([0.,0.,1.,0.,0.,0.])
    academy_birth = np.array([False,False,False,True,True,False])
    mask = clean_refresher_assignment(np,focus,active,athletic,
        academy_birth,np.zeros(6),(.0,.2,.2,.9,.0,.0))
    assert np.array_equal(mask,[True,False,False,False,False,True])
    slope, up, down, cross = clean_refresher_terrain(np,focus,mask,
        np.full(6,3.),np.full(6,.01),np.full(6,.02),np.ones(6,bool))
    assert np.array_equal(slope,[0.,3.,3.,3.,3.,3.])
    assert np.array_equal(up==0.,mask) and np.array_equal(down==0.,mask)
    assert np.array_equal(cross,~mask)


def _verify_refresher_pin(tmp_path):
    import hashlib
    import json
    from dataclasses import replace
    from emu.developmental_school import (
        bind_refresher_receipt, refresher_recipe_sha256)
    from emu.training_config import TrainingConfig
    root = tmp_path/"refresher_student"
    ckpts = root/"checkpoints"
    ckpts.mkdir(parents=True)
    checkpoint = ckpts/"final.pkl"
    checkpoint.write_bytes(b"exact frozen activation checkpoint")
    cfg = TrainingConfig(run_dir=str(root),mission_refreshers=True,seed=736)
    config_sha = refresher_recipe_sha256(cfg)
    assert config_sha == refresher_recipe_sha256(replace(
        cfg,steps=110_000_000,resume=str(checkpoint),device="cuda"))
    assert config_sha != refresher_recipe_sha256(replace(cfg,seed=737))
    identity = dict(run_name=root.name,training_seed=736,
        source_commit="a"*40,training_config_sha256=config_sha,
        activation_checkpoint_sha256=hashlib.sha256(
            checkpoint.read_bytes()).hexdigest())
    base = (.2,.2,.2,.2,.1,.1)
    ordinary = dict(zip(FOCUS_NAMES,base))
    clean = dict.fromkeys(FOCUS_NAMES,0.)
    start = 100_007_936
    end = 110_000_000
    receipt = dict(schema="emu_mission_refresher_schedule_v1",**identity,
        start_step=start,until_step=end,base_weights=base,
        academy_probability=.6,applied=False,advisory=dict(
            schema="emu_mission_refresher_advisory_v1",current_step=start,
            applied=False,plan=dict(ordinary=ordinary,extra_clean=clean)))
    data = json.dumps(receipt).encode()
    digest = hashlib.sha256(data).hexdigest()
    path = root/"mission_refresher_approval.json"
    meta = dict(run_name=root.name,step=start,
                source_provenance={"git_commit":"a"*40})
    args = dict(enabled=True,run_dir=root,receipt_sha256=digest,
        config_sha256=config_sha,source_commit="a"*40,training_seed=736,
        resumed_meta=meta,resumed_checkpoint=checkpoint,mature_step=100_000_000)
    assert bind_refresher_receipt(**dict(args,receipt_sha256="")) == (None,None)
    path.write_bytes(data)
    with pytest.raises(ValueError,match="Unapproved"):
        bind_refresher_receipt(**dict(args,receipt_sha256=""))
    with pytest.raises(ValueError,match="disabled"):
        bind_refresher_receipt(**dict(args,enabled=False))
    with pytest.raises(ValueError,match="identity"):
        bind_refresher_receipt(**dict(args,training_seed=737))
    checkpoint.write_bytes(b"wrong activation checkpoint")
    with pytest.raises(ValueError,match="activation checkpoint digest"):
        bind_refresher_receipt(**args)
    assert not (root/"mission_refresher_pin.json").exists()
    checkpoint.write_bytes(b"exact frozen activation checkpoint")
    with pytest.raises(ValueError,match="baseline"):
        bind_refresher_receipt(**dict(args,expected_base=(base,.7)))
    assert not (root/"mission_refresher_pin.json").exists()
    args["expected_base"]=(base,.6)
    pin,raw = bind_refresher_receipt(**args)
    assert raw == data
    # Crash before next checkpoint: exact activation remains valid.
    assert bind_refresher_receipt(**args) == (pin,data)
    # Later process resume validates the persisted pin, not newest file hash.
    checkpoint.write_bytes(b"later learning checkpoint")
    later = dict(meta,step=end,mission_refresher_pin=pin)
    assert bind_refresher_receipt(**dict(args,resumed_meta=later)) == (pin,data)
    with pytest.raises(ValueError,match="Unpinned checkpoint"):
        bind_refresher_receipt(**dict(args,resumed_meta=dict(meta,step=end)))
    with pytest.raises(ValueError,match="predates activation"):
        bind_refresher_receipt(**dict(args,resumed_meta=dict(meta,step=start-1)))
    with pytest.raises(ValueError,match="explicit pinned"):
        bind_refresher_receipt(**dict(args,receipt_sha256="",resumed_meta=later))
    path.write_bytes(data+b" ")
    with pytest.raises(ValueError,match="approval digest"):
        bind_refresher_receipt(**dict(args,resumed_meta=later))


def _verify_abc_campaign_contract(tmp_path):
    import json
    from dataclasses import asdict
    from emu.cli import main
    from emu.run import one_run_config
    from scripts import ks150_abc_school as abc
    root=tmp_path/"abc"
    root.mkdir()
    captured=[]
    def capture(ns):
        captured.append(asdict(one_run_config(ns)))
        return 0
    with patch("emu.run.train_one",side_effect=capture):
        for arm in abc.ARMS:
            assert main(["train",*abc.recipe(root,arm,abc.TRAIN_SEEDS[0],abc.STAGES[0])])==0
    a,b,c=captured
    for d in captured:
        d.pop("run_dir")
    assert not a["cross_specialty_stairs"] and not a["mission_refreshers"]
    assert b["cross_specialty_stairs"] and not b["mission_refreshers"]
    assert c["cross_specialty_stairs"] and c["mission_refreshers"]
    assert {k for k in a if a[k]!=b[k]}=={"cross_specialty_stairs"}
    assert {k for k in b if b[k]!=c[k]}=={"mission_refreshers"}
    assert all(abc.boundary(s)>=s for s in abc.STAGES)
    assert len(set(abc.TRAIN_SEEDS+abc.DISCOVERY+abc.HOLDOUT))==6
    with pytest.raises(RuntimeError,match="decision required"):
        abc.approval_digest(root,"C",abc.TRAIN_SEEDS[0],120_000_000)
    assert abc.approval_digest(root,"A",abc.TRAIN_SEEDS[0],120_000_000)==""
    assert abc.approval_digest(root,"C",abc.TRAIN_SEEDS[0],110_000_000)==""
    run=abc.student(root,"A",abc.TRAIN_SEEDS[0])
    (run/"checkpoints").mkdir(parents=True)
    abc.write_new(run/"training_config.json",{"steps":110_000_000})
    old=run/"checkpoints/recovery.pkl"
    old.write_bytes(b"old candidate")
    abc.reset_recovery_epoch(root,"A",abc.TRAIN_SEEDS[0])
    assert not old.exists()
    archived=root/"decisions/recovery-epoch"/(run.name+".pkl")
    assert archived.read_bytes()==b"old candidate"
    old.write_bytes(b"new candidate")
    abc.reset_recovery_epoch(root,"A",abc.TRAIN_SEEDS[0])
    assert old.read_bytes()==b"new candidate"
    assert archived.read_bytes()==b"old candidate"
    with pytest.raises(FileExistsError):
        abc.write_new(run/"training_config.json",{"steps":120_000_000})
    assert json.loads((run/"training_config.json").read_text())["steps"]==110_000_000


def _verify_refresher_budget_properties():
    """Exhaustively exercise all healthy/warning/regression role patterns.

    Run both the mature ABC allocation and balanced reference, then
    deterministic randomized allocations including zero-share roles.
    No synthetic physical performance is claimed.
    """
    import itertools
    from emu.capability_focus import birth_lesson_weights, STEP
    from emu.developmental_school import (
        mission_refresher_plan,refresher_birth_parameters)
    roles=tuple(r for r in FOCUS_NAMES if r!="step")
    base,academy=birth_lesson_weights(schedule="terrain-early",
        step=110_034_944,foundation_steps=20_000_000,retention_share=.30,
        academy_enabled=True,athletic_share=.15,academy_intro_steps=60_000_000,
        academy_start_steps=80_000_000,academy_ramp_steps=20_000_000,
        academy_intro_share=.10,academy_max_share=.28)
    for weights,ap in ((base,academy),((.2,.2,.2,.2,.1,.1),.6)):
        for pattern in itertools.product(range(3),repeat=5):
            reference={r:{"task":{6901:(40,48),6902:(40,48)}} for r in roles}
            current={r:{"task":{6901:(40-6*(s>0),48),6902:(40-6*(s>1),48)}}
                     for r,s in zip(roles,pattern)}
            plan=mission_refresher_plan(base_weights=weights,reference=reference,
                                       current=current,enabled=True)
            w,p,clean=refresher_birth_parameters(base_weights=weights,
                academy_probability=ap,plan=plan)
            assert sum(w)==pytest.approx(1.)
            assert w[STEP]==weights[STEP] and p==ap and clean[STEP]==0.
            assert sum(x*y for x,y in zip(w,clean))==pytest.approx(
                sum(plan["extra_clean"].values()))
            assert sum(plan["extra_clean"].values())<=.05+1e-10
            for r,s in zip(roles,pattern):
                i=FOCUS_NAMES.index(r)
                assert plan["ordinary"][r]>=weights[i]*.90-1e-10
                if s>0:
                    assert plan["ordinary"][r]==weights[i]
                if s<2:
                    assert plan["extra_clean"][r]==0.
    rng=np.random.default_rng(20261125)
    for _ in range(1000):
        raw=rng.dirichlet(np.ones(6))
        raw[rng.random(6)<.15]=0.
        if not raw.any():
            raw[STEP]=1.
        weights=tuple(raw/raw.sum())
        def counts():
            return {r:{"task":{s:(int(rng.integers(0,49)),48)
                               for s in (6901,6902)}} for r in roles}
        plan=mission_refresher_plan(base_weights=weights,
            reference=counts(),current=counts(),enabled=True)
        w,p,clean=refresher_birth_parameters(base_weights=weights,
                                            academy_probability=.7,plan=plan)
        assert sum(w)==pytest.approx(1.)
        assert w[STEP]==weights[STEP]
        assert all(0.<=x<=1. for x in clean)


def _verify_abc_go_state_machine(tmp_path):
    """No GPU: exercise orchestration with explicit mock stage receipts.

    The campaign may not skip the review, bypass smoke or launch a later
    stage after an incomplete predecessor. Actual GPU/ZIP validation
    is separate from this state-machine test.
    """
    from contextlib import ExitStack
    import os
    from scripts import ks150_abc_school as abc
    root=tmp_path/"abc_go"
    root.mkdir()
    lock={"source_commit":"a"*40}
    smoke=dict(source_commit=lock["source_commit"],model_sha256=abc.MODEL,
               operator_attested_ci=False,gpu_smoke=True,lifecycle=True)
    done=set()
    decisions=set()
    calls=[]
    reports=[]
    recovery=[]
    def complete(root_arg,stage):
        return all((arm,seed,stage) in done
                   for seed in abc.TRAIN_SEEDS for arm in abc.ARMS)
    def stage(root_arg,lock_arg,arm,seed,target):
        assert root_arg==root and lock_arg==lock
        calls.append((arm,seed,target))
        done.add((arm,seed,target))
    def report(root_arg,target):
        assert root_arg==root and complete(root,target)
        reports.append(target)
        (root/f"results-{target//1_000_000}m.zip").write_bytes(b"mock report")
    def approve(root_arg,arm,seed,target):
        if arm=="C" and target>110_000_000 and seed not in decisions:
            raise RuntimeError("decision required")
        return ""
    with ExitStack() as stack:
        # The CLI selects KS150 at process entry. Restore the test process
        # environment so the subsequent default-H40 contracts stay isolated.
        stack.enter_context(patch.dict(os.environ))
        stack.enter_context(patch.object(abc,"load_lock",return_value=lock))
        stack.enter_context(patch.object(abc,"stages_done",side_effect=complete))
        stack.enter_context(patch.object(abc,"run_stage",side_effect=stage))
        stack.enter_context(patch.object(abc,"report",side_effect=report))
        stack.enter_context(patch.object(abc,"approval_digest",side_effect=approve))
        stack.enter_context(patch.object(abc,"reset_recovery_epoch",
            side_effect=lambda r,a,s:recovery.append((a,s))))
        with pytest.raises(FileNotFoundError):
            abc.main(["go","--root",str(root)])
        assert not calls
        abc.write_new(root/"smoke.json",smoke)
        with pytest.raises(RuntimeError,match="Cannot skip"):
            abc.main(["advance","--root",str(root),"--stage","100000000"])
        assert not calls
        assert abc.main(["go","--root",str(root)])==0
        assert len(calls)==18 and all(t<=110_000_000 for _,_,t in calls)
        assert reports==[110_000_000] and not recovery
        assert abc.main(["go","--root",str(root)])==0
        assert len(calls)==18 and reports==[110_000_000]
        for seed in abc.TRAIN_SEEDS:
            decisions.add(seed)
            abc.write_new(abc.decision_path(root,seed),{"fixture":True})
        assert abc.main(["go","--root",str(root)])==0
        assert len(calls)==30 and len(set(calls))==30
        assert len(recovery)==6 and len(set(recovery))==6
        assert reports==[110_000_000,140_000_000]
        assert abc.main(["go","--root",str(root)])==0
        assert len(calls)==30 and len(reports)==2 and len(recovery)==6


def _verify_abc_unattended_review(tmp_path):
    from scripts import ks150_abc_school as abc
    root=tmp_path/"abc_auto"
    root.mkdir()
    selected=[]
    def prepare(root_arg,seed):
        assert root_arg==root
        dose=.03 if seed==abc.TRAIN_SEEDS[0] else 0.
        return {},{"plan":{"extra_clean":{"resilience":dose}}},.6
    def decide(root_arg,seed,action,*,mode):
        selected.append((seed,action,mode))
        abc.write_new(abc.decision_path(root_arg,seed),{"fixture":True})
    with patch.object(abc,"stages_done",return_value=True), \
         patch.object(abc,"prepare_decision",side_effect=prepare), \
         patch.object(abc,"decide",side_effect=decide), \
         patch.object(abc,"approval_digest",return_value=""), \
         patch.object(abc,"report") as report:
        abc.automatic_review(root)
        report.assert_called_once_with(root,110_000_000)
        assert selected==[
            (abc.TRAIN_SEEDS[0],"approve","preregistered_unattended"),
            (abc.TRAIN_SEEDS[1],"no_intervention","preregistered_unattended")]
        (root/"results-110m.zip").write_bytes(b"mock report")
        abc.automatic_review(root)
        assert len(selected)==2
