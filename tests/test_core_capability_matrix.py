"""v5053 GPU-matrix contract: true per-world fixtures and honest score bins."""
from __future__ import annotations

import unittest
import csv
import io
import json
import tempfile
import zipfile
from pathlib import Path
from dataclasses import asdict
import numpy as np

from scripts.v5053_matrix_exam import (
    assignments,reduce_results,wilson_95,compare_paired_exams,PAIRED_GATES,
    compare_school_diagnostic_cases,SCHOOL_DIAGNOSTIC_CASES,
    SCHOOL_DIAGNOSTIC_MODEL,SCHOOL_DIAGNOSTIC_SOURCE,
    SCHOOL_DIAGNOSTIC_EPISODE_LIMIT,SCHOOL_DIAGNOSTIC_GATES,
    summarize_existing_school_diagnostic)
from emu.physical_capability_exam import (
    Scenario, score_first_life, summarize, save_evidence,
    capture_representative_traces)
from emu.terrain_carpet_mjx import (
    TILE_M,exact_exam_lip_profiles,tile_geometry)
from scripts.examine_h40_specialties import (
    allocate as pulse_allocate, score as pulse_score,
    summarize as pulse_summary, write_zip as pulse_write_zip)


class MatrixExamTests(unittest.TestCase):
    def test_ten_capabilities_twenty_levels_ten_trials(self):
        a=assignments(2048)
        self.assertEqual(len(a),2048)
        self.assertEqual(sum(x.kind!="padding" for x in a),2000)
        self.assertEqual(sum(x.kind=="padding" for x in a),48)
        self.assertEqual(len({(x.kind,x.level,x.replicate)
                              for x in a if x.kind!="padding"}),2000)
        self.assertEqual(len({x.kind for x in a if x.kind!="padding"}),10)
        steps=[x for x in a if x.kind=="step_up"]
        diagnostic=assignments(8,mode="stairs_up",levels=2,
                               trials_per_level=2,diagnostic_vx_mps=.10)
        self.assertEqual([t.vx for t in diagnostic if t.kind!="padding"],[.10]*4)
        self.assertEqual([t.exact_step_m for t in diagnostic if t.kind!="padding"],
                         [.04,.04,.08,.08])
        with self.assertRaisesRegex(ValueError,"only to stairs_up"):
            assignments(8,mode="stairs",levels=2,trials_per_level=2,
                        diagnostic_vx_mps=.10)
        self.assertEqual(len(steps),200)
        self.assertAlmostEqual(min(x.exact_step_m for x in steps),.004)
        self.assertAlmostEqual(max(x.exact_step_m for x in steps),.08)
        # Dedicated exact-height allocation: same world, different challenge.
        a=assignments(2048,mode="stairs")
        self.assertEqual(sum(x.kind=="step_up" for x in a),1000)
        self.assertEqual(sum(x.kind=="step_down" for x in a),1000)
        self.assertEqual(len({x.level for x in a if x.kind=="step_up"}),20)
        self.assertEqual(len({x.level for x in a if x.kind=="step_down"}),20)
        self.assertEqual(min(x.exact_step_m for x in a if x.kind=="step_down"),-.08)
        self.assertEqual(sum(x.kind=="step_up" for x in assignments(2048,mode="stairs_up")),2000)
        self.assertEqual(sum(x.kind=="step_down" for x in assignments(2048,mode="stairs_down")),2000)
        flat=assignments(128,mode="flat")
        self.assertEqual(sum(t.kind=="flat_control" for t in flat),100)
        self.assertTrue(all(t.exact_step_m==0. for t in flat))
        self.assertTrue(all(t.vx==.25 for t in flat if t.kind=="flat_control"))
        paired=assignments(2048,mode="flat",trials_per_level=2000)
        stairs=assignments(2048,mode="stairs")
        self.assertEqual(len([t for t in paired if t.kind=="flat_control"]),2000)
        self.assertEqual([t.world for t in paired],[t.world for t in stairs])
        self.assertTrue(all(t.vx==stairs[i].vx and t.vy==stairs[i].vy
                            and t.yaw==stairs[i].yaw for i,t in enumerate(paired)))
        with self.assertRaises(ValueError):
            assignments(2048,mode="flat",trials_per_level=2001)
        with self.assertRaisesRegex(ValueError,"Need at least"):
            assignments(128)
        with self.assertRaises(ValueError):
            assignments(2048,mode="unknown")
        # Grouped numerators must never average away labels or padding.
        a=assignments(4,mode="stairs_up",levels=1,trials_per_level=3)
        result=dict(
            actual_lip_m=np.array([.08,.08,.08,0.]),
            actual_grade_deg=np.zeros(4),
            survived=np.array([True,True,False,True]),
            lead_foot_top=np.array([True,True,False,False]),
            both_feet_top_five=np.array([True,False,False,False]),
            goal_line_crossed=np.array([True,True,False,False]),
            goal_line_after_both=np.array([True,False,False,False]),
            goal_x_window_seen=np.array([True,True,False,False]),
            goal_x_window_after_both=np.array([True,False,False,False]),
            first_both_foot_frame=np.array([8,-1,-1,-1]),
            first_both_foot_body_x_m=np.array([1.30,0,0,0]),
            traversed_upright_5frame=np.array([True,True,False,False]),
            traversed_in_lane_5frame=np.array([True,False,False,False]),
            goal_window_after_both=np.array([True,False,False,False]),
            goal_window_aligned=np.array([True,False,False,False]),
            goal_window_safe_except_slip=np.array([True,False,False,False]),
            goal_window_all_gates=np.array([True,False,False,False]),
            traversed_5frame=np.array([True,False,False,False]),
            completed_destination=np.array([True,False,False,False]),
            best_forward_progress_m=np.array([.82,.4,.1,0.]),
            speed_mae_mps=np.zeros(4),
            yaw_mae_rad_s=np.zeros(4))
        detail,curve=reduce_results(a,result)
        self.assertEqual(len(detail),3)
        self.assertEqual(len(curve),1)
        row=curve[0]
        self.assertEqual(row["leading_top"],2)
        self.assertEqual(row["each_foot_top_five"],1)
        self.assertEqual(row["completed_destinations"],1)
        self.assertEqual(row["goal_line_crossed"],2)
        self.assertEqual(row["goal_line_after_both"],1)
        self.assertEqual(row["goal_x_window_seen"],2)
        self.assertEqual(row["goal_x_window_after_both"],1)
        self.assertEqual(row["traversed_upright_5frame"],2)
        self.assertEqual(row["traversed_in_lane_5frame"],1)
        self.assertAlmostEqual(row["first_both_foot_x_mean_m"],1.3)
        self.assertEqual(row["traversed_5frame"],1)
        self.assertAlmostEqual(row["traversal_rate"],1/3,places=4)
        self.assertAlmostEqual(row["completion_rate"],1/3,places=4)
        self.assertLess(row["completion_wilson95_lo"],1/3)
        self.assertGreater(row["completion_wilson95_hi"],1/3)
        self.assertEqual(wilson_95(0,0),(0.,0.))
        flat_records=assignments(4,mode="flat",trials_per_level=3)
        flat_result={k:np.array(v,copy=True) for k,v in result.items()}
        flat_result["actual_lip_m"]=np.zeros(4)
        _,flat_curve=reduce_results(flat_records,flat_result)
        self.assertEqual(flat_curve[0]["kind"],"flat_control")
        self.assertEqual(flat_curve[0]["completed_destinations"],1)
        self.assertEqual(flat_curve[0]["traversed_5frame"],1)



    def test_same_index_paired_flat_comparison_rejects_false_pairs(self):
        stairs=assignments(4,mode="stairs",levels=1,trials_per_level=2)
        flats=assignments(4,mode="flat",trials_per_level=4)
        def row(t,ok):
            record=asdict(t)
            record["actual_lip_m"]=t.exact_step_m
            record["speed_mae_mps"]=.02 if t.kind=="flat_control" else .05
            for key in PAIRED_GATES:
                record[key]=str(ok)  # same strings read from CSV
            return record
        sr=[row(t,i%2==0) for i,t in enumerate(stairs)]
        fr=[row(t,True) for t in flats]
        common=dict(schema="h40_true_prism_heterogeneous_matrix_v5_signed80",
                    policy_sha256="policy",actor_sha256="weights",
                    robot_model_sha256="model",actor_training_source={"step":120061952},
                    exam_source_sha256="same-exam-source",
                    seed=1701,worlds=4,horizon=350,device="gpu",
                    collision="8 true prisms",first_life_only=True,
                    zero_optimizer_updates=True,assigned_worlds=4)
        up={"manifest":dict(common,mode="stairs")}
        flat={"manifest":dict(common,mode="flat")}
        pairs,curves=compare_paired_exams(up,sr,flat,fr)
        self.assertEqual(len(pairs),4)
        self.assertEqual(len(curves),2)
        for entry in curves:
            self.assertEqual(entry["pairs"],2)
            self.assertEqual(entry["traversed_5frame_stair"],1)
            self.assertEqual(entry["traversed_5frame_flat"],2)
            self.assertEqual(entry["traversed_5frame_lost"],1)
            self.assertEqual(entry["traversed_5frame_gained"],0)
            self.assertEqual(entry["traversed_5frame_difference_pct"],-50.)
            self.assertAlmostEqual(entry["speed_mae_excess_mps"],.03)
        with self.assertRaisesRegex(ValueError,"exam_source_sha256"):
            compare_paired_exams(up,sr,{"manifest":dict(flat["manifest"],exam_source_sha256="different")},fr)
        with self.assertRaisesRegex(ValueError,"seed"):
            compare_paired_exams(up,sr,{"manifest":dict(flat["manifest"],seed=99)},fr)
        with self.assertRaisesRegex(ValueError,"misindexed"):
            compare_paired_exams(up,sr,flat,fr[:-1])
        with self.assertRaisesRegex(ValueError,"unmatched vx"):
            compare_paired_exams(up,sr,flat,[dict(fr[0],vx=.12),*fr[1:]])
        with self.assertRaisesRegex(ValueError,"mismatched physical seam"):
            compare_paired_exams(up,sr,flat,[dict(fr[0],actual_lip_m=.01),*fr[1:]])
        with self.assertRaisesRegex(ValueError,"Unrecognised physical"):
            compare_paired_exams(up,[dict(sr[0],traversed_5frame="maybe"),*sr[1:]],flat,fr)

        # Pure read-only 2x2 pairing contract, folded into an existing test.
        cases={}
        for label,vx,horizon in SCHOOL_DIAGNOSTIC_CASES:
            manifest=dict(
                schema="h40_true_prism_heterogeneous_matrix_v5_signed80",
                policy_sha256="frozen",actor_sha256="weights",
                robot_model_sha256=SCHOOL_DIAGNOSTIC_MODEL,
                actor_training_source={"git_commit":SCHOOL_DIAGNOSTIC_SOURCE},
                exam_source_sha256="same-exam-source",
                seed=5701,worlds=2,assigned_worlds=1,mode="stairs_up",
                levels=20,trials_per_level=1,device="gpu",
                collision="8 real prisms",first_life_only=True,
                zero_optimizer_updates=True,diagnostic_school=True,
                qualification_eligible=False,diagnostic_vx_mps=vx,
                horizon=horizon,
                episode_limit_frames=SCHOOL_DIAGNOSTIC_EPISODE_LIMIT)
            row=dict(world=0,kind="step_up",level=8,replicate=0,
                     vx=vx,vy=0.,yaw=0.,exact_step_m=.032,
                     actual_lip_m=.032,exact_grade_deg=0.,
                     initial_kick_mps=0.,lead_foot_top=True,
                     both_feet_top_five=False,traversed_5frame=False,
                     survived=horizon==350)
            cases[label]=({"manifest":manifest},[row])
        audit=compare_school_diagnostic_cases(cases)
        self.assertEqual(audit["totals"]["worlds_per_condition"],1)
        self.assertEqual(audit["curves"][0]["step_mm"],32.)
        self.assertFalse(audit["qualification_eligible"])
        failing={k:(m,[dict(v[0])]) for k,(m,v) in cases.items()}
        failing["slow_1200"][1][0]["lead_foot_top"]=False
        flagged=compare_school_diagnostic_cases(failing)
        self.assertEqual(flagged["horizon_prefix_disagreement_count"],1)
        self.assertFalse(flagged["same_trajectory_prefix_verified"])
        self.assertEqual(flagged["horizon_prefix_disagreements"][0],
                         dict(world=0,speed="slow",gate="lead_foot_top",
                              short_350=1,long_1200=0))
        self.assertEqual(flagged["horizon_prefix_disagreement_counts"][
            "slow"]["lead_foot_top"],1)
        # A long-horizon survival pass despite a short-horizon failure
        # likewise warns about independently compiled prefix divergence.
        failing["slow_1200"][1][0]["lead_foot_top"]=True
        failing["slow_350"][1][0]["survived"]=False
        failing["slow_1200"][1][0]["survived"]=True
        flagged=compare_school_diagnostic_cases(failing)
        self.assertEqual(flagged["horizon_prefix_disagreement_counts"][
            "slow"]["survived"],1)
        wrong={k:(dict(m),v) for k,(m,v) in cases.items()}
        wrong["fast_350"][0]["manifest"]=dict(
            wrong["fast_350"][0]["manifest"],robot_model_sha256="main")
        with self.assertRaisesRegex(ValueError,"wrong frozen KS150"):
            compare_school_diagnostic_cases(wrong)

        # The expensive four GPU cases may finish even if the old host-side
        # comparator rejects one non-monotonic independently compiled prefix.
        # Recovery MUST reuse those original files: no new MJX/JAX/PPO call.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for label,(manifest,records) in failing.items():
                directory=root/label
                directory.mkdir()
                (directory/"matrix_summary.json").write_text(
                    json.dumps(manifest),encoding="utf-8")
                with (directory/"matrix_worlds.csv").open(
                        "w",newline="",encoding="utf-8") as fd:
                    writer=csv.DictWriter(fd,fieldnames=tuple(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
            original=(root/"slow_350"/"matrix_worlds.csv").read_bytes()
            recovered=summarize_existing_school_diagnostic(root)
            self.assertEqual(recovered["horizon_prefix_disagreement_count"],1)
            self.assertEqual(json.loads((root/"school_diagnostic.json").read_text())[
                "horizon_prefix_disagreement_count"],1)
            self.assertIn("Horizon-prefix disagreement audit",
                          (root/"school_diagnostic.md").read_text())
            self.assertTrue((root/"school_diagnostic_prefix_disagreements.csv").is_file())
            self.assertEqual((root/"slow_350"/"matrix_worlds.csv").read_bytes(),
                             original)
            with self.assertRaises(FileExistsError):
                summarize_existing_school_diagnostic(root)

        # New paired-snapshot format: only TWO physical 1200-frame files;
        # the early 350-frame gates were recorded from each SAME JAX carry.
        # This verifies a zero-discordance offline merge and read-only CSVs.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for speed in ("slow","fast"):
                label=speed+"_1200"
                manifest,records=cases[label]
                source_manifest=dict(
                    manifest["manifest"],
                    same_rollout_snapshot_frame=350,
                    same_rollout_snapshot_gates=list(SCHOOL_DIAGNOSTIC_GATES))
                directory=root/label
                directory.mkdir()
                (directory/"matrix_summary.json").write_text(
                    json.dumps({"manifest":source_manifest}),encoding="utf-8")
                early=cases[speed+"_350"][1][0]
                record=dict(records[0],**{
                    "snapshot_"+gate:early[gate]
                    for gate in SCHOOL_DIAGNOSTIC_GATES})
                with (directory/"matrix_worlds.csv").open(
                        "w",newline="",encoding="utf-8") as fd:
                    writer=csv.DictWriter(fd,fieldnames=tuple(record))
                    writer.writeheader()
                    writer.writerow(record)
            original=(root/"slow_1200"/"matrix_worlds.csv").read_bytes()
            recovered=summarize_existing_school_diagnostic(root)
            self.assertTrue(recovered["same_trajectory_prefix_verified"])
            self.assertTrue(recovered["early_horizon_captured_from_same_rollout"])
            self.assertEqual(recovered["physical_gpu_runs"],2)
            self.assertEqual(recovered["horizon_prefix_disagreement_count"],0)
            self.assertEqual(recovered["totals"]["slow_350_survived"],1)
            self.assertEqual(recovered["totals"]["slow_1200_survived"],0)
            self.assertEqual((root/"slow_1200"/"matrix_worlds.csv").read_bytes(),
                             original)

        # The new v1 first-life scoring checks share the existing physical
        # examiner contract case; no test-per-experiment growth.
        v1 = _PhysicalV1Checks()
        for check in ["verify_zero_command_real_standing","verify_slow_drift_passes_balance_but_not_station_keeping","verify_fast_motion_fails_balance","verify_spin_fails_zero_yaw_balance","verify_first_fall_excludes_subsequent_reset_lives","verify_walk_away_is_not_standing","verify_requested_trajectory_and_actor_are_distinct","verify_static_survival_cannot_pass_walking","verify_early_fall_cannot_pass_walking","verify_reject_wrong_operator_commands","verify_transition_requires_real_stop","verify_perfect_transition_passes","verify_trace_archive_ends_at_first_terminal","verify_trace_archive_captures_extreme_drift","verify_partial_scenario_cannot_become_complete_summary","verify_zip_does_not_overwrite_prior_exam"]:
            getattr(v1, check)()
        specialties = _PhysicalSpecialtyChecks()
        for check in ("verify_specialist_allocation",
                      "verify_signed_terrain_crossing_not_survival",
                      "verify_recovery_needs_settling",
                      "verify_exam_archive_nonoverwrite",
                      "verify_refresher_review"):
            getattr(specialties, check)()

    def test_signed_exact_step_and_continuous_grade_geometry(self):
        heights=np.array([.0025,.05,-.0375,0.],np.float32)
        x,y=exact_exam_lip_profiles(np,heights)
        self.assertEqual(x.shape,(4,256))
        np.testing.assert_allclose(y,0.)
        np.testing.assert_allclose(x[:,128],0.)
        np.testing.assert_allclose(x[:,129],heights)
        seed=np.zeros(4,dtype=np.int32)
        zeros=np.zeros(4,dtype=np.float32)
        grades=np.array([0.,0.,0.,12.],np.float32)
        x0=np.zeros(4,dtype=np.int32)
        x1=np.ones(4,dtype=np.int32)
        for tile in (x0,x1):
            centre,vertices=tile_geometry(
                np,tile,x0,seed,x,y,zeros,zeros,zeros,
                exact_grade_x=grades)
            self.assertEqual(vertices.shape,(4,4))
            self.assertTrue(np.isfinite(centre).all())
        c0,h0=tile_geometry(np,x0,x0,seed,x,y,zeros,zeros,zeros,
                            exact_grade_x=grades)
        c1,h1=tile_geometry(np,x1,x0,seed,x,y,zeros,zeros,zeros,
                            exact_grade_x=grades)
        def real_edge(c,h,which):
            return c[:,2]+.5*.5*(h[:,which[0]]+h[:,which[1]])
        measured=real_edge(c1,h1,(0,2))-real_edge(c0,h0,(1,3))
        np.testing.assert_allclose(measured,heights,atol=1e-6)
        grad=(h0[:,1]-h0[:,0])*.5/TILE_M
        self.assertAlmostEqual(float(np.rad2deg(np.arctan(grad[-1]))),
                               12.,places=4)


    def test_true_eight_prism_matrix_compiles_and_measures_exacts(self):
        # On CI: only 4 worlds x 3 frames (no PPO updates), preventing
        # a fake NumPy-only test from certifying a broken batched MJX API.
        from emu.contracts import ROBOT_XML,OBS_SCHEMA_TERRAIN
        from emu.environment import EmuMJXEnv
        from emu.ppo import make_trainer
        from emu.training_config import (
            PPO_LR,ROLLOUT_STEPS,PPO_ENTROPY_COST,PPO_VALUE_COST)
        import jax
        import jax.numpy as jnp
        env=EmuMJXEnv(
            str(ROBOT_XML),num_envs=4,seed=1701,
            observation_schema=OBS_SCHEMA_TERRAIN,
            unified_capability_focus=True,
            terrain_carpet=True,terrain_carpet_prisms=True,
            terrain_step_max_m=.08,academy_stream=True,
            science_step_finish_on_transfer=True,
            solver_iterations=2,solver_ls_iterations=4,
            exam_fixture_steps_m=np.array([0.,.0025,.02,-.05]),
            exam_fixture_grades_deg=np.array([0.,0.,0.,0.]))
        teacher=dict(specialist_mix=0.,
            regime_frac_steady=1.,regime_frac_transition=0.,
            regime_frac_resilience=0.,
            probe_cmd_vx=0.,probe_cmd_vy=0.,probe_cmd_yaw=0.,
            probe_push_n=0.,probe_tilt_rad=0.,
            probe_linvel_mps=0.,probe_angvel_rad_s=0.,
            probe_joint_rad=0.,academy_episode_probability=0.)
        task=env.params_array(teacher)
        from emu.contracts import P
        np.testing.assert_array_equal(np.asarray(task)[
            P.clean_refresher_prob_command:P.clean_refresher_prob_control+1],0.)
        with self.assertRaisesRegex(ValueError,"mature non-exam"):
            env.params_array(dict(teacher,specialist_mix=1.,
                focus_weight_resilience=1.,clean_refresher_prob_resilience=.05))
        trainer=make_trainer(env,seed=1701,lr=PPO_LR,rollout=ROLLOUT_STEPS,
            epochs=1,minibatches=1,
            entropy_cost=PPO_ENTROPY_COST,value_cost=PPO_VALUE_COST)
        init=trainer["make_initial_state"](teacher)
        # Exact H40 one-metre tile: 22cm upstream and centred in Y.
        self.assertFalse(np.any(np.asarray(init.env_state.clean_refresher_birth)))
        spawn_xy=np.asarray(jax.device_get(init.env_state.data.qpos[:,:2]))
        np.testing.assert_allclose(spawn_xy[:,0],.78,atol=1e-6)
        np.testing.assert_allclose(spawn_xy[:,1],.50,atol=1e-6)
        # The new success/reset curriculum must retain the EXACT first
        # signed physical seam at birth, even after a later foot transfer.
        np.testing.assert_allclose(
            np.asarray(jax.device_get(init.env_state.academy_birth_lip_m)),
            [0.,.0025,.02,-.05],atol=.0005)
        # The difficulty reference is captured at the SAME birth;
        # an eventual promotion must never relabel this older trial.
        birth_ref=np.asarray(jax.device_get(
            init.env_state.academy_birth_frontier_m))
        assert birth_ref.shape==(4,)
        assert np.all(birth_ref>0.)
        out=trainer["evaluate_matrix"](
            init.params,task,jnp.zeros((360,),dtype=jnp.float32),
            jnp.ones((360,),dtype=jnp.float32),
            jnp.array([[0.,0.,0.],[.15,0.,0.],[.25,0.,0.],
                       [.25,0.,0.]],dtype=jnp.float32),
            jnp.asarray([False,True,True,True]),
            jax.random.PRNGKey(1701),3,
            jnp.array([0,1,0,1],dtype=jnp.int32),
            snapshot_frame=2)
        # Snapshot is captured from the SAME three-frame physics rollout.
        # It may not contain an event missing from the full observation;
        # a world alive after frame 3 must have been alive after frame 2.
        for name in ("lead_foot_top","both_feet_top_five",
                     "traversed_5frame","survived"):
            early=np.asarray(jax.device_get(out["snapshot_"+name]))
            late=np.asarray(jax.device_get(out[name]))
            self.assertEqual(early.shape,(4,))
            if name=="survived":
                self.assertFalse(np.any(late & ~early))
            else:
                self.assertFalse(np.any(early & ~late))
        actual=np.asarray(jax.device_get(out["actual_lip_m"]))
        np.testing.assert_allclose(
            actual,[0.,.0025,.02,-.05],atol=.0005)
        self.assertEqual(out["lead_foot_top"].shape,(4,))
        self.assertEqual(out["completed_destination"].shape,(4,))
        self.assertEqual(out["traversed_5frame"].shape,(4,))
        self.assertEqual(out["goal_window_safe_except_slip"].shape,(4,))
        self.assertEqual(out["goal_line_after_both"].shape,(4,))
        self.assertEqual(out["goal_x_window_after_both"].shape,(4,))
        self.assertEqual(out["first_both_foot_frame"].shape,(4,))
        self.assertEqual(out["traversed_upright_5frame"].shape,(4,))
        self.assertEqual(out["traversed_in_lane_5frame"].shape,(4,))
        for field in ("initial_world_x_velocity_mps",
                      "final2s_horizontal_speed_mps",
                      "longest_stable_streak_frames",
                      "transition_initial_vx_mps",
                      "transition_stop_speed_mps",
                      "transition_final_vx_mps",
                      "positive_servo_shaft_work_j"):
            self.assertEqual(out[field].shape, (4,))
        # Integration smoke: exercise the *real* exported Coach-735 actor through
        # the actual JAX trace endpoint, rather than only synthetic NumPy
        # scoring. Three frames are API/physics evidence, NOT certification.
        from emu.policy_export import load_exported_actor_for_exam
        from pathlib import Path
        policy, norm, actor = load_exported_actor_for_exam(
            Path("showcase/gen2/champion.emupolicy"))
        self.assertEqual(actor["obs_dim"], 360)
        trace = trainer["evaluate_trace"](
            policy, task, jnp.asarray(norm["mean"]),
            jnp.asarray(norm["std"]), jax.random.PRNGKey(1711),
            3, 0., command_schedule=jnp.zeros((3, 3), dtype=jnp.float32))
        self.assertEqual(trace["done"].shape, (3, 4))
        self.assertEqual(trace["physical_position_xy_after_step"].shape, (3, 4, 2))
        self.assertTrue(np.isfinite(np.asarray(jax.device_get(
            trace["physical_position_xy_after_step"]))).all())


def physical_v1_fixture(seconds=1, worlds=2):
    n = 50 * seconds
    zeros = np.zeros((n, worlds))
    pos = np.zeros((n, worlds, 2))
    return dict(
        done=np.zeros((n, worlds), dtype=bool),
        fell=np.zeros((n, worlds), dtype=bool),
        position_xy=pos.copy(),
        physical_position_xy_after_step=pos.copy(),
        heading_rad=zeros.copy(),
        physical_heading_rad_after_step=zeros.copy(),
        command=np.zeros((n, worlds, 3)),
        terrain_gravity_z=np.ones((n, worlds)),
        terrain_bad_contact=zeros.copy(),
        floor_contact=np.ones((n, worlds, 2), dtype=bool),
        servo_shaft_drive_power_w=zeros.copy(),
    )


class _PhysicalV1Checks(unittest.TestCase):
    def verify_zero_command_real_standing(self):
        case = Scenario("still", 1, ((1, 0., 0., 0.),), "balance")
        rows = score_first_life(physical_v1_fixture(), case)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(x["bounded_standing_pass"] for x in rows))
        self.assertTrue(all(x["survived_full_horizon"] for x in rows))
        self.assertAlmostEqual(rows[0]["final_drift_m"], 0.)
        self.assertEqual(rows[0]["physical_touchdown_events"], 0)
        self.assertEqual(rows[0]["standing_failure_reasons"], "")
        self.assertTrue(all(r["zero_command_balance_pass"] for r in rows))

    def verify_slow_drift_passes_balance_but_not_station_keeping(self):
        # An already balancing robot with no world-XY position input
        # must not fail basic balance after a minute of slow creep.
        case = Scenario("still", 60, ((60, 0., 0., 0.),), "balance")
        x = physical_v1_fixture(seconds=60)
        dt = .02
        frames = np.arange(1, 3001)
        x["physical_position_xy_after_step"][:, 0, 0] = frames * dt * .04
        x["physical_heading_rad_after_step"][:, 0] = frames * dt * .02
        rows = score_first_life(x, case)
        drifted = rows[0]
        self.assertTrue(drifted["survived_full_horizon"])
        self.assertTrue(drifted["zero_command_balance_pass"])
        self.assertFalse(drifted["bounded_standing_pass"])
        self.assertAlmostEqual(drifted["mean_horizontal_speed_mps"], .04)
        self.assertAlmostEqual(drifted["final_drift_m"], 2.4)
        self.assertIn("position_drift", drifted["standing_failure_reasons"])
        self.assertIn("heading_drift", drifted["standing_failure_reasons"])
        self.assertEqual(drifted["balance_failure_reasons"], "")
        summary = summarize(rows, expected_worlds=2)
        self.assertEqual(summary[0]["zero_command_balance_passes"], 2)
        self.assertEqual(summary[0]["bounded_standing_passes"], 1)

    def verify_fast_motion_fails_balance(self):
        case = Scenario("still", 1, ((1, 0., 0., 0.),), "balance")
        x = physical_v1_fixture()
        x["physical_position_xy_after_step"][:, 0, 0] = (
            .25 * .02 * np.arange(1, 51))
        row = score_first_life(x, case)[0]
        self.assertTrue(row["survived_full_horizon"])
        self.assertFalse(row["zero_command_balance_pass"])
        self.assertIn("excessive_average_horizontal_motion",
                      row["balance_failure_reasons"])

    def verify_spin_fails_zero_yaw_balance(self):
        case = Scenario("still", 1, ((1, 0., 0., 0.),), "balance")
        x = physical_v1_fixture()
        x["physical_heading_rad_after_step"][:, 0] = (
            .50 * .02 * np.arange(1, 51))
        row = score_first_life(x, case)[0]
        self.assertTrue(row["survived_full_horizon"])
        self.assertFalse(row["zero_command_balance_pass"])
        self.assertIn("excessive_average_yaw_rotation",
                      row["balance_failure_reasons"])
        self.assertAlmostEqual(row["mean_abs_yaw_rate_rad_s"], .5)

    def verify_first_fall_excludes_subsequent_reset_lives(self):
        case = Scenario("still", 1, ((1, 0., 0., 0.),), "balance")
        x = physical_v1_fixture()
        x["done"][6, 1] = True
        x["fell"][6, 1] = True
        x["physical_position_xy_after_step"][7:, 1, 0] = 99.
        rows = score_first_life(x, case)
        self.assertEqual(rows[1]["first_life_frames"], 7)
        self.assertAlmostEqual(rows[1]["time_to_first_fall_s"], .14)
        self.assertEqual(rows[1]["terminal_reason"], "fall")
        self.assertIn("terminal", rows[1]["standing_failure_reasons"])
        self.assertFalse(rows[1]["survived_full_horizon"])
        self.assertFalse(rows[1]["bounded_standing_pass"])
        self.assertAlmostEqual(rows[1]["max_radius_m"], 0.)
        self.assertTrue(rows[0]["survived_full_horizon"])

    def verify_walk_away_is_not_standing(self):
        case = Scenario("still", 1, ((1, 0., 0., 0.),), "balance")
        x = physical_v1_fixture()
        x["physical_position_xy_after_step"][:, 0, 0] = (
            .01 * np.arange(1, 51))
        rows = score_first_life(x, case)
        self.assertTrue(rows[0]["survived_full_horizon"])
        self.assertFalse(rows[0]["bounded_standing_pass"])
        self.assertIn("position_drift", rows[0]["standing_failure_reasons"])
        self.assertAlmostEqual(rows[0]["max_radius_m"], .5)

    def verify_requested_trajectory_and_actor_are_distinct(self):
        case = Scenario("forward", 1, ((1, .25, 0., 0.),),
                        "locomotion")
        x = physical_v1_fixture()
        x["command"][:, :, 0] = .25
        x["physical_position_xy_after_step"][:, :, 0] = (
            .005 * np.arange(1, 51)[:, None])
        rows = score_first_life(x, case)
        self.assertAlmostEqual(rows[0]["vx_mae_mps"], 0., places=5)
        self.assertAlmostEqual(rows[0]["final_trajectory_error_m"],
                               0., places=5)
        self.assertTrue(rows[0]["locomotion_mission_pass"])
        self.assertEqual(rows[0]["locomotion_failure_reasons"], "")

    def verify_static_survival_cannot_pass_walking(self):
        case = Scenario("forward", 1, ((1, .25, 0., 0.),),
                        "locomotion")
        x = physical_v1_fixture()
        x["command"][:, :, 0] = .25
        rows = score_first_life(x, case)
        self.assertTrue(rows[0]["survived_full_horizon"])
        self.assertFalse(rows[0]["locomotion_mission_pass"])
        self.assertIn("vx_tracking", rows[0]["locomotion_failure_reasons"])

    def verify_early_fall_cannot_pass_walking(self):
        case = Scenario("forward", 1, ((1, .25, 0., 0.),),
                        "locomotion")
        x = physical_v1_fixture()
        x["command"][:, :, 0] = .25
        x["physical_position_xy_after_step"][:, :, 0] = (
            .005 * np.arange(1, 51)[:, None])
        x["done"][4, 0] = True
        x["fell"][4, 0] = True
        rows = score_first_life(x, case)
        self.assertFalse(rows[0]["locomotion_mission_pass"])
        self.assertIn("terminal", rows[0]["locomotion_failure_reasons"])
        self.assertTrue(rows[1]["locomotion_mission_pass"])
        self.assertEqual(rows[0]["first_life_frames"], 5)

    def verify_reject_wrong_operator_commands(self):
        case = Scenario("forward", 1, ((1, .25, 0., 0.),),
                        "locomotion")
        x = physical_v1_fixture()
        # A trace delivering no operator command cannot be credited as
        # forward walking merely because its pose happened to move.
        x["physical_position_xy_after_step"][:, :, 0] = (
            .005 * np.arange(1, 51)[:, None])
        with self.assertRaisesRegex(ValueError, "operator commands differ"):
            score_first_life(x, case)

    def verify_transition_requires_real_stop(self):
        case = Scenario("forward_stop_reverse_30s", 30,
                        ((10, .25, 0., 0.), (10, 0., 0., 0.),
                         (10, -.20, 0., 0.)), "transitions")
        x = physical_v1_fixture(seconds=30)
        x["command"][:, :, :] = case.command_schedule()[:, None, :]
        # A policy moving forward through the middle rest period.
        x["physical_position_xy_after_step"][:, :, 0] = (
            .005 * np.arange(1, 1501)[:, None])
        rows = score_first_life(x, case)
        self.assertGreater(rows[0]["stop_interval_mean_speed_mps"], .20)
        self.assertFalse(rows[0]["locomotion_mission_pass"])
        self.assertIn("failed_to_stop", rows[0]["locomotion_failure_reasons"])

    def verify_perfect_transition_passes(self):
        case = Scenario("forward_stop_reverse_30s", 30,
                        ((10, .25, 0., 0.), (10, 0., 0., 0.),
                         (10, -.20, 0., 0.)), "transitions")
        x = physical_v1_fixture(seconds=30)
        schedule = case.command_schedule()
        x["command"][:] = schedule[:, None, :]
        x["physical_position_xy_after_step"][:, :, 0] = (
            np.cumsum(schedule[:, 0])[:, None] * .02)
        rows = score_first_life(x, case)
        self.assertTrue(all(r["locomotion_mission_pass"] for r in rows))
        self.assertAlmostEqual(rows[0]["stop_interval_mean_speed_mps"], 0.)
        summary = summarize(rows, expected_worlds=2)
        self.assertEqual(summary[0]["locomotion_mission_passes"], 2)

    def verify_trace_archive_ends_at_first_terminal(self):
        case = Scenario("still", 1, ((1, 0., 0., 0.),), "balance")
        x = physical_v1_fixture()
        x["done"][5, 1] = True
        x["fell"][5, 1] = True
        x["physical_position_xy_after_step"][6:, 1, 0] = 999.
        n, w = x["done"].shape
        x["actor_action"] = np.zeros((n, w, 6))
        x["foot_xyz"] = np.zeros((n, w, 2, 3))
        x["servo_torque_nm"] = np.zeros((n, w, 6))
        x["servo_joint_rate_rad_s"] = np.zeros((n, w, 6))
        x["policy_phase_rad"] = np.zeros((n, w))
        x["policy_cmd_vx"] = np.zeros((n, w))
        x["policy_cmd_vy"] = np.zeros((n, w))
        x["issued_yaw_rate"] = np.zeros((n, w))
        rows = score_first_life(x, case)
        selected = capture_representative_traces(x, rows, case)
        self.assertEqual(len(selected), 2)
        failed = next(v for k, v in selected.items() if "-fail-" in k)
        with np.load(io.BytesIO(failed)) as trace:
            self.assertEqual(trace["done"].shape, (6,))
            self.assertTrue(bool(trace["done"][-1]))
            self.assertLess(np.max(trace["physical_position_xy_after_step"]),
                            999.)

    def verify_trace_archive_captures_extreme_drift(self):
        case = Scenario("still", 1, ((1, 0., 0., 0.),), "balance")
        x = physical_v1_fixture(worlds=3)
        n, w = x["done"].shape
        for field in ("policy_phase_rad", "policy_cmd_vx",
                      "policy_cmd_vy", "issued_yaw_rate"):
            x[field] = np.zeros((n, w))
        x["actor_action"] = np.zeros((n, w, 6))
        x["foot_xyz"] = np.zeros((n, w, 2, 3))
        x["servo_torque_nm"] = np.zeros((n, w, 6))
        x["servo_joint_rate_rad_s"] = np.zeros((n, w, 6))
        for world, distance in enumerate((.5, .3, .9)):
            x["physical_position_xy_after_step"][:, world, 0] = (
                distance * (np.arange(n) + 1) / n)
        rows = score_first_life(x, case)
        files = capture_representative_traces(x, rows, case)
        self.assertEqual(len(files), 3)
        self.assertTrue(any("fail-world0" in name for name in files))
        self.assertTrue(any("best_error-world1" in name for name in files))
        self.assertTrue(any("worst_error-world2" in name for name in files))
        self.assertAlmostEqual(rows[0]["time_to_radius_breach_s"], .42)
        self.assertIsNone(rows[0]["time_to_heading_breach_s"])

    def verify_partial_scenario_cannot_become_complete_summary(self):
        case = Scenario("still", 1, ((1, 0., 0., 0.),), "balance")
        rows = score_first_life(physical_v1_fixture(), case)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize(rows[:-1], expected_worlds=2)

    def verify_zip_does_not_overwrite_prior_exam(self):
        case = Scenario("still", 1, ((1, 0., 0., 0.),), "balance")
        rows = score_first_life(physical_v1_fixture(), case)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results.zip"
            save_evidence(path, {"schema": "test"}, rows,
                          summarize(rows, expected_worlds=2))
            self.assertTrue(path.is_file())
            with self.assertRaises(FileExistsError):
                save_evidence(path, {"schema": "test"}, rows,
                              summarize(rows, expected_worlds=2))



class _PhysicalSpecialtyChecks(unittest.TestCase):
    def fixture(self, worlds=46):
        cases = pulse_allocate(worlds)
        def vals(field):
            return np.asarray([getattr(t.case, field) for t in cases])
        n = len(cases)
        actual_vx = np.zeros(n)
        for t in cases:
            if t.case.specialty == "transition":
                actual_vx[t.world] = np.sign(t.case.vx)*.19
        evidence = dict(
            actual_lip_m=vals("step_m"),
            actual_grade_deg=vals("grade_deg"),
            survived=np.ones(n, bool),
            fall_frame=np.full(n, -1),
            first_life_frames=np.full(n, 600),
            both_feet_top_five=np.ones(n, bool),
            traversed_upright_5frame=np.ones(n, bool),
            traversed_5frame=np.ones(n, bool),
            best_forward_progress_m=np.ones(n),
            speed_mae_mps=np.full(n, .02),
            lateral_mae_mps=np.full(n, .02),
            yaw_mae_rad_s=np.full(n, .02),
            mean_support=np.ones(n),
            mean_horizontal_speed_mps=np.full(n, .03),
            mean_abs_yaw_rate_rad_s=np.full(n, .02),
            bad_contact_fraction=np.zeros(n),
            minimum_gravity_z=np.ones(n),
            mean_stance_slip_proxy=np.zeros(n),
            positive_servo_shaft_work_j=np.ones(n),
            final2s_horizontal_speed_mps=np.full(n, .03),
            final2s_abs_yaw_rate_rad_s=np.full(n, .02),
            longest_stable_streak_frames=np.full(n, 100),
            initial_world_x_velocity_mps=vals("birth_kick_mps"),
            transition_initial_vx_mps=actual_vx,
            transition_stop_speed_mps=np.full(n, .02),
            transition_final_vx_mps=-actual_vx*.8,
        )
        return cases, evidence

    def verify_specialist_allocation(self):
        full = pulse_allocate(2048)
        self.assertEqual(len(full), 2048)
        self.assertEqual(len({x.world for x in full}), 2048)
        counts = {name: sum(t.case.specialty == name for t in full)
                  for name in ("command", "control", "transition",
                               "slope", "step", "resilience")}
        self.assertEqual(counts, dict(command=384, control=256,
                                      transition=256, slope=384,
                                      step=512, resilience=256))
        self.assertEqual(len(pulse_allocate(46)), 46)
        with self.assertRaisesRegex(ValueError, "worlds must"):
            pulse_allocate(32)

    def verify_signed_terrain_crossing_not_survival(self):
        cases, evidence = self.fixture()
        step = next(t for t in cases if t.case.kind == "step_up")
        evidence["both_feet_top_five"][step.world] = False
        rows = pulse_score(cases, evidence, 600)
        self.assertTrue(rows[step.world]["survived"])
        self.assertFalse(rows[step.world]["physical_mission_pass"])
        self.assertIn("both_feet_not_supported", rows[step.world]["failure_reasons"])
        self.assertTrue(next(r for r in rows if r["kind"] == "step_down")
                        ["physical_mission_pass"])
        headline, curves, auc = pulse_summary(rows)
        self.assertEqual(len(headline), 6)
        self.assertEqual(sum(x["attempted"] for x in headline), 46)
        self.assertTrue(any(x["tested_range_auc"] is not None for x in auc))
        evidence["actual_lip_m"][step.world] = .08
        with self.assertRaisesRegex(ValueError, "physical step fixture mismatch"):
            pulse_score(cases, evidence, 600)

    def verify_recovery_needs_settling(self):
        cases, evidence = self.fixture()
        kick = next(t for t in cases if t.case.kind == "kick_forward")
        evidence["final2s_horizontal_speed_mps"][kick.world] = .24
        evidence["longest_stable_streak_frames"][kick.world] = 0
        forward = next(t for t in cases if t.case.kind == "forward_stop_reverse")
        evidence["transition_stop_speed_mps"][forward.world] = .22
        rows = pulse_score(cases, evidence, 600)
        self.assertFalse(rows[kick.world]["physical_mission_pass"])
        self.assertIn("not_settled_linear", rows[kick.world]["failure_reasons"])
        self.assertFalse(rows[forward.world]["physical_mission_pass"])
        self.assertIn("never_stopped", rows[forward.world]["failure_reasons"])
        other = next(t for t in cases if t.case.kind == "kick_backward")
        self.assertTrue(rows[other.world]["physical_mission_pass"])
        evidence["initial_world_x_velocity_mps"][kick.world] = 0.
        with self.assertRaisesRegex(ValueError, "physical kick was not delivered"):
            pulse_score(cases, evidence, 600)

    def verify_exam_archive_nonoverwrite(self):
        cases, evidence = self.fixture()
        rows = pulse_score(cases, evidence, 600)
        heads, curves, auc = pulse_summary(rows)
        fixture_manifest = dict(schema="fixture", actor_step=100000000,
                                seed=1701, worlds=len(rows),
                                horizon_frames=600, mjx_compute_wall_s=1.0)
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "pulse.zip"
            pulse_write_zip(dest, fixture_manifest, rows,
                            heads, curves, auc)
            self.assertTrue(dest.is_file())
            with zipfile.ZipFile(dest) as archive:
                self.assertEqual(set(archive.namelist()),
                                 {"manifest.json", "summary.json",
                                  "summary.md", "worlds.csv",
                                  "curves.csv", "pulse.csv"})
            with self.assertRaises(FileExistsError):
                pulse_write_zip(dest, fixture_manifest, rows,
                                heads, curves, auc)


    def verify_refresher_review(self):
        from hashlib import sha256
        from scripts.mission_refresher_review import review, source_hashes
        from scripts.examine_h40_specialties import SCHEMA
        cases, evidence = self.fixture(2048)
        sources = source_hashes()
        model, sensor = "1"*64, "2"*64
        seeds = [6901, 6902]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def stage(step, actor, regress):
                source = dict(step=step, run_name="student", seed=736,
                              git_commit="a"*40, robot_model_sha256=model,
                              actor_sha256=actor)
                artifact = ("3" if not regress else "4")*64
                physical = {k:v.copy() for k,v in evidence.items()}
                if regress:
                    for t in cases:
                        if t.case.kind == "kick_forward" and t.case.level == 1:
                            physical["final2s_horizontal_speed_mps"][t.world] = .24
                rows = pulse_score(cases, physical, 600)
                heads, curves, auc = pulse_summary(rows)
                entries = []
                for seed in seeds:
                    path = root / f"{step}-{seed}.zip"
                    manifest = dict(schema=SCHEMA, source_sha256=sources,
                        actor_source=source, actor_sha256=actor,
                        artifact_sha256=artifact, actor_step=step,
                        robot_model_sha256=model, sensor_sha256=sensor,
                        physical_profile="h40-spring-only", seed=seed,
                        worlds=2048, assigned_worlds=2048, horizon_frames=600,
                        backend="gpu", training_updates=0, first_life_only=True,
                        runtime={"fixture":True}, mjx_compute_wall_s=1.,
                        trials_per_case={f"{c['specialty']}/{c['kind']}/{c['level']}":
                                         c["attempted"] for c in curves})
                    pulse_write_zip(path,manifest,rows,heads,curves,auc)
                    entries.append(dict(seed=seed,path=str(path),
                        sha256=sha256(path.read_bytes()).hexdigest()))
                return dict(actor_source=source,artifact_sha256=artifact,
                            exams=entries)
            registration = dict(schema="emu_mission_refresher_review_v1",
                seeds=seeds, source_sha256=sources, model_sha256=model,
                sensor_sha256=sensor, base_weights=[.2,.2,.2,.2,.1,.1],
                reference=stage(90_000_000,"5"*64,False),
                current=stage(100_000_000,"6"*64,True))
            result = review(registration)
            self.assertFalse(result["applied"])
            self.assertEqual(set(result["plan"]["confirmed"]), {"resilience"})
            self.assertGreater(result["plan"]["extra_clean"]["resilience"],0.)
            self.assertEqual(result["current_counts"]["resilience"]
                             ["kick_forward/1"][6901],(0,32))
            self.assertEqual(result["current_counts"]["slope"]
                             ["downhill/1"][6901],(48,48))
            from scripts.mission_refresher_review import approve_schedule
            from emu.developmental_school import replay_refresher_schedule
            registration["training_config_sha256"] = "7"*64
            registration["current"]["checkpoint_sha256"] = "8"*64
            receipt = approve_schedule(registration,until_step=110_000_000,
                                       academy_probability=.6)
            data = json.dumps(receipt,sort_keys=True).encode()
            lineage = dict(run_name="student",training_seed=736,
                source_commit="a"*40,training_config_sha256="7"*64,
                activation_checkpoint_sha256="8"*64)
            replay = dict(enabled=True,receipt_bytes=data,
                receipt_sha256=sha256(data).hexdigest(),lineage=lineage,
                base_weights=registration["base_weights"],
                academy_probability=.6)
            weights, academy, clean = replay_refresher_schedule(
                step=100_000_000,**replay)
            self.assertGreater(weights[1],.20)
            self.assertGreater(clean[1],0.)
            self.assertEqual(weights[3],.20)
            self.assertEqual(academy,.6)
            self.assertEqual(replay_refresher_schedule(
                step=110_000_000,**replay)[2],(0.,)*6)
            registration["current"]["exams"][0]["sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError,"archive digest mismatch"):
                review(registration)


if __name__=="__main__":
    unittest.main()
