"""v5045 GPU trainer gate: one eight-prism MJX model, per-world
streaming state, real 4x4 ToF and a genuine PPO gradient update.

Does NOT claim learned locomotion; CPU smoke is not 2048 GPU acceptance.
"""
from __future__ import annotations
import argparse
import json
import os
import time
import sys
from pathlib import Path

# Executing "python scripts/smoke_gpu_carpet.py" puts scripts/ first on
# sys.path, NOT necessarily the repository root.  A shared venv may contain
# an editable install of another EMU checkout, causing a deceptively mixed
# script/environment pair.  Always use the source next to THIS script.
_SOURCE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SOURCE_ROOT))


def physics_report_fields() -> dict:
    """Report the only active collision topology."""
    return dict(
        physics="eight-dynamic-convex-triangular-prisms",
        active_collision_geoms=8,
        terrain_carpet_prisms=True,
    )


def _gpu_tree_bytes(name, tree):
    """Logical JAX array inventory; never copies data from the accelerator.

    This is NOT an allocator/peak report: XLA may reuse buffers or
    compile constants into executables. It distinguishes retained
    JAX GPU arrays from host metadata so they aren't double-counted.
    """
    import jax
    import numpy as np
    items=[]
    for path,leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        if not isinstance(leaf,jax.Array):
            continue
        size=int(np.prod(leaf.shape))*int(np.dtype(leaf.dtype).itemsize)
        items.append(dict(path=jax.tree_util.keystr(path),
                          shape=list(leaf.shape),dtype=str(leaf.dtype),
                          logical_bytes=size))
    items.sort(key=lambda item:item['logical_bytes'],reverse=True)
    return dict(group=name,arrays=len(items),
                logical_bytes=sum(item['logical_bytes'] for item in items),
                top_arrays=items[:16])


def _memory_counters(device):
    """Allocator snapshot, not bytes allocated per physics frame."""
    return {str(k):int(v) for k,v in (device.memory_stats() or {}).items()
            if isinstance(v,(int,float))}



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds",type=int,default=4)
    p.add_argument("--seed",type=int,default=735,
                   help="fixed seed for matched GPU solver/physics A/B")
    p.add_argument("--device",choices=("cpu","cuda","gpu"),default="cpu")
    p.add_argument("--frames",type=int,default=2)
    p.add_argument("--ppo",action="store_true")
    p.add_argument("--prisms",action="store_true",
                   help="required compatibility flag: current EMU always uses real prisms")
    p.add_argument("--stair-survival-curriculum",action="store_true",
                   help="compile survival-aware full first-life Academy, its safe-cross evidence and protected ordinary births")
    p.add_argument("--full-update",action="store_true")
    p.add_argument("--live-uphill-smoke",action="store_true",
                   help="active fixed-height uphill reference/practice prism acceptance")
    from emu.live_skill_uphill import UPHILL_PROFILES, DISCOVERY_PROFILES, uphill_share_cap
    p.add_argument("--uphill-profile",choices=UPHILL_PROFILES,default="ladder")
    p.add_argument("--novice-fall-relief",action="store_true")
    p.add_argument("--school-tall-smoke",action="store_true")
    p.add_argument("--cold-retention-smoke",action="store_true",help="Use ordinary school speed grid and partially earned families")
    p.add_argument("--retention-smoke",action="store_true",help="Exercise real protected PPO gradient and faster registered practice")
    p.add_argument("--movement-lab-smoke",action="store_true",help="Bounded varied clearance, raised std and replay gradient acceptance")
    p.add_argument("--recovery-reference-share",type=float,default=.15)
    p.add_argument("--recovery-practice-share",type=float,default=.15)
    p.add_argument("--live-recovery-smoke",action="store_true",
                   help="actual mature fixed reference and targeted practice births and PPO")
    p.add_argument("--abc-refresher-smoke",action="store_true",
                   help="matched real 2048-world clean refresher birth acceptance")
    p.add_argument("--benchmark-updates",type=int,default=1,
                   help="1..16 full PPO updates; report synchronized steady FPS "
                        "after the first compilation; no checkpoint")
    p.add_argument("--profile-rollout",action="store_true",
                   help="independently time the exact 32-frame training rollout "
                        "without PPO gradients; requires >=3 full updates")
    p.add_argument("--torso-contacts",action="store_true",
                   help="A/B control: restore physical torso-vs-prism contacts "
                        "and disable the geometric non-foot strike sentinel")
    p.add_argument("--reset-forward-capacity",type=int,default=128,metavar="N",
                   help="fixed-size exact MJX forward batch for episode resets; "
                        "0 uses the original all-world reference for matched A/B")
    p.add_argument("--solver-iterations",type=int,default=None,metavar="N",
                   help="benchmark-only: override MuJoCo Newton solver iteration cap; "
                        "normal training recipe stays unchanged")
    p.add_argument("--solver-ls-iterations",type=int,default=None,metavar="N",
                   help="benchmark-only: override MuJoCo solver linesearch iteration cap")
    p.add_argument("--gpu-audit-dir",default=None,metavar="DIR",
                   help="opt-in: capture XProf GPU kernel trace, JAX live "
                        "allocations, XLA buffer analysis and full rollout "
                        "array shapes in DIR; requires --profile-rollout")
    a=p.parse_args()
    if a.cold_retention_smoke and not a.retention_smoke:p.error("Cold retention mask smoke needs retention smoke")
    if a.retention_smoke and not a.movement_lab_smoke:p.error("Retention needs movement lab smoke")
    if a.movement_lab_smoke and (a.uphill_profile!="scaffold-transfer" or not a.live_uphill_smoke or not a.full_update):
        p.error("Movement lab smoke requires full transfer classroom acceptance")
    if not a.prisms:
        p.error("The active EMU simulator is prism-only; pass --prisms")
    if a.worlds<4 or not 1<=a.frames<=20:p.error("Need >=4 worlds, 1..20 frames")
    if not 0 <= a.seed < 2**31:p.error("--seed must be 0..2147483647")
    if a.reset_forward_capacity<0:p.error("--reset-forward-capacity must be >=0")
    if (a.solver_iterations is not None and
            not 1<=a.solver_iterations<=100):
        p.error("--solver-iterations must be 1..100")
    if (a.solver_ls_iterations is not None and
            not 1<=a.solver_ls_iterations<=100):
        p.error("--solver-ls-iterations must be 1..100")
    if a.full_update and (a.worlds not in (1024,2048,4096) or not a.ppo or a.device=="cpu"):
        p.error("--full-update requires --worlds 1024, 2048 or 4096, --device cuda --ppo")
    if (not 1<=a.benchmark_updates<=16 or
            (a.benchmark_updates>1 and not a.full_update)):
        p.error("--benchmark-updates must be 1..16 and >1 requires --full-update")
    if a.abc_refresher_smoke and (not a.full_update or a.worlds!=2048 or not a.stair_survival_curriculum):
        p.error("ABC smoke requires 2048-world full-update survival school")
    if a.live_recovery_smoke and (not a.full_update or a.worlds!=4096 or
            not a.stair_survival_curriculum or a.abc_refresher_smoke or a.benchmark_updates<5):
        p.error("Live recovery smoke needs 4096-world full-update survival school and >=5 updates")
    if a.live_uphill_smoke and (not a.full_update or a.worlds!=4096 or
            not a.stair_survival_curriculum or a.abc_refresher_smoke or
            a.benchmark_updates<12):
        p.error("Live uphill smoke needs 4096-world full-update survival school and >=12 updates")
    if a.profile_rollout and (not a.full_update or a.benchmark_updates<3):
        p.error("--profile-rollout requires --ppo --full-update and --benchmark-updates >=3")
    if a.gpu_audit_dir and not a.profile_rollout:
        p.error("--gpu-audit-dir requires --profile-rollout and full 2048/1024-world PPO")
    import faulthandler
    if a.novice_fall_relief and (not a.live_uphill_smoke or a.uphill_profile!="engagement"):
        p.error("Novice relief smoke requires engagement uphill smoke")
    from emu.live_skill_reference import valid_recovery_shares
    if not valid_recovery_shares(a.recovery_reference_share,a.recovery_practice_share):
        p.error("Invalid recovery classroom budget")
    if a.live_recovery_smoke and not (a.recovery_reference_share>0 and a.recovery_practice_share>0):
        p.error("Recovery smoke needs both fixed cohorts")
    live_smoke=a.live_recovery_smoke or a.live_uphill_smoke
    if live_smoke:
        print("STUDIO PREFLIGHT initializing CUDA and physical geometry (15-minute watchdog)",flush=True)
        faulthandler.dump_traceback_later(900,exit=True)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false")
    from emu.ppo import configure_jax
    configure_jax("cuda" if a.device=="gpu" else a.device)
    import jax
    import jax.numpy as jnp
    import numpy as np
    from emu.contracts import ROBOT_XML,OBS_SCHEMA_TERRAIN
    from emu.environment import EmuMJXEnv
    from emu.terrain_carpet_mjx import TILE_COUNT, TILE_M, validate_prism_only_geoms
    import emu.environment as environment_module
    imported_path = Path(environment_module.__file__).resolve()
    intended_path = (_SOURCE_ROOT / "emu" / "environment.py").resolve()
    if imported_path != intended_path:
        raise RuntimeError(
            "EMU source mismatch: launcher is in " + str(_SOURCE_ROOT) +
            " but emu.environment was imported from " + str(imported_path) +
            "; aborting to protect benchmark validity")
    print(f"EMU SOURCE: {imported_path}", flush=True)

    if a.device in ("cuda","gpu") and jax.default_backend()!="gpu":
        raise RuntimeError("Expected a CUDA-capable GPU")
    # Keep the production robot.xml untouched.  MuJoCo compiles options
    # into MJX at construction, so a benchmark-only temporary XML is the
    # smallest honest A/B control (and cannot mutate saved training runs).
    robot_xml_path=str(ROBOT_XML)
    solver_xml_tmp=None
    if a.solver_iterations is not None or a.solver_ls_iterations is not None:
        import tempfile
        from xml.etree import ElementTree as ET
        solver_xml_tmp=tempfile.TemporaryDirectory(prefix="emu_solver_ab_")
        source=ET.parse(ROBOT_XML)
        option=source.getroot().find("option")
        if option is None:
            raise RuntimeError("Robot XML is missing the MuJoCo option element")
        if a.solver_iterations is not None:
            option.set("iterations",str(a.solver_iterations))
        if a.solver_ls_iterations is not None:
            option.set("ls_iterations",str(a.solver_ls_iterations))
        probe_xml=Path(solver_xml_tmp.name)/"robot.xml"
        source.write(probe_xml,encoding="utf-8",xml_declaration=True)
        robot_xml_path=str(probe_xml)
        print(f"SOLVER A/B: iterations={option.get('iterations','default')} "
              f"ls_iterations={option.get('ls_iterations','default')} "
              "(benchmark only; original XML unchanged)",flush=True)
    school_kwargs=(dict(
        stair_survival_curriculum=True,ordinary_step_cap_m=.04,
        science_step_goal_weight=.12,science_step_velocity_relief=.55,
        science_step_approach_m=.22,science_bilateral_support_bonus=6.,
        science_followthrough_bonus=7.,retention_share=.30,
        academy_course_episode_frames=1200)
        if a.stair_survival_curriculum else {})
    if a.live_recovery_smoke:
        school_kwargs.update(skill_reference_recovery_share=a.recovery_reference_share,
                             skill_practice_recovery_share=a.recovery_practice_share)
    if a.live_uphill_smoke:
        share=uphill_share_cap(a.uphill_profile)
        school_kwargs.update(live_skill_observer=True,skill_uphill_reference_share=share,
                             skill_uphill_practice_share=share,skill_adaptive_uphill=a.uphill_profile not in DISCOVERY_PROFILES,
                             skill_uphill_profile=a.uphill_profile,
                             skill_novice_fall_relief=a.novice_fall_relief)
    env=EmuMJXEnv(
        robot_xml_path,num_envs=a.worlds,seed=a.seed,max_episode_steps=700,
        terrain_step_max_m=(.055 if a.stair_survival_curriculum else .08),
        observation_schema=OBS_SCHEMA_TERRAIN,
        unified_capability_focus=True,terrain_lesson="coherent-careful",
        academy_stream=True,
        academy_height_cap_m=(.055 if a.stair_survival_curriculum else .15),
        terrain_carpet=True,terrain_carpet_prisms=True,
        attitude_profile='v5015',pitch_command_max_deg=8.0,
        reset_forward_capacity=a.reset_forward_capacity,
        feet_only_contacts=not a.torso_contacts,**school_kwargs)
    params=dict(specialist_mix=1.,terrain_exposure=1.,slope_exposure=1.,
                slope_max_deg=8.,terrain_height_m=.02,
                academy_height_up_m=.02,academy_height_down_m=.03,
                focus_weight_step=1.,academy_episode_probability=1.,
                athletic_rehearsal_frac=0.)
    if a.live_recovery_smoke:
        params.update({f"skill_practice_weight_{i}":1./6 for i in range(6)})
    if a.live_uphill_smoke and a.uphill_profile not in DISCOVERY_PROFILES:
        params.update({f"skill_uphill_weight_{i}":1./6 for i in range(6)})
        params.update({f"skill_uphill_stage_{i}":float((2,4,5)[i%3] if a.uphill_profile=="engagement" else 2) for i in range(6)})
        params.update({f"skill_uphill_bonus_{i}":4. for i in range(6)})
    if a.movement_lab_smoke:env.movement_lab_lift=True
    if a.school_tall_smoke:
        if not a.movement_lab_smoke:raise ValueError("Tall school smoke needs combined acceptance")
        from emu.school import practice_for,TARGET
        env.skill_uphill_practice_heights=practice_for(TARGET)
    if a.retention_smoke and not a.cold_retention_smoke:
        from emu.skill_retention import HEIGHTS,SPEEDS
        env.skill_uphill_practice_heights=tuple(h/1000 for h in HEIGHTS)
        env.skill_uphill_practice_speeds=SPEEDS
    packet=env.params_array(params)
    state,obs=env.reset(params)
    if a.abc_refresher_smoke:
        from emu.capability_focus import RESILIENCE
        ordinary=dict(params,focus_weight_step=.50,focus_weight_command=.45,
                      focus_weight_resilience=.05,academy_episode_probability=1.,
                      cross_stair_blend=1.)
        old,old_obs=env.reset(ordinary)
        abc_ppo_params=dict(ordinary,clean_refresher_prob_resilience=1.)
        clean,clean_obs=env.reset(abc_ppo_params)
        mask=np.asarray(clean.clean_refresher_birth)
        if not mask.any() or not np.array_equal(mask,np.asarray(clean.focus_id)==RESILIENCE):
            raise RuntimeError("GPU clean refresher birth assignment mismatch")
        np.testing.assert_array_equal(old.focus_id,clean.focus_id)
        assert not np.asarray(old.clean_refresher_birth).any()
        for field in ("carpet_up","carpet_down","carpet_slope",
                      "carpet_xprofile","carpet_yprofile"):
            x,y=np.asarray(getattr(old,field)),np.asarray(getattr(clean,field))
            assert np.all(y[mask]==0.),field
            np.testing.assert_array_equal(x[~mask],y[~mask])
        np.testing.assert_array_equal(np.asarray(old_obs)[~mask],
                                      np.asarray(clean_obs)[~mask])
        assert clean_obs.shape==(a.worlds,360)
        assert np.isfinite(np.asarray(clean_obs)).all()
        assert not np.asarray(clean.cross_stair_birth)[mask].any()
        np.testing.assert_array_equal(old.academy_active,clean.academy_active)
        assert np.asarray(clean.academy_active).any()
        assert not np.any(mask & np.asarray(clean.academy_active))
        print("ABC GPU clean births PASS:",int(mask.sum()),"of",a.worlds,flush=True)
        del old,old_obs,clean,clean_obs

    if a.live_recovery_smoke:
        from emu.live_skill_reference import REFERENCE_KICKS_MPS
        from emu.environment import T
        ordinary=dict(params,focus_weight_step=.50,focus_weight_resilience=.50)
        old,old_obs=env.reset(ordinary)
        old_ids=np.asarray(old.skill_reference_id)
        old_obs_host=np.asarray(old_obs)
        del old,old_obs
        live_ppo_params=dict(ordinary,**{f"skill_practice_weight_{i}":
                                      (7./12 if i==0 else 1./12) for i in range(6)})
        new,new_obs=env.reset(live_ppo_params)
        ids=np.asarray(new.skill_reference_id)
        fixed=(ids>=0)&(ids<6); practice=ids>=6; active=ids>=0
        assert fixed.any() and practice.any() and set(ids[fixed])==set(range(6))
        np.testing.assert_array_equal(old_ids[fixed],ids[fixed])
        np.testing.assert_array_equal((old_ids>=0)&(old_ids<6),fixed)
        np.testing.assert_array_equal(old_ids>=6,practice)
        np.testing.assert_array_equal(old_obs_host[~practice],np.asarray(new_obs)[~practice])
        for name in ("carpet_up","carpet_down","carpet_slope","carpet_xprofile","carpet_yprofile"):
            assert np.all(np.asarray(getattr(new,name))[active]==0.),name
        assert not np.asarray(new.academy_active)[active].any()
        assert not np.asarray(new.cross_stair_birth)[active].any()
        assert np.all(np.asarray(new.step_i)[active]==0)
        np.testing.assert_allclose(np.asarray(new.data.qvel)[active,0]-.16,
            np.asarray(REFERENCE_KICKS_MPS)[ids[active]%6],atol=1e-5)
        np.testing.assert_allclose(np.asarray(new.data.qvel)[active,1:6],0.,atol=1e-5)
        np.testing.assert_allclose(np.asarray(new.task)[active,T.sensor_scale],1.,atol=1e-6)
        print("LIVE RECOVERY GPU birth isolation PASS:",int(fixed.sum()),int(practice.sum()),flush=True)
        del new,new_obs,old_obs_host

    if a.live_uphill_smoke:
        from emu.live_skill_uphill import uphill_heights,practice_heights,assigned_height,UP_DISCOVERY_SPEEDS,UP_LIFT_TARGETS_M,UP_APPROACH_M,UP_VX
        UP_HEIGHTS_M=uphill_heights(a.uphill_profile)
        from emu.environment import T
        ids=np.asarray(state.skill_uphill_id); active=ids>=0
        assert set(ids)==set(range(-1,12))
        assert np.all(np.asarray(state.academy_active)[active])
        assert np.all(np.asarray(state.step_i)[active]==0)
        np.testing.assert_allclose(np.asarray(state.academy_birth_lip_m)[active],
            assigned_height(np,ids[active],UP_HEIGHTS_M,env.skill_uphill_practice_heights),atol=5e-5)
        if a.uphill_profile=="scaffold-transfer":
            from emu.scaffold_transfer import audit_reset_geometry
            seen=audit_reset_geometry(ids,state.skill_transfer_birth_variant,state.data.qpos)
            print("TRANSFER reset pose and fixed reference isolation PASS:",seen,flush=True)
        else:
            np.testing.assert_allclose(np.asarray(state.data.qpos)[active,:2],
                np.broadcast_to([TILE_M-UP_APPROACH_M,.5*TILE_M],(int(active.sum()),2)),atol=1e-6)
        speeds=np.asarray(state.task)[:,T.vx]
        if a.uphill_profile in DISCOVERY_PROFILES:
            np.testing.assert_allclose(speeds[(ids>=0)&(ids<6)],UP_VX,atol=1e-6)
            for case in range(6,12):
                for vx in getattr(env,"skill_uphill_practice_speeds",UP_DISCOVERY_SPEEDS):
                    assert np.any((ids==case)&np.isclose(speeds,vx,atol=1e-6)),(case,vx)
            assert not np.asarray(state.skill_uphill_birth_bonus).any()
            lifts=np.asarray(state.task)[:,T.step_height]
            np.testing.assert_allclose(lifts[(ids>=0)&(ids<6)],.012,atol=1e-6)
            varied_lift=a.uphill_profile=="lift-discovery" or a.movement_lab_smoke
            for target in (UP_LIFT_TARGETS_M if varied_lift else (.012,)):
                assert np.any((ids>=6)&np.isclose(lifts,target,atol=1e-6))
            if not varied_lift:
                np.testing.assert_allclose(lifts[ids>=6],.012,atol=1e-6)
        else:
            np.testing.assert_allclose(speeds[active],UP_VX,atol=1e-6)
        for field in ("carpet_up","carpet_down","carpet_slope","carpet_yprofile"):
            assert np.all(np.asarray(getattr(state,field))[active]==0.),field
        if a.uphill_profile not in DISCOVERY_PROFILES:
            # Reallocate practice and fade credit, without changing fixed births.
            fixed=(ids>=0)&(ids<6); practice=ids>=6
            changed=dict(params,**{f"skill_uphill_weight_{i}":(7./12 if i==4 else 1./12) for i in range(6)},
                         **{f"skill_uphill_bonus_{i}":1. for i in range(6)})
            changed_state,changed_obs=env.reset(changed)
            changed_ids=np.asarray(changed_state.skill_uphill_id)
            np.testing.assert_array_equal(fixed,(changed_ids>=0)&(changed_ids<6))
            np.testing.assert_array_equal(ids[fixed],changed_ids[fixed])
            np.testing.assert_array_equal(practice,changed_ids>=6)
            np.testing.assert_array_equal(np.asarray(obs)[~practice],np.asarray(changed_obs)[~practice])
            assert np.all(np.asarray(state.skill_uphill_birth_bonus)[practice]==4.)
            assert np.all(np.asarray(changed_state.skill_uphill_birth_bonus)[practice]==1.)
            assert not np.asarray(changed_state.skill_uphill_birth_bonus)[~practice].any()
            if a.uphill_profile=="engagement":
                birth_stages=np.asarray(state.skill_uphill_birth_stage)
                assert not birth_stages[~practice].any()
                np.testing.assert_array_equal(birth_stages[practice],
                    np.asarray([2,4,5,2,4,5])[ids[practice]%6])
                print("ENGAGEMENT GPU birth stage isolation PASS",flush=True)
            del changed_state,changed_obs
        print("LIVE UPHILL GPU exact signed prism births PASS:",
            int(((ids>=0)&(ids<6)).sum()),int((ids>=6).sum()),flush=True)

    if obs.shape!=(a.worlds,360):
        raise RuntimeError(f"Invalid 360-input contract: {obs.shape}")
    ncon=int(state.data._impl.contact.geom1.shape[1])
    nefc=int(state.data._impl.efc_J.shape[1])
    print(f"CONTACT SOLVER: feet_only={env.feet_only_contacts} "
          f"padded_contact_slots_per_world={ncon} "
          f"constraint_rows_per_world={nefc}",flush=True)
    if len(env.carpet_geom_ids)!=TILE_COUNT or env.mj_model.nhfield!=TILE_COUNT:
        raise RuntimeError("Expected exactly four inactive source hfields")
    validate_prism_only_geoms(__import__('mujoco'),env.mj_model)
    if np.any(env.mj_model.geom_contype[np.asarray(
            env.carpet_geom_ids,dtype=np.int32)]!=0):
        raise RuntimeError("Source heightfield skirts must not collide")
    if len(env.carpet_prism_geom_ids)!=8:
        raise RuntimeError("Expected exactly eight physical prism geoms")
    if np.any(env.mj_model.geom_contype[list(env.carpet_prism_geom_ids)]!=4):
        raise RuntimeError("Prism bit-4 contacts are not enabled")
    if env.mj_model.geom_contype[env.ids["floor_geom"]] != 0:
        raise RuntimeError("Static XML floor must not enter prism contact pairs")
    if np.any((env.mj_model.geom_conaffinity[
            np.asarray(env.ids["foot_geoms"],dtype=np.int32)] & 4)==0):
        raise RuntimeError("Robot feet must collide with carpet bit-4 surfaces")
    if state.carpet_seen_cells.shape!=(a.worlds,64,2):
        raise RuntimeError("Per-world visited-tile anti-rocking memory missing")
    if state.carpet_seen_write.shape!=(a.worlds,):
        raise RuntimeError("Per-world visit write pointer missing")
    heights=np.asarray(jax.device_get(state.carpet_hfields))
    if heights.shape!=(a.worlds,TILE_COUNT*4) or not np.isfinite(heights).all():
        raise RuntimeError("Per-world source hfield geometry must be finite [E,4*TILE_COUNT]")
    if np.max(np.abs(heights-np.mean(heights,axis=1,keepdims=True)))<1e-4:
        raise RuntimeError("Terrain must contain genuine changing triangles")
    if not np.all(np.isfinite(np.asarray(jax.device_get(obs)))):
        raise RuntimeError("Nonfinite initial sensor observations")
    from emu.terrain_carpet_mjx import sample_surface
    roots=state.data.qpos[:,:3][:,None,:]
    source=sample_surface(jnp,state.data,env.carpet_mocap_ids,
                          state.carpet_hfields,roots)[:,0]
    actual=env._carpet_real_top_height(
        state.data,roots,state.carpet_hfields)[:,0]
    gap=np.asarray(jax.device_get(jnp.abs(actual-source)))
    if not np.all(np.isfinite(gap)) or np.max(gap)>.00005:
        raise RuntimeError(f"Collision surface diverges from analytic teacher by {gap}")
    print("surface PASS: two triangles agree with convex prism tops "
          f"within {float(np.max(gap))*1000:.3f}mm",flush=True)
    tile_positions=np.asarray(jax.device_get(state.data.mocap_pos[
        :,list(env.carpet_mocap_ids),:]))
    if tile_positions.shape!=(a.worlds,TILE_COUNT,3):
        raise RuntimeError("Missing independently positioned tiles")
    physical_ids=env.carpet_prism_mocap_ids
    solid_pos=np.asarray(jax.device_get(state.data.mocap_pos[
        :,list(physical_ids),:]))
    if solid_pos.shape!=(a.worlds,8,3) or not np.isfinite(solid_pos).all():
        raise RuntimeError("Invalid per-world physical collision tile poses")
    print("reset PASS: 8 convex prisms, distinct per-world 360-input JAX physics",
          flush=True)
    # One robot crossing into a 75cm tile midpoint must recycle only
    # abandoned slots. If a rear foot still occupies an abandoned tile,
    # the whole window must remain unchanged.
    old=state.carpet_center
    desired=old+jnp.asarray([1,0],dtype=jnp.int32)[None,:]
    root_xy=(desired.astype(jnp.float32)+.75)*TILE_M
    fake_q=state.data.qpos.at[:,0:2].set(root_xy)
    foot_xpos=state.data.xpos.at[:,env.foot_bodies,0:2].set(
        jnp.broadcast_to(root_xy[:,None,:],(a.worlds,2,2)))
    safe_data=state.data.replace(qpos=fake_q,xpos=foot_xpos)
    relocated,new_h,new_c=env._carpet_recycle(state,safe_data)
    if not np.array_equal(np.asarray(jax.device_get(new_c)),
                          np.asarray(jax.device_get(desired))):
        raise RuntimeError("Safe midpoint passage did not advance the tile ring")
    before=np.asarray(jax.device_get(
        safe_data.mocap_pos[:,list(env.carpet_mocap_ids),:]))
    after=np.asarray(jax.device_get(
        relocated.mocap_pos[:,list(env.carpet_mocap_ids),:]))
    if not np.any(np.abs(after-before)>.3):
        raise RuntimeError("Abandoned physical tile colliders did not recycle")
    solid_after=np.asarray(jax.device_get(
        relocated.mocap_pos[:,list(physical_ids),:]))
    if not np.any(np.abs(solid_after-solid_pos)>.3):
        raise RuntimeError("Abandoned real prism collision tiles did not recycle")
    trailing=((old-jnp.asarray([1,0],dtype=jnp.int32)[None,:]
               ).astype(jnp.float32)+.5)*TILE_M
    blocked_data=safe_data.replace(xpos=state.data.xpos.at[
        :,env.foot_bodies,0:2].set(
        jnp.broadcast_to(trailing[:,None,:],(a.worlds,2,2))))
    blocked,blocked_h,blocked_c=env._carpet_recycle(state,blocked_data)
    if not np.array_equal(np.asarray(jax.device_get(blocked_c)),
                          np.asarray(jax.device_get(old))):
        raise RuntimeError("Recycler moved a tile while a trailing foot stood on it")
    if not np.array_equal(np.asarray(jax.device_get(blocked_h)),heights):
        raise RuntimeError("Blocked recycling changed live collision triangles")
    old_solids=np.asarray(jax.device_get(
        blocked.mocap_pos[:,list(physical_ids),:]))
    if not np.array_equal(old_solids,solid_pos):
        raise RuntimeError("Blocked recycling moved a physical collision tile under a trailing foot")
    # A spherical foot may still touch an outgoing solid even when its
    # CENTRE has entered the new tile cell. The old integer-cell test
    # incorrectly recycled such a tile, potentially teleporting support.
    seam_x=desired[:,0].astype(jnp.float32)*TILE_M+.020
    edge_feet=jnp.broadcast_to(root_xy[:,None,:],(a.worlds,2,2))
    edge_feet=edge_feet.at[:,0,0].set(seam_x)
    edge_data=safe_data.replace(xpos=safe_data.xpos.at[
        :,env.foot_bodies,0:2].set(edge_feet))
    edge_shifted,edge_h,edge_c=env._carpet_recycle(state,edge_data)
    if not np.array_equal(np.asarray(jax.device_get(edge_c)),
                          np.asarray(jax.device_get(old))):
        raise RuntimeError("Recycler moved a physical prism sidewall under a foot sphere")
    if not np.array_equal(np.asarray(jax.device_get(edge_h)),heights):
        raise RuntimeError("Recycler altered physical triangle heights before a foot cleared a sidewall")
    print("recycler PASS: safe tile advance, trailing-foot hold, "
          "real sphere/solid-footprint clearance",flush=True)
    for i in range(a.frames):
        out=env.step(state,jnp.zeros((a.worlds,6),dtype=jnp.float32),packet)
        state=out.state
        if not np.isfinite(np.asarray(jax.device_get(out.obs))).all():
            raise RuntimeError("Non-finite observations after physics step")
    print(f"physics PASS: {a.frames} frames in {a.worlds} worlds",flush=True)
    if a.stair_survival_curriculum:
        for band in ('near','easy'):
            for outcome in ('attempts','survived','crossed','safe_crossed'):
                key=f'safe_ascent_{band}_{outcome}_up'
                if key not in out.metrics:
                    raise RuntimeError(f'Missing actual school evidence {key}')
                measured=np.asarray(jax.device_get(out.metrics[key]))
                if measured.shape!=(a.worlds,) or not np.isfinite(measured).all():
                    raise RuntimeError(f'Invalid school evidence {key}')
        if env.ordinary_step_cap_m!=.04:
            raise RuntimeError('Survival school escaped nominal 40mm ordinary cap')
        print("SURVIVAL SCHOOL physical metrics and nominal cap PASS",flush=True)
    if a.ppo:
        # Geometry probe worlds are not PPO worlds. Drop their large data
        # trees before compiling the 4096-world learner to avoid a false
        # VRAM failure caused by smoke-only simultaneous allocations.
        lab_kwargs={}
        if a.movement_lab_smoke:
            # Smoke-only real reset observations and synthetic bounded targets.
            # No checkpoint, no research demonstrations are manufactured.
            lab_kwargs=dict(exploration_floor=.10 if a.retention_smoke else .22,lab_replay=(np.asarray(obs[:256]),np.full((256,6),.15,np.float32),np.full(256,.30,np.float32)))
            if a.retention_smoke:
                from emu.skill_retention import FAMILIES,ANCHOR_ROWS
                ao=np.asarray(obs[:len(FAMILIES)*ANCHOR_ROWS]).reshape(len(FAMILIES),ANCHOR_ROWS,360)
                lab_kwargs["retention_anchor"]=(ao,np.full((len(FAMILIES),ANCHOR_ROWS,6),.3,np.float32),.30,2.)
                if a.cold_retention_smoke:lab_kwargs["retention_anchor"]+= (np.array([1,0,1,0,1,0],np.float32),)
        del state,obs,out,safe_data,relocated,blocked,blocked_data,edge_data,edge_shifted
        import gc
        gc.collect()
        from emu.ppo import make_trainer
        from emu.training_config import ppo_minibatches_for_envs
        trainer=make_trainer(env,seed=a.seed,lr=2e-4,
             rollout=32 if a.full_update else 2,
             epochs=4 if a.full_update else 1,
             minibatches=ppo_minibatches_for_envs(a.worlds) if a.full_update else 1,**lab_kwargs)
        # In ABC acceptance the genuine PPO update must include active
        # clean, shared-stair and Academy cohorts, not merely compile an
        # inactive branch after an isolated reset probe.
        active_params=(abc_ppo_params if a.abc_refresher_smoke else
                       live_ppo_params if a.live_recovery_smoke else params)
        if a.uphill_profile in ("scaffold-control","scaffold-train","scaffold-adaptive","scaffold-transfer"):
            from emu.robot_weight import check_audit
            bw=check_audit(env.scaffold_weight_audit)
            assert 1.94<=.50*bw<=3.22 and .776<=.20*bw<=1.29
            if a.uphill_profile in ("scaffold-adaptive","scaffold-transfer"):
                from emu.adaptive_scaffold import AdaptiveScaffold, KEY
                adaptive_smoke_teacher=AdaptiveScaffold()
                active_params=dict(active_params,**{KEY:adaptive_smoke_teacher.packet()})
                smoke_doses=set()
                smoke_variants=set()
            else:
                active_params=dict(active_params,skill_scaffold_gain=float(a.uphill_profile=="scaffold-train"))
        packet=env.params_array(active_params)
        initial=trainer["make_initial_state"](active_params)
        reference_verdicts=[0,0]
        live_observer=None
        if a.live_recovery_smoke or a.live_uphill_smoke:
            import tempfile
            from emu.capability_field import CapabilityField, RECOVERY_BINS, EDGE_DIRS
            from emu.live_skill_observer import LiveSkillObserver
            from emu.live_skill_teacher import RecoveryTeacher
            from emu.live_skill_uphill_teacher import UphillTeacher
            from emu.contracts import CONTROL_DT
            live_temp=tempfile.TemporaryDirectory(prefix="emu-live-smoke-")
            live_field=CapabilityField()
            live_observer=LiveSkillObserver(live_temp.name,start_step=0,worlds=a.worlds,
                field_shape=live_field.shape,field_bounds=live_field.bounds,
                recovery_bins=RECOVERY_BINS,edge_directions=EDGE_DIRS,
                source_commit="bounded_gpu_acceptance",uphill_profile=a.uphill_profile,
                practice_override=env.skill_uphill_practice_heights if a.school_tall_smoke or a.retention_smoke else None,
                speed_override=getattr(env,"skill_uphill_practice_speeds",None))
            if a.uphill_profile in ("scaffold-control","scaffold-train","scaffold-adaptive","scaffold-transfer"):
                live_observer.header["scaffold_weight_audit"]=env.scaffold_weight_audit
            if a.movement_lab_smoke:
                live_observer.header["movement_lab"]={"vary_lift":True,"smoke_only":True}
                live_observer.header["uphill_practice_lift_commands_m"]=[.012,.036,.060]
            live_teachers=[]
            if a.live_recovery_smoke: live_teachers.append(RecoveryTeacher())
            if a.live_uphill_smoke and a.uphill_profile not in DISCOVERY_PROFILES: live_teachers.append(UphillTeacher(a.uphill_profile))
        def check_observer(metrics,step):
            if live_observer is None:
                return
            host=jax.device_get(metrics)
            counts=live_observer.observe(host,step=step)
            live_field.update_from_rollout(host,step=step,control_dt=CONTROL_DT,
                event_sink=live_observer.field_events)
            for teacher in live_teachers:
                teacher.observe(counts if isinstance(teacher,RecoveryTeacher) else
                    live_observer.last_uphill_counts,a.worlds*32)
            live_observer.flush()
        uphill_verdicts=np.zeros((2,6),dtype=np.int64)
        uphill_survivors=np.zeros((2,6),dtype=np.int64)
        relief_falls=0
        ordinary_falls=0
        def check_uphill_metrics(metrics):
            nonlocal relief_falls,ordinary_falls
            if not a.live_uphill_smoke:
                return
            keys=("skill_uphill_id","skill_first_birth_lip_m","episode_done","episode_length",
                  "episode_fell","reward_uphill_prerequisite","skill_uphill_birth_stage",
                  "skill_uphill_birth_bonus","skill_stair_first_support",
                  "skill_stair_each_foot_five","skill_stair_traversed")
            if a.novice_fall_relief:
                keys+=("skill_fall_relief","skill_full_fall_payment","reward_weighted_fall_penalty","skill_physics_diverged")
            m={k:np.asarray(v) for k,v in jax.device_get({k:metrics[k] for k in keys}).items()}
            ids=m["skill_uphill_id"]; active=ids>=0
            if a.novice_fall_relief:
                fell=m["episode_fell"]>.5
                eligible=(ids>=6)&(m["skill_uphill_birth_stage"]>0)&(m["skill_uphill_birth_bonus"]>0)&~(m["skill_physics_diverged"]>.5)
                scale=np.where(eligible,1.-.9*m["skill_uphill_birth_bonus"]/4.,1.)
                full=np.where(fell,-(65.+.1*np.maximum(0.,700.-m["episode_length"])),0.)
                np.testing.assert_allclose(m["skill_full_fall_payment"],full,atol=2e-5)
                np.testing.assert_allclose(m["reward_weighted_fall_penalty"],full*scale,atol=2e-5)
                np.testing.assert_allclose(m["skill_fall_relief"],full*scale-full,atol=2e-5)
                assert np.all(m["episode_done"][fell]>.5)
                relief_falls+=int((fell & eligible).sum())
                ordinary_falls+=int((fell & ~eligible).sum())
            assert ids.shape==(32,a.worlds) and active.any()
            np.testing.assert_allclose(m["skill_first_birth_lip_m"][active],
                assigned_height(np,ids[active].astype(int),UP_HEIGHTS_M,env.skill_uphill_practice_heights),atol=5e-5)
            if a.uphill_profile in DISCOVERY_PROFILES:
                extra={k:np.asarray(v) for k,v in jax.device_get({k:metrics[k] for k in (
                    "skill_style_removed","reward_weighted_clearance","reward_weighted_smoothness")}).items()}
                removed=extra["skill_style_removed"]
                assert np.all(removed>=0.) and not removed[ids<6].any()
                if a.uphill_profile=="style-discovery":
                    assert np.any(removed[ids>=6]>0.)
                    assert not extra["reward_weighted_clearance"][ids>=6].any()
                    assert not extra["reward_weighted_smoothness"][ids>=6].any()
                else: assert not removed.any()
            if a.uphill_profile in ("scaffold-control","scaffold-train","scaffold-adaptive","scaffold-transfer"):
                aid={k:np.asarray(v) for k,v in jax.device_get({k:metrics[k] for k in (
                    "skill_scaffold_gain","skill_scaffold_x_bw","skill_scaffold_z_bw","skill_scaffold_wrench_error_bw")}).items()}
                x,z,g=aid["skill_scaffold_x_bw"],aid["skill_scaffold_z_bw"],aid["skill_scaffold_gain"]
                if a.uphill_profile in ("scaffold-adaptive","scaffold-transfer"):
                    from emu.adaptive_scaffold import decode
                    code=np.asarray(jax.device_get(metrics["skill_scaffold_birth_code"]))
                    u,f=decode(np,code)
                    np.testing.assert_array_equal(g,np.maximum(u,f))
                    assert np.all(code[ids<6]==-1)
                    assert np.all(code[ids>=6]>=0)
                    from emu.scaffold_school import bridge_envelope,episode_gain
                    pre_x=np.asarray(jax.device_get(metrics["skill_scaffold_pre_x"]))
                    expected=np.where(ids>=6,bridge_envelope(np,pre_x)*episode_gain(np,m["episode_length"]-1),0.)
                    np.testing.assert_allclose(z,.50*u*expected,atol=1e-6,rtol=0)
                    assert np.all(x<=.20*f*expected+1e-6)
                    birth=(ids[1:]>=6)&(m["episode_length"][1:]==1)
                    generation=active_params[KEY][0][2]
                    assert np.all(code[1:][birth]//25==generation)
                    if generation==1: assert np.all(code[1:][birth]%25==0)
                    else: assert np.all(np.isin(code[ids>=6]%25,[0,19,23,24]))
                    smoke_doses.update(np.unique(code[ids>=6]%25).tolist())
                    if a.uphill_profile=='scaffold-transfer':
                        from emu.scaffold_transfer import audit_variant
                        names=('skill_transfer_birth_variant','skill_transfer_pre_y','skill_transfer_pre_qw','skill_transfer_pre_qz','skill_scaffold_pre_x')
                        tm={k:np.asarray(jax.device_get(metrics[k])) for k in names}
                        variants=audit_variant(tm,ids,m['episode_done']>.5,m['episode_length']-1,None)
                        smoke_variants.update(np.unique(variants[ids>=6]).tolist())
                else:
                    assert np.all(g==active_params["skill_scaffold_gain"])
                    u=f=g
                assert np.all(x>=0.) and np.all(x<=.20*f+1e-6)
                assert np.all(z>=0.) and np.all(z<=.50*u+1e-6)
                assert not x[ids<6].any() and not z[ids<6].any()
                assert not x[m["episode_length"]>200].any() and not z[m["episode_length"]>200].any()
                assert np.max(aid["skill_scaffold_wrench_error_bw"])<=1e-5
                if a.uphill_profile in ("scaffold-adaptive","scaffold-transfer"):
                    if active_params[KEY][0][2]==0: assert np.any(z>0.)
                elif active_params["skill_scaffold_gain"]>0.:assert np.any(z>0.)
                else:assert not x.any() and not z.any()
            credit=m["reward_uphill_prerequisite"]
            assert np.all((credit==0.)|(credit==m["skill_uphill_birth_bonus"]))
            assert not m["skill_uphill_birth_bonus"][ids<6].any()
            assert not credit[ids<6].any() and not credit[m["episode_fell"]>.5].any()
            done=active & (m["episode_done"]>.5)
            survived=done & (m["episode_fell"]<.5)
            assert np.all(m["episode_length"][done]<=350)
            assert np.all(m["episode_length"][survived]==350)
            assert np.all(m["skill_stair_traversed"][done]<=m["skill_stair_each_foot_five"][done])
            assert np.all(m["skill_stair_each_foot_five"][done]<=m["skill_stair_first_support"][done])
            for i,mask in enumerate(((ids>=0)&(ids<6),ids>=6)):
                for case in range(6):
                    selected=mask & (ids%6==case)
                    uphill_verdicts[i,case]+=int((done & selected).sum())
                    uphill_survivors[i,case]+=int((survived & selected).sum())
        def check_live_metrics(metrics):
            if not a.live_recovery_smoke:
                return
            keys=("skill_reference_id","episode_done","episode_fell","episode_length",
                  "skill_birth_vx_error","skill_birth_vy_error","skill_reference_settled")
            m={k:np.asarray(v) for k,v in jax.device_get({k:metrics[k] for k in keys}).items()}
            ids=m["skill_reference_id"]; active=ids>=0
            assert active.any() and ids.shape==(32,a.worlds)
            np.testing.assert_allclose(m["skill_birth_vx_error"][active],
                np.asarray(REFERENCE_KICKS_MPS)[ids[active].astype(int)%6],atol=1e-5)
            np.testing.assert_allclose(m["skill_birth_vy_error"][active],0.,atol=1e-5)
            done=active & (m["episode_done"]>.5)
            survived=done & (m["episode_fell"]<.5)
            assert np.all(m["episode_length"][done]<=150)
            assert np.all(m["episode_length"][survived]==150)
            reference_verdicts[0]+=int((done & (ids<6)).sum())
            reference_verdicts[1]+=int((done & (ids>=6)).sum())
        initial_leaves=jax.tree_util.tree_leaves(jax.device_get(initial.params))
        initial_actor=jax.tree_util.tree_leaves(jax.device_get(initial.params["pi"]))
        if live_smoke:
            print("STUDIO PREFLIGHT starting update 1 (compile + execution)",flush=True)
            faulthandler.dump_traceback_later(900,exit=True)
        start_update=time.perf_counter()
        updated,rollout_metrics,diag,raw_obs,previous_policy=trainer["train_update"](
             initial,packet,jnp.zeros((360,),dtype=jnp.float32),
             jnp.ones((360,),dtype=jnp.float32),jnp.asarray(.25,jnp.float32))
        # Device transfer synchronizes the asynchronous XLA update. Include
        # compilation in this first-update time; it is NOT steady-state FPS.
        updated_leaves=jax.tree_util.tree_leaves(jax.device_get(updated.params))
        updated_actor=jax.tree_util.tree_leaves(jax.device_get(updated.params["pi"]))
        first_update_seconds=time.perf_counter()-start_update
        if len(initial_leaves)!=len(updated_leaves):
            raise RuntimeError("PPO parameter tree structure changed unexpectedly")
        if not all(np.isfinite(leaf).all() for leaf in updated_leaves):
            raise RuntimeError("Non-finite PPO actor parameters")
        max_param_delta=max(float(np.max(np.abs(after-before))) for before,after
                            in zip(initial_leaves,updated_leaves))
        if not np.isfinite(max_param_delta) or max_param_delta<=1e-10:
            raise RuntimeError("PPO update did not change any network parameters")
        max_actor_delta=max(float(np.max(np.abs(after-before))) for before,after
                            in zip(initial_actor,updated_actor))
        if not np.isfinite(max_actor_delta) or max_actor_delta<=1e-10:
            raise RuntimeError("PPO update changed the critic but not the actor")
        if a.abc_refresher_smoke:
            clean=np.asarray(jax.device_get(rollout_metrics["clean_refresher_birth"]))>.5
            stairs=np.asarray(jax.device_get(rollout_metrics["cross_stair_birth"]))>.5
            academy=np.asarray(jax.device_get(rollout_metrics["academy_active"]))>.5
            assert clean.shape==stairs.shape==academy.shape==(32,a.worlds)
            assert clean.any() and stairs.any() and academy.any()
            assert not np.any(clean & (stairs | academy))
            for role in ("command","resilience","slope","step","transition","control"):
                for kind in ("episodes","survived"):
                    key=f"clean_refresher_{role}_{kind}"
                    values=np.asarray(jax.device_get(rollout_metrics[key]))
                    assert values.shape==clean.shape and np.isfinite(values).all()
                    if role!="resilience":
                        assert not values.any()
            print("ABC GPU active PPO cohort PASS: clean/mixed/Academy fractions",
                  float(clean.mean()),float(stairs.mean()),float(academy.mean()),flush=True)
        # The smoke does not need the pre-update full MJX state or
        # the 131072 x 360 raw observation matrix after the update.
        # Retaining them into the next update increases live VRAM.
        if a.movement_lab_smoke:
            replay_loss=float(np.asarray(diag["lab_replay_loss"]))
            assert np.isfinite(replay_loss) and replay_loss>0.
            assert float(np.asarray(diag["exploration_std_mean"]))>=(.09999 if a.retention_smoke else .21999)
            if a.retention_smoke:
                assert np.isfinite(float(np.asarray(diag["retention_loss"]))) and float(np.asarray(diag["retention_loss"]))>0.
                assert np.isfinite(float(np.asarray(diag["retention_worst_mse"])))
                if a.cold_retention_smoke:
                    for family in ("command","recovery","downhill"):assert float(np.asarray(diag["retention_mse_"+family]))==0.
                print("RETENTION protected PPO acceptance PASS",float(np.asarray(diag["retention_loss"])),flush=True)
            print("MOVEMENT LAB replay gradient and raised exploration PASS",replay_loss,flush=True)
        last=updated
        del initial,updated,raw_obs,previous_policy,diag
        if live_smoke:
            print("STUDIO PREFLIGHT update 1: transferring diagnostics",flush=True)
            rollout_metrics=jax.device_get(rollout_metrics)
        check_live_metrics(rollout_metrics)
        check_uphill_metrics(rollout_metrics)
        check_observer(rollout_metrics,a.worlds*32)
        del rollout_metrics
        gc.collect()
        if live_smoke:
            faulthandler.cancel_dump_traceback_later()
            print('STUDIO PREFLIGHT allocator after update 1:',_memory_counters(jax.devices('gpu')[0]),flush=True)
        rollout_frames=32 if a.full_update else 2
        first_update_world_steps=a.worlds*rollout_frames
        print("real batched PPO training update PASS; "
              f"max_parameter_delta={max_param_delta:.8g}; "
              f"max_actor_delta={max_actor_delta:.8g}; "
              f"first_update_including_compile={first_update_seconds:.2f}s; "
              f"world_steps={first_update_world_steps:,}",flush=True)
        # The first update compiles XLA and CANNOT measure sustained
        # performance. Subsequent calls use the SAME 2048x32 rollout and
        # real four-epoch PPO, synchronized before reading each elapsed time.
        # This mode never writes a checkpoint or launches an overnight run.
        if a.live_recovery_smoke or a.live_uphill_smoke:
            print(f'STUDIO PREFLIGHT 1/{a.benchmark_updates}',flush=True)
        steady_update_times=[]
        physics_summary={}
        if a.benchmark_updates>1:
            final_steady_metrics=None
            for i in range(1,a.benchmark_updates):
                if a.uphill_profile in ("scaffold-control","scaffold-train","scaffold-adaptive","scaffold-transfer") and i==6:
                    if a.uphill_profile in ("scaffold-adaptive","scaffold-transfer"):
                        # Change only next births. Existing lives retain their dose.
                        active_params=dict(active_params,**{KEY:[[0,0,1] for _ in range(6)]})
                    else:
                        active_params=dict(active_params,skill_scaffold_gain=0.)
                    packet=env.params_array(active_params)
                if a.live_uphill_smoke and a.uphill_profile not in DISCOVERY_PROFILES and i==6:
                    # A real teacher change during active lives: existing birth
                    # credit is retained, subsequent births receive faded credit.
                    # Preserve the actual mixed role/recovery packet when both
                    # fixed lesson families share this compiled learner.
                    packet=env.params_array(dict(active_params,**{k:v for k,v in changed.items()
                        if k.startswith('skill_uphill_')}))
                if live_smoke:
                    print(f"STUDIO PREFLIGHT starting update {i+1}/{a.benchmark_updates}",flush=True)
                    faulthandler.dump_traceback_later(300,exit=True)
                start_steady=time.perf_counter()
                nxt,steady_metrics,steady_diag,raw_obs,previous_policy=trainer["train_update"](
                    last,packet,jnp.zeros((360,),dtype=jnp.float32),
                    jnp.ones((360,),dtype=jnp.float32),
                    jnp.asarray(.25,jnp.float32))
                jax.block_until_ready((nxt.obs,nxt.params["pi"][-1]["w"]))
                steady_update_times.append(time.perf_counter()-start_steady)
                last=nxt
                del nxt,steady_diag,raw_obs,previous_policy
                if live_smoke:
                    print(f"STUDIO PREFLIGHT update {i+1}: GPU execution finished; transferring diagnostics",flush=True)
                    steady_metrics=jax.device_get(steady_metrics)
                    print(f"STUDIO PREFLIGHT update {i+1}: checking observer and teacher",flush=True)
                check_live_metrics(steady_metrics)
                check_uphill_metrics(steady_metrics)
                check_observer(steady_metrics,(i+1)*a.worlds*32)
                if i==a.benchmark_updates-1:
                    final_steady_metrics=steady_metrics
                del steady_metrics
                gc.collect()
                if live_smoke:
                    print(f'STUDIO PREFLIGHT allocator after update {i+1}:',_memory_counters(jax.devices('gpu')[0]),flush=True)
                    faulthandler.cancel_dump_traceback_later()
                    print(f'STUDIO PREFLIGHT {i+1}/{a.benchmark_updates}',flush=True)
            if live_observer is not None:
                print("STUDIO PREFLIGHT final evidence and teacher restoration checks",flush=True)
                faulthandler.dump_traceback_later(300,exit=True)
                live_observer.flush(force=True,reason="acceptance_end")
                step=a.benchmark_updates*a.worlds*32
                for teacher in live_teachers:
                    restored=type(teacher).from_state_dict(teacher.state_dict(step),step)
                    assert restored.state_dict(step)==teacher.state_dict(step)
                if a.uphill_profile in ("scaffold-adaptive","scaffold-transfer"):
                    assert smoke_doses=={0,19,23,24},smoke_doses
                    if a.uphill_profile=="scaffold-transfer":
                        assert 0 in smoke_variants and len(smoke_variants)>1,smoke_variants
                        print("TRANSFER actual nominal and varied birth geometry PASS",sorted(smoke_variants),flush=True)
                    assert adaptive_smoke_teacher.from_state_dict(adaptive_smoke_teacher.state_dict(step),step).state_dict(step)==adaptive_smoke_teacher.state_dict(step)
                    print("ADAPTIVE SCAFFOLD birth-locked dose and zero-birth switch PASS",flush=True)
                print("LIVE GPU actual-rollout observer, capability field and teacher state PASS",flush=True)
                live_temp.cleanup()
            if a.live_recovery_smoke:
                assert all(reference_verdicts),reference_verdicts
                print("LIVE RECOVERY GPU terminal verdicts PASS:",reference_verdicts,flush=True)
            if a.live_uphill_smoke:
                assert np.all(uphill_verdicts>0),uphill_verdicts
                if a.novice_fall_relief:
                    assert relief_falls>0 and ordinary_falls>0,(relief_falls,ordinary_falls)
                    print("NOVICE FALL GPU isolation PASS:",relief_falls,ordinary_falls,flush=True)
                print("LIVE UPHILL GPU completed trials per cohort/case:",uphill_verdicts.tolist(),flush=True)
                print("LIVE UPHILL GPU survived full horizons:",uphill_survivors.tolist(),flush=True)
                # Random initial actor need not master or survive a climb.
                # Survival counts are learning evidence, not software acceptance.
            # Keep output meaningful if a later PPO update blows up.
            if not bool(np.asarray(jax.device_get(
                    jnp.all(jnp.isfinite(last.params["pi"][-1]["w"]))))):
                raise RuntimeError("Nonfinite actor parameters during sustained PPO benchmark")
            steady_seconds=sum(steady_update_times)
            steady_fps=(a.benchmark_updates-1)*first_update_world_steps/steady_seconds
            print(f"steady state PPO PASS: {a.benchmark_updates-1} "
                  f"post-compile full updates; "
                  f"mean={steady_seconds/(a.benchmark_updates-1):.3f}s/update; "
                  f"throughput={steady_fps:,.0f} world-steps/s "
                  "(synchronized; no checkpoint)",flush=True)
            # This mask is already retained for curriculum scoring;
            # analyse it AFTER timing so host transfer cannot skew FPS.
            # Sampled physical diagnostics from the LAST 32-frame PPO
            # rollout. These are initial-policy smoke distributions, not a
            # frozen competent gait exam. Transfer AFTER timing only.
            physics_keys=(
                "episode_fell", "episode_done", "support", "bad_contact",
                "exam_stance_slip_proxy", "virtual_nonfoot_strike",
                "fall_virtual_contact", "vx", "cmd_vx", "servo_shaft_abs_power_w",
                "servo_over_rated_frac", "servo_peak_torque_limit_frac",
                "academy_cross_new", "terrain_cross_new")
            sampled={k:final_steady_metrics[k] for k in physics_keys
                     if k in final_steady_metrics}
            sample_host=jax.device_get(sampled)
            max_limit_frac=float(np.max(np.asarray(
                sample_host["servo_peak_torque_limit_frac"])))
            over_rated=float(np.max(np.asarray(
                sample_host["servo_over_rated_frac"])))
            if (not np.isfinite(max_limit_frac) or
                    max_limit_frac>1.00001 or over_rated>0.0):
                raise RuntimeError(
                    "RATED C018 MOTOR LIMIT VIOLATION in real MJX PPO rollout: "
                    f"max_rated_fraction={max_limit_frac}, "
                    f"over_rated_fraction={over_rated}")
            print("rated-torque MJX PASS: all six delivered motor forces "
                  "within 0.980665 Nm throughout 32-frame PPO rollout",
                  flush=True)
            physics_summary={f"mean_{k}":float(np.mean(np.asarray(v)))
                             for k,v in sample_host.items()}
            print("PHYSICAL SNAPSHOT (last PPO rollout, untrained policy): "
                  +json.dumps(physics_summary,sort_keys=True),flush=True)
            deaths=np.sum(np.asarray(jax.device_get(
                final_steady_metrics["episode_done"]))>.5,axis=1)
            cap=env.reset_forward_capacity
            print("RESET BATCH STATS: "
                  f"mean={np.mean(deaths):.2f}/frame "
                  f"p95={np.percentile(deaths,95):.0f} "
                  f"max={np.max(deaths):.0f} "
                  f"capacity={cap} "
                  f"fallback_frames={np.sum(deaths>cap) if cap else 32}/32",
                  flush=True)
        if a.gpu_audit_dir:
            out_dir=Path(a.gpu_audit_dir).expanduser().resolve()
            out_dir.mkdir(parents=True,exist_ok=True)
            dev=jax.devices("gpu")[0]
            audit={
                "explanation":"Array totals describe logical trees, NOT "
                              "simultaneously live VRAM or per-step transfers.",
                "jax_version":jax.__version__,
                "backend":jax.default_backend(),
                "worlds":a.worlds,"rollout_frames":32,
                "reset_forward_capacity":env.reset_forward_capacity,
                "feet_only_contacts":env.feet_only_contacts,
                "contact_slots_per_world":ncon,
                "constraint_rows_per_world":nefc,
                "tiles":TILE_COUNT,"active_prisms":len(env.carpet_prism_geom_ids),
                "environment":_gpu_tree_bytes("mjx_model",env.mjx_model),
                "mjx_data":_gpu_tree_bytes("mjx_data",last.env_state.data),
                # Static contact slots (NOT active contacts) are central to
                # the 18-vs-8-prism hypothesis. Ask the actual installed
                # MJX model, never derive capacity from geom counts.
                "mjx_contact":_gpu_tree_bytes(
                    "mjx_contact",last.env_state.data._impl.contact),
                "contact_capacity_per_world":int(
                    last.env_state.data._impl.contact.geom1.shape[1]),
                "physical_mujoco_model_counts":{
                    key:int(getattr(env.mj_model,key))
                    for key in ("nq","nv","nbody","ngeom","nu","nmocap")
                    if hasattr(env.mj_model,key)},
                "env_state_excluding_mjx_data":_gpu_tree_bytes(
                    "env_state_excluding_mjx_data",
                    last.env_state._replace(data=None)),
                "network_weights":_gpu_tree_bytes("network_weights",last.params),
                "adam_and_optax_state":_gpu_tree_bytes("adam_and_optax_state",last.opt_state),
                "live_allocator_after_full_ppo":_memory_counters(dev),
            }
            # Pprof shows resident arrays/executables when the fully
            # synchronized update has completed. It is not a peak view.
            jax.profiler.save_device_memory_profile(
                str(out_dir/"device_after_full_ppo.pprof"))
            print("GPU AUDIT: tracing ONE extra steady full PPO update "
                  "(profiler overhead excluded from throughput figures)...",
                  flush=True)
            with jax.profiler.trace(str(out_dir/"xprof")):
                traced,_,_,_,_=trainer["train_update"](
                    last,packet,jnp.zeros((360,),dtype=jnp.float32),
                    jnp.ones((360,),dtype=jnp.float32),
                    jnp.asarray(.25,jnp.float32))
                jax.block_until_ready(traced)
            last=traced
            audit["live_allocator_after_trace"]=_memory_counters(dev)
        if a.profile_rollout:
            # Separate JIT: same 32-frame rollout with actor inference,
            # real prism MJX physics, sensors, reward and next-state value
            # bootstrap, but NO GAE/optimizer epochs. Materializing all
            # output leaves is deliberate: timing only nxt.obs could
            # otherwise dead-code-eliminate reward/sensor diagnostics.
            # The JIT boundary prevents an exact additive split:
            # report this as independent evidence, not "physics = X%".
            rollout_state=last
            rollout_times=[]
            for i in range(3):
                t_rollout=time.perf_counter()
                rollout_state,traj,next_values=trainer["benchmark_rollout"](
                    rollout_state,packet,jnp.zeros((360,),dtype=jnp.float32),
                    jnp.ones((360,),dtype=jnp.float32))
                jax.block_until_ready((rollout_state,traj,next_values))
                seconds=time.perf_counter()-t_rollout
                if i==0:
                    print("separate rollout-only first use "
                          f"(includes JIT)={seconds:.2f}s",flush=True)
                else:
                    rollout_times.append(seconds)
            rollout_mean=sum(rollout_times)/len(rollout_times)
            full_mean=sum(steady_update_times)/len(steady_update_times)
            print("ROLLOUT-ONLY PROFILE: "
                  f"policy+MJX+sensor+reward+bootstrap={rollout_mean:.3f}s "
                  f"for {first_update_world_steps:,} steps; "
                  f"full_PPO={full_mean:.3f}s/update; "
                  f"rollout/full={rollout_mean/full_mean:.1%} "
                  "(separate JIT, not an additive decomposition)",flush=True)
            print(json.dumps(dict(stage="rollout_only_profile",
                full_update_seconds_mean=round(full_mean,4),
                standalone_rollout_seconds_mean=round(rollout_mean,4),
                standalone_rollout_world_steps_per_second=round(
                    first_update_world_steps/rollout_mean,1),
                standalone_rollout_over_full_ratio=round(
                    rollout_mean/full_mean,4))),flush=True)
            if a.gpu_audit_dir:
                audit["rollout_outputs"]=_gpu_tree_bytes("all_rollout_outputs",
                                                        (traj,next_values))
                audit["rollout_metrics"]=_gpu_tree_bytes(
                    "rollout_metrics",traj["metrics"])
                audit["rollout_observations"]=_gpu_tree_bytes(
                    "rollout_observations",traj["obs"])
                audit["rollout_bootstrap_observations"]=_gpu_tree_bytes(
                    "rollout_bootstrap_observations",traj["bootstrap_obs"])
                audit["allocator_with_materialized_rollout"]=_memory_counters(dev)
                jax.profiler.save_device_memory_profile(
                    str(out_dir/"device_with_rollout_outputs.pprof"))
                # Ask XLA for its compiled buffer-assignment budget, which
                # includes temp allocations invisible in Python JAX trees.
                # This lower/compile may incur an ADDITIONAL JIT compile.
                executable=trainer["train_update"].lower(
                    last,packet,jnp.zeros((360,),dtype=jnp.float32),
                    jnp.ones((360,),dtype=jnp.float32),
                    jnp.asarray(.25,jnp.float32)).compile()
                mem=executable.memory_analysis()
                audit["xla_compiled_full_ppo_memory"]=(
                    {key:int(getattr(mem,key)) for key in (
                        "argument_size_in_bytes","output_size_in_bytes",
                        "temp_size_in_bytes","alias_size_in_bytes",
                        "generated_code_size_in_bytes")
                     if getattr(mem,key,None) is not None}
                    if mem is not None else None)
                audit["allocator_after_compiler_report"]=_memory_counters(dev)
                (out_dir/"gpu_allocation_audit.json").write_text(
                    json.dumps(audit,indent=2)+"\n",encoding="utf-8")
                print("GPU AUDIT artifacts:",str(out_dir),flush=True)
                print("GPU AUDIT summary:",json.dumps({
                    "worlds":a.worlds,
                    "mjx_data_logical_bytes":audit["mjx_data"]["logical_bytes"],
                    "rollout_metrics_count":audit["rollout_metrics"]["arrays"],
                    "rollout_metrics_bytes":audit["rollout_metrics"]["logical_bytes"],
                    "rollout_outputs_logical_bytes":audit["rollout_outputs"]["logical_bytes"],
                    "xla_full_ppo_memory":audit["xla_compiled_full_ppo_memory"],
                    "allocator_after_full_ppo":audit["live_allocator_after_full_ppo"]
                }),flush=True)
        if live_smoke:
            faulthandler.cancel_dump_traceback_later()
        if a.full_update:
            dev=jax.devices("gpu")[0]
            stats=dev.memory_stats() or {}
            print("GPU memory:",{k:v for k,v in stats.items()
                if "peak" in k or "limit" in k},flush=True)
    print(json.dumps(dict(status="PASS",worlds=a.worlds,seed=a.seed,
          solver_iterations=int(getattr(env.mj_model.opt,"iterations",-1)),
          solver_ls_iterations=int(getattr(env.mj_model.opt,"ls_iterations",-1)),
          **(dict(physics_summary=physics_summary) if a.ppo else {}),
          feet_only_contacts=env.feet_only_contacts,
          contact_slots_per_world=ncon,
          constraint_rows_per_world=nefc,
          reset_forward_capacity=env.reset_forward_capacity,
          **physics_report_fields(),tiles=TILE_COUNT,
          finite_actor=True,ppo=a.ppo,full_update=a.full_update,
          **(dict(ppo_parameter_delta=max_param_delta,
                  ppo_actor_delta=max_actor_delta,
                  first_update_seconds=round(first_update_seconds,3),
                  first_update_world_steps=first_update_world_steps,
                  benchmark_updates=a.benchmark_updates,
                  **(dict(steady_update_seconds_mean=round(
                             sum(steady_update_times)/len(steady_update_times),3),
                          steady_world_steps_per_second=round(
                             (a.benchmark_updates-1)*first_update_world_steps/
                             sum(steady_update_times),1))
                     if steady_update_times else {}))
             if a.ppo else {}))))


if __name__=="__main__":
    main()
