"""Read-only learning evidence from existing PPO experience.

No actor inputs, reward changes, teacher feedback or extra MJX worlds.
Windows contain raw integer counts, not pooled mastery declarations.
Process restarts/rollbacks are explicit boundaries; incomplete episodes
are never manufactured into attempts.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import uuid

import numpy as np

SCHEMA = "emu_live_skill_window_v1"
WINDOW_STEPS = 1_000_000
FOCUS = ("command", "resilience", "slope", "step", "transition", "control")
LIP_EDGES_MM = (2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 55)
GRADE_EDGES_DEG = (0.25, 1, 2, 4, 6, 8, 10, 15)


class LiveSkillObserver:
    """Aggregate sparse evidence, publishing one append-only stream per process.

    Existing field events are reused, not re-simulated. Relative recovery
    severity and terminal slope geometry are NOT fixed physical reference
    tasks; comparisons against them must respect changing lesson exposure.
    """
    def __init__(self, folder, *, start_step, worlds, field_shape, field_bounds,
                 source_commit, window_steps=WINDOW_STEPS,
                 recovery_bins=6, edge_directions=(), field_evidence_from_taught=False,
                 uphill_profile='ladder',practice_override=None,speed_override=None,approach_override=None):
        if worlds <= 0 or window_steps <= 0:
            raise ValueError("Invalid observer dimensions")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"segment-{int(start_step)}-{uuid.uuid4().hex}.jsonl"
        from .live_skill_reference import (REFERENCE_KICKS_MPS, REFERENCE_VX_MPS,
            REFERENCE_SENSOR_SCALE, REFERENCE_STEP_COMMAND_M, SETTLE_DEADLINE_S, SETTLE_FRAMES)
        from .live_skill_uphill import uphill_heights,practice_heights,UP_DISCOVERY_SPEEDS,UP_FRAMES,UP_VX,UP_APPROACH_M,UP_SENSOR_SCALE
        self.uphill_profile=uphill_profile
        self.practice_speeds=tuple(UP_DISCOVERY_SPEEDS if speed_override is None else speed_override)
        self.approaches=tuple((.18,.22,.28) if approach_override is None else approach_override)
        self.movement_speeds=tuple(sorted(set(self.practice_speeds)|{UP_VX}))
        if not self.practice_speeds or any(not 0<v<=.65 for v in self.practice_speeds):raise ValueError('Invalid practice speeds')
        self.uphill_heights=uphill_heights(uphill_profile)
        self.practice_heights=tuple(practice_heights(uphill_profile) if practice_override is None else practice_override)
        if len(self.practice_heights)!=6 or any(not 0<h<=.100001 for h in self.practice_heights):raise ValueError('Invalid practice heights')
        self.header = dict(schema=SCHEMA, worlds=int(worlds),
                           uphill_heights_m=list(self.uphill_heights),uphill_horizon_frames=UP_FRAMES,
                           uphill_vx_mps=UP_VX,uphill_approach_m=UP_APPROACH_M,
                           uphill_sensor_scale=UP_SENSOR_SCALE,
                           reference_kicks_mps=list(REFERENCE_KICKS_MPS),
                           reference_vx_mps=REFERENCE_VX_MPS,
                           reference_sensor_scale=REFERENCE_SENSOR_SCALE,
                           reference_step_command_m=REFERENCE_STEP_COMMAND_M,
                           reference_settle_deadline_s=SETTLE_DEADLINE_S,
                           reference_settle_frames=SETTLE_FRAMES,
                           reference_horizon_s=SETTLE_DEADLINE_S,
                           reference_mastery_gate='settled_and_survived',
                           source_commit=str(source_commit),
                           field_shape=list(map(int, field_shape)),
                           field_bounds=np.asarray(field_bounds).tolist(),
                           recovery_relative_bins=int(recovery_bins),
                           transition_edge_directions=np.asarray(edge_directions).tolist(),
                           field_evidence_from_taught=bool(field_evidence_from_taught),
                           lip_edges_mm=list(LIP_EDGES_MM),
                           grade_edges_deg=list(GRADE_EDGES_DEG),
                           process_start_step=int(start_step))
        if self.uphill_profile in ('engagement','discovery','lift-discovery','style-discovery','scaffold-control','scaffold-train','scaffold-adaptive','scaffold-transfer'):
            self.header['uphill_profile']=self.uphill_profile
        if self.uphill_profile in ('discovery','lift-discovery','style-discovery','scaffold-control','scaffold-train','scaffold-adaptive','scaffold-transfer'):
            self.header['uphill_practice_heights_m']=list(self.practice_heights)
            self.header['uphill_practice_speeds_mps']=list(self.practice_speeds)
            if speed_override is not None:self.header['uphill_movement_speed_bins_mps']=list(self.movement_speeds)
            from .live_skill_uphill import UP_LIFT_TARGETS_M
            self.header['uphill_practice_lift_commands_m']=list(UP_LIFT_TARGETS_M if uphill_profile=='lift-discovery' else (.012,))
        if uphill_profile=='scaffold-transfer':
            from .scaffold_transfer import CONTRACT
            self.header['transfer_birth_contract']={**CONTRACT,'approach_m':list(self.approaches),
                'speed':CONTRACT['speed'] if speed_override is None else 'registered practice speed grid'}
        self.start = self.last = int(start_step)
        self.window_steps = int(window_steps)
        self.counts = {}
        self.motion_reward_sums = {}
        self.fall_cost_sums = {}
        self.updates = 0
        self.epoch = 0
        self.host_seconds = 0.
        self.reference_frames=np.zeros(12,dtype=np.int64)
        self.uphill_frames=np.zeros(12,dtype=np.int64)
        self.world_frames=0

    def _add(self, key, attempts, passes):
        n, k = int(attempts), int(passes)
        if not 0 <= k <= n:
            raise ValueError(f"Invalid skill count {key}: {k}/{n}")
        if not n:
            return
        old = self.counts.get(key, (0, 0))
        self.counts[key] = (old[0] + n, old[1] + k)

    def _binned(self, prefix, bins, passed):
        bins = np.asarray(bins, dtype=np.int64).ravel()
        passed = np.asarray(passed, dtype=bool).ravel()
        if bins.shape != passed.shape:
            raise ValueError("Skill bin/outcome mismatch")
        if not bins.size:
            return
        ids, inv = np.unique(bins, return_inverse=True)
        n = np.bincount(inv)
        k = np.bincount(inv, weights=passed).astype(np.int64)
        for cell, a, p in zip(ids, n, k):
            self._add(f"{prefix}/{int(cell)}", a, p)

    def field_events(self, family, cell_ids, successes):
        """Raw verdicts from the existing capability event machines.

        COMMAND counts windows, RESILIENCE counts birth recovery windows,
        TRANSITION counts command maneuvers; none are mislabeled episodes.
        Cell encodings are the existing field's flattened grid indices.
        """
        if family not in ("command_window", "recovery_relative", "transition_edge"):
            raise ValueError("Unknown field family")
        t = time.perf_counter()
        if np.any((np.asarray(successes) != 0) & (np.asarray(successes) != 1)):
            raise ValueError("Nonbinary capability verdict")
        self._binned(family, cell_ids, successes)
        self.host_seconds += time.perf_counter() - t

    def observe(self, metrics, *, step):
        t = time.perf_counter()
        if int(step) <= self.last:
            raise ValueError("Repeated or unordered rollout")
        done = np.asarray(metrics["episode_done"]) > .5
        if done.ndim != 2 or done.shape[1] != self.header["worlds"]:
            raise ValueError("Wrong live rollout shape")
        self.world_frames+=done.size
        # Gather only terminal rows, once per metric. Reuse one flat index.
        terminal_indices = np.flatnonzero(done.ravel())
        cache = {}
        def terminal(name):
            if name in cache:
                return cache[name]
            a = np.asarray(metrics[name])
            if a.shape != done.shape:
                raise ValueError("Wrong metric shape: " + name)
            cache[name] = a.ravel()[terminal_indices]
            return cache[name]
        role = terminal("specialist_focus").astype(int)
        survived = terminal("episode_fell") < .5
        for i, name in enumerate(FOCUS):
            sel = role == i
            self._add(f"role_survival/{name}", sel.sum(), (sel & survived).sum())
        # Separate fixed, signed, flat reference tasks from changing ordinary
        # recovery severity. No survival-only verdict can count as settling.
        teacher_counts=[[0,0] for _ in range(6)]
        self.last_uphill_counts=[[0]*(7 if self.uphill_profile in ('engagement','discovery','lift-discovery','style-discovery','scaffold-control','scaffold-train','scaffold-adaptive','scaffold-transfer') else 6) for _ in range(6)]
        if 'skill_reference_id' in metrics:
            assigned=np.asarray(metrics['skill_reference_id'])
            if assigned.shape!=done.shape or np.any((assigned<-1)|(assigned>=12)):
                raise ValueError('Unknown reference task or rollout shape')
            # Exposure is measured in actual PPO frames, NOT attempts or
            # nominal birth probability. Short trials change occupancy.
            self.reference_frames+=np.bincount(assigned[assigned>=0].astype(np.int64),minlength=12)
            reference=terminal('skill_reference_id').astype(int)
            take=reference>=0
            lengths=terminal('episode_length')[take]
            if np.any((lengths<1)|(lengths>150)) or np.any(survived[take] & (lengths!=150)):
                raise ValueError('Wrong reference first-life horizon')
            vx=terminal('skill_birth_vx_error')
            vy=terminal('skill_birth_vy_error')
            from .live_skill_reference import REFERENCE_KICKS_MPS
            expected=np.asarray(REFERENCE_KICKS_MPS)[reference[take]%6]
            if not np.allclose(vx[take],expected,atol=1e-5) or not np.allclose(vy[take],0.,atol=1e-5):
                raise ValueError('Reference physical birth velocity mismatch')
            for prefix, cohort in (('reference_recovery',take & (reference<6)),
                                   ('practice_recovery',reference>=6)):
                settled=terminal('skill_reference_settled')[cohort]>.5
                self._binned(prefix+'/settled',reference[cohort]%6,settled)
                self._binned(prefix+'/survived',reference[cohort]%6,survived[cohort])
                mission=settled & survived[cohort]
                self._binned(prefix+'/mission',reference[cohort]%6,mission)
                if prefix=='reference_recovery':
                    cases=reference[cohort]
                    n=np.bincount(cases,minlength=6)
                    k=np.bincount(cases,weights=mission,minlength=6).astype(np.int64)
                    teacher_counts=[[int(a),int(b)] for a,b in zip(n,k)]
            # Ordinary physical birth residuals include carryover and are
            # observational cohorts, not isolated kicks or matched references.
            ordinary=(role==1)&(~take)&np.isfinite(vx)&np.isfinite(vy)
            speed=np.hypot(vx[ordinary],vy[ordinary])
            bins=np.searchsorted((.10,.25,.40,.60,.80,1.),speed,side='right')
            self._binned('ordinary_recovery_birth_residual/survival',bins,survived[ordinary])
        academy = terminal("academy_active") > .5
        lip = terminal("skill_first_birth_lip_m") * 1000.
        if 'skill_uphill_id' in metrics:
            from .live_skill_uphill import UP_FRAMES
            assigned_up=np.asarray(metrics['skill_uphill_id'])
            if assigned_up.shape!=done.shape or np.any((assigned_up<-1)|(assigned_up>=12)):
                raise ValueError('Invalid uphill rollout cohort')
            self.uphill_frames+=np.bincount(assigned_up[assigned_up>=0].astype(np.int64),minlength=12)
            if self.uphill_profile in ('scaffold-control','scaffold-train','scaffold-adaptive','scaffold-transfer'):
                from .scaffold_school import UP_BW,FORWARD_BW,RELEASE_AGE,episode_gain
                from .robot_weight import check_audit
                check_audit(self.header["scaffold_weight_audit"])
                gain=np.asarray(metrics['skill_scaffold_gain'])
                fx=np.asarray(metrics['skill_scaffold_x_bw'])
                fz=np.asarray(metrics['skill_scaffold_z_bw'])
                error=np.asarray(metrics['skill_scaffold_wrench_error_bw'])
                age=np.asarray(metrics['episode_length'])-1.
                new=np.asarray(metrics['skill_scaffold_new_traversal'])>.5
                if any(a.shape!=done.shape or not np.isfinite(a).all() for a in (gain,fx,fz,error,age)):
                    raise ValueError('Invalid scaffold frame telemetry')
                practice=(assigned_up>=6)&(assigned_up<12)
                up_gain=forward_gain=gain
                if self.uphill_profile in ('scaffold-adaptive','scaffold-transfer'):
                    from .adaptive_scaffold import decode, terminal_counts, GATES
                    code=np.asarray(metrics['skill_scaffold_birth_code'])
                    if (code.shape!=done.shape or not np.isfinite(code).all() or
                            np.any(code!=np.floor(code)) or np.any(code[practice]<0) or
                            np.any(code[~practice]!=-1) or np.any(code>25024)):
                        raise ValueError('Invalid adaptive scaffold code')
                    up_gain,forward_gain=decode(np,code)
                    if not np.array_equal(gain,np.maximum(up_gain,forward_gain)):
                        raise ValueError('Dose telemetry differs from birth code')
                    same=~done[:-1]
                    if np.any(code[1:][same]!=code[:-1][same]):
                        raise ValueError('Scaffold dose changed within a life')
                    prev=getattr(self,'_scaffold_tail',None)
                    if prev is not None and np.any(code[0][~prev[1]]!=prev[0][~prev[1]]):
                        raise ValueError('Scaffold dose changed across rollouts')
                    self._scaffold_tail=(code[-1].copy(),done[-1].copy())
                    if self.uphill_profile=='scaffold-transfer':
                        from .scaffold_transfer import audit_variant
                        variant=audit_variant(metrics,assigned_up,done,age,getattr(self,'_transfer_tail',None),self.approaches)
                        self._transfer_tail=(variant[-1].copy(),done[-1].copy())
                        # Separate real terminal outcomes by birth variation and support.
                        ids=assigned_up[done].astype(int);d=code[done].astype(int);v=variant[done].astype(int)
                        passed=(np.asarray(metrics['skill_stair_traversed'])[done]>.5)&(np.asarray(metrics['episode_fell'])[done]<.5)
                        for cohort,sel in (('nominal',v==0),('varied',v>0)):
                            for support,mask in (('zero',d%25==0),('supported',d%25!=0)):
                                take=sel&mask
                                self._binned(f'transfer_mission/{cohort}/{support}',ids[take]-6,passed[take])
                        self._binned('transfer_variant_mission',v[v>=0],passed[v>=0])
                    self.last_scaffold_counts=terminal_counts(metrics)
                    for (case,dose),counts in self.last_scaffold_counts.items():
                        for gate,k in zip(GATES,counts[1:]):
                            self._add(f'scaffold_dose/{case}/{dose}/{gate}',counts[0],k)
                envelope=np.where(practice,episode_gain(np,age),0.)
                if self.uphill_profile in ('scaffold-adaptive','scaffold-transfer'):
                    from .scaffold_school import bridge_envelope
                    x=np.asarray(metrics['skill_scaffold_pre_x'])
                    if x.shape!=done.shape or not np.isfinite(x).all():
                        raise ValueError('Invalid bridge position telemetry')
                    envelope=envelope*bridge_envelope(np,x)
                if (np.any((gain<0)|(gain>1)) or np.any(fx<0) or
                    np.any(fx>FORWARD_BW*envelope*forward_gain+1e-6) or
                    not np.allclose(fz,UP_BW*envelope*up_gain,atol=1e-6,rtol=0) or
                    np.any(error>1e-5) or np.any(new & ~practice) or
                    (self.uphill_profile=='scaffold-control' and np.any(gain!=0))):
                    raise ValueError('Scaffold force escaped registered treatment')
                cases=assigned_up[practice]%6
                assisted=(fx>0)|(fz>0)
                for gate,passed in (
                    ('assisted',assisted),('zero_gain',gain==0),
                    ('post_episode_release',age>=RELEASE_AGE),
                    ('new_traversal',new),
                    ('new_traversal_after_episode_release',new & (age>=RELEASE_AGE)),
                    ('new_traversal_zero_gain',new & (gain==0))):
                    self._binned('scaffold_frame/'+gate,cases,passed[practice])
            # Frame-denominator approach diagnostics; never mission passes.
            # Fixed seam at x=1m, approach line x=.85m. Include retreat
            # frames rather than silently censoring non-engagement.
            if self.uphill_profile in ('cliff','engagement','discovery','lift-discovery','style-discovery','scaffold-control','scaffold-train','scaffold-adaptive','scaffold-transfer'):
                pos=np.asarray(metrics['physical_position_xy_after_step'])
                heading=np.asarray(metrics['physical_heading_rad_after_step'])
                vx=np.asarray(metrics['skill_world_vx_after_step'])
                cmd=np.asarray(metrics['cmd_vx'])
                if pos.shape!=done.shape+(2,) or any(x.shape!=done.shape for x in (heading,vx,cmd)):
                    raise ValueError('Wrong cliff approach diagnostic shape')
                reference=(assigned_up>=0)&(assigned_up<6)
                take=reference&(pos[...,0]<.85)&np.isfinite(vx)&np.isfinite(heading)&np.isfinite(cmd)
                cases=assigned_up[take]
                for gate,passed in (
                        ('forward_gt_005',vx>.05),('reverse_lt_minus005',vx<-.05),
                        ('slow_abs_le_005',np.abs(vx)<=.05),
                        ('heading_aligned',np.abs(heading)<=.35),
                        ('command_016',np.abs(cmd-.16)<=.02)):
                    self._binned('reference_uphill_before_approach_frame/'+gate,cases,passed[take])
                if self.uphill_profile in ('engagement','discovery','lift-discovery','style-discovery','scaffold-control','scaffold-train','scaffold-adaptive','scaffold-transfer'):
                    # Same PPO reward, not a hypothetical reward reconstruction.
                    total=np.asarray(metrics['skill_total_reward'])
                    locomotion=np.asarray(metrics['reward_weighted_locomotion'])
                    if total.shape!=done.shape or locomotion.shape!=done.shape:
                        raise ValueError('Wrong engagement reward diagnostic shape')
                    for label,motion in (('forward',vx>.05),('reverse',vx<-.05),('slow',np.abs(vx)<=.05)):
                        select=take & motion
                        for i in range(6):
                            mask=select & (assigned_up==i)
                            n=int(mask.sum())
                            if n:
                                key=f'{label}/{i}'
                                sums=self.motion_reward_sums.setdefault(key,[0,0.,0.])
                                sums[0]+=n
                                sums[1]+=float(np.sum(total[mask],dtype=np.float64))
                                sums[2]+=float(np.sum(locomotion[mask],dtype=np.float64))
                    stage=np.asarray(metrics['skill_uphill_birth_stage'])
                    bonus=np.asarray(metrics['skill_uphill_birth_bonus'])
                    pay=np.asarray(metrics['reward_uphill_prerequisite'])
                    age=np.asarray(metrics['episode_length'])
                    if any(a.shape!=done.shape for a in (stage,bonus,pay,age)):
                        raise ValueError('Wrong uphill credit diagnostic shape')
                    if (not np.isin(stage,range(6)).all() or not np.isin(bonus,range(5)).all()
                            or np.any((pay!=0)&((assigned_up<6)|(pay!=bonus)|(stage==0)|
                                               (np.asarray(metrics['episode_fell'])>.5)))):
                        raise ValueError('Invalid actual uphill bonus payment')
                    practice=assigned_up>=6
                    if 'skill_fall_relief' in metrics:
                        # All arms publish the same diagnostics, including
                        # zero relief in U/H. Sum actual terminal payments,
                        # not inferred reward from prescribed lessons.
                        relief=np.asarray(metrics['skill_fall_relief'])
                        full=np.asarray(metrics['skill_full_fall_payment'])
                        actual=np.asarray(metrics['reward_weighted_fall_penalty'])
                        diverged=np.asarray(metrics['skill_physics_diverged'])>.5
                        fell=np.asarray(metrics['episode_fell'])>.5
                        if any(a.shape!=done.shape for a in (relief,full,actual,diverged,fell)):
                            raise ValueError('Wrong fall cost diagnostic shape')
                        if (not np.isfinite(relief).all() or not np.isfinite(full).all() or
                            np.any(relief<0.) or np.any(actual>0.) or
                            not np.allclose(full+relief,actual,atol=2e-5) or
                            np.any((relief>0.)&(~practice|~fell|~done|diverged|(stage==0)|(bonus==0)))):
                            raise ValueError('Invalid actual novice fall relief')
                        for cohort,mask in (('reference',reference),('practice',practice)):
                            for s in range(6):
                                selected=mask & fell & (stage==s)
                                for i in range(6):
                                    take_fall=selected & (assigned_up%6==i)
                                    n=int(take_fall.sum())
                                    if n:
                                        sums=self.fall_cost_sums.setdefault(f'{cohort}/{s}/{i}',[0,0,0.,0.,0.,0])
                                        sums[0]+=n
                                        sums[1]+=int((take_fall & (relief>0.)).sum())
                                        sums[2]+=float(np.sum(full[take_fall],dtype=np.float64))
                                        sums[3]+=float(np.sum(actual[take_fall],dtype=np.float64))
                                        sums[4]+=float(np.sum(age[take_fall],dtype=np.float64))
                                        sums[5]+=int((take_fall & diverged).sum())
                    for s in range(6):
                        selected=practice & (stage==s)
                        self._binned(f'practice_uphill_stage_{s}_frames',assigned_up[selected]%6,pay[selected]>0.)
                        born=selected & (age==1)
                        self._binned(f'practice_uphill_stage_{s}_births',assigned_up[born]%6,np.ones(int(born.sum()),bool))
                        for amount in range(1,5):
                            paying=selected & (pay==amount)
                            self._binned(f'practice_uphill_stage_{s}_bonus_{amount}',assigned_up[paying]%6,np.ones(int(paying.sum()),bool))
            if 'skill_lift_command_m' in metrics:
                from .live_skill_uphill import UP_LIFT_TARGETS_M,UP_DISCOVERY_SPEEDS
                lift=np.asarray(metrics['skill_lift_command_m'])
                speed=np.asarray(metrics['target_cmd_vx'])
                removed=np.asarray(metrics['skill_style_removed'])
                clearance=np.asarray(metrics['swing_clearance'])
                torque=np.asarray(metrics['servo_peak_torque_limit_frac'])
                joint=np.asarray(metrics['skill_joint_limit_pressure'])
                tof=np.asarray(metrics['skill_tof_valid_fraction'])
                if any(a.shape!=done.shape for a in (lift,speed,removed,clearance,torque,joint,tof)):
                    raise ValueError('Wrong movement diagnostic shape')
                active=assigned_up>=0
                practice=assigned_up>=6
                if (np.any(removed<0.) or np.any(removed[~practice]!=0.)
                        or (self.uphill_profile!='style-discovery' and np.any(removed!=0.))):
                    raise ValueError('Style ablation escaped treatment')
                if np.any(np.abs(lift[active & ~practice]-.012)>1e-5):
                    raise ValueError('Reference lift command changed')
                li=np.argmin(np.abs(lift[...,None]-np.asarray(UP_LIFT_TARGETS_M)),axis=-1)
                si=np.argmin(np.abs(speed[...,None]-np.asarray(self.movement_speeds)),axis=-1)
                if np.any(np.abs(speed[practice,None]-np.asarray(self.practice_speeds)).min(axis=-1)>1e-5):
                    raise ValueError('Unregistered practice speed in rollout')
                if np.any(np.abs(lift[practice]-np.asarray(UP_LIFT_TARGETS_M)[li[practice]])>1e-5):
                    raise ValueError('Unregistered lift command')
                varied_lift=(self.uphill_profile=='lift-discovery' or bool(self.header.get('movement_lab',{}).get('vary_lift',False)))
                if not varied_lift and np.any(li[practice]!=0):
                    raise ValueError('Lift treatment escaped arm')
                # Frame counts near the approach, not episode maxima.
                take=active & (pos[...,0]>=.65) & (pos[...,0]<1.) & (np.asarray(metrics['skill_physics_diverged'])<.5)
                bins=assigned_up*(3*len(self.movement_speeds))+si*3+li
                for name,passed in (
                    ('clearance_ge_032',clearance>=.032),('clearance_ge_048',clearance>=.048),
                    ('clearance_ge_064',clearance>=.064),('clearance_ge_080',clearance>=.080),
                    ('peak_torque_ge_095',torque>=.95),('joint_pressure_gt_005',joint>.05),
                    ('tof_all_valid',tof>=.999),('style_payment_removed',removed>0.)):
                    self._binned('movement_approach_frame/'+name,bins[take],passed[take])
            ids=terminal('skill_uphill_id').astype(int)
            fixed=ids>=0
            if np.any(ids[fixed]>=12) or np.any(fixed & ~academy):
                raise ValueError('Invalid uphill cohort identity')
            if fixed.any():
                from .live_skill_uphill import assigned_height,practice_heights
                expected=assigned_height(np,ids[fixed],self.uphill_heights,self.practice_heights)*1000.
                if not np.allclose(lip[fixed],expected,atol=.05):
                    raise ValueError('Physical uphill lip mismatch')
                length=terminal('episode_length')
                if np.any(length[fixed]>UP_FRAMES) or np.any(fixed & survived & (length!=UP_FRAMES)):
                    raise ValueError('Wrong uphill first-life horizon')
                for prefix,cohort in (('reference_uphill',fixed & (ids<6)),('practice_uphill',ids>=6)):
                    for gate in ('approach','first_contact','first_support','each_foot_five','traversed'):
                        self._binned(prefix+'/'+gate,ids[cohort]%6,(terminal('skill_stair_'+gate)>.5)[cohort])
                    self._binned(prefix+'/mission',ids[cohort]%6,(survived & (terminal('skill_stair_traversed')>.5))[cohort])
                    self._binned(prefix+'/survived',ids[cohort]%6,survived[cohort])
                    if self.uphill_profile in ('discovery','lift-discovery','style-discovery','scaffold-control','scaffold-train','scaffold-adaptive','scaffold-transfer') and cohort.any():
                        from .live_skill_uphill import UP_DISCOVERY_SPEEDS
                        cmd=terminal('target_cmd_vx')
                        allowed=np.asarray(self.practice_speeds if prefix=='practice_uphill' else (.16,))
                        index=np.argmin(np.abs(cmd[:,None]-allowed[None,:]),axis=1)
                        if np.any(np.abs(cmd[cohort]-allowed[index[cohort]])>1e-5):
                            raise ValueError('Discovery command differs from assigned fixed speed')
                        for i,v in enumerate(allowed):
                            take=cohort & (index==i)
                            for gate in ('approach','first_contact','first_support','each_foot_five','traversed'):
                                self._binned(f'{prefix}_speed_{round(v*100)}/{gate}',ids[take]%6,
                                    (terminal('skill_stair_'+gate)>.5)[take])
                            self._binned(f'{prefix}_speed_{round(v*100)}/mission',ids[take]%6,
                                (survived & (terminal('skill_stair_traversed')>.5))[take])
                            self._binned(f'{prefix}_speed_{round(v*100)}/survived',ids[take]%6,survived[take])
                    if 'skill_lift_command_m' in metrics and cohort.any():
                        from .live_skill_uphill import UP_LIFT_TARGETS_M,UP_DISCOVERY_SPEEDS
                        lc=terminal('skill_lift_command_m')
                        sc=terminal('target_cmd_vx')
                        li=np.argmin(np.abs(lc[:,None]-np.asarray(UP_LIFT_TARGETS_M)),axis=1)
                        si=np.argmin(np.abs(sc[:,None]-np.asarray(self.movement_speeds)),axis=1)
                        bins=(ids%6)*(3*len(self.movement_speeds))+si*3+li
                        for gate in ('approach','first_contact','first_support','each_foot_five','traversed'):
                            self._binned(prefix+'_movement/'+gate,bins[cohort],
                                (terminal('skill_stair_'+gate)>.5)[cohort])
                        self._binned(prefix+'_movement/survived',bins[cohort],survived[cohort])
                        self._binned(prefix+'_movement/mission',bins[cohort],
                            (survived & (terminal('skill_stair_traversed')>.5))[cohort])
            reference=fixed & (ids<6)
            for case in range(6):
                take=reference & (ids==case)
                if take.any():
                    self.last_uphill_counts[case]=[int(take.sum())]+[
                        int((take & (terminal('skill_stair_'+gate)>.5)).sum())
                        for gate in ('first_contact','first_support','each_foot_five','traversed')]+[
                        int((take & survived & (terminal('skill_stair_traversed')>.5)).sum())]
                    if self.uphill_profile in ('engagement','discovery','lift-discovery','style-discovery','scaffold-control','scaffold-train','scaffold-adaptive','scaffold-transfer'):
                        self.last_uphill_counts[case].append(int((take & (terminal('skill_stair_approach')>.5)).sum()))
            academy=academy & ~fixed
        for sign, direction in ((1, "up"), (-1, "down")):
            take = academy & (sign * lip > 1.5) & np.isfinite(lip)
            bins = np.searchsorted(LIP_EDGES_MM, np.abs(lip[take]), side="right")
            # All gates share the denominator of completed first-lip births,
            # including failures to reach the lip. No later-lip substitution.
            for gate, value in (
                ("survived", survived),
                ("first_lip_armed", terminal("academy_episode_first_lip_armed") > .5),
                ("bilateral_ready", terminal("academy_episode_two_foot_ready") > .5),
                ("goal_completed", terminal("skill_first_goal_completed") > .5),
                ("safe_bilateral", (terminal("academy_episode_two_foot_ready") > .5) & survived)):
                self._binned(f"academy_first_birth/{direction}/{gate}", bins, value[take])
            if 'skill_stair_first_contact' in metrics:
                for gate in ('approach','first_contact','first_support','each_foot_five','traversed'):
                    passed=terminal('skill_stair_'+gate)>.5
                    self._binned(f'academy_physical_first_lip/{direction}/{gate}',bins,passed[take])
                self._binned(f'academy_physical_first_lip/{direction}/traversed_and_survived',bins,
                             (survived & (terminal('skill_stair_traversed')>.5))[take])
        # Existing ordinary STEP success is first-encounter + safe timeout,
        # not a birth-denominator Academy gate.
        height = terminal("physical_step_height_m") * 1000.
        for direction in ("up", "down"):
            take = terminal(f"terrain_episode_attempt_{direction}") > .5
            bins = np.searchsorted(LIP_EDGES_MM, height[take], side="right")
            passed = terminal(f"terrain_episode_success_{direction}") > .5
            self._binned(f"ordinary_first_encounter/{direction}/safe_cross", bins, passed[take])
        grade = terminal("physical_slope_deg")
        for direction in ("uphill", "downhill", "cross_left", "cross_right"):
            take = terminal(f"slope_episode_attempt_{direction}") > .5
            bins = np.searchsorted(GRADE_EDGES_DEG, grade[take], side="right")
            for gate in ("stable", "success"):
                passed = terminal(f"slope_episode_{gate}_{direction}") > .5
                self._binned(f"slope_terminal_grade/{direction}/{gate}", bins, passed[take])
        self.last = int(step)
        self.updates += 1
        self.host_seconds += time.perf_counter() - t
        return teacher_counts

    def flush(self, *, reason="window", force=False):
        if not self.updates or (not force and self.last - self.start < self.window_steps):
            return
        row = dict(self.header, start_step=self.start, end_step=self.last,
                   policy_epoch=self.epoch, updates=self.updates, reason=reason,
                   host_aggregation_seconds=self.host_seconds,
                   world_frames=int(self.world_frames),
                   reference_frames_by_case=self.reference_frames[:6].tolist(),
                   practice_frames_by_case=self.reference_frames[6:].tolist(),
                   uphill_reference_frames_by_case=self.uphill_frames[:6].tolist(),
                   uphill_practice_frames_by_case=self.uphill_frames[6:].tolist(),
                   cells={key: {"attempts": n, "passes": k}
                          for key, (n, k) in sorted(self.counts.items())})
        if self.uphill_profile in ('engagement','discovery','lift-discovery','style-discovery','scaffold-control','scaffold-train','scaffold-adaptive','scaffold-transfer'):
            row['uphill_motion_reward_sums']={k:list(v) for k,v in self.motion_reward_sums.items()}
            row['uphill_fall_cost_sums']={k:list(v) for k,v in self.fall_cost_sums.items()}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            f.flush()
        self.start = self.last
        self.counts.clear()
        self.motion_reward_sums.clear()
        self.fall_cost_sums.clear()
        self.updates = 0
        self.host_seconds = 0.
        self.reference_frames.fill(0)
        self.uphill_frames.fill(0)
        self.world_frames=0
        return row

    def rollback(self):
        self.flush(reason="before_rollback", force=True)
        self.epoch += 1
        self._scaffold_tail=None
        self._transfer_tail=None
