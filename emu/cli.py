#!/usr/bin/env python3
"""Public command line for modern EMU."""
from __future__ import annotations

import argparse
from pathlib import Path

# The browser sensor lab is a CPU-only calibration instrument. Keep the
# public CLI importable without NumPy/JAX/MuJoCo; training dependencies are
# loaded only by the commands that actually require them.
VERSION = (Path(__file__).resolve().parent / 'VERSION').read_text(encoding='utf-8').strip()


def main(argv=None) -> int:
    p=argparse.ArgumentParser(
        prog='emu', description=f'EMU {VERSION} — dynamically unstable biped RL',
        epilog='One source-pinned lineage: emu train --help. Unified GPU training remains launch-guarded.')
    p.add_argument('--version',action='version',version=VERSION)
    sub=p.add_subparsers(dest='cmd',required=True)

    q=sub.add_parser('view',help='open the read-only capability-field viewer'); q.add_argument('--seed',type=int,default=None,help='legacy explicit seed subfolder'); q.add_argument('--run-root',default=''); q.add_argument('--run-dir',default=''); q.add_argument('--port',type=int,default=8765)
    q=sub.add_parser('doctor',help='validate Python/JAX/MJX and core contracts')
    q.add_argument('--require-gpu',action=argparse.BooleanOptionalAction,default=True)
    q.add_argument('--no-mjx-smoke',action='store_true')
    q.add_argument('--domain-smoke',action='store_true',
                   help='also compile/step an 8-world randomized MJX model')
    q=sub.add_parser('posture-report',help='read-only height drift report for saved metrics.csv')
    q.add_argument('--root',default='')
    q=sub.add_parser('prism-exam',
        help='read-only frozen 360 actor on true MJX prisms: raw support, terrain and progress')
    q.add_argument('--policy',type=Path,required=True)
    q.add_argument('--output',type=Path,required=True,help='new or empty directory outside policy')
    q.add_argument('--worlds',type=int,default=4)
    q.add_argument('--horizon',type=int,default=300)
    q.add_argument('--speed',type=float,default=.12,help='positive forward command in m/s')
    q.add_argument('--seed',type=int,default=1701)
    q.add_argument('--device',choices=('cpu','cuda','gpu','auto'),default='cpu')
    q.add_argument('--mode',choices=('flat','slope','step','mixed'),default='mixed')
    q.add_argument('--grade-deg',type=float,default=3.,help='requested slope frontier, not a fixed fixture')
    q.add_argument('--lip-cm',type=float,default=1.,help='requested signed-step frontier, not a fixed fixture')
    q=sub.add_parser('dashboard',help='read-only live dashboard for existing training metrics')
    q.add_argument('--run-dir',type=Path,required=True,help='training run folder with metrics.csv')
    q.add_argument('--target-steps',type=int,default=None,help='optional override for a not-yet-written training config')
    q.add_argument('--interval',type=float,default=1.0,help='live polling period (seconds)')
    q.add_argument('--once',action='store_true',help='single non-interactive snapshot')
    q.add_argument('--plain',action='store_true',help='disable ANSI screen redraw')
    q=sub.add_parser('report',help='regenerate campaign results.md and evidence ZIP without GPU')
    q.add_argument('--root',required=True)
    q.add_argument('--no-bundle',action='store_true')
    q=sub.add_parser('train',help='one source-pinned 360-input prism training lineage')
    q.add_argument('--run-dir',required=True,help='unique experiment directory OUTSIDE source checkout')
    q.add_argument('--solver-iterations',type=int,default=None,
                   help='EXPERIMENTAL: exact MuJoCo solver iterations; default uses unchanged robot.xml')
    q.add_argument('--solver-ls-iterations',type=int,default=None,
                   help='EXPERIMENTAL: exact MuJoCo linesearch cap; default uses unchanged robot.xml')
    q.add_argument('--steps',type=int,required=True,help='absolute target environment steps')
    q.add_argument('--envs',type=int,default=2048)
    q.add_argument('--seed',type=int,default=733)
    q.add_argument('--device',choices=['auto','cpu','cuda','gpu'],default='cuda')
    q.add_argument('--profile',choices=['sim2real'],default='sim2real')
    q.add_argument('--pitch-deg',type=float,default=None,help='chassis pitch command limit in degrees (current prism default 8)')
    q.add_argument('--motor-guidance-weight',type=float,default=0.0,
                   help='optional motor effort teaching term in [0, 0.10], default 0 unchanged')
    q.add_argument('--terrain-actor',action='store_true',
                   help='required: current 360-input 4x4 depth-ToF policy')
    q.add_argument('--terrain-step-max-m',type=float,default=0.,
                   help='maximum signed procedural-prism step frontier, up to 0.08m')
    q.add_argument('--unified-capabilities',action='store_true',help='single-policy capability specialists')
    q.add_argument('--terrain-carpet',action='store_true',
                   help='required: rolling 2x2 window of four 1m procedural source tiles')
    q.add_argument('--carpet-prisms',action='store_true',
                   help='required: eight true convex triangular-prism MJX colliders (GPU gate required)')
    q.add_argument('--carpet-transition-cap-deg',type=float,default=3.0,
                   help='maximum local slope-angle change between 1m tiles')
    q.add_argument('--foundation-steps',type=int,choices=(10000000,20000000),default=20000000,
                   help='cold foundation length: experiment at 10M or reference 20M')
    q.add_argument('--fixed-eval-every-steps',type=int,default=60000000,
                   help='steps between independent read-only retention exams; zero with live skill observer delegates endpoint exams to external runner')
    q.add_argument('--teaching-schedule',choices=('balanced','staged','terrain-early','steering'),
                   default='balanced',help='per-episode focus weights: balanced, staged, terrain-early or steering')
    q.add_argument('--foundation-mix',choices=('main','command-heavy','curious'),default='main',
                   help='one learner; compare original regime allocation with command-heavy or gentle grace nursery')
    q.add_argument('--growth-recipe',choices=('legacy','main-mature'),default='legacy',
                   help='experiment: old 360 recipe or restore main mature commands/phase/rehearsal')
    q.add_argument('--athletic-rehearsal-share',type=float,default=None,
                   help='0..0.5 of growth births reserved for fast-gait rehearsal; default inherits profile')
    q.add_argument('--temporal-vx-reward-share',type=float,default=0.,
                   help='v5030 B: 0..1 rolling 25-frame (0.5s) forward tracking blend; OFF by default')
    q.add_argument('--stillness-birth-frac',type=float,default=0.,
                   help='0..0.25 new episodes with exactly zero commanded vx/vy/yaw')
    # v5051 PPO SCIENCE (default baseline, all source/checkpoint-pinned).
    q.add_argument('--science-gate-mode',choices=('legacy','zero-only','off'),default='legacy',
                   help='post-1s posture/contact stepping gate experiment')
    q.add_argument('--science-phase-lowcmd-scale',type=float,default=1.,
                   help='multiply phase-clock advance near zero command; 0=pause')
    q.add_argument('--science-phase-sync-strength',type=float,default=1.,
                   help='0=no gait-clock synchronisation component in lift reward')
    q.add_argument('--science-crouch-allowance-m',type=float,default=0.,
                   help='up to 5cm extra posture-height allowance in STEP-focused lessons')
    q.add_argument('--science-stride-efficiency-weight',type=float,default=0.,
                   help='bounded command-tracking useful-progress-per-lift shaping')
    q.add_argument('--science-supported-cross-bonus',type=float,default=0.,
                   help='additional one-time true supported prism-lip crossing payment')
    q.add_argument('--science-foothold-bonus',type=float,default=0.,
                   help='additional first real upper foothold payment')
    q.add_argument('--science-bilateral-support-bonus',type=float,default=0.,
                   help='additional verified 5-frame two-foot upper-tile support payment')
    q.add_argument('--science-followthrough-bonus',type=float,default=0.,
                   help='one-time reward for 50cm after bilateral lip support with heading bound')
    q.add_argument('--science-sensor-teacher-bonus',type=float,default=0.,
                   help='privileged sensor-visible foothold teaching bonus; actor input unchanged')
    q.add_argument('--science-step-goal-weight',type=float,default=0.,
                   help='v5052 bounded supported forward-progress payment ONLY in real Academy steps')
    q.add_argument('--science-step-velocity-relief',type=float,default=0.,
                   help='v5052 loosen forward-speed tracking during Academy step negotiation, 0..1')
    q.add_argument('--gen2',action='store_true',help='mixed run-up and independent height/speed/clearance lessons')
    q.add_argument('--science-step-approach-m',type=float,default=0.,
                   help='v5052 respawn Academy robots 0.1..0.35m before next real 1m tile boundary; 0=original spawn')
    q.add_argument('--science-step-finish-on-transfer',action='store_true',
                   help='v5054 Academy-only: end as success after both feet top + safe 10cm ascent, respawn for next lip')
    q.add_argument('--science-step-promotion-mm',type=float,default=0.,
                   help='v5047 frontier A/B: fixed step promotion mm, 0 uses mature +18% rule')
    q.add_argument('--science-step-retreat-mm',type=float,default=0.,
                   help='v5047 frontier A/B: fixed step retreat mm, 0 uses 0.82x rule')
    q.add_argument('--stair-survival-curriculum',action='store_true',
                   help='survival-aware Academy teacher: two-foot first-lip transfer plus same-life survival; independent of warm/cold start')
    q.add_argument('--science-step-min-attempts',type=int,default=4,
                   help='v5047 frontier A/B: actual signed near/easy attempts in 4..32')
    q.add_argument('--retention-share',type=float,default=0.0,
                   help='0..0.4 of focused births reserved for dynamic old-skill rehearsal')
    q.add_argument('--terrain-lesson',choices=('mixed','coherent','coherent-direct','coherent-careful'),default='mixed',
                   help='mixed, coherent, coherent-direct, or bounded considered-step ascent')
    q.add_argument('--force-program',choices=('gentle','aggressive'),default='aggressive',
                   help='gentle 0.7N research push ceiling or aggressive 4N push frontier')
    q.add_argument('--velocity-i-ramp-s',type=float,default=0.4,
                   help='experimental vx/vy integral ramp seconds (0.1..5)')
    q.add_argument('--velocity-i-multiplier',type=float,default=1.0,
                   help='experimental command trim ceiling: 1=OFF, 1.5/2=trial')
    # From-scratch streaming STEP worlds, same actor/optimizer/world batch.
    q.add_argument('--academy-stream',action='store_true',
                   help='required: Academy episodes share the same streaming prism carpet')
    q.add_argument('--academy-intro-steps',type=int,default=60000000,
                   help='birth age for initial easy multi-lip nursery')
    q.add_argument('--academy-intro-share',type=float,default=.10,
                   help='Academy share at start of the main age ramp')
    q.add_argument('--academy-start-steps',type=int,default=80000000,
                   help='start increasing Academy allocation toward maximum')
    q.add_argument('--academy-ramp-steps',type=int,default=20000000,
                   help='world-step duration for smooth Academy ramp')
    q.add_argument('--academy-max-share',type=float,default=.50,
                   help='fraction of ALL new episode births (not PPO steps) at full ramp')
    q.add_argument('--academy-height-cap-m',type=float,default=.150,
                   help='maximum earned UP or DOWN frontier in streaming terrain')
    q.add_argument('--academy-course-episode-frames',type=int,default=1200,
                   help='streaming episode time; ordinary births retain 700 frames')
    q.add_argument('--cross-specialty-stairs',action='store_true',
                   help='experimental nursery: modest earned-height stair encounters in command, resilience, slope, transition and control roles')
    q.add_argument('--cross-specialty-stairs-start-steps',type=int,default=90000000,
                   help='start the extra cross-specialty stair exposure ramp')
    q.add_argument('--cross-specialty-stairs-ramp-steps',type=int,default=20000000,
                   help='steps needed to reach maximum modest per-role exposure')
    q.add_argument('--skill-reference-recovery-share',type=float,default=0.,
                   help='fraction of mature resilience births assigned fixed signed flat recovery tasks (max .50)')
    q.add_argument('--skill-practice-recovery-share',type=float,default=0.,
                   help='separate fixed-budget practice share within mature resilience births (max .25)')
    q.add_argument('--skill-adaptive-recovery',action='store_true',
                   help='bias the practice distribution using fixed reference evidence; otherwise uniform')
    q.add_argument('--skill-uphill-reference-share',type=float,default=0.)
    q.add_argument('--skill-uphill-practice-share',type=float,default=0.)
    q.add_argument('--skill-adaptive-uphill',action='store_true')
    q.add_argument('--skill-novice-fall-relief',action='store_true',
                   help='practice-only adaptive direct fall penalty reduction; real falls still terminate')
    from .live_skill_uphill import UPHILL_PROFILES
    q.add_argument('--skill-uphill-profile',choices=UPHILL_PROFILES,default='ladder',
                   help='fixed physical reference ladder; cliff concentrates 20/28/29/30/31/32mm')
    q.add_argument('--skill-uphill-stage',choices=('none','first_support','bilateral','traversal'),default='none')
    q.add_argument('--live-skill-observer',action='store_true',
                   help='write passive per-skill counts from existing PPO rollouts; no extra exams')
    q.add_argument('--mission-refreshers',action='store_true',
                   help='cold research only: permit one explicitly pinned mature-school refresher programme')
    q.add_argument('--resume',default='',help='auto for same-run checkpoint, or an authorised experiment fork')
    q.add_argument('--research-parent-source',default='',
                   help='explicit cross-source fork only: full 40-char parent Git SHA (requires parent SHA256)')
    q.add_argument('--research-parent-sha256',default='',
                   help='explicit cross-source fork: SHA256 of exact immutable parent checkpoints/*.pkl file')
    q.add_argument('--check-resume-only',action='store_true',
                   help='validate source/parent/checkpoint now, exit before any PPO training')
    q.add_argument('--plan',action='store_true',help='print exact resolved config without training or writing files')
    q=sub.add_parser('export-policy',help='export a checkpoint to browser-native .emupolicy'); q.add_argument('checkpoint'); q.add_argument('output'); q.add_argument('--pretty',action='store_true')
    q=sub.add_parser('viewer-build',help='build the static browser viewer into the package (requires npm once)')
    q=sub.add_parser('viewer',help='serve the local-browser MuJoCo viewer'); q.add_argument('policy',nargs='?',default=''); q.add_argument('--port',type=int,default=8765); q.add_argument('--no-open',action='store_true'); q.add_argument('--sensor-lab',action='store_true',help='CPU-only 40cm h40 + 4x1m eight-prism sensor aiming laboratory (no learned actor)'); q.add_argument('--live',action='store_true',help='watch newest validated checkpoint from a training lineage'); q.add_argument('--root',default='',help='experiment run root to watch')

    args=p.parse_args(argv)
    if args.cmd=='doctor':
        from .doctor import doctor
        return doctor(args)
    if args.cmd=='view':
        from .contracts import seed_root, run_base
        from .capability_viewer import field_main as view
        av=['--port',str(args.port)]
        if args.run_dir: av += ['--run-dir',args.run_dir]
        elif args.run_root: av += ['--run-root',str(Path(args.run_root).expanduser())]
        elif args.seed is not None: av += ['--run-root',str(seed_root(args.seed))]
        else: av += ['--run-root',str(run_base())]
        return int(view(av) or 0)
    if args.cmd=='posture-report':
        from .contracts import run_base
        from .results import posture_report
        return posture_report(Path(args.root).expanduser() if args.root else run_base())
    if args.cmd=='prism-exam':
        from .prism_exam import evaluate_prism_policy
        paths=evaluate_prism_policy(
            policy=args.policy, output=args.output, worlds=args.worlds,
            horizon=args.horizon, speed=args.speed, seed=args.seed,
            device=args.device, mode=args.mode,
            grade_deg=args.grade_deg, lip_cm=args.lip_cm)
        for path in paths:
            print(path)
        return 0
    if args.cmd=='dashboard':
        from .console_dashboard import main as dashboard_main
        options=['--run-dir',str(args.run_dir),'--interval',str(args.interval)]
        if args.target_steps is not None:
            options+=['--target-steps',str(args.target_steps)]
        if args.once:
            options.append('--once')
        if args.plain:
            options.append('--plain')
        return dashboard_main(options)
    if args.cmd=='report':
        from .results import write_report
        for output in write_report(Path(args.root),bundle=not args.no_bundle):
            print(output)
        return 0
    if args.cmd=='train':
        from .run import train_one
        return train_one(args)
    if args.cmd=='export-policy':
        from .policy_export import build_bundle, write_bundle
        bundle=build_bundle(Path(args.checkpoint)); write_bundle(bundle,Path(args.output),pretty=args.pretty); print(Path(args.output).expanduser().resolve()); return 0
    if args.cmd=='viewer-build':
        from .viewer_server import build
        return build()
    if args.cmd=='viewer':
        from .viewer_server import serve
        if args.live and not args.root:
            raise ValueError('Live viewer needs --root /path/to/exact/run; no historical default folder')
        pol=Path(args.policy) if args.policy else None
        return serve(port=args.port,policy=pol,
                     live_root=Path(args.root).expanduser() if args.live else None,
                     open_browser=not args.no_open,sensor_lab=args.sensor_lab)
    return 2


if __name__=='__main__': raise SystemExit(main())
