# EMU — a little robot learning to walk

**One dynamically unstable 40 cm biped · six central servos · one learned policy**

EMU uses PPO reinforcement learning in MuJoCo/MJX to discover balancing, walking, steering and disturbance recovery. Its gait is **learned**, not scripted.

[Browser playground](https://mdt733.github.io/emu/) · [Current handover](handover.md) · [Core skeleton](docs/CORE_SKELETON.md) · [Installation](docs/INSTALL.md) · [Forward roadmap](https://github.com/mdt733/emu/issues/62)

## Consolidated school — release candidate

The default Studio launch now qualifies a repeatable cold-start education, not another warm-start tournament. Six random-init learners share one physical/teaching recipe, with no demonstrations, a fixed historical library, or their own periodically discovered targeted movement memory. See [current handover](handover.md) and [Studio](docs/STUDIO.md). Use `bash scripts/run_h40_school_wsl.sh plan` for the registered budget and `all` to run it on the local GPU. The original main/showcase actor remains frozen until independent qualification and manual review.

Recorded MJX clips are available from Studio's **Recorded MJX climbs** page. These are not the CPU playground.

## Frozen showcase: H40 120M

The current source model is the **40 cm central-servo H40**: six 12 V Feetech ST-3215-C018 servos in a roughly 460 g central chassis (about **506 g estimated** including lightweight carbon limbs, feet and carriers), remote knee actuation, passive knee/shin springs and **±0.980665 N·m capped** actuator output. Masses, transmission losses, thermal performance and carbon components are **not yet hardware-validated**.

One 360-input / six-output policy observes a four-frame history of noisy IMU, optical flow, proprioception, command and a forward **4×4 VL53L8CX** approximation. The 45°×45° sensor points 70° down from a mount 30 mm below the torso centre. Training uses **four 1 m tiles / eight true triangular prisms** with recycling.

The owner-selected H40 actor was trained **from scratch to 120,061,952 world steps** (seed **735**), with these immutable identities:

| Identity | Value |
|---|---|
| Trained source commit | `301d18b7b1cd1b165e6578fc53f9f8cda94fb680` |
| Run | `h40-1m-tof70-120m-s735` |
| Actor | `showcase/champion.emupolicy` |
| Actor SHA-256 | `d4e35f814baef5e46afa6e96e942c86ab100ef25a4ae1913c76bbdb22615e673` |
| Exported policy SHA-256 | `178c201af661d3172d701a7d1d8a7711f9b2106e1f7058bc4902aa9c64a37c7a` |
| Sensor contract SHA-256 | `d8f559641d240f6eb4bd54a3dc7e96f414994682ebc1b478209df202cc903995` |

**Capability status:** The owner reports a stable, fast gait and successful slopes up to about 15° in viewer use. That is **not** an independent frozen MJX exam. **Reliable step ascent remains unsolved.** Infinite Meadow's streaming CPU heightfields are a qualitative playground, **not** the GPU trainer's eight convex-prism physics or a step-certification exam. Never use this policy to imply tested hardware feasibility.

The exact training `final.pkl`, its normalizer/optimizer state, logs and GPU run directory stay **outside Git**, frozen in `~/emu-data/runs/h40-1m-tof70-120m-s735/` on the training PC. The checked-in `.emupolicy` contains only the deployable actor and its model/sensor contract.

## Try the trained robot

From a checkout with its dependencies installed:

```bash
python -m emu.cli viewer-build
python -m emu.cli viewer showcase/champion.emupolicy --no-open --port 8765
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/). **Infinite Meadow is the only viewer world and the public showcase's default.** A seeded 15×15 m physical CPU heightfield window streams indefinitely through natural hills; +Y north gradually increases hill and step difficulty, and returning to old coordinates reproduces the same ground and walk-through trees. It features the original locally bundled Meadow panorama. The public trained-policy showcase begins with an optional **scripted eastbound stroll** (not learned navigation), and joystick/WASD takes manual control. No GPU training environment is needed for playback.

For the **untrained geometry/ToF calibration lab**:

```bash
bash scripts/start_sensor_lab_wsl.sh
```

This uses the current generated H40 model but deliberately contains **no neural policy**. It can be useful for checking ray occlusion, mounting and contact before buying hardware.

## Train, inspect, export

```text
physical robot + 4×4 ToF + four-tile MJX world
                    ↓
              2048 GPU worlds
                    ↓
         shared 360→256→256→6 PPO
                    ↓
         checkpoints + independent exams
                    ↓
         export-policy → browser viewer
```

Training defaults to a fresh learner. Explicit research warm starts are supported for compatible actor/robot/sensor contracts, with the source commit and complete ancestor checkpoint hash authenticated when changing source. No incompatible sensor/model migration is implicit. Use `emu train --help`, `emu prism-exam --help`, and [the core skeleton](docs/CORE_SKELETON.md) for supported interfaces. Keep training and policy evaluation pinned to the exact source SHA, generated robot XML and observation contract.

### Current research school: teach from birth, not checkpoint by checkpoint

The research-only cold-school branch integrates our repeated KS150
stair evidence into **one teacher**. In this particular research study,
a single shared 360-input policy starts from random initial weights;
the same saved Academy/retention/survival-aware curriculum autonomously
adjusts lessons throughout 180 million environment steps.

**Warm starts remain supported by the general `emu train` tool.**
Researchers can choose a compatible checkpoint from another run and
authorise cross-source forks with its full source Git SHA and checkpoint
SHA256. The school feature is a teaching method, not a ban on the
origin of a student's weights. This study deliberately omits a parent
checkpoint so its outcome measures teaching from birth, not a
hand-selected rescue.

```bash
bash scripts/run_h40_school_wsl.sh plan
bash scripts/run_h40_school_wsl.sh preflight
bash scripts/run_h40_school_wsl.sh gpu-smoke
bash scripts/run_h40_school_wsl.sh all  # ONLY after local gates pass
```

For a **separate 0→120M from-scratch sanity run**, set
`export EMU_SCHOOL_STEPS=120000000` before running the same commands.
The school recipe is unchanged; only the requested final budget differs.
That run is isolated at
`~/emu-data/runs/h40-school-cold-120m-s735/` (for default seed 735),
whereas the 180M study retains its original root
`~/emu-data/runs/h40-school-cold-s735/`. Each has its own source-pinned
full-state checkpoints, final examiner and single evidence ZIP; no
automatic checkpoint continuation or teacher switch between them.
The 120M run is an **execution/reproducibility shakeout**; don't treat
a successful first run as proof of the best possible teaching method.

**Completed revised 120M shakeout:** seed **736**, source
[`4048e845`](https://github.com/mdt733/emu/commit/4048e8450c36882501cbb624f4ca656e11da9419),
reached **120,061,952** steps on `h40-spring-only`. Held-out seed
**5701** measured **64/500** supported uphill traversals at 4–40 mm,
but **0/500** at 44–80 mm; long-duration command missions remain weak.
Its final uphill Academy frontier was **3.5 mm**. This is one successful
cold execution, **not** proof of a superior teacher or a new mainline
champion. Full examination and provenance: [research findings](docs/RESEARCH_FINDINGS.md).

For future independent cold runs, choose an **unused training seed**
and one frozen source/config/budget. Keep the finished seed-736
checkpoints and evidence at `~/emu-data/runs/h40-school-cold-120m-s736/`
outside Git; do not resume those checkpoints from newer cleanup
commits. No auto-promotion or public showcase change.


**Release is separate from source promotion.** GitHub Pages deployment is manual and requires `showcase/release_approval.json` matching the exact actor and the original checkpoint SHA-256; `python scripts/verify_showcase_release.py` must pass before the public build can deploy. A merge alone does not update GitHub Pages.

## Architecture

| Purpose | Owner |
|---|---|
| Robot XML + physical variants | `emu/robot.xml`, `emu/physical_variants.py` |
| Observations + sensor contract | `emu/contracts.py`, `emu/tof_geometry.py` |
| Physics + four-tile terrain | `emu/environment.py`, `emu/carpet_prism_mjx.py` |
| PPO, curriculum and rewards | `emu/ppo.py`, `emu/curriculum.py`, `emu/rewards.py` |
| Source-pinned checkpoint + export | `emu/checkpoint_io.py`, `emu/policy_export.py` |
| Exam + browser playback | `emu/prism_exam.py`, `emu/viewer_server.py`, `emu/viewer_src/` |

The active code supports **one 360-input physical actor**, not old 220/232-input policies or retired sensor geometries. Git is the archive: do not keep duplicate experiments or compatibility scaffolding in the current source.

## Historical research and measured limitations

[Retained research findings](docs/RESEARCH_FINDINGS.md) distills the measured v5032–v5058 experiments, GPU performance, stair scoring pitfalls, gait-incentive hypotheses and rated-torque correction. The original complete reports and old run commands remain at the [pre-cleanup Git snapshot](https://github.com/mdt733/emu/tree/ded2a111c9ab50c304e1b1a70736a84b32449887/docs), **not** in current `main`.

Old checkpoints belong to their original source/model hashes; never warm-start the new physical configuration using an incompatible checkpoint.

[Documentation index](docs/README.md) · [Maintenance principles](docs/MAINTENANCE.md) · [Current handover](handover.md).
