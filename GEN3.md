# Gen3 · Learning to keep walking

Does a walker hesitate at a ledge because a fall costs too much, or because moving forward pays too little? This branch trains independent walkers from random weights and compares how they learn. **Coach-735 enters only after training ends.** No saved actor, demonstration, observation statistics or optimizer state from another robot enters a learner.

## One overnight run

With the [WSL installation](docs/INSTALL.md) in place, download [Run-EMU-Gen3.bat](Run-EMU-Gen3.bat) and double-click it. The launcher fetches `research/emu-gen3`, uses a clean detached checkout and reuses `~/emu/.venv`. It leaves your working tree and the published actor alone.

On Linux, from a clean checkout with the environment activated, run

```bash
python -u -m scripts.gen3 run
```

The first compilation can be quiet. Each completed block prints the learner, cumulative steps, change in motor weights, falls per thousand frames, target height, measured stair share, continuations per target attempt and throughput. The same command resumes an interrupted revision. The launcher tries to open the results folder in Explorer.

Send **EMU-gen3-summary.zip** from `~/emu-data/studies/gen3-<12-character-commit>/SEND-THIS/`. Keep the parent directory. It contains the models, optimizers and midpoint snapshots. The small ZIP contains the evidence only. The Gen2 browser cannot load these recurrent checkpoints.

### Where the time goes

The target is eight hours of active runtime including compilation, training and exams. This is a soft target. The runner saves after each block, keeps interrupted time between invocations out of the budget and completes matched cycles even if throughput changes. An interruption can cost the last unfinished block or compilation. Reopening a finished revision verifies its archive and reports zero new steps.

Each block runs 16 PPO updates × 64 frames × 1,024 worlds, or **1,048,576 training steps**. The first three blocks include one compilation and two timing samples. All three learners run in rotation. The runner reserves seven minutes plus an allowance for 14 exam panels and revises the common finish using recent block timings. At 21,000 steps/s and five minutes of compilation, the estimate is 175 blocks each (183.5 million steps). The ceiling is 200 blocks each.

Run `python -m scripts.gen3 plan` for other rates. The temporary CPU check, `python -u -m scripts.gen3 smoke`, runs one tiny foundation block per learner and short exams. It cannot measure walking ability.

## One memory design, three reward rules

Every learner uses Long, a 32-unit GRU with trainable retention gates initially biased to 4.5. The actor sees four frames of history and the GRU reads the latest 90 channels. PPO replays whole sequences with gradients spanning 64 frames (1.28 seconds). Memory continues across updates and clears on individual resets. Each block starts fresh physical lives, limiting a continuous walk to 20.48 seconds.

All learners use seed 736 and the same difficulty schedule. They start with identical weights and random streams. Once actions differ, falls and resets can change the routes actually encountered. Compare exposure as well as scores.

| Learner | Change on continuous routes |
| --- | --- |
| standard | Full fall cost and usual command tracking |
| relief | Pay a quarter of the explicit fall penalty. Invalid physics still pays in full |
| progress | Full fall cost plus 45 points per metre of signed world-X displacement, clipped to ±4 cm per frame. Backtracking loses points |

Ordinary worlds retain their normal reward rules. The explicit cost of a fall starts near 135 and drops to 65 after 700 frames. A fall also ends the opportunity to collect future rewards. All three learners retain supported crossing and follow-through rewards. The old fixed destination bonus and special relaxation of forward-speed tracking are off. No controller steers the robot through the obstacle.

## A walk across changing ground

The shared schedule starts on ordinary ground. Continuous routes open after about 13% of the initial estimated depth and ramp to 30% of parallel worlds. The remaining worlds practise commands, recovery, slopes, moderate steps, transitions and control. Each block verifies the actual route allocation, including early resets.

- A new route begins 0.68–1.55 m before its first ledge with a forward command of 0.24–0.44 m/s.
- The height ceiling increases from 8 to 80 mm in 4 mm increments independently of success. About half the first ledges are at the ceiling, a quarter are at 55% of it, and a quarter are descents capped at 55 mm.
- Subsequent one-metre boundaries can rise, drop or stay flush. Seeded slopes and cross-slopes vary smoothly between adjacent tiles, with an envelope up to 10°. Passing a ledge does not reset the walk.
- The generator builds 32 boundaries per route at birth. A rolling two-by-two tile window uses eight physical prisms for collision and the same surfaces for range sensing. Ground beyond the generated profile keeps the last offset. There are no moving stones or deformable materials.

## Reading the evidence

**training.csv** records each block. `attempts`, `approach`, `lead`, `both` and `walk` cover only first ascents at the current ceiling. These count starts, reaching within 10 cm of the edge, upper-surface contact by either foot, contacts by both feet and supported upright progress 35 cm beyond the edge. Starts include lives interrupted by a block boundary.

Across all routes, compare `path_metres`, `path_falls`, `paid_falls`, `up_crossings`, `down_crossings` and `later_crossings` per thousand `path_frames`. The later count measures supported fresh lip crossings at X ≥ 2 m. Before the first obstacle, `before_falls` counts falls more than 10 cm short. After one second of settling, `slow_frames` and `backward_frames` measure near-zero and reverse X speed against `before_frames` using a 0.05 m/s threshold. Slow frames alone cannot establish intent.

**runups.csv** pairs the three final actors and Coach across 32 groups. Each group repeats one starting pose, command and random key with level ground or a 28, 32, 36, 48 or 80 mm rise. The short approach is 14–46 cm. The long one moves the ledge one metre farther away. Contact and walk-away checks move with it. Compare reaching the edge, lead contact, five consecutive contacts per foot, sustained recovery and survival separately. The zero-height condition measures ordinary travel through the same region.

**contrasts.csv** compares each treatment with standard and each final robot with its midpoint and erased-memory versions. **exam.csv** contains the original 384-world panel, **situations.csv** splits it by task, **comparison.csv** compares against Coach and **results.json** records the run budget and counts. Check command accuracy, falls, slip and work alongside climbing. These are single-seed comparisons.

### Held-out walks

The examiner gives every actor the same 384 first lives, 32 per situation, without exploration noise. Walks last up to 640 frames (12.8 seconds). Flat ground, stop and restart, a bend, grades, 40 and 80 mm climbs, a 55 mm drop, rolling ground, rough turns, a turn with a late shove, broken ground and a delayed 80 mm ledge probe different skills. Grades vary in two dimensions. The physical first seam is checked against the requested height. Loose ground, stones and deformable soil remain outside this simulation.

A finish requires survival without turning around, mean support of at least 0.4, bad contact on at most 2% of frames, mean motion of at least 0.12 m/s over the last two seconds and reaching world X of 3.4 m. Starting X ranges from 0.54 to 0.86 m. **A wide detour is allowed.** The examiner separately counts finishes beyond the former 0.75 m lateral limit.

For stop and restart, command compliance replaces the distance threshold. Mean forward speed must reach 0.15 m/s in both moving thirds and mean horizontal speed must stay below or equal to 0.10 m/s during the pause. Turning trials also require mean absolute heading error no greater than 0.30 radians and a measured yaw response in the requested direction. Rough and pushed turns require countersteering.

The dedicated 80 mm walk-away measure requires independent top contacts from both feet, then 51 upright frames beyond the ledge with at least 75 mm more progress and at least 21 supported samples. The robot must survive the walk without turning around. Riser grazes receive no foothold credit.

The study is exploratory. An improvement on one seed needs replication. Nothing here automatically replaces the published policy.
