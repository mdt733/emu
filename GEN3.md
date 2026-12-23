# Gen3 · How high can EMU go?

When the ground changes, can EMU improvise a way across and still follow the operator’s direction? This branch trains independent walkers from random weights and compares how they learn. **Coach-735 enters only after training ends.** No saved actor, demonstration, observation statistics or optimizer state from another robot enters a learner.

## Watch the candidate

![Coach-735 walking in the local Terrain Lab](docs/terrain-lab.webp)

Download [View-EMU-Gen3.bat](View-EMU-Gen3.bat) and double-click it on the training PC. The launcher uses WSL, the existing Python environment and Node 24 with npm. It builds the viewer and opens [Terrain Lab](http://127.0.0.1:8766/lab.html). Keep the console open. No training is required.

Select **free-736** and press **Walk**. Try the same kerb with different approach distances, then try six consecutive risers under **Staircase**. Drag to orbit or select the side view. Adjust the tread between 240 and 1,000 mm. Wild trail varies slopes, rises and drops after the first ledge. The orange dot tracks position on the terrain profile. The route repeats on reset, while sensor noise and cadence can vary.

The viewer drives MuJoCo in the browser with the live recurrent policy. Contacts and the range sensor use the same solid boxes. Rocks and plants are scenery and the carbon rods are drawn thicker for visibility. This is a separate course generator from MJX. The training school still uses metre-long tiles. A single high kerb and a flight of short stairs require different skills.

Either launcher looks for the original study in `~/emu-data/studies/gen3-102a3d2a77b0/`. It validates the training ledger, copies `free-736.npz` and `results.json` to `~/emu-data/candidates/free-736-102a3d2a77b0/` and checks the saved checkpoint against a local SHA-256 digest. The summary ZIP alone cannot restore weights. With no checkpoint the viewer offers Coach and any completed local Round 5 actors. No weights are uploaded.

## One overnight run

With the [WSL installation](docs/INSTALL.md) in place, download [Run-EMU-Gen3.bat](Run-EMU-Gen3.bat) and double-click it. The launcher fetches `research/emu-gen3`, uses a clean detached checkout and reuses `~/emu/.venv`. It leaves your working tree and the published actor alone.

On Linux, from a clean checkout with the environment activated, run

```bash
python -u -m scripts.gen3 run
```

The first compilation can be quiet. Each completed block prints the learner, cumulative steps, change in motor weights, falls per thousand frames, target height, measured stair share, continuations per target attempt and throughput. The same command resumes an interrupted revision. The launcher tries to open the results folder in Explorer.

Send **EMU-gen3-summary.zip** from `~/emu-data/studies/gen3-<12-character-commit>/SEND-THIS/`. Extract **walks.html** from the ZIP and open it locally for a synchronised top-down replay. Keep the parent directory. It contains the models, optimizers and midpoint snapshots. The small ZIP contains the evidence only. The Gen2 browser cannot load these recurrent checkpoints.

### Where the time goes

The target is eight hours of active runtime including compilation, training and exams. This is a soft target. The runner saves after each block, keeps interrupted time between invocations out of the budget and completes matched cycles even if throughput changes. An interruption can cost the last unfinished block or compilation. Reopening a finished revision verifies its archive and reports zero new steps.

Each block runs 16 PPO updates × 64 frames × 1,024 worlds, or **1,048,576 training steps**. The first three blocks include one compilation and two timing samples. All three learners run in rotation. The runner reserves seven minutes plus an allowance for up to 21 exam panels and revises the common finish using recent block timings. At 21,000 steps/s and five minutes of compilation, the estimate is 173 blocks each (181.4 million steps). The ceiling is 200 blocks each.

Run `python -m scripts.gen3 plan` for other rates. The temporary CPU check, `python -u -m scripts.gen3 smoke`, runs one tiny foundation block per learner and short exams. It cannot measure walking ability.

## One reward rule, three learners

All three walkers train from scratch. Each has a 32-unit Long GRU, initial retention bias 4.5 and a four-frame observation history. PPO replays 64-frame sequences in order. Hidden state persists across updates and clears per world on reset. A fresh set of physical births starts each block, limiting a continuous walk to 20.48 seconds.

The command defines how the requested heading changes. The robot estimates its own yaw rate using measured gyro and gravity, starting with zero relative heading error at each birth. Every 20 ms it integrates the difference between requested and estimated yaw rates. Sine and cosine of the resulting error replace two derived shin-load proxies in the newest frame. Raw shin flexion remains available. Absolute simulator heading is used only for rewards and measurements. This is dead reckoning and can drift.

The examiner uses the same sensor calculation. An erased-memory run still receives the heading estimate. Coach retains its original inputs. Earlier Gen3 checkpoints do not share these input semantics.

| Learner | Maximum rise / drop | Purpose |
| --- | --- | --- |
| reference-735 | 80 / 55 mm | Replicate the Free school at its previous limits |
| free-735 | 190 / 120 mm | Change only the limits with the same starting seed |
| free-1701 | 190 / 120 mm | Check an independent seed |

Free-736 finished 364 of 384 held-out walks in Round 4 and walked away from 54 of 64 dedicated 80 mm approaches. Its work per metre was about 26% higher than Coach’s. Keep it as a candidate while checking energy use, recovery, turning and success across seeds. The new exams include it if available.

The Free rule removes the explicit fall charge on routes. All falls end the life. Invalid physics retains the full penalty. Ordinary commands, including turns and reverse walking, keep their original rewards.

Continuous routes request straight travel along world +X. Multiply 30% of the positive per-frame reward and up to 2.45 points of forward progress by the nonnegative cosine of the heading error. Progress is measured relative to the requested speed and saturates at that speed. Reverse motion costs 2.45 points per unit of speed ratio, capped at four times the requested speed. Negative base rewards and separate physical contact bonuses remain. Facing away earns no positive per-frame tracking reward. There is no lateral position cutoff or forced turn controller.

## Continuous terrain at the learner’s level

Ordinary ground comes first. Route practice opens after about 13% of the initial estimated depth and ramps to 30% of parallel worlds. The other worlds retain command, recovery, transition, slope, step and control practice. Route allocation is checked every block.

A walk starts 0.68–1.55 m before the first ledge with a forward command of 0.24–0.44 m/s. The generator samples 32 boundaries per birth, with some uninterrupted stretches after the first ledge. Grades vary up to 10°. Eight rolling physical prisms supply collision and range geometry. There are no mobile stones.

Each learner starts at 12 mm up and 12 mm down. Each non-flat boundary independently samples a direction and a lesson band.

| Probability | Magnitude |
| --- | --- |
| 35% | 60% of the current level |
| 40% | Current level |
| 20% | 8 mm higher, capped |
| 5% | Challenge level, initially 80 mm up or 55 mm down |

Once a direction passes its previous limit, its challenge level moves to 24 mm above current practice, bounded by its new maximum. A learner can finish without reaching these heights.

After at least 32 exact-level first attempts in a block, a continuation rate of 55% or better advances that direction 4 mm. Below 20% it retreats 4 mm, down to 8 mm. Otherwise it holds. The teacher counts all starts, including retreats and unfinished lives. Only training data affects the next lesson. The two directions and the three learners may progress differently, so compare final results on common exams.

## Reading the evidence

- **training.csv** records the two levels and the first boundary at each level. The ascent columns are attempts, approach within 10 cm, lead contact, contacts by both feet and supported upright continuation 35 cm beyond the edge. The corresponding descent columns start with `drop_`. Compare `facing_away_frames` with `path_frames` and watch crossings beyond the first obstacle.
- **heights.csv** repeats each of 32 short approaches at −120, −90, −70, 80, 90, 100, 110, 115, 130, 150, 170 and 190 mm. Compare sustained walk-aways, first contacts, turnarounds and survival across heights. These are isolated boundaries.
- **runups.csv** contains 32 matched groups per final actor and Coach. Each repeats a starting pose, command and random key across level ground and 28, 32, 36, 48 and 80 mm rises. Short approaches are 14–46 cm. Long approaches move the obstacle a metre farther away. Positive turn distance means the body was still short of the edge when heading first deviated by 90°. Realignment time measures the wait until heading cosine exceeds 0.9 again. The five-consecutive-contact diagnostic is stricter than the walk-away contact requirement.
- **walks.html** shows the first eight groups sampled at 10 Hz, including unsuccessful attempts. Select a height, approach and birth. Scrub the same instant for all available robots. Dots show sampled supported contacts on the target surface. The original 50 Hz records determine scores.
- **contrasts.csv** compares the paired height limits, midpoint snapshots and erased GRU history. **exam.csv** records individual trials, **situations.csv** splits them by task and **comparison.csv** compares against Coach. **results.json** records time, hardware and verified counts.

### Held-out walks

The examiner gives every actor the same 384 first lives, 32 per situation, without exploration noise. Walks last up to 640 frames (12.8 seconds). Flat ground, stop and restart, a bend, grades, 40 and 80 mm climbs, a 55 mm drop, rolling ground, rough turns, a turn with a late shove, broken ground and a delayed 80 mm ledge probe different skills. Grades vary in two dimensions. The physical first seam is checked against the requested height. Loose ground, stones and deformable soil remain outside this simulation.

A finish requires survival without turning around, mean support of at least 0.4, bad contact on at most 2% of frames, mean motion of at least 0.12 m/s over the last two seconds and reaching world X of 3.4 m. Starting X ranges from 0.54 to 0.86 m. **A wide detour is allowed.** The examiner separately counts finishes beyond the former 0.75 m lateral limit.

For stop and restart, command compliance replaces the distance threshold. Mean forward speed must reach 0.15 m/s in both moving thirds and mean horizontal speed must stay below or equal to 0.10 m/s during the pause. Turning trials also require mean absolute heading error no greater than 0.30 radians and a measured yaw response in the requested direction. Rough and pushed turns require countersteering.

The dedicated 80 mm walk-away measure requires independent top contacts from both feet, then 51 upright frames beyond the ledge with at least 75 mm more progress and at least 21 supported samples. The robot must survive the walk without turning around. Riser grazes receive no foothold credit.

The study is exploratory. An improvement on one seed needs replication. Nothing here automatically replaces the published policy.
