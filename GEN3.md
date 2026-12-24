# Gen3 · How high can EMU go?

When the ground changes, can EMU improvise a way across and still follow the operator’s direction? This branch trains independent walkers from random weights and compares how they learn. **Coach-735 enters only after training ends.** No saved actor, demonstration, observation statistics or optimizer state from another robot enters a learner.

## Check Free-736 before promotion

On the PC that trained Free-736, double-click [Audit-EMU-Gen3.bat](Audit-EMU-Gen3.bat). This needs the original checkpoint, WSL GPU environment and Node 24. It runs the MJX exam, then runs the viewer’s actual MuJoCo WebAssembly, sensors and control loop in Node without rendering. No policy is trained. The console prints the results and opens the folder containing **EMU-transfer-audit.zip**. Its two files are a readable summary and trial-level CSV. Checkpoints and full observations stay out of the ZIP.

The comparison uses 32 starts per condition for both Coach-735 and Free-736. Each MJX start supplies its pose, joint speeds, commands, phase and cadence to the browser test. The environments use independent sensor noise, different collision representations and different fall detectors. The viewer uses solid boxes, while MJX uses rolling triangular prisms. The shared endpoint requires survival to 12.8 seconds, no turnaround and finishing at least 75 cm beyond the edge. The stricter MJX foot contact and walk-away check is reported separately.

- **Archive** repeats the long flat and 80 mm approaches. If the original Round 4 `runups.csv` remains available, the report counts changed verdicts.
- **Random** uses sampled exam starts at the viewer’s 1.10 m approach and 0.36 m/s command. **Viewer** starts moving at that speed at phase zero. **Slow** lowers only the scheduled gait frequency by 0.75 Hz relative to Viewer. MJX also has small world-indexed measurement errors.
- **Old**, **Depth**, **Fixed** and **History** compare the old sensor rules, the depth correction alone, all corrections and all corrections with the first four-frame history copied from MJX. The actor parity check compares the first 16 available actions on identical inputs. Subsequent motion is closed-loop in each engine.

### What went wrong at the edge

When the range array sees both ground levels, fitting one plane can fail. MJX still estimates depth from steep central rays. The browser used that fallback internally for velocity but sent zero depth to the policy. It also ignored the age of delayed range samples when estimating confidence. The corrected viewer preserves usable depth, reports unreliable slope separately and uses both sensor ages.

In a local CPU MJX and Node WASM check with **Coach-735**, these were the results for the moving start, aggregated over 32 cadences per height.

| Height | Old viewer | Depth fix alone | Corrected viewer | MJX |
| --- | ---: | ---: | ---: | ---: |
| Flat | 32 | 32 | 32 | 32 |
| 36 mm | 0 | 32 | 32 | 32 |
| 80 mm | 0 | 2 | 0 | 0 |

At 80 mm, 21 corrected viewer trials survived without completing the task. On the separate archive starts, Coach managed one 80 mm walk-away in the original GPU study and zero in the CPU rerun. Fourteen survival verdicts differed. These comparisons are sensitive to the simulation setup. Free-736 needs its own results.

## Watch the candidate

![Coach-735 walking in the local Terrain Lab](docs/terrain-lab.webp)

Download [View-EMU-Gen3.bat](View-EMU-Gen3.bat) and double-click it on the training PC. The launcher uses WSL, the existing Python environment and Node 24 with npm. It builds the viewer and opens [Terrain Lab](http://127.0.0.1:8766/lab.html). Keep the console open. No training is required.

Select **free-736** and press **Walk**. Try the same kerb with different approach distances, then try six consecutive risers under **Staircase**. Drag to orbit or select the side view. Adjust the tread between 240 and 1,000 mm. Wild trail varies slopes, rises and drops after the first ledge. The orange dot tracks position on the terrain profile. Select a numbered trial to repeat the cadence and sensor noise, or leave them random. Use **Straight**, **Single kerb**, 1.10 m and 0.36 m/s to investigate the Viewer rows. Trial 1 corresponds to CSV group 0. Small numerical differences can change a trajectory.

**Follow path** uses the simulated pose to aim 64 cm ahead on the centreline. It requests a turn of up to 0.85 rad/s and backs off the speed on sharp bends. Only the operator commands change. This is a viewer navigation aid with privileged position information. The independent exams never use it.

**Manual** takes over as soon as you drag the stick or press WASD. Up and down request forward and reverse speed. Left and right request yaw. Release to ask for a stop. Watch the live NN inputs in the lower right as the command ramps, and compare them with measured speed and heading. You can switch steering or adjust speed mid-walk. **Straight** requests zero yaw even if the robot drifts. Terrain, trial and actor changes reset the simulation.

**Wild trail** combines independently adjustable hills, fine roughness, bends, grades and sharp ledges. Natural ledges use MuJoCo heightfields sampled every 10 mm along the trail and about 28 mm across it. A lip transitions over one grid cell. Straight across retains independent vertical walls between sections. The render mesh uses the same samples and triangles, and the range sensor casts against the physical fields. The spawn area starts level. Changing roughness leaves the ledge sequence intact. Set Hills and Roughness to zero to isolate slopes and ledges. Rocks and plants are scenery. The carbon rods are drawn thicker for visibility.

In the previous finite viewer (e77cece), on seed 736 with the default 36 mm first rise, 35 mm hills, 10 mm roughness, 24 cm bends and 4° grade setting, Coach-735 completed eight 12-second simulations in each mode without falling. Mean absolute lateral error fell from 27.4 cm in Straight to 4.7 cm in Follow path. Mean forward distance changed from 3.59 to 3.51 m. This checks the viewer controller on trials 1–8 at 0.36 m/s. It says nothing about whether Free-736 has improved.

Either launcher looks for the original study in `~/emu-data/studies/gen3-102a3d2a77b0/`. It validates the training ledger, copies `free-736.npz` and `results.json` to `~/emu-data/candidates/free-736-102a3d2a77b0/` and checks the saved checkpoint against a local SHA-256 digest. The summary ZIP alone cannot restore weights. With no checkpoint the viewer offers Coach and any completed local Round 5 actors. No weights are uploaded.

## Endless Wild trail

The browser reuses 18 physical heightfields, each 1.25 m long. Travel forward or back to stream new ground. The terrain beneath the feet stays put, and the clock, sensor history and policy memory carry through each change. A fall, reset or leaving the 8 m wide world still ends a walk.

The viewer layers soil grain and dappled colour over the physical surface. Soft shadows follow the robot as elevation changes. Firs, flowers, grass, pebbles and pollen are decorative. **Hide foliage** removes those details during a walk so you can inspect foot placement. The collision surface, sensor readings and policy memory are independent of this switch. The viewer limits paused rendering to 20 frames per second.

**Step edges** defaults to Natural mix. Select Angled, Curved or Straight across to repeat the course with one shape. Try a 60 mm rise, no hills and no roughness, then orbit overhead to see where each foot will meet the ledge. The centreline run-up stays fixed when the edge changes. Single kerb and Staircase retain their original straight edges.

The centre metre follows the selected ascent, descent, grade, hills and roughness settings. **Trail banks** adds rising slopes, rougher ground and shelves on both sides. Turn it down to zero to repeat the trail without them. The lower-right display reports distance from the centreline. Changing terrain resets the walk.

For actors trained by the new study, **Use training targets** loads the final logged ascent and descent levels, roughness and maximum grade. It removes the viewer’s extra hills and keeps the bend and bank sliders available. Older actors without those measurements use manual settings. The viewer is a stress test. Its winding route and sampled terrain differ from the straight training strip and its distribution of challenges.

## Overnight study with raised banks

Download [Train-EMU-Valley.bat](Train-EMU-Valley.bat) or run `python -u -m scripts.gen3 valley`. This is an independent eight-hour target. No earlier run is required. The Windows Valley launcher stays on 8e4284a so viewer updates preserve the existing study directory. The original Windows texture launcher remains pinned to e77cece so it can resume the earlier experiment.

Both long-memory policies learn from scratch with seed 1701, the same passage starts and the same texture ramp to 8 mm. Each advances its own ascent and descent levels. Texture-1701 is the control. Valley-1701 adds banks on passage terrain as fine texture ramps up. The central metre keeps the normal curriculum. Beyond it the bank adds 90 mm of lift over the first metre and 145 mm per metre thereafter, plus seeded shelves. Fine relief grows to 18 mm. The same physical vertices and fine surface shape contacts, clearance checks and sensor readings. MJX continues to recycle eight prisms throughout each timed episode.

Both learners encounter approximately 25% straight, 35% angled and 40% curved edges in passage practice. Each new edge can lean either way. Angles range from about 13° to 27° across the middle 60 cm and then level off. Curves vary in phase and wavelength. The offset stays within 150 mm of the nominal edge. The lesson still controls vertical rise and drop.

MJX maps foot centres into the rolling prism grid before collision detection. It transforms the local contact normal, position and penetration back into world coordinates for the solver. This is a local approximation for the 18 mm spherical feet. Range rays solve for the shifted wall intersection. Foot support and walk-away checks use the ledge at each sample’s lateral position. The viewer uses the same shape family on its winding path, so it is a separate test of transfer.

Four out of five passage starts are inside the central metre on average. The other fifth start farther out on either side so even a policy that walks straight experiences the shoulders. Those practice starts contribute to PPO but cannot advance the central step lesson. No steering assistance or new lateral penalty enters training.

The verified `SEND-THIS/EMU-gen3-summary.zip` includes six matched exams without steering assistance. Each uses the same 384 starts in the GPU study.

| File | Edges | Fine relief | Banks |
| --- | --- | --- | --- |
| `exam.csv` | Straight | Off | Off |
| `texture.csv` | Straight | 8 mm | Off |
| `edges.csv` | Angled, curved and mixed in separate panels | 8 mm | Off |
| `valley.csv` | Mixed | 8 mm | On |

Compare `geometry`, `relief_mm` and `banks` in `contrasts.csv` for Valley against Texture. To isolate the effect of edge shape, compare the three panels in `edges.csv` with `texture.csv`. To isolate the effect of the banks, compare mixed edges with and without banks. In `training.csv`, `outside_frames` counts passage frames outside the central metre. Divide `returned_frames` by `shoulder_start_frames` for the share of time shoulder starters spend back inside, not a count of unique recoveries.

Run `python -m scripts.gen3 valley-smoke` for a short CPU wiring check only.

## Original texture experiment

Run [Train-EMU-Texture.bat](Train-EMU-Texture.bat) or use `python -u -m scripts.gen3 texture` from a clean checkout. The existing Round 5 launcher remains pinned. The new study targets eight hours including compilation and exams. It trains two long-memory policies from the same random initialization. Both keep the continuous passage school and adaptive ledge progression. Free-1701 uses the original ground. Texture-1701 introduces relief in passage worlds after the first 15% of curriculum difficulty, reaching 8 mm at 75%. Other worlds retain the original contact model.

MJX keeps the original moving prisms. It samples seeded noise on 100 mm and 36 mm lattices at the feet, body clearance checks and range rays. At each physics substep the local slope and depth change the contact plane before solving forces. The fine relief tapers to zero at tile walls to preserve the exact step. This approximates the viewer’s fine texture. The viewer uses a sampled grid and broader hills, and the two simulators do not reproduce identical terrain. Neither simulates loose stones.

The regular exam and a second 8 mm version use matched worlds without steering assistance. In `SEND-THIS/EMU-gen3-summary.zip`, compare `contrasts.csv` at both relief levels, `exam.csv` and `texture.csv` for individual outcomes, and `training.csv` for actual texture settings and PPO updates. The viewer picks up both trained actors after completion on this revision. A small CPU wiring check is available with `python -m scripts.gen3 texture-smoke`.

## Optional delayed progress experiment

Run `python -u -m scripts.gen3 recovery` in the GPU environment to compare Free and Recover from the same seed 1701. This is a separate study under a directory ending in `-recovery`. Both use the extended school. Recover holds 70% of positive route progress for 20 frames (0.4 seconds). To collect it, the robot must make another 40 mm of net progress, finish upright and clean, and have six clean, supported samples in the window. Either foot can provide support. A terminal fall clears pending credit and cancels that frame’s positive forward payment. Sparse contact bonuses are unchanged so this tests one change. Short CPU tests verified training and resume only. This treatment is experimental.

## One overnight run

With the [WSL installation](docs/INSTALL.md) in place, download [Run-EMU-Gen3.bat](Run-EMU-Gen3.bat) and double-click it. The launcher fetches `research/emu-gen3` and keeps Round 5 on its original commit `c97363d5e1ef` for resumability. It uses a clean detached checkout and reuses `~/emu/.venv`. It leaves your working tree and the published actor alone.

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
