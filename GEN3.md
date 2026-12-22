# Gen3 · How does a walker learn?

Can a biped learn to balance faster, follow a bend and keep going when the ground changes underfoot? This branch trains independent walkers from random weights and compares how they learn. **Coach-735 enters only after training ends.** No saved actor, demonstration, observation statistics or optimizer state from another robot enters a learner.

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

Each block runs 16 PPO updates × 64 frames × 1,024 worlds, or **1,048,576 training steps**. The first three blocks include one compilation and two timing samples. All six learners run in rotation. The runner reserves seven minutes plus an allowance for exams and revises the common finish using recent block timings. Each learner tops out at 133 blocks (139,460,608 steps). At 31,500 steps/s with five minutes of compilation, the estimate is 132 blocks each. The longer sequences may change throughput.

Run `python -m scripts.gen3 plan` for other rates. The temporary CPU check, `python -u -m scripts.gen3 smoke`, exercises one seed on tiny batches. Its scores are meaningless for walking quality.

## Three ways to remember

Each design trains from scratch on seeds 735 and 736. The actor gets four frames of sensor and command history. A GRU reads the latest 90 channels and feeds the first motor layer. The critic uses the regular four frames. PPO replays whole sequences in order with gradients spanning 64 frames (1.28 seconds).

| Learner | Active GRU units | Initial retention bias |
| --- | ---: | --- |
| slow | 32 | 3.0, the previous study's promising setting |
| long | 32 | 4.5 to favour longer retention |
| dual | 64 | 32 at 1.5 and 32 at 4.5, with shared recurrent connections |

These biases train along with the weights. All variants use the same array shapes with unused units masked. Compare long with slow to isolate the bias. Dual changes both capacity and initial timescales. Paired seeds share initial draws and sampling streams. Different behaviour will change what each policy experiences.

Memory carries across updates and clears when a world resets. Each block begins with fresh births and empty memory, limiting continuous training walks to 1,024 frames (20.48 seconds). The last transition retains its value bootstrap. Network weights, optimiser, sampling key, observation statistics and teacher state persist.

## How the teacher allocates terrain

Most worlds practise commands, recovery, slopes, transitions, steps and fine control. Ordinary steps are capped at 45 mm. Dedicated uphill practice opens after 15% of the difficulty schedule once a block has fewer than four falls per thousand frames and mean upright alignment above 0.89. Difficulty reaches full scale at about 85% of the initially estimated training depth.

The teacher reserves 15% of worlds across resets at first. It checks actual frame share every block and stops on a mismatch. The target rises to 24% for scarce or difficult attempts, settles at 16% otherwise and drops to 10% when ordinary falls exceed five per thousand. Allocation moves by at most three percentage points per block.

Each reserved world has one full-width ledge. About 70% of births target the current height, 20% rehearse at 65% of it and 10% stretch 8 mm higher, capped at 80 mm. The teacher starts at 8 mm and counts exact-height attempts, including unfinished lives at block boundaries. Each milestone counts once per life.

- **approach** records the body reaching within 10 cm of the edge or farther.
- **lead** and **both** record actual upper-surface contacts by either foot and then both feet, in any order. A sideways detour is fine.
- **walk** requires both contacts and an upright, supported sample at least 35 cm past the edge. The held-out walk-away exam below demands sustained recovery.

With at least 64 attempts, 50% reaching both contacts and 38% continuing earns a 4 mm increase. Below 20% leading contacts, 12% both or 6% continuing, the teacher backs off 4 mm. Otherwise it holds. The range is 4–80 mm. Each learner advances independently using training evidence alone.

## Reading the evidence

- **training.csv** tracks every block. Compare falls, speed error, posture, support, course exposure, motor and GRU updates, action saturation, PPO divergence and measured throughput at equal step counts. Compare the task difficulty too. Lower falls on easier ground can be misleading.
- **contrasts.csv** pairs different schools within the same seed. Start with the all-situations rows. Positive net counts mean more finishes for the candidate. Negative speed error differences mean closer command tracking.
- **comparison.csv** reports each learner against Coach on the same worlds. The erased exam clears an already trained memory policy's history every frame to measure reliance on it. Midpoint snapshots reveal later gains or regressions.
- **situations.csv** separates the twelve situations. Read the gains and losses together. A single extra finish on flat ground should not hide a loss on broken ground.
- **exam.csv** contains individual first lives. Pair rows by world. **results.json** records the revision, active time, calibration, scheduled learners and verified training counts.

### Held-out walks

The examiner gives every actor the same 384 first lives, 32 per situation, without exploration noise. Walks last up to 640 frames (12.8 seconds). Flat ground, stop and restart, a bend, grades, 40 and 80 mm climbs, a 55 mm drop, rolling ground, rough turns, a turn with a late shove, broken ground and a delayed 80 mm ledge probe different skills. Grades vary in two dimensions. The physical first seam is checked against the requested height. Loose ground, stones and deformable soil remain outside this simulation.

A finish requires survival without turning around, mean support of at least 0.4, bad contact on at most 2% of frames, mean motion of at least 0.12 m/s over the last two seconds and reaching world X of 3.4 m. Starting X ranges from 0.54 to 0.86 m. **A wide detour is allowed.** The examiner separately counts finishes beyond the former 0.75 m lateral limit.

For stop and restart, command compliance replaces the distance threshold. Mean forward speed must reach 0.15 m/s in both moving thirds and mean horizontal speed must stay below or equal to 0.10 m/s during the pause. Turning trials also require mean absolute heading error no greater than 0.30 radians and a measured yaw response in the requested direction. Rough and pushed turns require countersteering.

The dedicated 80 mm walk-away measure requires independent top contacts from both feet, then 51 upright frames beyond the ledge with at least 75 mm more progress and at least 21 supported samples. The robot must survive the walk without turning around. Riser grazes receive no foothold credit.

The study is exploratory. An improvement on one seed needs replication. Nothing here automatically replaces the published policy.
