# Gen3 · How does a walker learn?

Can a biped learn to balance faster, follow a bend and keep going when the ground changes underfoot? This branch trains independent walkers from random weights and compares how they learn. **Coach-735 enters only after training ends.** No saved actor, demonstration, observation statistics or optimizer state from another robot enters a learner.

## One overnight run

With the [WSL installation](docs/INSTALL.md) in place, download [Run-EMU-Gen3.bat](Run-EMU-Gen3.bat) and double-click it. The launcher fetches `research/emu-gen3`, uses a clean detached checkout and reuses `~/emu/.venv`. It leaves your working tree and the published actor alone.

On Linux, from a clean checkout with the environment activated, run

```bash
python -u -m scripts.gen3 run
```

The first compilation can be quiet. Each completed block prints the learner, cumulative steps, change in motor weights, falls per thousand frames, lesson height ceiling and throughput. The same command resumes an interrupted revision. The launcher tries to open the results folder in Explorer.

Send **EMU-gen3-summary.zip** from `~/emu-data/studies/gen3-<12-character-commit>/SEND-THIS/`. Keep the parent directory. It contains the models, optimizers and midpoint snapshots. The small ZIP contains the evidence only. The Gen2 browser cannot load these recurrent checkpoints.

### Where the time goes

The target is eight hours of active runtime including compilation, training and exams. This is a soft target. The runner saves after each block, keeps interrupted time between invocations out of the budget and completes matched cycles even if throughput changes. An interruption can cost the last unfinished block or compilation. Reopening a finished revision verifies its archive and reports zero new steps.

One block contains 16 PPO updates × 32 frames × 2,048 worlds, or **1,048,576 training steps**. The first three learners each do a real block. The slower of the two warm blocks sets the initial roster. The runner budgets seven minutes plus additional blocks for the exams, targets at least 40 million steps per learner, and caps each at about 180 million. The first three comparisons always run, even if the GPU cannot fit 40 million each. Later rounds use recent median timings to adjust the finish together. The lesson schedule stays tied to the initial depth estimate.

Run `python -m scripts.gen3 plan` for illustrative counts at different throughputs. The CPU integration check, `python -u -m scripts.gen3 smoke`, uses tiny batches and a temporary directory. Its scores are meaningless for walking quality.

## What the school teaches

The learner gets four frames of normal sensor and command history. A 32-unit GRU reads the latest 90 channels. Its output joins the first hidden layer of the motor network. The entire actor, GRU, value network and exploration scale train together. The critic sees the regular four-frame history. PPO shuffles whole worlds and replays their frames in order. Gradients span 32 frames. Hidden state continues across updates within each block and clears independently on each episode boundary.

At each block boundary, all learners receive fresh physical births and empty memory. This limits a continuous training walk to 512 frames (10.24 seconds). The last transition retains its normal value bootstrap. The optimizer, actor, critic, random sampling key and running observation statistics persist. Learners sharing a seed start with paired network draws, physics and sampling streams. Their episode histories can diverge.

Balance and basic commands come first. The standard schedule starts adding terrain around 15% of planned training. Difficulty expands across commands, recovery, slopes, steps, transitions and fine control. There is protected practice on easier ground. Ordinary discontinuities are capped at 45 mm. The dedicated course can reach 80 mm up and 64 mm down. These are lesson ceilings, not claims of mastery. The same eight physical prisms provide collision surfaces and sensor geometry.

### Comparisons in priority order

The first pass uses seed 735. If the GPU has room the same list repeats with seed 736. Only compare arms actually present in the results.

| Learner | Question |
| --- | --- |
| memory | What does a recurrent generalist learn on the standard schedule? |
| reset | What changes when the same network loses its GRU history every frame? |
| paths | Does extra steering and transition practice improve command following? |
| mixed | Does spreading mild steps across other lessons improve transfer? |
| adaptive | Does slowing progression when falls increase help the robot consolidate skills? |
| slow | Does a higher initial GRU retention bias help longer memories form? |
| combined | How do steering practice, mixed terrain and adaptive pacing work together? |
| late | Does delaying uneven terrain until about 29% of training protect the foundation? |

The adaptive schedule uses recent fall rate and upright posture. It can advance, slow down or retreat without consulting exam outcomes. All learners retain the existing physics rewards, balance shaping and PPO safeguards. No demonstration library or separate controller takes over at a stair.

## Reading the evidence

- **training.csv** tracks every block. Compare falls, speed error, posture, support, course exposure, motor and GRU updates, action saturation, PPO divergence and measured throughput at equal step counts. Compare the task difficulty too. Lower falls on easier ground can be misleading.
- **contrasts.csv** pairs different schools within the same seed. Start with the all-situations rows. Positive net counts mean more finishes for the candidate. Negative speed error differences mean closer command tracking.
- **comparison.csv** reports each learner against Coach on the same worlds. Compare memory with reset within a seed to study learning. The erased exam clears an already trained memory policy's history every frame to measure reliance on it. Midpoint snapshots reveal later gains or regressions.
- **situations.csv** separates the twelve situations. Read the gains and losses together. A single extra finish on flat ground should not hide a loss on broken ground.
- **exam.csv** contains individual first lives. Pair rows by world. **results.json** records the revision, active time, calibration, scheduled learners and verified training counts.

### Held-out walks

The examiner gives every actor the same 384 first lives, 32 per situation, without exploration noise. Walks last up to 640 frames (12.8 seconds). Flat ground, stop and restart, a bend, grades, 40 and 80 mm climbs, a 55 mm drop, rolling ground, rough turns, a turn with a late shove, broken ground and a delayed 80 mm ledge probe different skills. Grades vary in two dimensions. The physical first seam is checked against the requested height. Loose ground, stones and deformable soil remain outside this simulation.

A finish requires survival without turning around, mean support of at least 0.4, bad contact on at most 2% of frames, mean motion of at least 0.12 m/s over the last two seconds and reaching world X of 3.4 m. Starting X ranges from 0.54 to 0.86 m. **A wide detour is allowed.** The examiner separately counts finishes beyond the former 0.75 m lateral limit.

For stop and restart, command compliance replaces the distance threshold. Mean forward speed must reach 0.15 m/s in both moving thirds and mean horizontal speed must stay below or equal to 0.10 m/s during the pause. Turning trials also require mean absolute heading error no greater than 0.30 radians and a measured yaw response in the requested direction. Rough and pushed turns require countersteering.

The dedicated 80 mm walk-away measure requires independent top contacts from both feet, then 51 upright frames beyond the ledge with at least 75 mm more progress and at least 21 supported samples. The robot must survive the walk without turning around. Riser grazes receive no foothold credit.

The study is exploratory. An improvement on one seed needs replication. Nothing here automatically replaces the published policy.
