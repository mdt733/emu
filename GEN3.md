# Gen3 · Can EMU keep walking?

A step is one moment in a walk. This experiment asks whether remembering recent
movement helps EMU handle the next surprise without giving up pace, steering or
the ability to stop. Coach-735 stays frozen. This branch makes no release claim.

## Run the entire study

With the [Gen2 WSL installation](docs/INSTALL.md) in place, download
[Run-EMU-Gen3.bat](Run-EMU-Gen3.bat) and double-click it. The launcher fetches
`research/emu-gen3`, uses a clean detached checkout and reuses
`~/emu/.venv`. It leaves your working tree and the published actor alone.
On Linux, from a clean checkout of this branch with the environment activated, run

```bash
python -u -m scripts.gen3 run
```

The first two simulator compilations can be quiet. Each PPO round prints live
samples, the change in actor weights, simulation rate and a rough time remaining
for that learner. Six learners run sequentially. The same command resumes after
the last fully saved round on the same revision. A completed revision verifies
its archive and explicitly reports zero new training.

The Windows launcher tries to open the results folder in Explorer. Send just
`~/emu-data/studies/gen3-<12-character-commit>/SEND-THIS/EMU-gen3-summary.zip`.
Start with **comparison.csv**. The archive includes paired world results,
training history, timings and six small NumPy adapters. Full optimizer states
stay on the training machine. The adapters require the exact base actor identified
by its SHA-256 and the Gen3 controller. The Gen2 browser cannot load them.

Use `python -m scripts.gen3 plan` for a count or `python -u -m scripts.gen3 smoke`
for a CPU integration check in a temporary directory. Smoke runs end before the
finish line and cannot measure walking quality.

## What changes between learners?

| Learner | Memory beyond Coach's four frames | Training ground |
| --- | --- | --- |
| reset | Cleared every frame | Mixed routes |
| memory | Carried for the walk | Mixed routes |
| single | Carried for the walk | Same first ledge, later vertical discontinuities removed |

Each trains on seeds 735 and 736. Within each seed the learners share initial
weights, birth keys, exploration draws, commands, grade envelopes and pushes.
The single control retains continuous grade changes. A fourth comparison erases
the trained memory learner's hidden state every frame during its exam.
Comparing memory with reset tests the effect of *learning with memory*.
Comparing memory with its erased version tests whether it actually uses history.

Coach still receives its usual 360 inputs. A 32-unit GRU reads only the latest
90 normalized channels. The actor head starts at zero and adds at most 0.15 to
each of six normalized actions before actuator clipping. No terrain label, future
profile or exam flag enters the network. This tests an addition to an existing
walker. It cannot establish whether a new walker can learn from scratch.

Each learner collects 10 batches of 384 worlds × 640 frames, or 2,457,600
simulated steps. The full pilot schedules **14,745,600** training steps plus
benchmarking and exams. The first fall ends learning credit in that world.
The ledger reports usable first-life frames separately. PPO scores the latent
Gaussian before squashing, estimates advantages across the whole remaining
life and trains on shuffled 32-frame sequences with their recorded initial
states. Each batch gets three passes. Memory continues across sequence
boundaries during the walk. Only the gradient stops at those boundaries.

Progress earns credit up to commanded speed. Forward speed and yaw error,
bad contacts and falling cost reward. Staying upright and facing forward help.
There is no lateral position penalty, prescribed foot sequence or stair command
selected by the course generator.

## What counts as evidence?

All candidates face the same 384 held-out births, 32 per situation, without
exploration noise. Every walk lasts up to 12.8 seconds. The twelve situations
cover flat ground, stopping and restarting, a turning command, grades, 40 and
80 mm climbs, a 55 mm drop, rolling ground, rough ground, a push, broken
ground with a push and a delayed obstacle. The last case raises the third
ledge from 60 mm in training to 80 mm in the exam. The standalone 80 mm
step remains in training.

The generator changes signed heights at metre boundaries on the existing
four recycled tiles. Each has two physical prisms. Seeded two-dimensional
grades, approach distance, speed and push timing vary. The simulator checks
the first physical seam against the request. This is still a simplified trail
with no loose stones, holes or deformable soil.

* **Finish** requires surviving without turning around, ending at world X of
  at least 3.4 m, sustained motion in the last two seconds (mean speed at least
  0.12 m/s), mean support at least 0.4 and bad contact on at most 2% of frames.
  Starting X ranges from 0.54 to 0.86 m. A wide detour is allowed.
  Stop-and-restart trials replace the distance threshold with three checks.
  Mean forward speed must reach 0.15 m/s in both moving thirds, and mean
  horizontal speed must stay at or below 0.10 m/s in the middle third.
* **80 mm walk-away** uses the dedicated first-ledge trials. Both feet must
  independently show real top contacts on the first plateau for at least two
  samples each. EMU must continue upright beyond the ledge for 51 frames,
  gain at least 75 mm in that window, show support in at least 21 frames,
  survive the route and avoid turning around. Riser grazes do not count.
* **Quality** includes speed and yaw errors, motion during the stop among survivors, slip,
  positive shaft work and final sideways offset among survivors. Check these
  alongside survival. A short failed walk can consume little energy.
* **Speed** compares warm single and mixed terrain rollouts, then mixed
  rollouts with recurrent data collection. The 85% target compares collection
  with frozen Coach on mixed terrain. Training update time is separate.
  These are single timing samples and a miss is flagged without aborting.

Read paired gains and losses against Coach, then compare the three learners
within each seed. Look for improvements on both seeds and inspect regressions
in situations.csv. Use exam.csv to inspect individual worlds. A finish alone cannot establish command fidelity.
The published Gen2 qualification remains separate and unchanged.
