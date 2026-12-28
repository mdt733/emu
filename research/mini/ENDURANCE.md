# Mini Endurance · Can Preview walk farther on less motor effort?

Use [Train-EMU-Endurance.bat](https://raw.githubusercontent.com/mdt733/emu/research/mini-endurance/Train-EMU-Endurance.bat) on the WSL training PC. It fetches this branch into its own checkout, uses the GPU environment under ~/emu and verifies the selected [Pace](PACE.md) Preview weights before starting. Leave the earlier runs intact. If they have moved, restore best-preview.npz from Pace-results.zip under ~/emu-data/studies/pace-gpu-c5d05239e865/ or supply its path on Linux.

From this checkout with the EMU training environment active:

```bash
cd research/mini
python check_endurance.py
python -u endurance.py
```

Use --smoke for a separate short wiring check. A full run requires a JAX GPU. Each arm has its own resumable checkpoint. Reopen the same launcher to resume an interrupted block from its last save. Changed training code selects a new directory. The console reports new steps, throughput and minutes until the next probe. The first report includes compilation time.

**Return Endurance-results.zip** from the printed folder. It contains baseline.json, a training history per learner and the six selected parameter files at completion. Each history ends with held_out. Keep the larger optimizer and world checkpoints at home. The final message verifies all six reports. A second launch of a finished study reports zero new steps.

## Budget and comparisons

Each learner inherits Preview's actor, critic and exploration scales. The eight additional context inputs start with zero weights. All start with a fresh optimizer, the same random key, six original servos and round feet. One paired seed identifies promising candidates. Replication is needed before drawing broad conclusions.

| Arm | Difference to inspect |
|---|---|
| control | Longer training on the new lessons with ideal terrain preview |
| economy | Control plus a penalty for mean and maximum motor loading and time above rated torque |
| sensor | Control with delayed, noisy preview during practice |
| combined | Both changes together |
| roll | Combined plus a cost on abrupt hip-roll target changes |
| context | Combined plus exponentially averaged body velocities and foot proximity, with a time constant near 0.39 seconds |

The context arm tests a low-cost memory signal. It has no trainable recurrent cell. The roll cost leaves rapid corrections available. Filtering all joints during an early CPU pilot disturbed the inherited gait, so this study keeps the position loop unchanged.

Six arms rotate every 256 PPO updates. Each runs 12 rounds of 576 worlds × 64 frames × 256 updates, totalling 679,477,248 new training transitions across the six. At the previous average throughput, training alone would take about 5.2 hours. Allow extra time for motor logging, 72 probes, compilation and final evaluation. This is a fixed amount of training with no wall-clock cutoff.

## What counts as progress

There are 36 first lives per task. Each lasts up to seven seconds. Flat commands request 0.15, 0.20, 0.24 and 0.30 m/s. The other tasks cover standing, stop and restart, uneven ground, 3/6/10 mm ledges, a 4 mm drop, ±2° slopes, a sideways disturbance, mixed terrain and three consecutive 5 mm rises with 160 mm treads. The last landing must be cleared by both feet. Walking progress is measured conservatively from both body and landing displacement. Failed walks contribute zero speed. A speed pass requires 75% of the requested pace.

The restart task asks for two seconds walking, two seconds stopped and three seconds walking. It allows 0.4 seconds to settle, then requires drift below 80 mm, at least 140 mm before the pause and 280 mm after, plus the usual walk checks. Standing separately requires staying within 80 mm of the start.

Speed and terrain grow or retreat independently. The delayed development panel chooses checkpoints using 35% flat passes, 50% terrain passes and 15% standing/restart passes, minus a penalty for high RMS torque on flat and rough walks. Compare all selected snapshots and Preview on identical held-out starts with ideal and degraded perception. The degraded signal uses four ground differences, a 40 ms delay after initialization, ±1 mm uniform perturbations, 1 mm quantization and an 8% chance of zeroing a packet. This remains a simplified sensor experiment.

## Interpreting the motor data

Motor order is left roll, left pitch, left knee, right roll, right pitch, right knee. Each metric uses every 2 ms physics tick through the first termination. Compare like tasks at similar completion rates. A short failed attempt can look cheap.

- **rms** gives root mean square motor torque divided by rated torque, per motor.
- **over** gives the fraction of active physics ticks above that rating in absolute value.
- **abs_work_J_per_start** integrates absolute joint torque times joint speed, averaged over starts. This is mechanical work at the joint, excluding electrical losses.

In an initial CPU check of the unmodified Preview actor with ideal sensing, 32 flat 0.20 m/s commands (seed 66719) produced about 0.182 m/s of shared landing progress. Both hip-roll motors had higher RMS torque ratios than the corresponding knees. That observation motivates the roll arm. These measurements cannot predict winding temperatures or certify hardware safety. The study does not change the physical design or publish a new champion.
