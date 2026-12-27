# Round Rhythm · How fast can Mini walk without losing its footing?

Use [Train-EMU-Pace.bat](https://raw.githubusercontent.com/mdt733/emu/research/mini-round-pace/Train-EMU-Pace.bat) on the existing EMU training PC. The old Mini launcher stays on the earlier experiment. This one fetches research/mini-round-pace into a detached worktree. It checks the SHA-256 of the final Round Rhythm actor before training. If the previous study was moved, restore actor-round-rhythm-2048.npz from its Mini-results.zip to ~/emu-data/studies/mini-gpu-1701-0776215ff0ed/ or supply --parent on Linux.

From this branch in WSL, with the EMU GPU environment active:

```bash
cd research/mini
python check_pace.py
python -u pace.py
```

Use --smoke for a separate CPU-compatible wiring check. A normal run requires a JAX GPU. Reopen the launcher to resume. The run saves each learner every 32 updates in a source-specific directory under ~/emu-data/studies. Leave the large checkpoints there and share **Pace-results.zip**. It contains the baseline measurements, three training histories and the best development snapshot for each arm. Only complete histories have held_out evaluations. A completed rerun reports zero new steps.

## Why a shorter sweep?

The same six servos, round feet and 2 Hz reference remain. A smaller hip pitch oscillation changed forward speed considerably. The change fades in between 0.8 and 1.5 seconds. It is zero at commands up to 0.15 m/s and reaches 10% at 0.20 m/s.

In a preliminary CPU MJX screen with 16 starts per task (seed 40361), both settings completed 16/16 flat walks at a 0.20 m/s command. The original averaged 0.128 m/s and the shorter sweep averaged 0.151 m/s. Across the other eight moving challenges at the same command, completions dropped from 46 to 26 out of 128. That is why this is an experiment on a separate branch. A higher flat speed alone cannot justify promotion.

## What changes during training?

Each learner starts with the same trained actor, critic and exploration parameters and a fresh optimizer. Each gets 75,497,472 more transitions in 576 worlds. The runner rotates learners after each 256 updates, eight times. Console ETA estimates time to the next probe. The first block includes compilation.

| Learner | Hip sweep | Terrain information |
|---|---|---|
| original-sweep | Unchanged | Existing sensors |
| short-sweep | Reduced at speed | Existing sensors |
| preview | Reduced at speed | Four ideal ground-height differences at 4, 8, 12 and 16 cm ahead |

The preview is an upper bound on the usefulness of looking ahead. It samples a simulated height profile along the course, without latency, occlusion or sensor noise. All networks have the same four new inputs with zero initial weights. Blind learners receive zeros. Actor files require the matching sweep and observation settings.

Every learner practises a range of speeds, small rises, drops, grades, uneven strips and a lateral velocity disturbance at 2.4 seconds. The maximum requested speed starts near 0.21 m/s and can reach 0.26 m/s. Flat completion at 0.20 m/s adjusts command range. Completion across eight challenges adjusts terrain difficulty independently. PPO pays extra for advancing both feet and charges for sampled torque above rated. The network can still request peak torque.

## Reading the results

Compare baseline.json (original and trim_only) against each history's final held_out entry. The best policy is chosen on a separate development seed using speed, challenge performance, loading and a penalty for losing easy walks. No model is automatically promoted.

- **normal** requests 0.15 m/s on the challenges. **fast** requests 0.20 m/s on the same starts. The flat tests and standing test repeat across both panels. Each task uses 48 starts.
- **walk** counts seven-second first lives with sustained motion, independent foot support, both feet across the first edge, at least two landings per foot and sufficient distance. **pass** also requires 75% of commanded speed. Standing uses the original 8 cm radius rule.
- **mean_mps** averages the lesser of final body progress and the shared landing marker divided by seven seconds. Incomplete walks contribute zero. This penalizes a fast approach followed by a fall.
- **over** measures the fraction of sampled frames with at least one motor above rated torque. **peak_rms_ratio** is the RMS of those instantaneous maximum motor ratios. Neither establishes safe continuous operation.
- Slopes use ±2°, rises are 3 and 6 mm, the drop is 4 mm and the kick is ±0.05 m/s laterally. Rough and mixed courses use the same physical slabs as the earlier study. Results are paired simulations from one trained parent.
