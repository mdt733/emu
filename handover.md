# EMU Gen2 • 18 December 2026

## Start one batch

Windows with the existing WSL Ubuntu installation and CUDA environment at `~/emu/.venv` can run [Run-EMU-Gen2.bat](Run-EMU-Gen2.bat). Keep the console open. It fetches Gen2, leaves the existing branch alone, creates a clean detached worktree and opens the results directory in Explorer on exit. The default WSL distribution must be the one containing EMU.

The same launch from WSL works from any branch of the existing repo.

```bash
cd ~/emu
git fetch --no-tags origin refs/heads/research/emu-gen2
git show FETCH_HEAD:scripts/run_gen2.sh | bash -s
```

For Studio, use the Gen2 version of the UI and choose **Get update & run**. Use just one launcher. An older Studio instance follows its old channel.

```bash
cd ~/emu
git fetch --no-tags origin refs/heads/research/emu-gen2
git show FETCH_HEAD:scripts/start_studio_wsl.sh | bash -s
```

Studio runs at [localhost](http://127.0.0.1:8770/). The training ETA excludes the final exams. First compilation can be slow. The console and Studio use the same study directory for a given commit. Running `python -m scripts.gen2 --plan` from a Gen2 checkout prints the exact recipe without touching the GPU. The optional `--baseline-only` ends after both champion exams.

## Read or resume a run

Find `~/emu-data/studies/emu-gen2-<first 12 commit characters>/results-emu-gen2.zip`. The first copy contains the baseline. A completed run replaces it with both subjects. Check `status.json` for `complete=true` and `baseline_only=false`. An exception also writes a diagnostic ZIP. A hard power loss can leave only the previous copy.

- Start with `report.md` for matched deltas, then `summary.csv` for cell counts. Counterfactual cells diagnose perception. Only use honest physical/visual matches for capability claims.
- Each actor has `worlds.csv`, `pulse.zip` and `first100.npz`. The trace stores the first 100 frames of the first replicate of seed 62011 in panel order. Mask by `live_before`. Each CSV row includes commands, measured speed, first supported top contact, both feet, traversal, survival and torque saturation. Top contact alone cannot establish a climb.
- `gen2.emupolicy` is the candidate. The original showcase and main branch are unchanged. No automatic promotion.
- Rerun the same revision to reuse verified panels and resume from the latest valid local checkpoint. Incomplete panels restart. Studio Resume uses the selected job commit. If the branch has moved since a console run, use the saved SHA below in the original detached checkout.

```bash
cd "$HOME/.local/share/emu-gen2/checkouts/$SHA"
"$HOME/emu/.venv/bin/python" -m scripts.gen2
```

## Teaching design

One cold PPO learner uses seed 735, 4,096 worlds, 32 frames per update and 916 updates. This matches the showcase step budget. The actor still uses 360 inputs and six outputs. The champion was exported for the original H40. Both actors use this model, so comparisons with the spring-only research line require care. No inherited weights, replay libraries, residual actions, adaptive scaffold or historical lab selection in the Gen2 training path.

The first 20M steps build ordinary locomotion. As specialists join, 20% of eligible non-athletic CONTROL births practise zero-command balance 180–260 mm from an actual 32–80 mm rise. These receive no Academy ascent credit. Academy allocation ramps from zero at 25M to 8% at 40M and 28% at 60M within specialist allocation. One quarter of Academy births retain the ongoing multi-lip course. Three quarters sample a single 8–80 mm step, with dense coverage around 28 mm. Distance (180–490 mm), speed (0.20–0.50 m/s) and requested clearance (12/36/60 mm) vary independently. The robot must maintain balance after crossing. The 100 mm test is outside the Gen2 single-step practice ladder.

Read [the lesson and panel](emu/gen2.py), [batch runner](scripts/gen2.py), [physics](emu/environment.py) and [independent gates](emu/ppo.py). Earlier experiments and their launch recipes remain available in [the previous handover](https://github.com/mdt733/emu/blob/78700c27158592b1948c1997ff81c7dd9f4ee523/handover.md).

## What the first CPU experiment found

[512 champion trials](research/gen2/champion-cpu.csv) used MJX 3.17.0, JAX 0.12.0, Python 3.12.16 and 350 frames per trial. The production environment remains Python 3.13 and CUDA. Reproduce the CPU panel from a clean Gen2 checkout with the original H40 profile.

```bash
mkdir -p /tmp/emu-gen2-panel
EMU_PHYSICAL_PROFILE=h40 python -c 'from scripts.gen2 import BASE, Path, probe; probe(BASE, Path("/tmp/emu-gen2-panel"), cpu=True)'
```

At a 220 mm start with 12 mm commanded lift, pooling two commands (0.25 and 0.45 m/s) and eight paired starts per command gave the following results. Early failure means a fall by frame 61 with less than 20 mm best forward progress.

| Physical step | Depth shows | Early failures | Survived | Median best advance |
|---|---|---:|---:|---:|
| Flat | Flat | 0/16 | 16/16 | 2,237 mm |
| Flat | 100 mm | 16/16 | 0/16 | 1.6 mm |
| 100 mm | Flat | 0/16 | 0/16 | 512 mm |
| 100 mm | 100 mm | 16/16 | 0/16 | 1.6 mm |

The synthetic depth return alone could destabilise this actor on flat ground. Hiding the real obstacle still led to falls. At the 470 mm start the false 100 mm return still produced zero survivors, despite greater early progress. This is one actor with shared initial conditions. It does not establish why the network reacts this way or explain all failures at 28 mm.

For the next decision, check whether the student stays up in the false-step trials, then whether it transfers both feet and keeps moving on real steps. Check broad command, control, transition, slope, step and resilience alongside these results. One seed cannot establish a general improvement or isolate a single curriculum change. Keep the policy architecture fixed for this batch. Recurrent memory and privileged training remain future experiments.
