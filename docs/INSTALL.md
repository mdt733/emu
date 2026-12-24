# Installation and running

## Browser only

For a local demonstration, use [the quick start](../README.md#watch-first). Windows users with Ubuntu in WSL can also run `bash scripts/install_viewer_wsl.sh --branch research/emu-gen3`. That installer uses a separate checkout at `~/emu-viewer-cpu` and serves the viewer on port 8767.

## Training in Ubuntu or WSL2

Use the Linux filesystem, Python 3.13, Git, a recent NVIDIA driver compatible with CUDA 13 and Node 24. The original study used an RTX 4060 Ti with 8 GB VRAM. A smaller batch changes the curriculum schedule and is outside this recipe.

```bash
git clone --branch research/emu-gen3 https://github.com/mdt733/emu.git ~/emu
cd ~/emu
bash scripts/setup_wsl.sh --cuda13 --install-node
source .venv/bin/activate
emu doctor --require-gpu
python -m scripts.gen3 plan
```

Skip the clone on an existing installation. The setup script creates a local environment and builds the viewer. Omit `--install-node` if a suitable Node is already available. For a CPU-only development install use `bash scripts/setup_wsl.sh --viewer-only`.

## Gen3 Valley

[Train-EMU-Valley.bat](../Train-EMU-Valley.bat) starts or resumes the pinned study from Windows. [View-EMU-Gen3.bat](../View-EMU-Gen3.bat) fetches the current viewer separately. Both use detached checkouts and the environment under `~/emu`. The [Valley guide](../GEN3.md) lists the output files and explains the two training arms.

To resume the same Windows study from WSL after the launcher has created its worktree, run the following commands.

```bash
cd ~/.local/share/emu-gen3/checkouts/8e4284aa109105b76ef8795171c54703437b66cb
~/emu/.venv/bin/python -u -m scripts.gen3 valley
```

Keep the existing training process running if it is already active. Starting the command from a newer checkout creates a separate study.

## Gen2 training

The following recipe reproduces the three-stage school behind the published baseline.

```bash
cd ~/emu
source .venv/bin/activate
python -m scripts.school plan
python -m scripts.school run
```

Use `--seed 736` for an independent learner. The default is 735. Repeating the command on the same clean commit resumes saved work. A new commit uses a new directory. Keep the original checkout available to finish interrupted work. Only resume checkpoints produced by a trusted local run.

Training writes to `~/emu-data/studies/gen2-<12-character-commit>-s<seed>/`. The GPU lock prevents two launchers from training simultaneously. Stage receipts protect completed exports. Training concludes with two matched sets of exams. The console distinguishes new and reused stages.

| Output | Purpose |
|---|---|
| `coach-735.emupolicy` | Viewer-ready graduate for the default seed |
| `report.md` and `decision.json` | Human and machine-readable results |
| `SEND-THIS/EMU-qualification-summary.zip` | Compact scores, trial rows, stage receipts and training metrics |
| `runs/` | Local checkpoints, logs and teacher evidence |

## Gen2 Windows shortcuts

With the existing WSL installation at `~/emu`, use [View-EMU-Gen2.bat](../View-EMU-Gen2.bat) to watch or [Run-EMU-Gen2.bat](../Run-EMU-Gen2.bat) to train. Each fetches main into a separate detached worktree. Your checked-out branch remains untouched. If main has advanced, use the matching older worktree to resume a previous run.
