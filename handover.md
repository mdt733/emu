# EMU Gen2 • 19 December 2026

## Start one batch

The supported school uses the original SHA-verified `targeted-climbs-v1.npz`. It looks in the study, the shared `~/emu-data/studies/_faculty` cache, previous Gen2 study 0c9f64c230a7, Ubuntu Downloads and, with the console launcher, Windows Downloads. The original `specialist-lab-v2-2fe05ec77832` study or its results ZIP in that directory can also supply the file. A missing or altered teaching file stops the batch before expensive work. Keep the verified copy when resuming. The ZIP of Gen2 results omits these teaching arrays.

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

Studio runs at [localhost](http://127.0.0.1:8770/). The console ETA covers the current training stage. Each stage has its own subsequent exams. First compilation can be slow. The console and Studio use the same study directory for a given commit. Running `python -m scripts.gen2 --paired --plan` from a Gen2 checkout prints the exact recipe without touching the GPU. The optional `--baseline-only` ends after all three champion exams.

## Paired school

[Archived A and B evidence](research/gen2/specialist-comparison.csv) comes from Specialist Lab V2 at 2fe05ec7, pulse and stair matrix seed 9890. Both pairs inherited their own 304,611,328-step L parent. In 320 updates, the B treatment with demonstration weight 0.30 finished with 161 and 68 more broad passes than A. On the historical strict 40–80 mm test the gains were 11 and 22 out of 110. These are two training seeds. The 80 mm benefits alone were inconclusive. The newer walkaway exam uses a different test.

The question is whether this benefit transfers to a younger school. The new batch trains two random seeds (735, 736) to 120,061,952 steps and measures each. The base-735 result also gets a historical comparison with 0c9f64c2 at the same age and seed. Multiple things changed between these schools. Only the within-seed continuation comparison isolates replay.

- Both foundations use the archived B physical and teaching settings from birth, including the long-stroke springs, ordinary locomotion, protected recovery practice and delayed stair lessons beginning at 60M. They retain the separate fixed climbing reference set and practice heights 28, 30, 32, 34, 38 and 48 mm. Practice varies clearance, run-up, lateral position and yaw. A saved teacher adjusts forward and upward assistance independently by height, including unaided trials. The actor controls the six motors.
- Each seed supplies its own checkpoint to both continuations. Restore the weights, optimizer, normalizer, curriculum and assistance state. Both start fresh episodes and train another 41,943,040 steps. The solo branch continues ordinary PPO with the adaptive teacher. Demo adds uniform replay of the original 7,944 recorded rows at weight 0.30 throughout the continuation. This replaces the earlier fixed-age withdrawal and phase sampling. Independent exams never apply the teaching force or replay.
- Each policy gets the same 3,072 evaluation worlds. No checkpoint selection uses those scores. Confirm a repeatable direction only if both demo learners add hard crossings without losing broad passes against their solo siblings. Separately require both learners of an arm to pass the original checks against main for a replicated benchmark win. Each family, effort and 80 mm remain visible. Two training seeds are a screen, not a population estimate.

## Read or resume

Find `~/emu-data/studies/emu-gen2-<first 12 commit characters>/results-emu-gen2.zip`. The archive refreshes after main and each learner. Read report.md and decision.json. Check status.json for complete=true and baseline_only=false. Six policy exports use the run names, for example demo-735.emupolicy. Each has an exam folder and a training metrics CSV. No policy is automatically promoted.

Rerun the same launcher on the same revision. Each completed policy, checkpoint and exam is verified. A partial job resumes its own checkpoint. If the branch has moved, use the original detached checkout with the saved SHA.

```bash
cd "$HOME/.local/share/emu-gen2/checkouts/$SHA"
"$HOME/emu/.venv/bin/python" -m scripts.gen2 --paired
```

The single-student experiment remains available using the previous [handover](https://github.com/mdt733/emu/blob/0c9f64c230a7b2420133eea6b0c5c04490c2cff9/handover.md). Keep separate output directories.

## Decision before training

[The independent exam](emu/crossing_exam.py) pairs four start distances, two speeds, two lift requests and eight births per condition at 28, 40, 60 and 80 mm. Each seed shares two reset draws across the conditions, so 512 rows are correlated. The seven-second trial requires survival, a clean actuator trace, no reversal, two supported upper samples on each foot and a further 75 mm over one second after reaching 450 mm beyond the edge. That second must remain upright, within 350 mm of the lane centre, free of bad contact and supported for at least 40% of samples. The old strict score is reported separately. Review files identify example worlds by zero-based row within the seed.

The following are engineering choices for this batch. They are recorded in source before seeing the student. Read decision.json alongside the raw scores.

- Require a gain of at least 10 percentage points across 40–80 mm and positive net crossings in at least three of four seed blocks. Allow at most five points lost at 28 mm.
- Require more broad passes in total, with no non-step family losing more than three percentage points and no more than five points lost in forward heading.
- Allow at most 15% extra positive shaft work per metre of peak forward progress on heading trials and five percentage points extra near-limit torque on honest flat trials. These are simulation proxies for effort.
- Separately flag 80 mm at 64/128 or more with successes in all four blocks. This is an interim target. A single trained seed cannot establish reliable generalisation.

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

## New CPU crossing benchmark

[Raw first-life outcomes](research/gen2/main-crossing-cpu.csv) for the frozen showcase from main at 78a261c2, using original H40. Reproduce using the CPU invocation above with challenge=True. Production repeats this panel on the same GPU as the student.

| Lip | Fell short | Survived short | Any upper foot | Survived | Strict | Walked away |
|---|---:|---:|---:|---:|---:|---:|
| 28 mm | 0 | 0 | 127 | 109 | 20 | 90 |
| 40 mm | 48 | 78 | 2 | 78 | 0 | 0 |
| 60 mm | 121 | 7 | 0 | 7 | 0 | 0 |
| 80 mm | 128 | 0 | 0 | 0 | 0 | 0 |

Each row has 128 trials. Short means the torso never reached the lip. A toe can hit the step earlier. At 28 mm, 52 of the 90 walkaways lacked the old five-frame confirmation on both feet. Other differences include exit distance and alignment. At 40 mm every survivor stayed short. The two upper contacts were in failed episodes. This is why the new school separates approach, transfer and departure.
