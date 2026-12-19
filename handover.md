# Gen2 qualification • 20 December 2026

Run **Qualify-EMU-Gen2.bat** once for a frozen comparison without PPO. Keep
`~/emu-data/studies/emu-gen2-a060594d8f36/coach-735.emupolicy` or the original
`results-emu-gen2.zip` in that directory. No checkpoints or teaching files are needed.
The existing training launcher below still runs the training branch.

```bash
cd ~/emu
git fetch --no-tags origin refs/heads/research/emu-gen2-qualification
git show FETCH_HEAD:scripts/run_gen2.sh | bash -s -- --qualify
```

The new study writes report.md, decision.json and results-emu-gen2.zip under
`~/emu-data/studies/qualification-448d542df72e`. Only upload
`SEND-THIS/EMU-qualification-summary.zip`. The full archive stays local. Retry with the same launcher to reuse verified stages.

## Selection evidence from a060594d8f36

The main policy matches 78a261c22487. Each system uses its own springs.
This comparison cannot isolate the contribution of training.

| Test | Main | coach-735 | coach-736 |
|---|---:|---:|---:|
| Broad missions /2048 | 1392 | 1705 | 1567 |
| Trail finishes /384 | 69 | 125 | 113 |
| All three push conditions /128 | 8 | 17 | 10 |
| In lane 40 mm /128 | 0 | 84 | 100 |
| In lane 60 mm /128 | 0 | 15 | 38 |
| In lane 80 mm /128 | 0 | 0 | 2 |

I selected coach-735 for its gains across all six families and the existing
work and saturation checks. Coach-736 missed the saturation limit. Neither
met the stair target. Both training pairs missed at least one school check.

## Held-out review

Use fresh reset blocks and four unseen combinations of signed seams and grades.
Keep the original broad, control, work and crossing checks. For this review I
also require higher controlled finish, pushed finish and triple counts than main
with at least as many survivors. Inspect each route separately. These are
screening criteria and small changes can be noise. The 80 mm gate remains
64/128 in lane with at least one pass in each of four blocks. Only passing both
screens warrants review. A repeat of the same seeds adds no evidence.

No automatic promotion. A release would need the matching spring profile across
training, viewer and export, a new release record and a separate decision on
whether the school reproduces its gains across independent training seeds.

---

# EMU Gen2 • 19 December 2026

## Start one batch

Keep the previous paired study at `~/emu-data/studies/emu-gen2-a69961630b06`. Both demo policy exports, each run’s training_config.json and checkpoints/final.pkl must remain there. The results ZIP alone cannot restore optimizer state. The launcher checks both checkpoint and actor hashes and also looks here for the teaching file.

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

## Uneven terrain school

The [transfer study](https://github.com/mdt733/emu/tree/74cca6208e46c3c41f2eebeac4cd89e51300cb0a) achieved six physical 80 mm crossings in 512 trials. Only three met the lane requirement. Its largest-failure rule picked commitment for every active target at 40 mm and above. The next test asks how well a student keeps walking when terrain and disturbances combine.

- The original demo-735 and demo-736 parents each supply two continuations. All four train 240 updates of 4,096 worlds × 32 frames from 162,004,992 to 193,462,272 steps. Total new work is 125,829,120 steps. Main, both parents and the four students each take 3,456 trials. Matched worlds are correlated.
- Both arms draw combined terrain for 25% of eligible ordinary births. The generator mixes signed changes along both axes, 6–24 mm nominal step scales and 2–8 degree slope envelopes. Academy, reference, clean refresher and designated cross-stair births are excluded. The physical collision surface drives the distance sensor.
- Fixed retains uniform uphill practice. Coach reserves 10% probability per phase on each practice birth. The other half starts on recovery, then targets the highest conditional failure rate every block of at least 32 unassisted attempts per height. Each estimate uses only lives reaching the preceding milestone, at least four observations and two pseudo-counts per outcome. At 75% recovery the unreserved half has no bonus. A target pays at most two points once. Half of height sampling stays uniform, with the rest weighted by failure rate. This comparison tests the coaching package.
- The milestones are forward commitment, upper foot placement, torso transfer with upper contact, two-foot completion and supported forward recovery. Target assignment does not teleport the student. Episodes start on approach and the live actor retains motor control. The same demonstrations, assistance withdrawal based on survival and recovery, and 28/40/48/56/64/80 mm practice grid apply to both arms.
- Each exposure.csv records mixed terrain frames and completed lives along with frame counts assigned to each skill. The archive verifier requires all five skills in coach, zero extra assignments in fixed and real mixed episodes in both. transfer.csv lists unaided outcomes by height. Newly assigned targets stay fixed for that life. The saved recovery snippets are training evidence only.
- With the optional prior study `~/emu-data/studies/emu-gen2-74cca6208e46`, the runner authenticates fixed-735 and fixed-736 from disk or that study’s results ZIP. These archived policies take just the 384 new trails each. Their comparison with the new fixed arm estimates the effect of mixed practice across revisions. No prior training is repeated for them.

## Primary exam

Four routes use the same 32 reset draws at two forward commands (0.30 and 0.41 m/s), each without a push and with either lateral push direction. Each run has one life of 800 frames at 50 Hz. An eight-frame 0.60 N push starts at a predetermined varying time. The same random two-dimensional grade geometry is used for each matched triple. Signed seam heights in millimetres and grade envelopes are listed below.

| Route | First | Second | Third | Grade envelope |
|---|---:|---:|---:|---:|
| Ripple | +9 | −14 | +12 | 4° |
| Descent | −25 | +18 | −20 | 7° |
| Ledges | +26 | −19 | +34 | 5° |
| Broken | −16 | +43 | −31 | 9° |

A controlled finish requires survival, no turn past 90 degrees, ending 400 mm or more beyond the third seam and within 750 mm of the centreline, at least 0.12 m/s mean horizontal speed over the last two seconds, mean support at least 0.40 and bad contact on at most 2% of frames. A robust triple passes all three push conditions. The separate distance count omits the offset, motion and contact gates. Read trails.csv for raw outcomes. Push assignments include early falls before the scheduled push.

To recommend cold-start validation, coach must gain at least 12/384 controlled finishes over fixed, improve on at least three routes and under pushes, retain robust triples, and beat parent and main on finishes. Allow up to seven lost survivals, 40 fewer broad passes, seven fewer recovery passes and 12 fewer controlled 60–80 mm crossings versus fixed. Effort and saturation limits below still apply. Both training seeds must qualify. The isolated stair screen remains a separate diagnostic. The simulator uses rigid one-metre tiles. Loose material, compliant footing and smaller-scale roughness remain open questions.

## Read or resume

Find `~/emu-data/studies/emu-gen2-<first 12 commit characters>/results-emu-gen2.zip`. The archive refreshes after main and each learner. Read report.md and decision.json. Check status.json for complete=true and baseline_only=false. Four new policy exports use the run names, for example coach-735.emupolicy. Each has an exam folder and a training metrics CSV. No policy is automatically promoted.

Rerun the same launcher on the same revision. Each completed policy, checkpoint and exam is verified. A partial job resumes its own checkpoint. If the branch has moved, use the original detached checkout with the saved SHA.

```bash
cd "$HOME/.local/share/emu-gen2/checkouts/$SHA"
"$HOME/emu/.venv/bin/python" -m scripts.gen2 --paired
```

The single-student experiment remains available using the previous [handover](https://github.com/mdt733/emu/blob/0c9f64c230a7b2420133eea6b0c5c04490c2cff9/handover.md). Keep separate output directories.

## Decision before training

[The independent exam](emu/crossing_exam.py) pairs four start distances, two speeds, two lift requests and eight births per condition at 28, 40, 60 and 80 mm. Each seed shares two reset draws across the conditions, so 512 rows are correlated. The seven-second trial requires survival, a clean actuator trace, no reversal, two supported upper samples on each foot and a further 75 mm over one second after reaching 450 mm beyond the edge. That second must remain upright, within 350 mm of the lane centre, free of bad contact and supported for at least 40% of samples. The old strict score is reported separately. Review files identify example worlds by zero-based row within the seed.

The separate versus_main comparisons use these thresholds. They are recorded in source before seeing the student. Read decision.json alongside the raw scores.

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
