# EMU Gen2 • 18 December 2026

## Start one batch

The supported school uses the original SHA-verified `targeted-climbs-v1.npz`. It looks in the study, the shared `~/emu-data/studies/_faculty` cache, Ubuntu Downloads and, with the console launcher, Windows Downloads. The original `specialist-lab-v2-2fe05ec77832` study or its results ZIP in that directory can also supply the file. A missing or altered teaching file stops the batch before expensive work. Keep the verified copy when resuming. The ZIP of Gen2 results omits these teaching arrays.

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

Studio runs at [localhost](http://127.0.0.1:8770/). The training ETA excludes the final exams. First compilation can be slow. The console and Studio use the same study directory for a given commit. Running `python -m scripts.gen2 --plan` from a Gen2 checkout prints the exact recipe without touching the GPU. The optional `--baseline-only` ends after all three champion exams.

## Read or resume a run

Find `~/emu-data/studies/emu-gen2-<first 12 commit characters>/results-emu-gen2.zip`. The first copy contains the baseline. A completed run replaces it with both subjects. Check `status.json` for `complete=true` and `baseline_only=false`. An exception also writes a diagnostic ZIP. A hard power loss can leave only the previous copy.

- Start with `report.md` for matched deltas, then `summary.csv` for cell counts. Counterfactual cells diagnose perception. Only use honest physical/visual matches for capability claims.
- Each actor has `worlds.csv`, `challenge.csv`, `review-*.npz`, `pulse.zip` and `first100.npz`. The trace stores the first 100 frames of the first replicate of seed 62011 in panel order. Mask by `live_before`. Each CSV row includes commands, measured speed, first supported top contact, both feet, traversal, survival and torque saturation. Top contact alone cannot establish a climb.
- `gen2.emupolicy` is the candidate. The original showcase and main branch are unchanged. No automatic promotion.
- Rerun the same revision to reuse verified panels and resume from the latest valid local checkpoint. Incomplete panels restart. Studio Resume uses the selected job commit. If the branch has moved since a console run, use the saved SHA below in the original detached checkout.

```bash
cd "$HOME/.local/share/emu-gen2/checkouts/$SHA"
"$HOME/emu/.venv/bin/python" -m scripts.gen2
```

## Teaching design

One cold PPO learner uses seed 735, 4,096 worlds, 32 frames per update and 916 updates. This matches the showcase step budget. The actor still uses 360 inputs and six outputs. The champion was exported for the original H40. The student uses h40-spring-only. Each exam loads the matching XML. This tests the two complete systems. Isolating the effect of the school alone would require an equal-budget old-school learner on the longer springs. The student starts with random weights. A supervised imitation loss uses the historical observations and actions. Only the live policy controls the motors during practice.

The first 20M steps build ordinary locomotion. As specialists join, 20% of eligible non-athletic CONTROL births practise zero-command balance 180–260 mm from an actual 32–80 mm rise. These receive no Academy ascent credit. Academy allocation ramps from zero at 25M to 8% at 40M and 28% at 60M within specialist allocation. Every Academy birth gets one real step. Distance (180–490 mm), speed (0.25–0.50 m/s) and requested clearance (12/36/60 mm) vary independently. One eighth sample the full ladder through 80 mm throughout. For the remaining random lessons the ceiling grows from 28 to 80 mm over 30–80M steps independently of the old promotion counter.

Academy replaces the cumulative survival and gait rewards. The robot earns signed progress for moving its torso and feet relative to the lip. Retreat costs progress. Each foot pays once on its third supported top sample. The finish needs both feet confirmed, ten upright aligned frames at least 320 mm past the edge and fresh contact with forward motion. A fall costs 22 points. The six-second deadline ends the return. No footfall sequence is required. Other lessons retain their original rewards.

## Recovering the successful sequences

The original Specialist Lab V2 archive has 64 search-assisted climbs at 40/48/60/80/100 mm (20/20/14/9/1 windows). They are teaching examples, never independent passes. The source archive has no reverse-trained rows. Each of the 7,944 observation/action pairs was checked against the matching seed, world and selected frame of its original trace. [Contact windows](research/gen2/contacts.csv) give zero-based indices into the teaching file. Lead and transfer use the first and second feet's five-sample confirmations from the original contact trace. End is exclusive. The learner checks the boundaries independently by comparing the overlapping three frames of each adjacent pair of four-frame histories.

| Age | Practice |
|---|---|
| 0–20M | Ordinary PPO foundation with zero imitation weight |
| 20–35M | Ramp imitation to 0.30 by 25M. Sample departures after both feet have supported the robot. |
| 35–50M | Mix departures with first-foot to second-foot transfer |
| 50M onward | Equal sampling of approach, transfer, departure and whole windows across trajectories. Fade imitation from 65M to zero at 100M. |
| 25–80M | Half of Academy births eligible for a brief upward and speed-limited forward force. Start fading at 45M. The other half always practise solo. |
| 25–90M | Up to one quarter of Academy births match nine historical height/speed pairs through 80 mm, starting 220 mm out with 12 mm lift. Fade this share from 60M. |
| 100M to finish | Autonomous practice, no physical aid or imitation loss |

The demonstration curriculum changes sampling order. It does not reset the simulator into historical poses. Live trials start from the ground. Maximum assistance is half the robot weight up and one fifth forward, confined to a region around the seam. It reaches zero by frame 200 or once the body moves 180 mm past the lip. Terrain mass is excluded.

The report splits assigned and solo finishes. An assigned trial may never enter the assistance zone. Force frames track actual nonzero requests. A rollout can straddle a withdrawal point, so audit age uses the start of each update. After recovery the final row per step wins. The independent exams never enable the training environment.

Once the student ZIP is safe, the runner looks for both original B policies and training receipts in the V2 evidence folders. When present and authenticated against the archived hashes they take the same exams. Missing actors are reported in specialists.json. They had a larger budget and provide a same-leg reference, not a causal control. The main verdict remains separate.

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
