# Gen3 · Can difficult banks teach better walking?

The goal is a generalist that follows walking commands over unpredictable terrain. A high step is useful because it exposes weak approaches, poor balance and bad landings. It is one of several tests.

The [released graduate](docs/RELEASE_READINESS.md) is Texture-1701. [See the six-panel comparison](docs/RESEARCH_FINDINGS.md#gen3-valley).

## Run the paired study

On a [configured WSL training PC](docs/INSTALL.md), double-click [Train-EMU-Valley.bat](Train-EMU-Valley.bat). The launcher fetches the research branch and runs the natural-edge study at [8e4284a](https://github.com/mdt733/emu/tree/8e4284aa109105b76ef8795171c54703437b66cb). Reopen the same launcher to resume. A viewer update leaves that study in place.

Use `python -m scripts.gen3 plan` to estimate steps at several throughput rates without starting training.

For a **new** study on Linux, activate the training environment in a clean checkout and run `python -u -m scripts.gen3 valley`. The command uses the checked-out revision. Running it at a different revision creates a different study. The short `valley-smoke` mode checks the wiring on CPU.

| Learner | Shared practice | Difference |
|---|---|---|
| `texture-1701` | Long memory, fine relief, straight and irregular ledges | No raised banks |
| `valley-1701` | Same seed, training budget and lesson rules | Banks rise and get rougher away from the centre |

Both start from random weights with fresh observation statistics and optimizer state. Neither inherits a robot or demonstrations. Coach-735 and an optional locally saved Free-736 serve as comparisons after training. This experiment isolates the change in terrain practice. It cannot establish whether a different memory architecture would train better.

## What to expect

The eight-hour target includes compilation, PPO and exams. Each block collects 64 frames from 1,024 worlds for 16 updates, or **1,048,576 steps**. The runner alternates learners, estimates the remaining rounds from measured throughput and saves after each block. It finishes matched rounds even if that takes longer than expected. An interruption can cost an unfinished block and compilation time.

The console prints cumulative steps, actor weight change, falls, current lessons, terrain exposure and throughput. Look for **Results verified** and the number of new steps. Reopening a completed study checks its archive and reports zero new work.

The pinned Windows study writes to `~/emu-data/studies/gen3-8e4284aa1091-valley/`. Share **SEND-THIS/EMU-gen3-summary.zip**. Keep the parent directory on the training PC. The ZIP contains measurements and replays. The local `.npz` files contain the actual learners needed by [Terrain Lab](docs/PLAYGROUND.md).

## How the lesson changes

Ordinary ground comes first. Route practice opens after about 13% of the initial estimated depth and ramps to 30% of parallel worlds. The other worlds retain command, recovery, transition, slope, step and control practice. Route allocation is checked every block.

A walk starts 0.68–1.55 m before the first ledge with a forward command of 0.24–0.44 m/s. The generator samples 32 boundaries per birth, with some uninterrupted stretches after the first ledge. Grades vary up to 10°. Eight rolling physical prisms supply collision and range geometry. There are no mobile stones.

Each learner starts at 12 mm up and 12 mm down. Each non-flat boundary independently samples a direction and a lesson band.

| Probability | Magnitude |
| --- | --- |
| 35% | 60% of the current level |
| 40% | Current level |
| 20% | 8 mm higher, capped |
| 5% | Challenge level, initially 80 mm up or 55 mm down |

Once a direction passes its previous limit, its challenge level moves to 24 mm above current practice, bounded by its new maximum. A learner can finish without reaching these heights.

After at least 32 exact-level first attempts in a block, a continuation rate of 55% or better advances that direction 4 mm. Below 20% it retreats 4 mm, down to 8 mm. Otherwise it holds. The teacher counts all starts, including retreats and unfinished lives. Only training data affects the next lesson. The two directions and the two learners may progress differently, so compare final results on common exams.

The upper limits are 190 mm up and 120 mm down. Those are limits on the sampler, not measured capabilities. Fine relief begins at 15% of curriculum difficulty and grows to 8 mm at 75%. Valley scales the banks over the same interval.

Both learners encounter approximately 25% straight, 35% angled and 40% curved edges in passage practice. Each new edge can lean either way. Angles range from about 13° to 27° across the middle 60 cm and then level off. Curves vary in phase and wavelength. The offset stays within 150 mm of the nominal edge. The lesson still controls vertical rise and drop.

MJX maps foot centres into the rolling prism grid before collision detection. It transforms the local contact normal, position and penetration back into world coordinates for the solver. This is a local approximation for the 18 mm spherical feet. Range rays solve for the shifted wall intersection. Foot support and walk-away checks use the ledge at each sample’s lateral position. The viewer uses the same shape family on its winding path, so it is a separate test of transfer.

Four out of five passage starts are inside the central metre on average. The other fifth start farther out on either side so even a policy that walks straight experiences the shoulders. Those practice starts contribute to PPO but cannot advance the central step lesson. No steering assistance or new lateral penalty enters training.

The passage reward removes the explicit fall charge on routes. All falls end the life. Invalid physics retains the full penalty. Ordinary commands, including turns and reverse walking, keep their original rewards.

Continuous routes request straight travel along world +X. Multiply 30% of the positive per-frame reward and up to 2.45 points of forward progress by the nonnegative cosine of the heading error. Progress is measured relative to the requested speed and saturates at that speed. Reverse motion costs 2.45 points per unit of speed ratio, capped at four times the requested speed. Negative base rewards and separate physical contact bonuses remain. Facing away earns no positive per-frame tracking reward. There is no lateral position cutoff or forced turn controller.

## Compare the graduates

The verified `SEND-THIS/EMU-gen3-summary.zip` includes six matched exams without steering assistance. Each uses the same 384 starts in the GPU study.

| File | Edges | Fine relief | Banks |
| --- | --- | --- | --- |
| `exam.csv` | Straight | Off | Off |
| `texture.csv` | Straight | 8 mm | Off |
| `edges.csv` | Angled, curved and mixed in separate panels | 8 mm | Off |
| `valley.csv` | Mixed | 8 mm | On |

Compare `geometry`, `relief_mm` and `banks` in `contrasts.csv` for Valley against Texture. To isolate the effect of edge shape, compare the three panels in `edges.csv` with `texture.csv`. To isolate the effect of the banks, compare mixed edges with and without banks. In `training.csv`, `outside_frames` counts passage frames outside the central metre. Divide `returned_frames` by `shoulder_start_frames` for the share of time shoulder starters spend back inside, not a count of unique recoveries.

Read gained and lost trials together. Compare survival, controlled finishes, turn response, effort and recovery as well as high steps. Inspect failures after the first lip. The erased-memory variant tests how much an already trained actor relies on its history. A corrected sensor or a better approach can change a walk even with identical weights.

## Reading the evidence

- **training.csv** records the two levels and the first boundary at each level. The ascent columns are attempts, approach within 10 cm, lead contact, contacts by both feet and supported upright continuation 35 cm beyond the edge. The corresponding descent columns start with `drop_`. Compare `facing_away_frames` with `path_frames` and watch crossings beyond the first obstacle.
- **heights.csv** repeats each of 32 short approaches at −120, −90, −70, 80, 90, 100, 110, 115, 130, 150, 170 and 190 mm. Compare sustained walk-aways, first contacts, turnarounds and survival across heights. These are isolated boundaries.
- **runups.csv** contains 32 matched groups per final actor and Coach. Each repeats a starting pose, command and random key across level ground and 28, 32, 36, 48 and 80 mm rises. Short approaches are 14–46 cm. Long approaches move the obstacle a metre farther away. Positive turn distance means the body was still short of the edge when heading first deviated by 90°. Realignment time measures the wait until heading cosine exceeds 0.9 again. The five-consecutive-contact diagnostic is stricter than the walk-away contact requirement.
- **walks.html** shows the first eight groups sampled at 10 Hz, including unsuccessful attempts. Select a height, approach and birth. Scrub the same instant for all available robots. Dots show sampled supported contacts on the target surface. The original 50 Hz records determine scores.
- **contrasts.csv** compares the paired schools, midpoint snapshots and erased GRU history. **exam.csv** records individual trials, **situations.csv** splits them by task and **comparison.csv** compares against Coach. **results.json** records time, hardware and verified counts.

### Held-out walks

The examiner gives every actor the same 384 first lives, 32 per situation, without exploration noise. Walks last up to 640 frames (12.8 seconds). Flat ground, stop and restart, a bend, grades, 40 and 80 mm climbs, a 55 mm drop, rolling ground, rough turns, a turn with a late shove, broken ground and a delayed 80 mm ledge probe different skills. Grades vary in two dimensions. The physical first seam is checked against the requested height. Loose ground, stones and deformable soil remain outside this simulation.

A finish requires survival without turning around, mean support of at least 0.4, bad contact on at most 2% of frames, mean motion of at least 0.12 m/s over the last two seconds and reaching world X of 3.4 m. Starting X ranges from 0.54 to 0.86 m. **A wide detour is allowed.** The examiner separately counts finishes beyond the former 0.75 m lateral limit.

For stop and restart, command compliance replaces the distance threshold. Mean forward speed must reach 0.15 m/s in both moving thirds and mean horizontal speed must stay below or equal to 0.10 m/s during the pause. Turning trials also require mean absolute heading error no greater than 0.30 radians and a measured yaw response in the requested direction. Rough and pushed turns require countersteering.

The dedicated 80 mm walk-away measure requires independent top contacts from both feet, then 51 upright frames beyond the ledge with at least 75 mm more progress and at least 21 supported samples. The robot must survive the walk without turning around. Riser grazes receive no foothold credit.

The study is exploratory. An improvement on one seed needs replication. Nothing here automatically replaces the published policy.

## Earlier experiments

[The archived notes](https://github.com/mdt733/emu/blob/1e8ba1bf182956c1927afbbec68118d6fbeec9ae/GEN3.md) preserve the Free-736 sensor investigation, replay instructions, delayed progress experiment, height-limit study and texture comparison. Already downloaded Windows shortcuts for those experiments still select the archived code.
