# How EMU learned to walk

Imagine the robot gets its head over a ledge and lands on its face. Did that work? **It might earn a little forward reward. It cannot advance the lesson by diving across the lip, and a fall fails the exam.** Those are three separate decisions, made at different times.

This is the school that produced **Texture-1701**. One network handles balance, turning, climbing and recovery. It started with random weights. No one supplied a sequence of leg movements. Coach-735 was a comparison robot. The old supported practice and replay stages belong to Gen2.

![EMU sensors, shared policy and six servos](docs/images/emu-architecture.svg)

## One stride

Every 20 milliseconds the simulator gives the robot 90 numbers. They include the requested motion, readings from the joints and inertial sensors, and a delayed 4 × 4 view of nearby ground. The controller receives four frames together. It has to infer what kind of obstacle lies ahead from those signals. The teacher knows the exact ledge height and the position of each foot, but keeps those answers out of the controller inputs.

Those 360 inputs capture a short slice of movement. A second path through the network updates 32 remembered values from the newest frame. This gated recurrent unit (GRU) can carry information from the approach into the landing. It decides what to retain during training. We have no evidence that any single value means “step height”. Disabling memory in the trained robot cut original-panel finishes from 369 to 243 out of 384.

The network requests six joint positions relative to a home pose. The simulated motors, springs, gravity and contacts determine what actually moves. A rolling strip of ground lets the robot keep walking without clearing its memory. A new life clears it. In the viewer, **Follow path** supplies steering commands from outside the network. **Straight** removes that help.

## Why try the step?

A robot that earns points for standing and loses heavily for falling can find a good reason to park at the lip. On continuous routes we changed what pays.

| Behaviour on a route | Immediate consequence |
|---|---|
| Wait facing forward | Keep 30% of positive base reward and earn no progress points. |
| Move at half the requested speed along the route, facing forward | Add 1.225 progress points per frame. |
| Reach the requested speed | Earn the maximum 2.45 progress points. Going faster adds nothing. |
| Turn away or back up | Heading reduces positive credit to zero at 90°. Moving backwards incurs a separate cost. |
| Transfer onto the new surface and continue | The simulator pays separate bonuses for bilateral transfer and follow-through, worth 6 and 7 points respectively. |
| Fall | The life ends and future rewards disappear. The extra fall charge is zero on valid route simulations. Invalid physics still incurs its penalty. |

Sideways motion can help a climb. There is no lane disqualification. The route pays for progress along world +X, so wandering sideways alone cannot earn progress. Ordinary command practice keeps its own rewards, including for intentionally walking backwards.

## How a better stride spreads

In training, 1,024 simulated robots share the same controller and try slightly different actions. Every 64 frames the learner has 65,536 transitions. A second network, the critic, estimates how much reward to expect from each situation. A landing that goes better than expected can give credit to earlier actions, including the approach.

Proximal policy optimization (PPO) makes actions with better estimated outcomes more likely and discourages worse ones. It clips the incentive for large changes so a lucky attempt has limited influence. The update trains memory as well as motor output. The critic stays in training. The browser only needs the controller and its input normalization.

After 16 updates the runner saves a block of 1,048,576 transitions. It checks that both the action layer and the memory weights changed. Live worlds and memory restart together at the next block. Learned weights, input statistics and optimizer state carry over. Texture completed 200 blocks, or **209,715,200 transitions**.

## Who sets the next height?

Two things change independently. A schedule gradually introduces more varied ground and more route practice. A separate teacher adjusts the height of rises and drops according to what the learner just managed.

For example, suppose the current rise is **36 mm**. The teacher follows the first ledge of each eligible central start at that height. Each life can add one count to each column, even if it crosses a PPO update boundary.

| Example block | Count | What the simulator saw |
|---|---:|---|
| attempts | 40 | The life started. Waiting or retreating still counts. |
| approach | 35 | The body got within 10 cm of the lip or went past it. |
| lead | 31 | One foot made qualifying contact on the new surface. |
| both | 26 | Each foot has made contact, possibly at different times. |
| walk | 22 | After both contacts the body reached at least 35 cm past the edge with support, upright posture and no fall or bad contact on that sample. |

The denominator is **40**. With 22 walks, 55% succeeded, so the next rise is **40 mm**. With 21 it stays at 36 mm. With seven it falls to 32 mm. Fewer than 32 attempts always holds the level. The descent counts have their own decision. These illustrative numbers show why counting only the robots that reached the lip would reward avoidance.

A training walk is recorded once. A later fall does not undo that count. The separate exam requires survival to the end. This is why the teacher can move on while a robot still struggles to string steps together.

## What the ground looks like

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

The upper limits are 190 mm up and 120 mm down. Those are limits on the sampler, not measured capabilities. Fine relief begins at 15% of curriculum difficulty and grows to 8 mm at 75%. Valley scales the banks over the same interval.

Both learners encounter approximately 25% straight, 35% angled and 40% curved edges in passage practice. Each new edge can lean either way. Angles range from about 13° to 27° across the middle 60 cm and then level off. Curves vary in phase and wavelength. The offset stays within 150 mm of the nominal edge. The lesson still controls vertical rise and drop.

MJX maps foot centres into the rolling prism grid before collision detection. It transforms the local contact normal, position and penetration back into world coordinates for the solver. This is a local approximation for the 18 mm spherical feet. Range rays solve for the shifted wall intersection. Foot support and walk-away checks use the ledge at each sample’s lateral position. The viewer uses the same shape family on its winding path, so it is a separate test of transfer.

Four out of five passage starts are inside the central metre on average. The other fifth start farther out on either side so even a policy that walks straight experiences the shoulders. Those practice starts contribute to PPO but cannot advance the central step lesson. No steering assistance or new lateral penalty enters training.

## What to inspect when learning stalls

- **Few attempts** can mean little exposure at the current height. Check the route share and the sampled heights before concluding the robot failed.
- **Many starts, few approaches** suggests checking speed and retreats. Replay the run-up before changing knee torque.
- **Many leads, few bilateral contacts** points to weight transfer. Inspect the trailing foot and body pitch.
- **Many walks, poor exam finishes** warrants watching the next few seconds. Check for late falls, lost heading or failure at the second obstacle.

For Texture the next question is repeatability. It walked away from 30 of 32 isolated 80 mm rises and six of 32 at 190 mm. Free-736 finished more missions when the two 80 mm categories were excluded. A useful next test would vary the spacing between two ledges and record survival after each landing while keeping turn and recovery trials in the exam.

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

## Where the rules live

| Change | Start here |
|---|---|
| Inputs, motor limits and contact bonuses | [Environment](emu/environment.py) |
| Memory, scheduled difficulty and milestone counts | [Gen3 actor and classroom](emu/gen3.py) |
| Heights, sampling and route reward | [Passage](emu/passage.py) |
| Lip shape and local ground texture | [Edges](emu/edges.py) and [relief](emu/relief.py) |
| Learning from sequences | [PPO](emu/ppo.py) |
| Block resets, checkpoints and exams | [Study runner](scripts/gen3.py) |
| Running the trained network in the viewer | [Browser inference](emu/viewer_src/src/long.js) |

## Earlier experiments

[The archived notes](https://github.com/mdt733/emu/blob/1e8ba1bf182956c1927afbbec68118d6fbeec9ae/GEN3.md) preserve the Free-736 sensor investigation, replay instructions, delayed progress experiment, height-limit study and texture comparison. Already downloaded Windows shortcuts for those experiments still select the archived code.
