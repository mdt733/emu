# Mini · Getting a foothold

Can a 428 g free biped learn to walk on two small cable-driven legs? This branch gives it a 120 g core, a pair of 154 g legs and six position targets. It learns from scratch. There is no test stand, external stabilizer or H40 policy.

## Run on the EMU training PC

Download [Train-EMU-Mini.bat](https://raw.githubusercontent.com/mdt733/emu/research/perfect-leg-mini/Train-EMU-Mini.bat) and double-click it. It fetches this branch in WSL, leaves your working tree alone and uses the existing CUDA environment in ~/emu/.venv. It refuses a full CPU run. Allow time for JAX compilation before the first report. The JAX implementation does not require Warp.

On Linux with the [EMU GPU environment](../../docs/INSTALL.md) active, run these commands from the checkout of this branch.

```bash
cd research/mini
python check_school.py
python -u train.py
```

For a CPU wiring check use **python train.py --smoke** in the training environment. It runs four small updates per learner and exercises all nine courses in a separate folder. A CPU test used MuJoCo and MJX 3.4.0, JAX 0.8.1 and Optax 0.2.9. The mechanical bench environment below lacks the learning dependencies.

**Share Mini-results.zip** from the printed directory under ~/emu-data/studies. It contains midpoint and final actor snapshots for each learner alongside four JSON logs. Keep the four per-learner checkpoints locally. Every 32 updates the runner saves the learner, optimizer, random key, histories and live worlds. Relaunch the same code and seed to resume. A source change creates a separate run. A finished run reports zero new steps. Use --seed 1702 on Linux for a fresh replication.

## What changed after zero finishes

The [first school](https://github.com/mdt733/emu/tree/2e817277bdba8f46c4be45b27d481f285076ac21/research/mini) failed all 2,304 examinations. A falling robot could cover about 16 cm with stationary feet. This study compares four fresh policies with the same seed, motor limits, body and budget.

| Learner | Ground contacts per leg | Motor reference |
|---|---|---|
| round-direct | Original 9 mm radius tip | Loaded stance |
| shoe-direct | Tip plus heel and toe | Loaded stance |
| round-rhythm | Original tip | Alternating knee and hip movement |
| shoe-rhythm | Tip plus heel and toe | Alternating knee and hip movement |

The shoe is a geometry experiment. Two massless spheres extend the contact centres 12 mm ahead and behind the tip in the initial pose. No ankle, spring or external support is added. Rhythm adds a 2 Hz reference to moving commands, ramps up over 0.4 seconds and remains active at evaluation. The network can override it. Run **python control.py** to compare all four with the network output fixed to zero.

The neutral pose and motor target now differ. The original round-foot inverse statics at 20° knee bend give a hip height of 205.61 mm and about 0.03062 Nm per knee. At 80% efficiency and 1.7 Nm/rad position gain, the knee target is 0.02252 radians straighter than the starting joint angle. Both geometries use this common reset. Exploration starts smaller to avoid overwhelming balance with random commands.

Each foot records its last landing position. A progress bonus follows the furthest point reached by the torso and **both** recorded foot placements together. Leaning past stationary feet cannot move this marker. Continuous reward still covers speed, heading and posture, with less credit as the body moves away from the midpoint of the landings. Slip, excessive effort and falls cost points.

## What happens overnight

The runner rotates through four learners every 256 updates. Each gets 2,048 updates × 576 worlds × 64 frames = 75,497,472 transitions. The whole batch totals 301,989,888 transitions. The printed ETA covers the current group of updates. Each geometry compiles separately. Shoe contacts can cost more GPU time.

Every group ends with a development exam. If at least 16 of 64 flat walking trials pass, terrain difficulty increases by a quarter. Below 10% it retreats by a quarter. Otherwise it holds. A learner can spend the entire run on flat ground. Standing trials remain in the mix. At full difficulty, 65% of moving starts sample uneven strips, ±5° slopes, 6 or 12 mm rises, an 8 mm drop or mixed terrain. These five solid slabs have no loose gravel or lateral variation.

## Read the exams

The last **exam** field uses fixed starts separate from the **probe** fields used for teaching. Every category gets 64 first lives with exploration disabled. Standing requires seven seconds within 8 cm. Walking requires survival, over 65 cm of travel, over 48 cm of shared foot and body progress, independent support on each side, repeated landings, both feet beyond the first edge and continued movement with support in the last second. Compare median_seconds, both_relanded, advanced_20cm and median_feet_m when complete walks are scarce. A held stance alone earns zero walking passes.

The four-frame actor sees simulated velocities, gravity, joint feedback, foot proximity, commands and a clock. It has no depth sensor or recurrent memory. Only feet collide. Contact is inferred from proximity. The motor model uses an assumed PD loop and peak torque envelope. over_rated_fraction samples the last substep per frame for any motor above rated load. Hardware safety, actual shoe mass and cable behaviour remain unverified. One paired seed can guide the next test but cannot establish repeatability.

---

# Perfect Leg Mini · Can two small legs carry a robot?

**Worth a walking experiment, especially with a nearly straight stance leg.** The largest uncertainty is how the real transmission behaves under load. This independent MuJoCo model is a feasibility screen, separate from the H40 school. It uses no rail, root stabilizer or external balance torque.

## Run the whole bench

From the repository root in Linux or WSL with Python 3.12, use an isolated environment. No GPU required.

```bash
python3 -m venv ~/.venvs/emu-mini
source ~/.venvs/emu-mini/bin/activate
python -m pip install mujoco==3.4.0 numpy==2.3.5 scipy==1.17.0
cd research/mini
export OPENBLAS_NUM_THREADS=1
python check_bench.py
python bench.py > my-run.csv
```

[Recorded run](results.csv) · [Model, controller and sweep](bench.py)

## What matters for walking

For an assumed 120 g body and a pair of 154 g legs, total mass is 428 g. Estimates below assume 80% knee transmission efficiency. The motor values include the loss. The CSV columns static_knee_Nm and loaded_knee_Nm are joint torques **before** dividing by efficiency.

| Knee bend from straight | Hip height | Motor per knee, standing | Motor under whole vertical load |
|---|---:|---:|---:|
| 15° | 206.9 mm | 0.0288 Nm | 0.0594 Nm |
| 20° | 205.6 mm | 0.0383 Nm | 0.0789 Nm |
| 35° | 199.5 mm | 0.0662 Nm | 0.1364 Nm |
| 50° | 190.3 mm | 0.0927 Nm | 0.1912 Nm |

Compare with roughly 0.0735 Nm rated at 6 V. At 35° two legs can stand, but shifting the full vertical load onto one knee would require about 1.86 times rated torque at the same geometry. At 15° the load fits, with little extension travel left. The whole-load calculation applies a vertical ground reaction through one foot using its Jacobian, retaining link gravity. It ignores lateral equilibrium and stride acceleration. It is a load estimate only.

At 35° the rated controller recovered from both signs of a 0.003 N push for 100 ms. Both 0.01 N directions failed even without torque saturation. Those are tiny forces. An exact initial pose can overstate robustness. The controller tries to stay in place and cannot plan a catch step.

## What the bench measures

The 504 deterministic cases combine three added body masses, six knee bends, two efficiencies, two motor caps and seven fore/aft forces. Each starts from solved double support. The linear quadratic regulator uses exact simulator state and recalculates torque at 50 Hz. MuJoCo integrates at 500 Hz. The test applies force to the body from 0.5 to 0.6 seconds. A pass requires three seconds with hip height above 80% and tilt within 30°, finishing within 5° and 5 mm of nominal upright height, under 0.03 m/s translation, with both feet touching. Saturated is the fraction of physics ticks with any motor clipped. Cases are parameter probes, not independent trials of a learned policy.

## Measurements and assumptions

- [Nikolay Tyulkin’s Perfect Leg](https://github.com/Nikolay-Tyulkin/Perfect-Leg) supplies the 83.8 mm thigh, 125 mm knee-to-tip length, three axes, proximal SCS0009 layout and 154 g total per leg. We conservatively use ±129° knee travel from the [cover clearance study](https://github.com/Nikolay-Tyulkin/Perfect-Leg/blob/main/hardware/README.md#joint-travel). No upstream CAD or media is bundled.
- [Feetech SCS0009 specification, section 5](https://www.feetech.cn/Data/feetechrc/upload/file/20220915/6379883463905538176347522.pdf) gives 0.75 kgf·cm rated, 2.3 kgf·cm stall and 0.10 s per 60° unloaded at 6 V. We assume linear torque loss with motoring speed. Stall is an optimistic bound, unsuitable as a sustained rating.
- Assumptions include 88 mm hip spacing, 9 mm spherical tips, simplified mass distribution, joint damping and inertia, hip limits, floor grip and no self-collision. The assumed 1:1 cable drive scales available knee torque by 80% or 100%. Cable routing, slack, elasticity, hip coupling, servo position response, thermal limits and bus latency remain unmeasured. No H40 springs.
- Next measure the knee angle during a hip sweep at fixed knee command and under reversed load. Fit the transmission and position servo response before introducing noisy sensing and free-base stepping. A new policy needs its own observations and reset posture. The H40 checkpoint and training launchers remain unchanged.
