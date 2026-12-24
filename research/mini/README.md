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
