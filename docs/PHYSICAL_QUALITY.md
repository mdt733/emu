# The H40 robot

EMU is a simulation project. Dimensions, actuator limits and sensor geometry constrain what the learner can do. They do not establish that a physical prototype will behave the same way.

| Property | Gen2 model |
|---|---|
| Neutral hip height | 400 mm |
| Estimated mass | 506 g |
| Feet | Two spheres of radius 18 mm |
| Actuation | Hip roll, hip pitch and knee on each side |
| Servo torque ceiling | 0.980665 N·m per actuator |
| Knee support | Preloaded spring, 150 N/m |
| Depth sensor | 4 × 4 zones, 45° square field of view, tilted 70° down |
| Actor history | Four frames of 90 values, oldest first |

## Why change the spring?

The original spring resisted knee compression as the motors tried to lift a foot. Gen2 uses a longer effective stroke. The model supplies about 0.521 N·m of knee support at zero angle while allowing more travel before force changes substantially. Motor limits and joint ranges stay unchanged. The long equivalent spring length would require a physical mechanism and bench measurements before a hardware build.

The default profile is `h40-spring-only`. The former `h40` profile remains available for comparisons. [Model generation](../emu/physical_variants.py) transforms [the MJCF template](../emu/robot.xml) before simulation. The browser policy embeds the generated model. The examiner refuses a mismatch.

## What the policy can see

A zone estimates range along its centre ray. Feet can obscure the ground. Delay, dropout and noise affect what reaches the learner. The terrain teacher can inspect simulated contacts when scoring a lesson. It cannot pass the answer to the policy as a future step height or a desired joint trajectory.

The training carpet uses eight triangular prisms across four moving tiles. The uneven-route examination tests successive changes of height on graded surfaces. It leaves open questions about loose ground, compliance, sensor calibration and hardware wear.

## Where the surfaces differ

Gen3 adds fine relief and angled or curved ledges to the rolling prisms. Contact near an edge uses a local approximation for a spherical foot. The browser samples a winding path into MuJoCo heightfields. Its rendered surface and contact mesh share the same vertices. Soil shading, loose-looking pebbles and plants do not change the range array or the forces on the robot. Neither model simulates mobile scree.
