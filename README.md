# EMU · A little robot learning to walk

**Research branch** · [Gen3 from scratch · Overnight study and one-click training](GEN3.md)

EMU is a simulated biped with a 40 cm hip height, six servos and two small round feet. It has to keep moving to balance. What happens when one foot lands higher than expected, the ground tilts sideways, or a push arrives halfway through a step?

![EMU senses the ground, chooses six motor commands and learns from the resulting motion](docs/images/emu-architecture.svg)

**Gen2** includes the trained **Coach-735** policy, the robot model it learned on and a school for training another robot from scratch. MuJoCo runs the physics. JAX and MJX run thousands of simulated worlds in parallel during training. The browser runs the trained policy locally.

[Watch EMU](docs/PLAYGROUND.md) · [Install](docs/INSTALL.md) · [How the school works](docs/CORE_SKELETON.md) · [Results and limitations](docs/RESEARCH_FINDINGS.md)

## Watch first

With Git, Python 3.10+ and Node 24 installed, run these commands from a fresh checkout. This path needs no GPU or Python machine learning packages.

```bash
python3 scripts/prepare_showcase.py --policy showcase/champion.emupolicy
npm ci --prefix emu/viewer_src
npm run dev --prefix emu/viewer_src -- --host 127.0.0.1
```

Open the local address Vite prints. Try the Meadow, then pick a step-up scene and vary the height. Watch where the second foot lands and which way the robot walks afterwards.

## What changed

On four previously unseen uneven routes, Gen2 stayed upright in **373 of 384 trials**. The earlier robot survived 185. Staying upright was only part of the problem.

| Simulation test | Previous H40 | Gen2 |
|---|---:|---:|
| Broad missions passed | 1,383 / 2,048 | 1,712 / 2,048 |
| Uneven routes finished under control | 54 / 384 | 99 / 384 |
| In-lane 40 mm climbs | 0 / 128 | 95 / 128 |
| In-lane 60 mm climbs | 0 / 128 | 27 / 128 |
| In-lane 80 mm climbs | 0 / 128 | 0 / 128 |

The new robot has longer-travel knee springs. These results compare complete simulated systems. **Lateral drift remains the largest obstacle on uneven ground.** On 260 trials Gen2 met every finish condition except the 75 cm lateral limit. The 80 mm goal remains open.

## Train one learner

After [GPU setup](docs/INSTALL.md), use a clean checkout and run the commands below. The first prints the three resolved configurations. The second starts training and automatically compares the graduate with the published policy.

```bash
source .venv/bin/activate
python -m scripts.school plan
python -m scripts.school run
```

One learner progresses through balance and locomotion, replay of successful climbs, then targeted practice on mixed terrain. The repository includes the [demonstration data](school/targeted-climbs-v1.npz). No previous training directory is needed. The default run uses 4,096 worlds and 193,462,272 environment steps. A new run never overwrites the published actor.

[Code map](docs/README.md) · [Physical model](docs/PHYSICAL_QUALITY.md) · [Release record](docs/RELEASE_READINESS.md) · [Checks and contributions](docs/MAINTENANCE.md)
