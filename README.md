# EMU · Learning to walk on uneven ground

**Round Rhythm research** · [Faster walking and recovery](research/mini/PACE.md) · [Windows GPU launcher](https://raw.githubusercontent.com/mdt733/emu/research/mini-round-pace/Train-EMU-Pace.bat)

EMU is a simulated biped with six servos, spring-loaded knees and two round feet. Its hips stand 40 cm above the ground. When the left foot meets a ledge before the right, can the robot adjust its next stride and keep following you?

[Open the published playground](https://mdt733.github.io/emu/) · [Try Terrain Lab locally](#watch-first) · [Train a learner](docs/INSTALL.md) · [Explore the code](docs/README.md)

![Texture-1701 approaching a curved step on the woodland trail in Terrain Lab](docs/terrain-lab.webp)

**Published controller · Texture-1701.** This Gen3 walker uses a recurrent neural network to remember recent movement. It learned from scratch in 209,715,200 simulation steps. The [release record](docs/RELEASE_READINESS.md) identifies the exact checkpoint and browser export.

Texture completed 2,078 of 2,304 simulated missions across six terrain conditions. Coach-735 finished 1,697 on the same starts. Texture also walked away from six of 32 isolated 190 mm steps. Repeated staircases remain unproven. [See the results and tradeoffs](docs/RESEARCH_FINDINGS.md#gen3-valley) or [read the training recipe](GEN3.md).

## Watch first

For a local copy of the Pages site, use Python 3.10+ and Node 24 in this checkout. The browser runs MuJoCo and the neural network locally. This preview needs no GPU training environment.

```bash
python3 scripts/prepare_showcase.py --policy showcase/champion.emupolicy --source-commit "$(git rev-parse HEAD)"
npm ci --prefix emu/viewer_src
npm run build --prefix emu/viewer_src
python3 -m http.server 8767 --bind 127.0.0.1 --directory emu/viewer_src/dist
```

Open [Terrain Lab](http://127.0.0.1:8767/) and press **Walk**. Drag the stick or use WASD to take over. Try the same numbered trial with **Straight** and **Follow path**. The latter supplies steering from the simulated position. The unassisted exams give a better measure of the robot’s own control.

Use the [viewer guide](docs/PLAYGROUND.md) to load local graduates, inspect sensors or repeat a difficult approach.

## How we judge a walk

Getting the torso over an edge is easy to mistake for a climb. The Gen3 examiner looks for both feet on top, continued upright motion and survival through the rest of the walk. A sideways detour is allowed. We also measure turning, speed control, stopping, recovery and effort.

In its [original qualification](docs/RESEARCH_FINDINGS.md), Coach-735 stayed upright on 373 of 384 uneven routes and finished 99 under the old lane rule. It completed zero of 128 in-lane 80 mm climbs. Gen3 uses different tests. To compare generations, run them on the same starts under the same scoring rules.

## Inside the school

[The training guide](docs/CORE_SKELETON.md) follows the observations, the six motor commands and the feedback that changes the policy. MuJoCo simulates the robot. JAX and MJX let PPO collect experience in thousands of parallel worlds.

- [Gen3 Valley](GEN3.md) tests recurrent memory and terrain practice in a paired overnight study.
- [Gen2 reproduction](docs/INSTALL.md#gen2-training) trains one learner through balance, replay and targeted coaching.
- [Checks and release review](docs/MAINTENANCE.md) cover local builds, validation and manual deployment.

All reported results are simulations. [Robot and sensor assumptions](docs/PHYSICAL_QUALITY.md) matter when interpreting them.
