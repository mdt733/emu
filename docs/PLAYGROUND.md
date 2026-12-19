# Watching EMU

The [hosted playground](https://mdt733.github.io/emu/) is deployed separately. To see the exact actor in your checkout, start the local viewer.

```bash
cd ~/emu
source .venv/bin/activate
emu viewer showcase/champion.emupolicy --no-open
```

Open [localhost on port 8765](http://127.0.0.1:8765/). The viewer rebuilds stale assets with npm. A first build may take a moment. To watch your own graduate, substitute the exported policy path printed at the end of training.

## Three things to try

- **Meadow.** Walk across a slope, then reverse the direction. Watch for gradual sideways drift even when EMU stays upright.
- **Step up.** Try 28, 40, 60 and 80 mm with different run-ups. The second foot and the first few strides after landing tell you more than a single frame above the lip.
- **Depth inspection.** Check when a swinging foot masks the ground. Run `emu viewer --sensor-lab --no-open` for geometry inspection without the trained policy.

The browser uses CPU MuJoCo and local inference. The Meadow recycles 225 heightfield tiles. Training uses a smaller moving window of convex prisms. An interesting browser run is a useful lead for an experiment. Reported scores come from the [fixed examinations](RESEARCH_FINDINGS.md).

The [Meadow panorama](https://github.com/mdt733/meadow/blob/6a56516/skybox.png) ships with the viewer. Trees, mountains and flowers are scenery. See [third-party notices](../emu/viewer_src/THIRD_PARTY_NOTICES.md).
