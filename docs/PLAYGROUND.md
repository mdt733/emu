# Watching EMU

| What you want to do | Where to start |
|---|---|
| Watch the last public release | [GitHub Pages](https://mdt733.github.io/emu/) |
| Preview this branch with the reviewed robot | [Local static build](../README.md#watch-first) on port 8767 |
| Compare local Gen3 graduates and Coach | [View-EMU-Gen3.bat](../View-EMU-Gen3.bat) on the training PC |
| Inspect the original Meadow or sensors | **Meadow inspector** in the static build, or the Python viewer below |

## First walk

Press **Walk**. Drag the scene to orbit, scroll to zoom or choose **Side view**. The orange dot on the terrain profile tracks the robot. **Hide foliage** clears the scenery during a walk. **Space** pauses or resumes. A fall stops the walk so you can inspect the landing.

**Follow path** uses the simulated pose to aim 64 cm ahead on the centreline. It requests a turn of up to 0.85 rad/s and backs off the speed on sharp bends. Only the operator commands change. This is a viewer navigation aid with privileged position information. The independent exams never use it.

**Manual** takes over as soon as you drag the stick or press WASD. Up and down request forward and reverse speed. Left and right request yaw. Release to ask for a stop. Watch the live NN inputs in the lower right as the command ramps, and compare them with measured speed and heading. You can switch steering or adjust speed mid-walk. **Straight** requests zero yaw even if the robot drifts. Terrain, trial and actor changes reset the simulation.

**Wild trail** combines independently adjustable hills, fine roughness, bends, grades and sharp ledges. Natural ledges use MuJoCo heightfields sampled every 10 mm along the trail and about 28 mm across it. A lip transitions over one grid cell. Straight across retains independent vertical walls between sections. The render mesh uses the same samples and triangles, and the range sensor casts against the physical fields. The spawn area starts level. Changing roughness leaves the ledge sequence intact. Set Hills and Roughness to zero to isolate slopes and ledges. Rocks and plants are scenery. The carbon rods are drawn thicker for visibility.

## Repeat a difficult ledge

1. Choose **Single kerb**, **Straight**, 1.10 m run-up and 0.36 m/s. Start at 36 mm and select a numbered trial to repeat cadence and sensor noise.
2. Watch the lead foot, the trailing foot and the next second of motion. Try a different run-up before concluding a height is reliable.
3. Return to **Wild trail**. Try a 60 mm rise with hills and roughness at zero. Orbit overhead and switch **Step edges** between straight, angled and curved. **New trail** changes the seed.
4. Increase roughness and restore the banks. The first metre across the path follows the selected difficulty. Outside it the ground rises and grows harder. The lower-right readout shows how far EMU has wandered.

The browser reuses 18 physical heightfields, each 1.25 m long. Travel forward or back to stream new ground. The terrain beneath the feet stays put, and the clock, sensor history and policy memory carry through each change. A fall, reset or leaving the 8 m wide world still ends a walk.

The viewer layers soil grain and dappled colour over the physical surface. Soft shadows follow the robot as elevation changes. Firs, flowers, grass, pebbles and pollen are decorative. **Hide foliage** removes those details during a walk so you can inspect foot placement. The collision surface, sensor readings and policy memory are independent of this switch. The viewer limits paused rendering to 20 frames per second.

## Compare local policies

The Windows launcher uses WSL, the existing Python environment in `~/emu/.venv` and Node 24. It opens [the local lab](http://127.0.0.1:8766/lab.html). Keep its console open. On Linux, with the Python environment active and npm dependencies installed, run the following from the repository root.

```bash
npm run build:lab --prefix emu/viewer_src
python -m scripts.candidate
```

Choose the actor by name and revision. Texture-1701 opens first. Coach-735 is also included. The viewer looks for Valley results at the current revision and the pinned Windows revision. It also offers the preserved Free-736 candidate when present. The trail seed changes the course independently of the training seed. If only one actor is available the selector stays hidden. Keep the original study folder and restart the viewer after training finishes. A summary ZIP cannot restore a policy.

For actors trained by the new study, **Use training targets** loads the final logged ascent and descent levels, roughness and maximum grade. It removes the viewer’s extra hills and keeps the bend and bank sliders available. Older actors without those measurements use manual settings. The viewer is a stress test. Its winding route and sampled terrain differ from the straight training strip and its distribution of challenges.

## Meadow and sensor inspection

The original viewer can load both released policies. With the [Python installation](INSTALL.md) active, choose one command and open [port 8765](http://127.0.0.1:8765/).

```bash
emu viewer showcase/champion.emupolicy --no-open
emu viewer --sensor-lab --no-open
```

The Meadow recycles 225 heightfield tiles. The [panorama](https://github.com/mdt733/meadow/blob/6a56516/skybox.png) ships with the viewer. See [third-party notices](../emu/viewer_src/THIRD_PARTY_NOTICES.md). Scored comparisons come from [matched exams](../GEN3.md#compare-the-graduates).
