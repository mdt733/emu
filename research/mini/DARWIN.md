# Mini Darwin · Can springs make the small servos viable?

Run [Train-EMU-Darwin.bat](https://raw.githubusercontent.com/mdt733/emu/research/mini-darwin/Train-EMU-Darwin.bat) on the Windows PC with the existing WSL checkout and CUDA environment in ~/emu/.venv. Save the raw link as a .bat file. It fetches this branch into a detached worktree. No previous results, policy files or checkpoints are needed.

On Linux, from this directory with the existing GPU environment active, run `python -u darwin.py`. A different seed such as `--seed 2702` creates a fresh experiment. The default seed is 2701. Use `--smoke` for an isolated CPU wiring test with tiny training blocks and full seven-second exams. A full run refuses a CPU backend.

## What happens overnight

| Stage | World steps | Purpose |
| --- | ---: | --- |
| Foundation | 37,748,736 | Random actor and critic, mostly flat 150 mm/s commands, built-in rhythmic reference |
| Shared search | 528,482,304 | 16 rounds with 12 designs, 48 worlds each. Gradually introduce the Endurance tasks and effort cost |
| Five specialists | 353,894,400 | Each gets 70,778,880 steps from the same final shared network with fresh optimiser state |
| Total | 920,125,440 | Excludes exams |

The actor sees four history frames, delayed terrain preview, eight short-term context signals and ten nominal design values. It controls six servo targets. The reference cadence evolves between designs within 1.3–3.1 Hz and stays fixed during each life. The network can modify the gait through its actions. No previous learner is loaded. A hand-picked roll and knee design, random designs and a fixed 2 Hz unsprung reference start together.

At the foundation boundary and each round end, every design faces the same 12 starts per task across four panels. If no design completes half the flat walks, the next round keeps the population to allow more learning. Otherwise keep the reference and four selections, create six crossover/mutation offspring and sample one newcomer. Existing lives keep their hardware to reset. The shared network and optimiser carry on.

Selection first favours candidates completing at least 75% of flat walks with mean scored speed at least 120 mm/s. The quality score weights flat completion 35%, flat passes 20%, terrain passes 35% and speed 10%. Load combines the worst motor RMS ratio across four equally weighted flat tasks with 0.3 times the worst over-rating duty fraction. From the remaining non-dominated candidates, choose in turn by balance, quality, low load and terrain. Shortfalls use the remaining designs by quality on their frontier. Specialist names describe selection order, not guaranteed capabilities. Zero stiffness is allowed. Every specialist receives identical training objectives and the same random stream. The comparison includes cadence and learned gait as well as springs.

## Mechanical model

Read each exported gene as **roll, pitch, knee** triples followed by **Hz**. Each triple gives free length in mm, stiffness in N/mm and signed angular separation of anchors at joint zero in radians. Each pair of anchors sits 24 and 10 mm from the axis. Right roll reverses the offset. At joint angle q with offset a, length in mm is sqrt(676 − 480 cos(q+a)). A tension-only spring pulls with rate times positive extension. The simulator applies its moment separately from the speed-limited servo every 2 ms. At 50 Hz a position target correction uses the nominal spring torque and modelled servo gain. Rate variation is hidden from the controller.

Free length spans 18–30 mm. Rates are bounded by 3 N/mm and a conservative torque envelope using 34 mm maximum separation and 10 mm lever arm. Even at +10% rate the model bounds spring moment at 0.130 Nm for hips and 0.105 Nm for knees. This static bound cannot guarantee retraction at speed. Training varies rates by up to 8% per joint type, shared left/right. The held-out tests use nominal and up to 10% variation on matched starts with delayed preview in both.

These are ideal massless springs. Anchor clearance, extension limits of actual parts, attachment mass, backlash, electrical consumption and thermal behaviour require separate checks. A simulated low RMS value alone cannot qualify a physical build.

## Reading the result

The console prints cumulative PPO steps, actor change, measured speed and remaining PPO time. Compilation distorts the first ETA. Reopen the same launcher to resume a matching source revision. Every 32 updates it saves live states, parameters, optimiser, RNG, population and generation history. A completed archive reports zero new steps. Each source fingerprint and seed has a separate study directory.

Share **Darwin-results.zip** in the folder opened at completion. It contains five policy files with genes and results.json with the population history and held-out exams. Each full final panel has 36 starts on each of 16 [Endurance tasks](ENDURANCE.md). Failed walks count as zero speed. Inspect per-task RMS, duty above rating and absolute mechanical work alongside walking and terrain success. Stand and restart remain diagnostic. Compare with the unsprung specialist at matched speed before interpreting motor savings. The paired panels and five graduates share a training lineage, so repeat on another seed before treating an advantage as general.

Run `python -m unittest check_darwin check_endurance check_pace check_school` for the fast contracts.
