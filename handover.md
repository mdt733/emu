# EMU · Release handover

[Coach-735](showcase/champion.emupolicy) is the approved control. [Valley](GEN3.md) produced the selected graduate Texture-1701. The public weights are pending the [verified export](docs/RELEASE_READINESS.md#selected-gen3-successor). The [woodland viewer](docs/PLAYGROUND.md) can be released independently of a change of robot.

## When the training PC finishes

1. Retain the whole `gen3-8e4284aa1091-valley` study directory. Check the verified step count and both learner names in the summary ZIP.
2. Compare the two graduates with Coach on identical starts. Report gained and lost finishes, unsupported landings, turns, stops, recovery, speed error and effort. Check all six terrain panels. Review failures as well as the best replay.
3. Use the same numbered trials in Terrain Lab with **Straight** selected. Inspect both feet and the following strides. Compare short and long approaches before attributing a difference to memory.
4. Freeze the proposed checkpoint and repeat on fresh courses. Distinguish the performance of one actor from evidence across training seeds.
5. Follow the [release checklist](docs/MAINTENANCE.md#changing-the-robot). The Pages build still uses the approved feedforward policy. A local recurrent bundle alone is insufficient for release.

The [pre-cleanup tree](https://github.com/mdt733/emu/tree/1e8ba1bf182956c1927afbbec68118d6fbeec9ae) retains the historical launchers, transfer study and GPU diagnostics.
