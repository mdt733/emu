# EMU documentation

**Start with [How EMU learned to walk](../GEN3.md).** It explains Texture-1701 from the first motor command through the final exam. You can read it without installing anything.

## Use the current robot

| I want to… | Open |
|---|---|
| Drive, change terrain or inspect sensors | [Terrain Lab and Meadow](PLAYGROUND.md) |
| Understand what the simulator assumes about the robot | [H40 mechanics and sensors](PHYSICAL_QUALITY.md) |
| See which missions improved and which got worse | [Matched results](RESEARCH_FINDINGS.md#gen3-valley) |
| Train from scratch | [Set up the machine](INSTALL.md), then [run the paired study](../GEN3.md#run-the-paired-study) |
| Diagnose a learner that stops improving | [Read the training counts](../GEN3.md#what-to-inspect-when-learning-stalls) |

## Maintain the project

- [Code map](../GEN3.md#where-the-rules-live) locates the implementation of each teaching rule.
- [Release record](RELEASE_READINESS.md) identifies the checkpoint behind the public controller.
- [Maintenance](MAINTENANCE.md) covers verification, builds and Pages deployment.

## Reproduce the previous generation

[Coach-735](CORE_SKELETON.md) used a different teaching sequence and scoring rules. Its [training instructions](INSTALL.md#gen2-training) are only needed to reproduce that baseline.
