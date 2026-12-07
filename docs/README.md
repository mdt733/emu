# EMU documentation — mainline and consolidated candidate

The maintained entry points are the [core skeleton](CORE_SKELETON.md), [H40 handover](../handover.md), and [install/recovery guide](INSTALL.md). These are the source of truth, not historical experiment notes.

| Question | Canonical page |
| --- | --- |
| What is the 40 cm robot, sensor, world, actor and learning loop? | [Core skeleton](CORE_SKELETON.md) |
| Which checkpoint/policy and source are the current baseline? | [H40 handover](../handover.md) |
| How to install, run, verify, or safely realign a diverged local checkout? | [Install and recovery](INSTALL.md) |
| Which code and tests remain supported? | [Maintenance](MAINTENANCE.md) |
| What actually counts as physical competence? | [Physical quality](PHYSICAL_QUALITY.md) |
| How to launch and view actual recorded climbs? | [Studio](STUDIO.md) |
| What is live in the browser versus the MJX trainer? | [Playground](PLAYGROUND.md) |
| What still separates source promotion from GitHub Pages publication? | [Release readiness](RELEASE_READINESS.md) |
| What did earlier experiments actually prove or disprove? | [Research findings](RESEARCH_FINDINGS.md) |

**Current source:** H40 120M was promoted to `main` via [PR #53](https://github.com/mdt733/emu/pull/53), commit `1b796144b128b326be1ac54f6a289ad87857cde6`. The policy is checked into `showcase/champion.emupolicy`; its original training checkpoint SHA-256 and strict release approval are recorded. Actual GitHub Pages publication remains a separate manual workflow.

**Active release candidate:** [research/ks150-live-skill-school-v1](https://github.com/mdt733/emu/tree/research/ks150-live-skill-school-v1). One shared physical/actor contract, six cold learners, adaptive assistance, variable clearance and staged movement memory. No automatic main or showcase promotion.

The [Studio guide](STUDIO.md) covers the default launch, recorded MJX viewer and ETA. Earlier cold and warm experiments remain historical evidence; see [research findings](RESEARCH_FINDINGS.md) and the pinned V2 report linked in [handover](../handover.md).

**Known limitation:** the new cold-start recipe is not yet qualified; simulated climbing discoveries are not hardware validation.
