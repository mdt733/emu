# Gen3 release · Texture-1701

The owner selected Texture-1701 after reviewing the [matched simulation results](RESEARCH_FINDINGS.md#gen3-valley). The [woodland showcase](PLAYGROUND.md) runs the recurrent controller locally. The original Coach remains the fixed comparison for the school and the Gen2 exams.

| Release input | Identity |
|---|---|
| Training revision | [8e4284a](https://github.com/mdt733/emu/tree/8e4284aa109105b76ef8795171c54703437b66cb) |
| Training | Seed 1701, 200 blocks, 3,200 PPO updates, 209,715,200 steps |
| Controller | Four 90-value frames, 32 recurrent values, six actions |
| Checkpoint SHA-256 | `055ae160b3857d3bb1fb3b623af32f8e62a4cfce5f1b07fe65ee4a3554732017` |
| Public policy SHA-256 | `4f0141062f1be955d5c9515747fd973d0565403be758ae7a71e8afb6f530c5a2` |

The [policy](../showcase/champion.emupolicy), [approval](../showcase/release_approval.json) and [benchmark](../showcase/benchmark.json) belong together. The checkpoint’s complete 200-row training history matched the reviewed summary. The summary itself contained no checkpoint digest. The hash above identifies the checkpoint supplied for release.

The Python checkpoint and JavaScript export agreed to within 0.000001 on all six motor outputs across a sequence of 128 synthetic observations played twice with a memory reset. This checks inference parity. Physical transfer between MJX and the browser requires separate tests.

On the original training PC, [Export-EMU-Texture.bat](../Export-EMU-Texture.bat) checks the recorded training history and writes `SEND-THIS/texture-1701.emupolicy`. The critic, optimizer and training checkpoint stay outside the public site. See [deployment instructions](MAINTENANCE.md#manual-deployment).

## Gen2 archive · Coach-735

**Policy selected by the project owner after reviewing the general locomotion results.** Coach-735 becomes the reference for subsequent work. The original automatic recommendation was to hold main because the 80 mm criterion failed. We retain that recommendation in [the benchmark](../showcase/gen2/benchmark.json) alongside the human decision.

### Provenance

| Artifact | Identity |
|---|---|
| Previous main | [78a261c](https://github.com/mdt733/emu/tree/78a261c22487871137c4c957a136080586842694) |
| Base and demonstration stages | [a699616](https://github.com/mdt733/emu/tree/a69961630b0676ec7077cda38ba6b3df3818bb38), seed 735 |
| Demonstration-stage checkpoint SHA-256 | `6800d217c8feeca6acac646cd5a6dce720fac1285056bb7674fc2dffa66e1b35` |
| Coaching stage | [a060594](https://github.com/mdt733/emu/tree/a060594d8f368bdeebfd8ee2400e461cd1f45eae), 193,462,272 total steps |
| Qualification runner | [8781b55](https://github.com/mdt733/emu/tree/8781b550084fe9509d0d3e85649dfea071a6a5e7) |
| Released policy SHA-256 | `d2f6405c4c8b6e3b0cb41a5002f6322c5373312b458a6778ef2c16213648667a` |

The [approval](../showcase/gen2/release_approval.json) records the training receipt's checkpoint digest, the actor digest, the sensor contract, the Git blob and the exact export. The checkpoint remains outside Git. The policy contains the weights, normalisation and physical model needed for inference. A new school run starts with random weights.

### Review policy

Keep a candidate frozen before evaluating it. Compare against the released actor with matched terrain and starting conditions. Publish losses as well as gains. Record hardware changes. A regression run using known courses is useful for finding breakage. Reserve fresh courses for independent qualification.

Source changes and [GitHub Pages deployment](../.github/workflows/emu-playground.yml) are separate operations. The Pages workflow verifies the approved artifact and built site and runs only by manual dispatch on main.
