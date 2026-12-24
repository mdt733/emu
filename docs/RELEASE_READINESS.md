# Approved robot · Gen2 Coach-735

**Policy selected by the project owner after reviewing the general locomotion results.** Coach-735 becomes the reference for subsequent work. The original automatic recommendation was to hold main because the 80 mm criterion failed. We retain that recommendation in [the benchmark](../showcase/benchmark.json) alongside the human decision.

## Provenance

| Artifact | Identity |
|---|---|
| Previous main | [78a261c](https://github.com/mdt733/emu/tree/78a261c22487871137c4c957a136080586842694) |
| Base and demonstration stages | [a699616](https://github.com/mdt733/emu/tree/a69961630b0676ec7077cda38ba6b3df3818bb38), seed 735 |
| Demonstration-stage checkpoint SHA-256 | `6800d217c8feeca6acac646cd5a6dce720fac1285056bb7674fc2dffa66e1b35` |
| Coaching stage | [a060594](https://github.com/mdt733/emu/tree/a060594d8f368bdeebfd8ee2400e461cd1f45eae), 193,462,272 total steps |
| Qualification runner | [8781b55](https://github.com/mdt733/emu/tree/8781b550084fe9509d0d3e85649dfea071a6a5e7) |
| Released policy SHA-256 | `d2f6405c4c8b6e3b0cb41a5002f6322c5373312b458a6778ef2c16213648667a` |

The [approval](../showcase/release_approval.json) records the training receipt's checkpoint digest, the actor digest, the sensor contract, the Git blob and the exact export. The checkpoint remains outside Git. The policy contains the weights, normalisation and physical model needed for inference. A new school run starts with random weights.

## Review policy

Keep a candidate frozen before evaluating it. Compare against the released actor with matched terrain and starting conditions. Publish losses as well as gains. Record hardware changes. A regression run using known courses is useful for finding breakage. Reserve fresh courses for independent qualification.

Source changes and [GitHub Pages deployment](../.github/workflows/emu-playground.yml) are separate operations. The Pages workflow verifies the approved artifact and built site and runs only by manual dispatch on main.

## Viewer changes

A viewer build identifies its source revision separately from the training revision above. Previewing Terrain Lab with this policy preserves the approved bytes. The [release checklist](MAINTENANCE.md) covers an actor change and a manual Pages deployment separately.

## Selected Gen3 successor

The owner selected [Texture-1701](RESEARCH_FINDINGS.md#gen3-valley) from the natural-edge study. On the original training PC, [Export-EMU-Texture.bat](../Export-EMU-Texture.bat) runs the CPU exporter. It checks all 200 recorded training rows against the reviewed summary and writes `SEND-THIS/texture-1701.emupolicy`. The export contains the actor, memory, observation normalization, robot and provenance. The optimizer and critic stay on the training PC.

The submitted results archive contains no model weights or checkpoint digest. The matching training history links the export to that study. The checkpoint hash recorded during export identifies the source bytes from that point forward. Publishing still requires checking the export and updating the approval and site together.
