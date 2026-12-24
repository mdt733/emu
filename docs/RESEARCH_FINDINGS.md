# What Coach-735 can do

The selection study compared two pairs of students. Coach-735 improved all six broad categories over the earlier H40 and stayed within the existing effort and saturation limits. We froze it before changing the reset seeds and terrain routes. The figures below come from that second examination.

## Mission results

| Family | Previous H40 | Coach-735 |
|---|---:|---:|
| Commands | 325 / 384 | 367 / 384 |
| Control | 254 / 256 | 256 / 256 |
| Transitions | 249 / 256 | 254 / 256 |
| Slopes | 205 / 384 | 329 / 384 |
| Steps | 153 / 512 | 274 / 512 |
| Resilience | 197 / 256 | 232 / 256 |
| **Total** | **1,383 / 2,048** | **1,712 / 2,048** |

Both passed all 64 forward-heading checks. Positive servo shaft work per metre of peak progress fell from 16.31 to 15.88 J/m. Flat-ground torque saturation rose from 20.5% to 22.2%. Shaft work excludes electrical losses.

## Uneven ground

Each route uses 32 starting conditions, each repeated without a push and with a push in either lateral direction. The push is 0.60 N for 160 ms. These paired trials share conditions. They are not 384 independent samples of real terrain.

| Course | Successive edges in mm | Grade envelope | H40 finishes / 96 | Coach-735 finishes / 96 |
|---|---|---:|---:|---:|
| Crest | +16, +14, −23 | 5° | 35 | 30 |
| Hollow | −21, −13, +29 | 6° | 17 | 21 |
| Stagger | +33, −24, +18 | 7° | 2 | 29 |
| Shelf | −12, +41, −18 | 8° | 0 | 19 |

A controlled finish requires survival, no reversal, a final x position of at least 3.4 m, lateral offset within 0.75 m, tail speed of at least 0.12 m/s, support of at least 40% and bad contact at most 2%.

Of 384 trials, Coach-735 survived 373 and reached the distance threshold without reversing in 359. Of those, 99 finished under control and 260 missed only the lateral limit. The earlier H40 reached the distance threshold without reversing in 162 trials and finished 54. Coach-735 finished 68 of 256 pushed trials versus 35 for H40. Only 10 of 128 Gen2 starting conditions passed all three push conditions, up from five.

## Single edges

Each height has 128 trials across four reset blocks, four approach distances, two speeds, two lift commands and two replicates. A physical crossing needs upper-surface contact on both feet and continued supported travel after the body reaches 45 cm beyond the edge. The in-lane test adds a 35 cm lateral limit during the one-second exit window.

| Height | H40 in lane | Coach-735 physical | Coach-735 in lane |
|---|---:|---:|---:|
| 28 mm | 94 | 128 | 127 |
| 40 mm | 0 | 110 | 95 |
| 60 mm | 0 | 41 | 27 |
| 80 mm | 0 | 1 | 0 |

The general checks passed. The 80 mm goal requires at least 64 in-lane successes with successes in all four blocks. That goal remains open. The [recorded verdict](../showcase/benchmark.json) is unchanged.

## Comparing against Gen3

The historical figures above use the original lane rule. The [Valley examiner](../GEN3.md#held-out-walks) accepts a wide detour and separately measures heading, motion after landing and supported contacts. Use Coach’s new rows in the same archive for comparisons. A historical in-lane count and a current walk-away count have different denominators and acceptance criteria.

## What to test next

Measure lateral error per metre alongside forward progress, signed cross-slope and heading. Separate drift during a detour from failure to regain the requested direction. Report survival and pace so that standing still cannot improve the result. Keep the published routes as regression tests and reserve fresh terrain for claims about generalisation.

The old and new systems have different springs. Neither this comparison nor a single successful training seed establishes how much of the gain comes from the curriculum. The paired study did not meet its school-wide criteria on both seeds.
