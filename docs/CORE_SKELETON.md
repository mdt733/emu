# How EMU learns

The same policy balances, steers, climbs and recovers. A teacher chooses what to practise. During an exam, the teacher has no control over the robot.

![From sensor readings to motor actions and training feedback](images/emu-architecture.svg)

## Gen3 · A walk through the loop

Every 20 ms the controller receives another 90-value observation. Four frames form the 360 inputs. The [Gen3 actor](../emu/gen3.py) also updates a 32-value recurrent state from the newest frame. It combines that memory with the first hidden layer and outputs six motor actions. Resetting the robot clears the memory. Rolling the terrain forward does not.

1. The [environment](../emu/environment.py) simulates contacts, delayed range readings and motion. An integrated heading error uses commands and inertial measurements. The actor receives no ground map.
2. The [passage teacher](../emu/passage.py) samples rises, drops and clear stretches. [Ledge geometry](../emu/edges.py) locates each lip at each foot. [Surface relief](../emu/relief.py) adjusts the local contacts.
3. [PPO](../emu/ppo.py) updates the policy from batches of experience. The [study runner](../scripts/gen3.py) adjusts the next lesson from attempts and supported walks. Uphill and downhill levels can diverge.
4. [Matched exams](../GEN3.md#held-out-walks) run separately. [Browser inference](../emu/viewer_src/src/long.js) uses the same recurrent equations. The winding viewer trail provides a separate transfer check.

## Gen2 · Reproducing Coach-735

[The runner](../scripts/school.py) trains one seed through three stages. Each update collects 32 frames from 4,096 worlds. A stage hands its weights, optimizer, observation statistics and curriculum state to the next. The checkpoint and its exported policy receive separate hashes.

| Stage | PPO updates added | Cumulative world steps | What changes |
|---|---:|---:|---|
| Base | 916 | 120,061,952 | Start from random weights. Build a gait and mix commands, recovery, slopes and stair practice. |
| Demo | 320 | 162,004,992 | Continue PPO and add an imitation loss from 64 successful climbs. |
| Coach | 240 | 193,462,272 | Keep replay, vary terrain and direct practice toward the part of the climb that breaks down. |

[The recipe](../emu/school.py) defines the boundaries, physical profile, launch options and demonstration identity. The first 20 million steps emphasise foundations. Stair course exposure starts with an introductory share at 60 million. From 80 to 100 million its configured share ramps towards 28%. Ordinary locomotion and recovery remain in the mix.

## How a climb is taught

A demonstration is a sequence of sensor observations and six actions. During replay, PPO also minimises the mean squared action error on a sample of recorded frames with weight 0.30. The bundled NumPy archive contains 7,944 rows, each with 360 inputs and six targets. It contains no checkpoint or executable Python objects. The examples came from the project's earlier specialist study at commit [2fe05ec77832](https://github.com/mdt733/emu/tree/2fe05ec77832).

The [adaptive scaffold](../emu/adaptive_scaffold.py) can apply temporary forces in practice. It keeps separate records of performance with and without help. The final stage carries forward assistance history for matching heights, resets the old graduation votes and starts by targeting recovery.

[The coach](../emu/transfer_school.py) tracks five milestones for each practice height.

1. **Commit.** Move towards the edge while upright, supported and facing forward.
2. **Place.** Establish two clean contact samples on the upper surface with either foot.
3. **Transfer.** Move the body beyond the edge with top contact.
4. **Both feet.** Establish upper contact with the other foot too.
5. **Recover.** Keep moving beyond the edge within the lane. A later fall or reversal invalidates recovery in the teacher's records.

A practice episode can earn its assigned milestone bonus once. Each milestone gets 10% of practice assignments. The other half can focus on the largest conditional failure rate. For example, if almost everyone reaches the edge but few place a foot, the teacher can focus on placement. It revisits that choice after at least 32 unaided completions at that height. At 75% recovery it removes the extra focus. Half of height sampling remains uniform.

The six practice heights are 28, 40, 48, 56, 64 and 80 mm. Five speed commands range from 0.10 to 0.45 m/s. Separately, a quarter of eligible ordinary births mix slopes with signed changes in ground height. This selection excludes reserved reference, clean, cross-stair and Academy worlds.

## Gen2 code map

| Question | Source |
|---|---|
| What does the robot perceive? | [Observation contract](../emu/contracts.py) and [depth geometry](../emu/tof_geometry.py) |
| What happens when a foot touches down? | [Environment](../emu/environment.py) and [prism contacts](../emu/carpet_prism_mjx.py) |
| How is a lesson chosen and scored? | [Curriculum](../emu/curriculum.py), [rewards](../emu/rewards.py) and [coach](../emu/transfer_school.py) |
| How does the policy change? | [PPO](../emu/ppo.py) and [training loop](../emu/training.py) |
| How is it tested? | [Qualification](../scripts/qualify.py), [crossings](../emu/crossing_exam.py) and [trails](../emu/trails.py) |

The original Coach-735 was trained across two research revisions. The consolidated runner uses one source revision for all three stages. Its configuration and handoffs are tested. Repeating the full run and measuring variation across seeds remain separate experiments.
