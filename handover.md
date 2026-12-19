# EMU Gen2 handover

The current reference is [Coach-735](showcase/champion.emupolicy) on the long-spring H40. Start with [the guide](docs/README.md) and [the release record](docs/RELEASE_READINESS.md).

Run `python -m scripts.school plan` to inspect the three stages. Run `python -m scripts.school run` to train a new seed-735 learner and compare it with the reference. The original campaign checkpoints are unnecessary. Repeating the command on the same commit reuses verified work.

## Open questions

1. Does the consolidated school reproduce the broad and uneven-ground results across multiple seeds? Record individual graduates and the spread across seeds.
2. Can the robot regain its line after a disturbance while keeping its pace? The reference lost 260 controlled finishes to drift alone.
3. Can it clear 80 mm and walk away reliably? The reference has zero in-lane successes in 128 attempts.

Keep the benchmark and published policy frozen while investigating these questions. The [historical runner](https://github.com/mdt733/emu/tree/8781b550084fe9509d0d3e85649dfea071a6a5e7) preserves the earlier studies and original qualification.
