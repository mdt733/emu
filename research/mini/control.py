"""Seven second negative control. No learned commands and no exploration."""

import jax
import jax.numpy as j
from learn import engine, init
from train import evaluate

if __name__ == "__main__":
    p = jax.tree.map(j.zeros_like, init(jax.random.PRNGKey(0)))
    for shoes in (False, True):
        collect, _, births = engine(144, 64, shoes)
        for rhythm in (0.0, 1.0):
            report = evaluate(p, 144, 64, births, collect, rhythm, 34998)
            print(
                "shoes",
                shoes,
                "rhythm",
                rhythm,
                report["stand"],
                report["flat"],
                flush=True,
            )
