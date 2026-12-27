"""Geometry and scoring regressions. Run with the Mini training environment."""

import unittest

import jax
import numpy as np
from train import evaluate, promote
from world import LIFE, NAMES, build, local, pose, reset


class School(unittest.TestCase):
    def test_grade(self):
        self.assertEqual(promote(0.0, {"starts": 64, "pass_count": 0}), 0.0)
        self.assertEqual(promote(0.5, {"starts": 64, "pass_count": 6}), 0.25)
        self.assertEqual(promote(0.5, {"starts": 64, "pass_count": 15}), 0.5)
        self.assertEqual(promote(0.5, {"starts": 64, "pass_count": 16}), 0.75)
        self.assertEqual(promote(1.0, {"starts": 64, "pass_count": 64}), 1.0)

    def test_shoes(self):
        model, _, ids = build(True)
        self.assertEqual(ids.shape, (2, 3))
        self.assertAlmostEqual(
            float(model.body_mass[model.body_mocapid < 0].sum()), 0.428, places=5
        )

    def test_surfaces(self):
        model, _, ids = build()
        self.assertEqual(len(ids), 2)
        self.assertAlmostEqual(
            float(model.body_mass[model.body_mocapid < 0].sum()), 0.428, places=5
        )
        for i, name in enumerate(NAMES):
            s = reset(jax.random.PRNGKey(42), 1.0, i)
            pos, _ = pose(s.track)
            _, depth = local(pos[:, 0], pos[:, 2], s.track)
            np.testing.assert_allclose(depth, -0.05, atol=1e-6)
            if name in ("step6", "step12", "drop"):
                np.testing.assert_allclose(
                    s.track[5:], {"step6": 0.006, "step12": 0.012, "drop": -0.008}[name]
                )
            if name in ("uphill", "downhill"):
                self.assertAlmostEqual(
                    float(np.rad2deg(s.track[1])), 5 if i == 2 else -5, places=5
                )

    def test_first_life_and_feet(self):
        shape = (LIFE, 9)
        done = np.zeros(shape, bool)
        done[20, 2] = True  # a subsequent long walk cannot repair this life
        done[-1, 3] = True  # last frame fall
        x = np.tile(np.linspace(0, 0.9, LIFE)[:, None], (1, 9))
        x[:, 0] = 0
        x[-55:, 4] = x[-55, 4]
        both = np.ones(shape, bool)
        both[:, 5] = False
        feet = np.zeros((*shape, 2), bool)
        feet[:, :, 0] = np.arange(LIFE)[:, None] % 20 < 10
        feet[:, :, 1] = ~feet[:, :, 0]
        feet[:, 6, 1] = feet[:, 6, 0]
        frontier = x.copy()
        frontier[:, 7] = 0.01
        metrics = (
            done,
            done,
            x,
            both,
            feet,
            np.zeros(shape),
            np.zeros(shape),
            frontier,
        )
        results = evaluate(
            None, 9, LIFE, lambda *_: None, lambda *_: (None, (None, metrics))
        )
        self.assertEqual(
            [results[name]["pass_count"] for name in NAMES], [1, 1, 0, 0, 0, 0, 0, 0, 1]
        )


if __name__ == "__main__":
    unittest.main()
