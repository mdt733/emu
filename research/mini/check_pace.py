"""Fast tests for feature transfer, benchmark matching and the adaptive teacher."""

import unittest

import jax
import jax.numpy as j
import learn
import numpy as np
import pace


class Pace(unittest.TestCase):
    def test_transfer(self):
        key = jax.random.PRNGKey(0)
        p = learn.init(key)
        x = jax.random.normal(key, (16, 132))
        for before, after in zip(
            learn.policy(p, x[:, :128]), learn.policy(pace.extend(p), x)
        ):
            np.testing.assert_allclose(before, after, atol=1e-5)

    def test_matching(self):
        keys = jax.random.split(jax.random.PRNGKey(5), 12)
        reset = jax.vmap(pace.birth, (0, None, 0))
        a = reset(keys, j.array([0.0, 0.0, 0.0, 0.0, 1.0]), j.arange(12))
        b = reset(keys, j.array([1.0, 1.0, 0.1, 1.0, 1.0]), j.arange(12))
        np.testing.assert_array_equal(a.track[:, :9], b.track[:, :9])
        np.testing.assert_array_equal(a.q, b.q)
        np.testing.assert_array_equal(a.history, b.history)
        np.testing.assert_allclose(pace.inputs(a)[:, -4:], 0.0)
        self.assertGreater(float(pace.inputs(b)[7, -1]), 0.5)
        self.assertAlmostEqual(float(b.track[9, 0]), 0.20)
        self.assertAlmostEqual(abs(float(b.track[9, 10])), 0.05)
        self.assertEqual(float(b.track[0, 9]), 0.0)

    def test_teacher(self):
        report = {label: {"walk": 0, "n": 48} for label in pace.LABELS}
        report["flat20"]["walk"] = 48
        speed, terrain, *_ = pace.advance([0.5, 0.5, 0.0, 0.0, 0.0], report)
        self.assertGreater(speed, 0.5)
        self.assertLess(terrain, 0.5)


if __name__ == "__main__":
    unittest.main()
