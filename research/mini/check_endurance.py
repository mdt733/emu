"""CPU contracts for Endurance."""

import unittest

import endurance as e
import jax
import jax.numpy as j
import numpy as np
import pace


class Endurance(unittest.TestCase):
    def test_stairs_and_pairing(self):
        key = jax.random.PRNGKey(1)
        states = [
            e.birth(key, j.array([0.5, 0.8, *cfg]), 13) for cfg in e.ARMS.values()
        ]
        for s in states:
            np.testing.assert_allclose(s.track[4:9], [0, 0.005, 0.01, 0.015, 0.015])
            np.testing.assert_array_equal(s.q, states[0].q)
            np.testing.assert_array_equal(s.history, states[0].history)
            self.assertAlmostEqual(float(s.track[0]), 0.2, places=5)

    def test_signals(self):
        keys = jax.random.split(jax.random.PRNGKey(11), 16)
        states = jax.vmap(e.birth, (0, None, 0))(
            keys, j.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]), j.arange(16)
        )
        np.testing.assert_allclose(
            e.inputs(states)[:, :132], pace.inputs(states), atol=1e-5
        )
        self.assertEqual(e.inputs(states).shape, (16, 140))
        states = states._replace(
            track=states.track.at[:, e.READING]
            .set(0.25)
            .at[:, e.NOISE]
            .set(1)
            .at[:, e.CONTEXT]
            .set(0.75)
        )
        np.testing.assert_array_equal(e.inputs(states)[:, 128:132], 0.25)
        np.testing.assert_array_equal(e.inputs(states)[:, 132:], 0)
        states = states._replace(track=states.track.at[:, e.MEM].set(1))
        np.testing.assert_array_equal(e.inputs(states)[:, 132:], 0.75)

    def test_substeps_and_first_life(self):
        load = np.zeros((2, 2, 3, 6))
        load[:, :, 0] = 40
        load[:, :, 1] = 5
        load[:, :, 2] = 1
        load[1, 0] = 10000
        report = e.motor_report(load, np.array([[True, True], [False, True]]))
        np.testing.assert_array_equal(report["rms"], [2] * 6)
        np.testing.assert_array_equal(report["over"], [0.5] * 6)
        np.testing.assert_array_equal(report["abs_work_J_per_start"], [1.5] * 6)

    def test_teacher(self):
        r = {k: {"n": 36, "walk": 0} for k in e.TASKS}
        for k in ("flat24", "fast30"):
            r[k]["walk"] = 36
        p = e.advance([0.55, 0.6, 1, 0, 0, 0], r)
        self.assertGreater(p[0], 0.55)
        self.assertLess(p[1], 0.6)
        self.assertEqual(p[2:], [1, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
