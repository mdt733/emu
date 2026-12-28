"""Small deterministic contracts for Mini spring search."""

import unittest

import jax
import jax.numpy as j
import numpy as np

import darwin as d


class Contracts(unittest.TestCase):
    def test_torque(self):
        g = d.population(np.random.default_rng(8))[1]
        t = j.array(np.r_[np.zeros(35), g, g[:9]])
        q = j.array([0.0, 0.0, 0.4] * 2)
        force = d.torque(q, t)
        self.assertGreater(force[0], 0)
        self.assertLess(force[2], 0)
        np.testing.assert_allclose(force[:3] * j.array([-1, 1, 1]), force[3:])

        def energy(x):
            l, k, a = t[45:54].reshape(3, 3).T
            dist = j.sqrt(676 - 480 * j.cos(x + a))
            return 0.0005 * j.sum(k * j.maximum(0.0, dist - l) ** 2)

        np.testing.assert_allclose(force[:3], -jax.grad(energy)(q[:3]), rtol=1e-5)
        slack = t.at[45:54:3].set(35.0)
        np.testing.assert_equal(np.asarray(d.torque(q, slack)), np.zeros(6))
        np.testing.assert_allclose(d.torque(q, slack, True), force)

    def test_population(self):
        rng = np.random.default_rng(1)
        p = d.population(rng)
        for _ in range(100):
            p = d.breed(p, [1, 2, 3, 4], rng)
            np.testing.assert_array_equal(p[0], d.ZERO)
            self.assertTrue(np.all((p >= d.LOW) & (p <= d.HIGH)))
            self.assertTrue(
                np.all(
                    0.011 * p[:, d.RATES] * (34 - p[:, [0, 3, 6]])
                    <= [0.130001, 0.130001, 0.105001]
                )
            )

    def test_pairing(self):
        pop = j.array(d.population(np.random.default_rng(1)))
        birth = jax.vmap(d.birth, (0, None, 0))
        idx = j.arange(192)
        keys = j.repeat(jax.random.split(jax.random.PRNGKey(0), 16), 12, axis=0)
        plan = (j.float32(1), pop, j.float32(0.1))
        r = birth(keys, plan, idx)
        np.testing.assert_array_equal(r.track[:, 16], idx // 12)
        np.testing.assert_allclose(r.track[:, 35:45], pop[idx % 12])
        np.testing.assert_allclose(
            birth(keys, plan, -2 - idx).track[:, 35:45], pop[idx % 12]
        )
        np.testing.assert_allclose(
            r.track[:, :9], j.repeat(r.track[::12, :9], 12, axis=0)
        )
        self.assertEqual(d.inputs(r).shape, (192, 150))

    def test_avoid_collapse(self):
        scores = [
            {
                "walk": 1.0,
                "speed": 0.18,
                "quality": 0.6,
                "score": 0.3,
                "terrain": 0.4,
                "load": 1.1,
            }
        ] * 12
        scores[1] = {
            "walk": 0.0,
            "speed": 0.0,
            "quality": 0.0,
            "score": 0.0,
            "terrain": 0.0,
            "load": 0.0,
        }
        picks = d.select(scores)
        self.assertEqual(len(set(picks)), 4)
        self.assertFalse(set(picks) & {0, 1})


if __name__ == "__main__":
    unittest.main()
