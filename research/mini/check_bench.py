import unittest

import numpy as np

import bench


class Mini(unittest.TestCase):
    def test_equilibrium(self):
        for payload in (.06, .12, .18):
            for bend in (10, 15, 20, 35, 50, 65):
                m, d = bench.standing(payload, bend)
                self.assertEqual((m.nv, m.nu, d.ncon), (12, 6, 2))
                self.assertAlmostEqual(m.body_mass.sum(), .308 + payload)
                np.testing.assert_allclose(d.ctrl[:3], d.ctrl[3:], atol=1e-8)
                np.testing.assert_allclose(d.qacc, 0, atol=1e-5)
                self.assertLess(d.qpos[2], .2088)

    def test_small_impulse_and_overload(self):
        for bend, push, expected in [(35, .003, 1), (35, -.003, 1), (50, 0, 0)]:
            m, d = bench.standing(.12, bend)
            k = bench.feedback(m, d)
            result = bench.trial(m, d, k, bench.RATED, push, .8)
            self.assertEqual(result[0], expected)
            self.assertLessEqual(result[3], bench.RATED + 5e-6)


if __name__ == '__main__':
    unittest.main()
