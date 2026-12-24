from types import SimpleNamespace

import numpy as np

from emu import edges
from emu.terrain_carpet_mjx import ray_surface


def test_anchored_monotone_and_asymmetric_edges():
    seed = np.arange(997)
    relief = (seed, 0, 0, np.ones_like(seed))
    y = np.array([[0.2, 0.4, 0.5, 0.6, 0.8]])
    shift, dy = edges.offset(np, np.ones_like(y), y, relief)
    assert np.all(shift[:, 2] == 0)
    assert np.max(np.abs(shift)) <= 0.15
    assert np.sum(np.all(shift == 0, axis=1)) == 249
    assert (dy[:, 2] > 0.2).any() and (dy[:, 2] < -0.2).any()
    assert np.any(np.abs(shift[:, 0] + shift[:, -1]) > 0.05)
    x = np.linspace(0.5, 1.5, 101)[None, :]
    u, dx, _ = edges.mapping(np, x, np.full_like(x, 0.31), relief)
    assert np.min(dx) > 0.29
    assert np.all(np.diff(u, axis=1) > 0)
    np.testing.assert_allclose(u[:, 0], 0.5)
    np.testing.assert_allclose(u[:, -1], 1.5)


def test_step_side_and_top_rays_match_local_crossing():
    for mode in [0, 1, 2, 3]:
        relief = (np.array([736]), np.zeros(1), np.zeros(1), np.array([mode]))
        data = SimpleNamespace(
            mocap_pos=np.array(
                [[[0.5, 0.5, 0], [1.5, 0.5, 0.08], [0.5, 1.5, 0], [1.5, 1.5, 0.08]]]
            )
        )
        for y in [0.26, 0.59, 0.75]:
            lip = 1 + edges.offset(np, np.array([1]), np.array([y]), relief)[0][0]

            def cast(x, z, ray, data=data, y=y, relief=relief):
                return ray_surface(
                    np,
                    data,
                    range(4),
                    np.zeros((1, 16)),
                    np.array([[x, y, z]]),
                    np.array([[ray]]),
                    relief=relief,
                )[0, 0]

            np.testing.assert_allclose(
                cast(lip - 0.1, 0.04, [1.0, 0.0, 0.0]), 0.1, atol=1e-6
            )
            for side in [-1, 1]:
                x = lip + 0.015 * side
                np.testing.assert_allclose(
                    cast(x, 0.4, [0.0, 0.0, -1.0]), 0.32 if side > 0 else 0.4, atol=1e-6
                )
                assert (
                    np.sign(
                        edges.past(np, np.array([[x, y]]), np.array([1]), relief)[0]
                    )
                    == side
                )
