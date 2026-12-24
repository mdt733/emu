from types import SimpleNamespace

import numpy as np

from emu.relief import adjust, surface
from emu.terrain_carpet_mjx import ray_surface


def test_relief_slope_and_prism_edges():
    texture = (np.array([736]), np.array([0.008]))
    x, y = np.array([[0.42, -0.32, 1.0, 0.94]]), np.array([[0.43, 0.15, -0.26, 0.45]])

    def height(u, v):
        return surface(np, u, v, texture)[0]

    z, dx, dy = surface(np, x, y, texture)
    assert z[0, 2] == dx[0, 2] == dy[0, 2] == 0
    assert np.all((z >= -0.008) & (z <= 0))
    eps = 1e-6
    np.testing.assert_allclose(
        (height(x + eps, y) - height(x - eps, y)) / (2 * eps), dx, atol=1e-6
    )
    np.testing.assert_allclose(
        (height(x, y + eps) - height(x, y - eps)) / (2 * eps), dy, atol=1e-6
    )


def test_relief_changes_top_contacts_and_depth_together():
    texture = (np.array([736]), np.array([0.008]))
    z = surface(np, np.array([0.42]), np.array([0.43]), texture)[0][0]
    data = SimpleNamespace(
        mocap_pos=np.array(
            [[[0.5, 0.5, 0], [1.5, 0.5, 0], [0.5, 1.5, 0], [1.5, 1.5, 0]]]
        )
    )
    distance = ray_surface(
        np,
        data,
        range(4),
        np.zeros((1, 16)),
        np.array([[0.42, 0.43, 0.4]]),
        np.array([[[0.0, 0.0, -1.0]]]),
        relief=texture,
    )
    np.testing.assert_allclose(distance, 0.4 - z)

    class Contact(SimpleNamespace):
        def replace(self, **kw):
            return Contact(**{**vars(self), **kw})

    c = Contact(
        geom1=np.array([1, 1]),
        geom2=np.array([3, 3]),
        dist=np.array([-0.001, -0.001]),
        frame=np.array(
            [[[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], np.eye(3)]
        ),
        pos=np.zeros((2, 3)),
    )
    feet = np.array([[0.42, 0.43, 0.017], [0.55, 0.56, 0.017]])

    def collide(a):
        return adjust(
            np, c, feet, np.array([1, 2]), np.array([3]), (np.array(736), np.array(a))
        )

    flat = collide(0.0)
    rough = collide(0.008)
    np.testing.assert_array_equal(flat.dist, c.dist)
    np.testing.assert_array_equal(rough.frame[1], c.frame[1])
    assert rough.dist[1] == c.dist[1]
    assert abs(rough.dist[0] - c.dist[0] + z) < 1e-5
    np.testing.assert_allclose(rough.frame[0] @ rough.frame[0].T, np.eye(3), atol=1e-6)


def test_banks_preserve_lesson_and_change_physical_shoulders():
    from emu.relief import shoulders
    from emu.terrain_carpet_mjx import TILE_SIZE_Z_M

    centers = np.array([[[0.5, j + 0.5, 0.0] for j in range(-3, 4)]])
    samples = np.full((1, 28), 0.5)
    seed = np.array([735])
    pos, heights = shoulders(np, centers, samples, seed, np.ones(1))
    lift = pos[0, :, 2, None] + (heights.reshape(7, 4) - 0.5) * TILE_SIZE_Z_M
    np.testing.assert_array_equal(lift[3], 0.0)
    for flank in (lift[2::-1], lift[4:]):
        assert np.all(flank > 0)
        assert np.all(np.diff(flank.mean(axis=1)) > 0.08)
        assert np.ptp(flank[1]) > np.ptp(flank[0])
    p, h = shoulders(np, centers, samples, seed, np.zeros(1))
    np.testing.assert_array_equal(p, centers)
    np.testing.assert_array_equal(h, samples)
    x = np.array([0.37, 0.37, 0.37])
    y = np.array([0.76, 1.37, -1.24])
    base = (seed, np.array([0.008]))
    z = surface(np, x, y, base)[0]
    banked = surface(np, x, y, (*base, np.ones(1)))[0]
    assert z[0] == banked[0] and np.all(banked[1:] < z[1:])


def test_paired_start_distribution():
    from emu.relief import passage_start

    y = passage_start(np, np.arange(5000))
    assert np.count_nonzero((y < 0) | (y > 1)) == 1000
    assert 425 < np.count_nonzero(y < 0) < 575
    assert np.min(np.minimum(abs(y), abs(y - 1))) >= .11999
