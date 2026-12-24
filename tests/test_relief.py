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
