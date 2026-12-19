import pytest
from scripts import gen2
import numpy as np
from emu.gen2 import panel, shadow_positions


def test_full_paired_design():
    cells = panel()
    assert len(set(cells)) == len(cells) == 64
    for height in (32, 40, 100):
        for distance in (220, 470):
            for speed in (0.25, 0.45):
                assert {
                    (c.physical_mm, c.visual_mm)
                    for c in cells
                    if c.approach_mm == distance
                    and c.speed == speed
                    and not c.grade
                    and c.lift_mm == 12
                    and {c.physical_mm, c.visual_mm} <= {0, height}
                } == {(0, 0), (0, height), (height, 0), (height, height)}


def test_shadow_is_separate_and_follows_slot_recycling():
    xp = pytest.importorskip("jax.numpy")
    pos = xp.zeros((2, 5, 3)).at[:, :, 0].set(xp.array([0.5, 1.5, 2.5, -0.5, 1.5]))
    virtual = shadow_positions(xp, pos, [0, 1, 2, 3], xp.array([0.1, -0.1]))
    np.testing.assert_allclose(
        virtual[:, :, 2], [[0, 0.1, 0.1, 0, 0], [0, -0.1, -0.1, 0, 0]]
    )
    assert not pos[:, :, 2].any()


def test_walk_away_requires_balance_forward_motion_and_both_feet():
    n = 120
    tr = {k: np.ones((n, 1)) for k in ("live_before", "gravity_z", "support_proxy")}
    tr.update(
        heading_rad=np.zeros((n, 1)),
        bad_contact=np.zeros((n, 1)),
        target_contact=np.zeros((n, 1, 2)),
        root_xyz=np.zeros((n, 1, 3)),
    )
    tr["root_xyz"][:, 0, 0] = np.linspace(0.9, 2.2, n)
    tr["root_xyz"][:, 0, 1] = 0.5
    tr["target_contact"][[20, 22], 0, 0] = 1
    tr["target_contact"][[30, 32], 0, 1] = 1
    assert gen2.exam.score(tr, 0, True)["dynamic_pass"]
    tr["root_xyz"][:, 0, 1] = 0.98
    drift = gen2.exam.score(tr, 0, True)
    assert drift["physical_pass"] and not drift["dynamic_pass"]
    assert not gen2.exam.score(tr, 0, False)["physical_pass"]
    tr["root_xyz"][:, 0, 1] = 0.5
    assert not gen2.exam.score(tr, 0, False)["dynamic_pass"]
    for key, value in (
        ("target_contact", 0),
        ("heading_rad", np.pi),
        ("support_proxy", 0),
    ):
        assert not gen2.exam.score({**tr, key: np.full_like(tr[key], value)}, 0, True)[
            "dynamic_pass"
        ]
    tr["root_xyz"][55:, 0, 0] = 1.5
    assert not gen2.exam.score(tr, 0, True)["dynamic_pass"]
