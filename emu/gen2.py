"""Gen2 lessons and paired physical/visual interventions. No trainer imports."""

from itertools import product
from typing import NamedTuple


class Cell(NamedTuple):
    physical_mm: int
    visual_mm: int
    approach_mm: int
    speed: float
    lift_mm: int
    grade: int = 0
    kick: float = 0.0


def panel():
    """64 conditions. Two paired replicates in every 128-world launch."""
    cells = [
        Cell(h, v, d, s, 12)
        for d, s in product((220, 470), (0.25, 0.45))
        for h, v in (
            [(0, 0)]
            + [(a, b) for k in (32, 40, 100) for a, b in ((k, k), (0, k), (k, 0))]
        )
    ]
    cells += [
        Cell(h, h, 470, 0.45, lift)
        for h, lift in product((24, 28, 32, 40, 48, 60, 80, 100), (36, 60))
    ]
    cells += [Cell(0, 0, 220, 0.25, 12, grade=g) for g in (-10, -5, 5, 10)]
    cells += [Cell(0, 0, 220, 0.0, 12, kick=k) for k in (-0.4, -0.2, 0.2, 0.4)]
    return cells


def shadow_positions(xp, positions, ids, delta):
    """Translate only virtual terrain on the far side of x=1, including recycled slots."""
    ids = xp.asarray(ids)
    return positions.at[:, ids, 2].add(
        xp.where(positions[:, ids, 0] >= 1.0, delta[:, None], 0.0)
    )
