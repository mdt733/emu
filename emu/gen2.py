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
    kick: float = 0.


def panel():
    """64 conditions. Two paired replicates in every 128-world launch."""
    cells = [Cell(h, v, d, s, 12)
             for d, s in product((220, 470), (.25, .45))
             for h, v in ([(0, 0)] + [(a, b) for k in (32, 40, 100)
                                      for a, b in ((k, k), (0, k), (k, 0))])]
    cells += [Cell(h, h, 470, .45, lift)
              for h, lift in product((24, 28, 32, 40, 48, 60, 80, 100), (36, 60))]
    cells += [Cell(0, 0, 220, .25, 12, grade=g) for g in (-10, -5, 5, 10)]
    cells += [Cell(0, 0, 220, 0., 12, kick=k) for k in (-.4, -.2, .2, .4)]
    return cells


def lesson(xp, draws, academy, control):
    """Independent draws avoid teaching the student that lift or speed encodes height.

    Keep one quarter of Academy births on the normal multi-lip course.
    The remaining lessons span easy, transfer, and stretch examples concurrently.
    """
    # Separately learn to balance with a strong depth discontinuity in view.
    # These are CONTROL births, never credited as Academy ascents.
    balance = control & (draws[:, 0] < .20)
    active = (academy & (draws[:, 0] < .75)) | balance

    def pick(i, values):
        return xp.asarray(values, dtype=xp.float32)[(draws[:, i]*len(values)).astype(xp.int32)]

    height = pick(1, (8, 16, 20, 24, 26, 28, 30, 32, 34, 36, 40, 44, 48, 56, 64, 80)) / 1000
    distance = .18 + .31 * draws[:, 2]
    speed = pick(3, (.20, .25, .30, .35, .40, .45, .50))
    lift = pick(4, (.012, .036, .060))
    height = xp.where(balance, .032 + .048*draws[:, 1], height)
    distance = xp.where(balance, .18 + .08*draws[:, 2], distance)
    return active, height, distance, xp.where(balance, 0., speed), lift


def draw_lesson(jax, xp, keys, academy, control):
    draws = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, 62001), (5,)))(keys)
    return lesson(xp, draws, academy, control)


def shadow_positions(xp, positions, ids, delta):
    """Translate only virtual terrain on the far side of x=1, including recycled slots."""
    ids = xp.asarray(ids)
    return positions.at[:, ids, 2].add(xp.where(positions[:, ids, 0] >= 1., delta[:, None], 0.))
