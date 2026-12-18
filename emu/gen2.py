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

    Every Academy episode has a single physical destination.
    The remaining lessons span easy, transfer, and stretch examples concurrently.
    """
    # Separately learn to balance with a strong depth discontinuity in view.
    # These are CONTROL births, never credited as Academy ascents.
    balance = control & (draws[:, 0] < .20)
    active = academy | balance

    def pick(i, values):
        return xp.asarray(values, dtype=xp.float32)[(draws[:, i]*len(values)).astype(xp.int32)]

    height = pick(1, (8, 16, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80)) / 1000
    distance = .18 + .31 * draws[:, 2]
    speed = pick(3, (.25, .30, .35, .40, .45, .50))
    lift = pick(4, (.012, .036, .060))
    height = xp.where(balance, .032 + .048*draws[:, 1], height)
    distance = xp.where(balance, .18 + .08*draws[:, 2], distance)
    return active, height, distance, xp.where(balance, 0., speed), lift


def draw_lesson(jax, xp, keys, academy, control, ceiling):
    draws = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, 62001), (5,)))(keys)
    active, height, distance, speed, lift = lesson(xp, draws, academy, control)
    # Scale the whole distribution as the school matures. Keep 1/8 of
    # ascents at full difficulty so the learner sees tall edges throughout.
    scaled = height * xp.clip(ceiling/.080, .35, 1.)
    height = xp.where(academy & (draws[:, 0] >= .125), scaled, height)
    return active, height, distance, speed, lift


def shadow_positions(xp, positions, ids, delta):
    """Translate only virtual terrain on the far side of x=1, including recycled slots."""
    ids = xp.asarray(ids)
    return positions.at[:, ids, 2].add(xp.where(positions[:, ids, 0] >= 1., delta[:, None], 0.))


def crossing(xp, *, x0, x1, old_feet, feet, edge, y_error, heading, up,
             bad, contacts, counts, streak, speed, failed):
    """One finite crossing. Distances in world coordinates, no prescribed step cycle.

    Pay changes in a bounded potential, including negative changes on retreat.
    A foot earns its landing once, on its third supported sample. A successful
    exit requires fresh support, a forward-facing body and sustained travel.
    """
    def potential(x, foot_x):
        # Give both legs a gradient while the body is waiting for weight transfer.
        stride = xp.clip(foot_x-edge[:, None], -.12, .12).sum(axis=1)
        return 100*xp.clip(x-edge, -.50, .55) + 45*stride

    dx = x1-x0
    pose = (xp.abs(heading)<.60) & (up>.82) & (bad<.5) & ~failed
    next_counts = xp.minimum(3, counts + (contacts & pose[:, None]).astype(xp.int32))
    landed = (next_counts>=3) & (counts<3)
    both = xp.all(next_counts>=3, axis=1)
    exit_zone = both & pose & (x1>=edge+.32) & (xp.abs(y_error)<.32)
    next_streak = xp.where(exit_zone, streak+1, 0)
    finish = (next_streak>=10) & xp.any(contacts, axis=1) & (dx>0.)
    gain = potential(x1, feet)-potential(x0, old_feet)
    # An unsafe gain cannot pay. Always charge retreats. Overspeed and lane
    # departure cost points, while a brief pause to load the other leg is cheap.
    gain = xp.where(pose, gain, xp.minimum(gain, 0.))
    cost = (.04 + .25*xp.minimum(1., (heading/.50)**2)
            + .12*xp.minimum(1., (y_error/.30)**2)
            + .35*xp.clip((dx/.02-speed-.20)/.3, 0., 1.))
    reward = gain-cost+5.*landed.sum(axis=1)+18.*finish
    return xp.where(failed, -22., reward), next_counts, next_streak, finish
