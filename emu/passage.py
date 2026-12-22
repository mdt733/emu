"""Continuous walking practice on the same prisms that supply range readings."""

from .terrain_carpet_mjx import PROFILE_HALF, hash_float

# Explicit fall multiplier and reward per net forward metre.
TREATMENTS = {"standard": (1.0, 0.0), "relief": (0.25, 0.0), "progress": (1.0, 45.0)}


def profile(xp, seeds, height, grade_limit):
    """First ledge at x=1 m, followed by seeded rises, shelves and drops."""
    # Generate only the reachable stretch, even for a long downhill walk.
    i = xp.arange(32)[None, :]
    seed = seeds[:, None]

    def draw(salt):
        return hash_float(xp, i, 0, seed, salt)

    kind = draw(610)
    size = 0.18 + 0.82 * draw(611)
    delta = (
        xp.where(
            kind < 0.34, 0.0, xp.where(kind < 0.67, height, -xp.minimum(height, 0.055))
        )
        * size
    )
    # Retain familiar ground as difficulty rises. Rotate the first obstacle too.
    u = draw(612)
    first = xp.where(
        u < 0.5, height, xp.where(u < 0.75, height * 0.55, -xp.minimum(height, 0.055))
    )
    levels = xp.cumsum(xp.where(i == 0, first, delta), axis=1)
    levels = xp.pad(levels, ((0, 0), (1, 0)))
    idx = xp.clip(xp.arange(2 * PROFILE_HALF) - PROFILE_HALF, 0, 32)
    grade = grade_limit * xp.maximum(0.0, (draw(613)[:, 0] - 0.25) / 0.75)
    return levels[:, idx], grade


def payment(xp, active, diverged, fall, dx, treatment):
    """Adjust only passage lives. Retain the full penalty for invalid physics."""
    scale, per_m = treatment
    valid = active & ~diverged
    cost = xp.where(valid, fall * scale, fall)
    progress = xp.where(valid, per_m * xp.clip(dx, -0.04, 0.04), 0.0)
    return cost, progress
