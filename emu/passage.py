"""Continuous walking lessons. All policy inputs come from onboard signals."""

from .contracts import CONTROL_DT
from .terrain_carpet_mjx import PROFILE_HALF, hash_float

# Explicit fall multiplier, route-aligned reward enabled.
TREATMENTS = {
    "standard": (0.25, 0.0),
    "bearing": (0.25, 1.0),
    "free": (0.0, 1.0),
    "recover": (0.0, 2.0),
}


def advance(height, attempts, walks, cap):
    """Use starts as denominator so retreating never makes a class look easy."""
    if attempts < 32:
        return height
    rate = walks / attempts
    if rate >= 0.55:
        return min(cap, height + 4)
    if rate < 0.20:
        return max(8, height - 4)
    return height


def profile(xp, seeds, height, grade_limit, down):
    """Draw independent ascent/descent bands on the same rolling prisms."""
    i = xp.arange(32)[None, :]

    def draw(salt):
        return hash_float(xp, i, 0, seeds[:, None], salt)

    up = draw(610) < 0.5
    frontier = xp.where(up, height, down)
    # Match the original 80/55 curriculum exactly until each old limit
    # is passed. Grow exploration with competence, never jump straight to 190.
    cap = xp.where(
        up,
        xp.where(height > 0.080, xp.minimum(0.190, height + 0.024), 0.080),
        xp.where(down > 0.055, xp.minimum(0.120, down + 0.024), 0.055),
    )
    band = draw(611)
    size = xp.where(
        band < 0.35,
        frontier * 0.6,
        xp.where(
            band < 0.75,
            frontier,
            xp.where(band < 0.95, xp.minimum(cap, frontier + 0.008), cap),
        ),
    )
    # Keep stretches of uninterrupted ground between some obstacles.
    delta = xp.where((i > 0) & (draw(612) < 0.34), 0.0, xp.where(up, size, -size))
    levels = xp.pad(xp.cumsum(delta, axis=1), ((0, 0), (1, 0)))
    idx = xp.clip(xp.arange(2 * PROFILE_HALF) - PROFILE_HALF, 0, 32)
    grade = grade_limit * xp.maximum(0.0, (draw(613)[:, 0] - 0.25) / 0.75)
    return levels[:, idx], grade


def payment(xp, active, diverged, fall, dx, treatment, dense, heading_cos, command):
    """Replace most positive shaping with progress along the fixed +X route.

    Keep all penalties, sparse contact payments and ordinary commands intact.
    A stationary walker earns some balance credit. A walker facing away can
    earn no positive dense credit. No lateral position or foot style target.
    """
    scale, enabled = treatment
    valid = active & ~diverged
    cost = xp.where(valid, fall * scale, fall)
    alignment = xp.clip(heading_cos, 0.0, 1.0)
    speed = xp.clip(dx / (CONTROL_DT * xp.maximum(0.20, command)), -4.0, 1.0)
    positive = xp.maximum(dense, 0.0)
    routed = alignment * (0.30 * positive + 2.45 * xp.maximum(speed, 0.0))
    change = routed - positive + 2.45 * xp.minimum(speed, 0.0)
    return cost, xp.where(valid & (enabled > 0), change, 0.0)


def recovery_credit(
    xp, history, active, terminal, x, dx, heading, command, clean, supported
):
    """Hold 70% of forward earnings for 400 ms. Never expose the queue to the actor."""
    speed = xp.clip(dx / (CONTROL_DT * xp.maximum(0.20, command)), 0.0, 1.0)
    held = 0.70 * 2.45 * xp.clip(heading, 0.0, 1.0) * speed
    due, origin, _ = history[:, 0, :].T
    sample = xp.stack((held, x, (clean & supported).astype(history.dtype)), axis=-1)
    queue = xp.concatenate((history[:, 1:, :], sample[:, None, :]), axis=1)
    valid = active & ~terminal
    recovered = clean & (x >= origin + 0.04) & (queue[:, :, 2].sum(axis=1) >= 6)
    released = xp.where(valid & recovered, due, 0.0)
    # Cancel the entire forward component on terminal frames, including
    # the immediate 30%. No change to negative progress or ordinary tasks.
    debit = xp.where(terminal, 2.45 * xp.clip(heading, 0.0, 1.0) * speed, held)
    return xp.where(valid[:, None, None], queue, 0.0), xp.where(
        active, released - debit, 0.0
    )
