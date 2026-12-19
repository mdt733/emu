"""Demonstration replay and the examiner's zero-residual control."""

KNOTS = 9
KNOT_INTERVAL = 20
BOUND = 0.45


def residual_at(xp, knots, i):
    k = xp.minimum(i // KNOT_INTERVAL, KNOTS - 2)
    frac = xp.clip((i - k * KNOT_INTERVAL) / KNOT_INTERVAL, 0.0, 1.0)
    return xp.where(
        i < (KNOTS - 1) * KNOT_INTERVAL,
        (1 - frac) * knots[:, k, :] + frac * knots[:, k + 1, :],
        0.0,
    )


def weighted_replay_loss(xp, pred, target, weight):
    return xp.mean(weight * xp.mean(xp.square(pred - target), axis=-1))
