"""Seeded ledges in world metres. X is forward, Y is lateral.

Map each sample to the existing rolling prism grid. At the lip this is
a pure shear, fading to identity before the tile recycling midpoint.
"""


def enabled(relief):
    return relief is not None and len(relief) == 4


def offset(xp, edge, y, relief):
    """Forward shift and dy. Mode 1 mixes shapes, 2/3 isolate the two probes."""
    seed, mode = relief[0], relief[3]
    while seed.ndim < y.ndim:
        seed, mode = seed[..., None], mode[..., None]
    # Different ledges get different handedness, angle and wavelength.
    k = (seed % 997 + 37 * edge.astype(xp.int32)) % 997
    r = (k * 193 + 71) % 997
    kind = xp.where(mode == 1, xp.where(r < 249, 0, xp.where(r < 600, 2, 3)), mode)
    sign = xp.where(k % 2 == 0, 1.0, -1.0)
    lateral = y - 0.5
    tilt = sign * (0.24 + 0.26 * ((k * 73) % 997) / 997)
    straight = tilt * xp.clip(lateral, -0.30, 0.30)
    phase = sign * (0.28 + 0.58 * ((k * 43) % 997) / 997)
    freq = sign * xp.where(k % 3 == 0, -1.0, 1.0) * (3.5 + 2.5 * ((k * 29) % 997) / 997)
    a = lateral * freq + phase
    # Anchor curved steps at the nominal centreline run-up.
    amp = 0.15 / (1 + xp.abs(xp.sin(phase)))
    curve = amp * (xp.sin(a) - xp.sin(phase))
    shift = xp.where(kind == 2, straight, xp.where(kind == 3, curve, 0.0))
    slope = xp.where(
        kind == 2,
        tilt * (xp.abs(lateral) < 0.30),
        xp.where(kind == 3, amp * freq * xp.cos(a), 0.0),
    )
    return shift, slope


def mapping(xp, x, y, relief):
    edge = xp.floor(x + 0.5)
    delta = x - edge
    shift, slope = offset(xp, edge, y, relief)
    u = xp.clip((xp.abs(delta) - 0.18) / 0.32, 0.0, 1.0)
    gate = 1 - u * u * (3 - 2 * u)
    # dx'/dx >= 1 - .15*1.5/.32 > 0, so adjacent ledges never fold.
    return (
        x - gate * shift,
        1 + shift * 6 * u * (1 - u) * xp.sign(delta) / 0.32,
        -gate * slope,
    )


def project(xp, points, relief):
    if not enabled(relief):
        return points
    x = mapping(xp, points[..., 0], points[..., 1], relief)[0]
    return xp.concatenate((x[..., None], points[..., 1:]), axis=-1)


def past(xp, xy, edge, relief):
    if enabled(relief):
        edge = edge + offset(xp, edge, xy[..., 1], relief)[0]
    return xy[..., 0] - edge
