"""Local fine relief for the Euler H40 school. No world mesh or maps per lane."""


def noise(xp, x, y, seed):
    i = xp.floor(x).astype(xp.int32)
    j = xp.floor(y).astype(xp.int32)
    u = x - i.astype(xp.float32)
    v = y - j.astype(xp.float32)

    def point(a, b):
        n = (
            (a.astype(xp.uint32) * xp.uint32(374761393))
            ^ (b.astype(xp.uint32) * xp.uint32(668265263))
            ^ (seed.astype(xp.uint32) * xp.uint32(982451653))
        )
        n = (n ^ (n >> 13)) * xp.uint32(1274126177)
        return (n ^ (n >> 16)).astype(xp.float32) * (1.0 / 4294967296.0)

    a, b, c, d = point(i, j), point(i + 1, j), point(i, j + 1), point(i + 1, j + 1)
    U, V = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    mix = a - b - c + d
    return (
        a + (b - a) * U + (c - a) * V + mix * U * V,
        6 * u * (1 - u) * (b - a + mix * V),
        6 * v * (1 - v) * (c - a + mix * U),
    )


def surface(xp, x, y, texture):
    """Height below the prism envelope and its two analytic partials.

    Taper to zero near vertical tile walls. This preserves real step heights
    and permits native sphere/prism broad phase to bound all contacts.
    """
    seed, amp = texture[:2]
    while seed.ndim < x.ndim:
        seed, amp = seed[..., None], amp[..., None]

    def border(p):
        t = p - xp.floor(p)
        u = xp.clip((xp.minimum(t, 1 - t) - 0.025) / 0.06, 0.0, 1.0)
        return u * u * (3 - 2 * u), 6 * u * (1 - u) * xp.sign(0.5 - t) / 0.06

    a, b, c = noise(xp, x * 10, y * 10, seed)
    d, e, f = noise(xp, x * 28, y * 28, seed)
    sx, dx = border(x)
    sy, dy = border(y)
    h = 0.67 * a + 0.33 * d - 1
    extra = 0.0
    if len(texture) >= 3:
        strength = texture[2]
        while strength.ndim < x.ndim:
            strength = strength[..., None]
        # Central one-metre strip is identical to the texture control.
        d = xp.abs(y - 0.5) - 0.5
        w = xp.clip(d / 1.5, 0.0, 1.0)
        extra = (
            0.010
            * strength
            * xp.where((d > 0) & (d < 1.5), xp.sign(y - 0.5) / 1.5, 0.0)
        )
        amp = amp + 0.010 * strength * w
    return (
        amp * sx * sy * h,
        amp * sy * (sx * (6.7 * b + 9.24 * e) + dx * h),
        extra * sx * sy * h + amp * sx * (sy * (6.7 * c + 9.24 * f) + dy * h),
    )


def adjust(xp, contact, centers, feet, prisms, texture):
    """Local tangent approximation for 18 mm feet, preserving contact IDs."""
    from .edges import enabled, mapping

    x, y = centers[:, 0], centers[:, 1]
    if enabled(texture):
        x, jx, jy = mapping(xp, x, y, texture)
    h, gx, gy = surface(xp, x, y, texture)
    a, b = contact.geom1, contact.geom2
    foot = (a == feet[0]) | (a == feet[1])
    other = xp.where(foot, b, a)
    eligible = (foot | (b == feet[0]) | (b == feet[1])) & xp.any(
        other[:, None] == prisms[None, :], axis=1
    )
    index = ((a == feet[1]) | (b == feet[1])).astype(xp.int32)
    normal = contact.frame[:, 0, :]
    nz = normal[:, 2]
    active = eligible & (xp.abs(nz) > 0.9) & (contact.dist < 0.02) & (h[index] < 0.0)

    def unit(v):
        return v / xp.maximum(1e-8, xp.linalg.norm(v, axis=1, keepdims=True))

    grad = xp.stack((gx, gy, xp.zeros_like(h)), axis=1)[index]
    raw = normal - nz[:, None] * grad
    deformed = xp.zeros_like(active)
    if enabled(texture):
        # Transform contact normals by the transpose of the world-to-grid
        # Jacobian. Include horizontal wall contacts and the rounded corner.
        deformed = (
            eligible
            & (contact.dist < 0.02)
            & (
                (jx[index] != 1.0)
                | (jy[index] != 0.0)
                | (x[index] != centers[index, 0])
            )
        )
        raw = xp.where(active[:, None], raw, normal)
        raw = (
            raw
            + raw[:, 0, None] * xp.stack((jx - 1, jy, xp.zeros_like(x)), axis=1)[index]
        )
    n = unit(raw)
    tangent = unit(xp.cross(contact.frame[:, 2, :], n))
    frame = xp.stack((n, tangent, xp.cross(n, tangent)), axis=1)
    radius = 0.018
    distance = (radius + contact.dist - h[index] * xp.abs(nz)) * xp.sum(
        n * normal, axis=1
    ) - radius
    if enabled(texture):
        signed = radius + contact.dist - xp.where(active, h[index] * xp.abs(nz), 0.0)
        distance = xp.where(
            deformed,
            signed / xp.maximum(1e-6, xp.linalg.norm(raw, axis=1)) - radius,
            distance,
        )
        active = active | deformed
    pos = (
        centers[index]
        + xp.where(foot, 1.0, -1.0)[:, None] * (radius + 0.5 * distance[:, None]) * n
    )
    return contact.replace(
        dist=xp.where(active, distance, contact.dist),
        frame=xp.where(active[:, None, None], frame, contact.frame),
        pos=xp.where(active[:, None], pos, contact.pos),
    )


def enable(env):
    """Opt in before tracing. Other schools continue to call native mjx.step."""
    from mujoco import mjx

    jnp = env.jnp
    feet = jnp.asarray(env.ids["foot_geoms"])
    prisms = jnp.asarray(env.carpet_prism_geom_ids)
    if env.mj_model.opt.integrator != 0 or not env.feet_only_contacts:
        raise ValueError("Relief requires Euler with feet-only contacts")

    def step(model, data, texture):
        d = mjx.fwd_position(model, data)
        from .edges import enabled, project

        centers = d.geom_xpos[feet]
        collision = d
        if enabled(texture):
            local = project(jnp, centers, texture)
            collision = mjx.collision(
                model, d.replace(geom_xpos=d.geom_xpos.at[feet].set(local))
            )
        contact = adjust(jnp, collision._impl.contact, centers, feet, prisms, texture)
        d = d.replace(_impl=d._impl.replace(contact=contact))
        d = mjx.make_constraint(model, d)
        for stage in (
            mjx.sensor_pos,
            mjx.fwd_velocity,
            mjx.sensor_vel,
            mjx.fwd_actuation,
            mjx.fwd_acceleration,
            mjx.solve,
            mjx.sensor_acc,
            mjx.euler,
        ):
            d = stage(model, d)
        return d

    env.relief_step = env.jax.vmap(step, in_axes=(env.model_in_axes, 0, 0))


def shoulders(xp, centers, samples, seeds, strength):
    """Raise real prism vertices outside y=[0,1], using world coordinates.

    Piecewise slopes steepen outward. A seeded offset per outer tile
    creates additional rock shelves without changing the central lesson.
    """
    from .terrain_carpet_mjx import TILE_SIZE_Z_M

    x, y = centers[:, :, 0], centers[:, :, 1]
    band = xp.minimum(xp.abs(y - 0.5), 3.0)
    d = xp.maximum(
        0.0, xp.abs(y[..., None] + xp.asarray([-0.5, -0.5, 0.5, 0.5]) - 0.5) - 0.5
    )
    bank = 0.09 * d + 0.055 * xp.maximum(d - 1.0, 0.0)
    # Constant across each tile. Avoid a gradient discontinuity inside a prism.
    shelf = band * (0.012 + 0.022 * noise(xp, x - 0.5, y - 0.5, seeds[:, None])[0])
    lift = strength[:, None, None] * (bank + shelf[..., None])
    mean = xp.mean(lift, axis=-1)
    delta = xp.stack((xp.zeros_like(mean), xp.zeros_like(mean), mean), axis=-1)
    values = samples + ((lift - mean[..., None]) / TILE_SIZE_Z_M).reshape(samples.shape)
    return centers + delta, values


def passage_start(xp, seeds):
    """Shared starts for both learners. One fifth practise on the flanks."""
    from .terrain_carpet_mjx import hash_float

    y = 0.12 + 0.76 * hash_float(xp, 0, 0, seeds, 6110)
    return y + xp.where(seeds % 5 == 0, xp.where(y < 0.5, -0.70, 0.70), 0.0)
