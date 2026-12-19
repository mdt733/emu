"""Matched first-life traversals on continuous, irregular two-dimensional grades."""

from itertools import product
import csv
import numpy as np

SEED = 97251
HORIZON = 800
REPS = 32
# Signed discontinuities in mm, grade envelope in degrees.
ROUTES = dict(
    crest=(16, 14, -23, 5),
    hollow=(-21, -13, 29, 6),
    stagger=(33, -24, 18, 7),
    shelf=(-12, 41, -18, 8),
)
PUSHES = (0, -1, 1)


def trials(reps=REPS):
    return [
        dict(
            route=name,
            push=push,
            rep=r,
            first=a,
            second=b,
            third=c,
            grade=g,
            start_frame=45 + (r * 37) % 246,
            speed=(0.30, 0.41)[r % 2],
        )
        for name, push, r in product(ROUTES, PUSHES, range(reps))
        for a, b, c, g in [ROUTES[name]]
    ]


def fixture(xp, rows):
    from .terrain_carpet_mjx import PROFILE_HALF

    def col(k):
        return xp.asarray([r[k] for r in rows], dtype=xp.int32)

    x = xp.arange(-PROFILE_HALF, PROFILE_HALF)
    profile = sum(
        (x[None, :] >= i) * col(k)[:, None]
        for i, k in enumerate(("first", "second", "third"), 1)
    )
    return dict(
        profile=profile.astype(xp.float32) / 1000,
        grade=col("grade").astype(xp.float32),
        group=col("rep"),
        push=col("push"),
        start=col("start_frame"),
    )


def force(xp, trail, frame, live):
    # Eight 20 ms frames. A zero-force sibling has the same terrain, RNG and commands.
    active = live & (frame >= trail["start"]) & (frame < trail["start"] + 8)
    y = xp.where(active, trail["push"] * 0.60, 0.0).astype(xp.float32)
    return xp.stack((xp.zeros_like(y), y, xp.zeros_like(y)), axis=1)


def evaluate(actor_path, folder, cpu=False, reps=REPS):
    from .ppo import configure_jax, require_backend

    configure_jax("cpu" if cpu else "cuda")
    require_backend(cpu)
    from .policy_export import load_exported_actor_for_exam
    from scripts.probes import evaluator
    from scripts.gen2 import write_rows

    rows = trials(reps)
    print(f"Trails · {len(rows)} first lives × {HORIZON} frames", flush=True)
    p, n, a = load_exported_actor_for_exam(actor_path)
    result = evaluator(
        p,
        n,
        a,
        np.array([r["first"] / 1000 for r in rows]),
        np.array([[r["speed"], 0.0, 0.0] for r in rows]),
        trail_rows=rows,
    )
    for i, r in enumerate(rows):

        def val(k):
            v = float(result[k][i])
            if not np.isfinite(v):
                raise ValueError("Nonfinite trail result " + k)
            return v

        if abs(val("actual_lip_m") - r["first"] / 1000) > 0.0005:
            raise ValueError("Wrong first trail seam")
        alive = int(val("survived"))
        r.update(
            survived=alive,
            frames=int(val("first_life_frames")),
            grade_x=val("actual_grade_deg"),
            grade_y=val("trail_grade_y"),
            turned=int(val("trail_turn")),
            final_x=val("trail_x"),
            final_offset=val("trail_y"),
            peak_progress=val("best_forward_progress_m"),
            tail_speed=val("final2s_horizontal_speed_mps"),
            speed_error=val("speed_mae_mps"),
            work=val("positive_servo_shaft_work_j"),
            support=val("mean_support"),
            bad=val("bad_contact_fraction"),
        )
        r["finish"] = int(finish(r))
    write_rows(folder / "trails.csv", rows)


def finish(r):
    return bool(
        r["survived"]
        and not r["turned"]
        and r["final_x"] >= 3.4
        and abs(r["final_offset"]) <= 0.75
        and r["tail_speed"] >= 0.12
        and r["support"] >= 0.4
        and r["bad"] <= 0.02
    )


def summarize(rows, reps=REPS):
    spec = trials(reps)
    if len(rows) != len(spec):
        raise ValueError("Missing trail worlds")
    indexed = {}
    for raw, expected in zip(rows, spec):
        if any(str(raw[k]) != str(v) for k, v in expected.items()):
            raise ValueError("Trail world identity mismatch")
        r = {k: float(v) for k, v in raw.items() if k != "route"}
        if not np.isfinite(list(r.values())).all() or r["finish"] != finish(r):
            raise ValueError("Invalid trail score")
        key = (raw["route"], r["rep"], r["push"])
        indexed[key] = r
        base = indexed[key[0], key[1], 0]
        if any(abs(r[k] - base[k]) > 0.001 for k in ("grade_x", "grade_y")):
            raise ValueError("Unmatched push terrain")

    def total(field, route=None, pushed=None):
        return sum(
            int(r[field])
            for (name, _, p), r in indexed.items()
            if (route is None or route == name)
            and (pushed is None or bool(p) == pushed)
        )

    return dict(
        survival=total("survived"),
        finishes=total("finish"),
        distance=sum(
            int(r["survived"] and r["final_x"] >= 3.4 and not r["turned"])
            for r in indexed.values()
        ),
        unpushed=total("finish", pushed=False),
        pushed=total("finish", pushed=True),
        robust=sum(
            all(indexed[name, i, p]["finish"] for p in PUSHES)
            for name in ROUTES
            for i in range(reps)
        ),
        routes={name: total("finish", name) for name in ROUTES},
    )
