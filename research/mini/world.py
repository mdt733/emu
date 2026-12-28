"""Mini locomotion environment. One free biped per MJX world."""

from typing import NamedTuple

import bench
import jax
import jax.numpy as j
import mujoco
from mujoco import mjx

# Along-track intervals start at edge + these offsets. Wide start/end pads.
CUTS = j.array([0.0, 0.16, 0.32, 0.48])
CENTRES = j.array([-0.7, 0.08, 0.24, 0.40, 1.74])
HOME = j.array([0.0, -0.21511951, 0.34906585] * 2)
SPAN = j.array([0.29, 0.48, 0.68] * 2)
ETA = j.array([1.0, 1.0, 0.8] * 2)
LIFE = 350
NAMES = [
    "stand",
    "flat",
    "uphill",
    "downhill",
    "rough",
    "step6",
    "step12",
    "drop",
    "mixed",
]


class State(NamedTuple):
    q: j.ndarray
    v: j.ndarray
    track: j.ndarray
    age: j.ndarray
    action: j.ndarray
    history: j.ndarray
    feet: j.ndarray
    contacts: j.ndarray
    visits: j.ndarray
    planted: j.ndarray
    frontier: j.ndarray


def add_shoes(xml):
    # Two massless contact samples per foot, aligned at the loaded shin angle.
    import math

    angle = 0.34906585 - 0.21511951
    for side in "LR":
        contacts = "".join(
            f'<geom name="{side}{i}foot" type="sphere" pos="{dx * math.cos(angle)} 0 {-0.116 + dx * math.sin(angle)}" size=".009" mass="0"/>'
            for i, dx in enumerate((-0.012, 0.012))
        )
        tag = f'<geom name="{side}foot"'
        if tag not in xml:
            raise ValueError(tag)
        xml = xml.replace(tag, contacts + tag)
    return xml


def build(shoes=False):
    xml = bench.xml(0.120).replace(
        'iterations="60"', 'iterations="5" ls_iterations="5"'
    )
    if shoes:
        xml = add_shoes(xml)
    xml = xml.replace('contype="1" conaffinity="2"', 'contype="0" conaffinity="0"')
    xml = xml.replace('foot" type=', 'foot" contype="1" conaffinity="2" type=')
    pads = "".join(
        f'<body mocap="true" name="pad{i}"><geom type="box" size="{w} 2 .05" contype="2" conaffinity="1"/></body>'
        for i, w in enumerate([0.7, 0.08, 0.08, 0.08, 1.26])
    )
    xml = xml.replace(
        '<geom type="plane" size="2 2 .1" contype="2" conaffinity="1"/>', pads
    )
    m = mujoco.MjModel.from_xml_string(xml)
    assert m.nq == 13 and m.nu == 6 and m.nmocap == 5
    return (
        mjx.put_model(m),
        mjx.make_data(m),
        j.array(
            [
                [
                    m.geom(s + tag + "foot").id
                    for tag in (["", "0", "1"] if shoes else [""])
                ]
                for s in "LR"
            ]
        ),
    )


def course(key, level, exam):
    u = jax.random.uniform(key, (12,))
    # Retain flat and standing births. Information about the course stays outside the policy.
    kind = j.where(
        u[0] < 0.16, 0, j.where(u[1] < 0.65 * level, 2 + j.floor(7 * u[2]), 1)
    )
    kind = j.where(exam >= 0, exam, kind)
    speed = j.where(kind == 0, 0.0, 0.10 + 0.10 * u[3])
    angle = j.deg2rad(
        level * j.select([kind == 2, kind == 3, kind == 8], [5.0, -5.0, 3.0], 0.0)
    )
    h = j.select(
        [kind == 5, kind == 6, kind == 7, kind == 8], [0.006, 0.012, -0.008, 0.006], 0.0
    )
    bumps = j.where((kind == 4) | (kind == 8), 0.004 * (2 * u[4:8] - 1), j.zeros(4))
    return j.concatenate(
        (
            j.array([speed, angle, 0.24 + 0.12 * u[8], u[9] * 6.28]),
            j.zeros(1),
            level * (h + bumps),
        )
    )


def local(x, z, t):
    c, s = j.cos(t[1]), j.sin(t[1])
    along = x * c + z * s
    floor = t[4:][j.sum(along[..., None] >= t[2] + CUTS, axis=-1)]
    return along, z * c - x * s - floor


def pose(t):
    c, s = j.cos(t[1]), j.sin(t[1])
    x, z = t[2] + CENTRES, t[4:9] - 0.05
    pos = j.stack([x * c - z * s, j.zeros(5), x * s + z * c], 1)
    quat = j.array([j.cos(t[1] / 2), 0.0, -j.sin(t[1] / 2), 0.0])
    return pos, j.tile(quat, (5, 1))


def axes(q):
    w, x, y, z = q[3:7]
    return j.array(
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    ), 1 - 2 * (y * y + z * z)


def observe(r):
    gravity, _ = axes(r.q)
    phase = r.track[3] + r.age * 0.02 * 2 * j.pi * 2
    return j.clip(
        j.concatenate(
            (
                gravity,
                r.v[:3] * 2,
                r.v[3:6] / 5,
                (r.q[7:] - HOME) / SPAN,
                r.v[6:] / 10,
                r.action,
                r.contacts.astype(float),
                j.array([r.track[0] * 5, j.sin(phase), j.cos(phase)]),
            )
        ),
        -5,
        5,
    )


def reset(key, level, exam=-1):
    a, b = jax.random.split(key)
    t = course(a, level, exam)
    c, s = j.cos(t[1]), j.sin(t[1])
    q = j.concatenate(
        (j.array([-0.20560925 * s, 0.0, 0.20560925 * c]), pose(t)[1][0], HOME)
    )
    v = 0.015 * jax.random.normal(b, (12,))
    r = State(
        q,
        v,
        t,
        j.int32(0),
        j.zeros(6),
        j.zeros(0),
        j.zeros((2, 3)),
        j.zeros(2, bool),
        j.zeros(2, bool),
        j.zeros(2),
        j.float32(0),
    )
    return r._replace(history=j.tile(observe(r), 4))


def gait(r):
    # A small position reference. The policy can cancel it or step out of phase.
    phase = r.track[3] + r.age * 0.02 * 2 * j.pi * 2
    sign = j.array([1.0, -1.0])
    swing = j.maximum(0.0, sign * j.sin(phase)) ** 2
    bend = 0.34 * swing
    scale = (
        1.0
        if r.track.shape[0] == 9
        else 1.0 - r.track[9] * j.clip((r.age - 40) / 35.0, 0.0, 1.0)
    )
    pitch = sign * scale * 0.095 * j.cos(phase) - 0.60 * bend
    ramp = j.minimum(1.0, r.age / 20.0) * j.clip(r.track[0] / 0.14, 0.0, 1.0)
    return ramp * j.stack([j.zeros(2), pitch, bend], axis=1).reshape(6)


def make_step(shoes=False, instrument=False, springs=None):
    m, template, ids = build(shoes)

    def step(r, raw, rhythm):
        t = r.track
        pos, rot = pose(t)
        initial_v = r.v
        if t.shape[0] > 9:
            initial_v = r.v.at[1].add(j.where(r.age == 120, t[10], 0.0))
        d = template.replace(qpos=r.q, qvel=initial_v, mocap_pos=pos, mocap_quat=rot)
        action = 0.55 * r.action + 0.45 * j.tanh(raw)
        target = (
            HOME
            + j.array([0.0, 0.0, -0.02251617] * 2)
            + SPAN * action
            + rhythm * gait(r)
        )

        if springs is not None:
            target -= springs(r.q[7:], t, nominal=True) / (1.7 * ETA)

        def tick(i, carry):
            if instrument:
                d, accum = carry
            else:
                d = carry
            # Approximate position servos, knee loss and speed-dependent peak limits.
            torque = 1.7 * (target - d.qpos[7:]) - 0.027 * d.qvel[6:]
            cap = bench.STALL * j.clip(
                1 - j.sign(torque) * d.qvel[6:] / bench.SPEED, 0.0, 1.0
            )
            motor = j.clip(torque, -cap, cap)
            if springs is not None:
                d = d.replace(
                    qfrc_applied=j.concatenate((j.zeros(6), springs(d.qpos[7:], t)))
                )
            new_d = mjx.step(m, d.replace(ctrl=ETA * motor))
            if instrument:
                ratio = motor / bench.RATED
                work = j.abs(motor * ETA * d.qvel[6:]) * 0.002
                return new_d, accum + j.stack(
                    [ratio**2, (j.abs(ratio) > 1).astype(ratio.dtype), work]
                )
            return new_d

        if instrument:
            d, accum = jax.lax.fori_loop(0, 10, tick, (d, j.zeros((3, 6))))
        else:
            d = jax.lax.fori_loop(0, 10, tick, d)
        q, v = d.qpos, d.qvel
        samples = d.geom_xpos[ids]
        feet = samples[:, 0]
        x, height = local(q[0], q[2], t)
        fx, gap = local(samples[:, :, 0], samples[:, :, 2], t)
        on = (gap < 0.010) & (gap > 0.003)
        contact = on.any(1)
        visits = r.visits | (on & (fx > t[2] + 0.012)).any(1)
        # Only advance on a fresh landing. Both feet must make ground.
        planted = j.where(contact & ~r.contacts, fx[:, 0], r.planted)
        frontier = j.maximum(r.frontier, j.minimum(planted.min(), x))
        credit = j.clip(frontier - r.frontier, 0.0, 0.09)
        up, heading = axes(q)
        bad = (
            (height < 0.13)
            | (up[2] < 0.55)
            | (heading < 0.3)
            | (x < -0.4)
            | (j.abs(q[1]) > 1.6)
        )
        bad = bad | (~j.all(j.isfinite(j.concatenate((q, v))))) | (j.max(j.abs(v)) > 80)
        done = bad | (r.age + 1 >= LIFE) | (x > t[2] + 2.6)
        speed = (x - local(r.q[0], r.q[2], t)[0]) / 0.02
        slip = j.sum(
            j.where(
                contact & r.contacts,
                j.linalg.norm(feet[:, :2] - r.feet[:, :2], axis=1),
                0.0,
            )
        )
        effort = j.mean(j.square(d.ctrl / ETA / bench.RATED))
        # No forward reward for the body outrunning its feet.
        balanced = j.exp(-120 * (x - planted.mean()) ** 2) * j.clip(
            (up[2] - 0.75) * 4, 0.0, 1.0
        )
        walking = t[0] > 0
        tracking = j.exp(-50 * (speed - t[0]) ** 2)
        single = contact[0] ^ contact[1]
        reward = (
            balanced
            * (
                0.40
                + 0.52 * tracking
                + 0.14 * heading
                + j.where(
                    walking,
                    0.18 * single + 0.44 * j.clip(speed / j.maximum(0.1, t[0]), -1, 1),
                    0.0,
                )
            )
            + j.where(walking, 110.0 * credit, 0.0)
            - 0.14 * j.abs(v[1])
            - 0.05 * j.mean((action - r.action) ** 2)
            - 0.018 * effort
            - 30 * slip
            - 0.008 * j.sum(v[3:6] ** 2)
        )
        new = State(
            q,
            v,
            t,
            r.age + 1,
            action,
            r.history,
            feet,
            contact,
            visits,
            planted,
            frontier,
        )
        new = new._replace(history=j.concatenate((r.history[32:], observe(new))))
        # Sample motor loading at the last substep of every control frame.
        return (
            new,
            j.where(bad, -2.0, reward),
            done,
            bad,
            accum if instrument else j.max(j.abs(d.ctrl / ETA)) / bench.RATED,
        )

    return step
