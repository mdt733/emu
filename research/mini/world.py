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
HOME = j.array([0.0, -0.218, 0.36] * 2)
SPAN = j.array([0.38, 0.70, 0.98] * 2)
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


def build():
    xml = bench.xml(0.120).replace(
        'iterations="60"', 'iterations="5" ls_iterations="5"'
    )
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
        j.array([m.geom(s + "foot").id for s in "LR"]),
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
    x, z = t[2] + CENTRES, t[4:] - 0.05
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
    q = j.concatenate((j.array([-0.207 * s, 0.0, 0.207 * c]), pose(t)[1][0], HOME))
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
    )
    return r._replace(history=j.tile(observe(r), 4))


def make_step():
    m, template, ids = build()

    def step(r, raw):
        t = r.track
        pos, rot = pose(t)
        d = template.replace(qpos=r.q, qvel=r.v, mocap_pos=pos, mocap_quat=rot)
        action = 0.55 * r.action + 0.45 * j.tanh(raw)
        target = HOME + SPAN * action

        def tick(i, d):
            # Approximate position servos, knee loss and speed-dependent peak limits.
            torque = 1.7 * (target - d.qpos[7:]) - 0.027 * d.qvel[6:]
            cap = bench.STALL * j.clip(
                1 - j.sign(torque) * d.qvel[6:] / bench.SPEED, 0.0, 1.0
            )
            return mjx.step(m, d.replace(ctrl=ETA * j.clip(torque, -cap, cap)))

        d = jax.lax.fori_loop(0, 10, tick, d)
        q, v = d.qpos, d.qvel
        feet = d.geom_xpos[ids]
        x, height = local(q[0], q[2], t)
        fx, gap = local(feet[:, 0], feet[:, 2], t)
        contact = (gap < 0.010) & (gap > 0.003)
        visits = r.visits | (contact & (fx > t[2] + 0.012))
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
        reward = (
            0.45 * up[2]
            + 0.20 * heading
            + 0.85 * j.exp(-35 * (speed - t[0]) ** 2)
            + j.where(t[0] > 0, 0.85 * j.clip(speed / t[0].clip(0.1), -1, 1), 0.0)
            - 0.15 * j.abs(v[1])
            - 0.04 * j.mean((action - r.action) ** 2)
            - 0.012 * effort
            - 25 * slip
            - 0.01 * j.sum(v[3:6] ** 2)
        )
        new = State(q, v, t, r.age + 1, action, r.history, feet, contact, visits)
        new = new._replace(history=j.concatenate((r.history[32:], observe(new))))
        # Sample motor loading at the last substep of every control frame.
        return (
            new,
            j.where(bad, -2.0, reward),
            done,
            bad,
            j.max(j.abs(d.ctrl / ETA)) / bench.RATED,
        )

    return step
