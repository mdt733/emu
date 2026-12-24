"""Free-base small biped feasibility bench. SI internally, angles in radians."""
import itertools
import csv
import sys

import mujoco as mj
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import brentq

THIGH, SHIN, RADIUS = .0838, .125, .009
RATED, STALL, SPEED = .75 * .0980665, 2.3 * .0980665, np.pi / .30
TICKS = 10  # 50 Hz decisions, 500 Hz physics


def xml(payload):
    """Approximate mass split per leg: fixed 65 g, hip 32 g, thigh 35 g, shin 22 g."""
    if not np.isfinite(payload) or payload <= 0:
        raise ValueError("expected positive body mass in kg")
    legs, motors = [], []
    for name, side in [('L', 1), ('R', -1)]:
        y = .044 * side
        legs.append(f"""
        <geom type="box" pos="0 {y} 0" size=".022 .014 .016" mass=".065"/>
        <body name="{name}" pos="0 {y} 0">
          <joint name="{name}roll" axis="1 0 0" range="-40 40"/>
          <geom type="sphere" size=".016" mass=".032"/>
          <body>
            <joint name="{name}pitch" axis="0 1 0" range="-90 90"/>
            <geom type="capsule" fromto="0 0 0 0 0 -{THIGH}" size=".008" mass=".035"/>
            <body pos="0 0 -{THIGH}">
              <joint name="{name}knee" axis="0 1 0" range="-129 129"/>
              <geom type="capsule" fromto="0 0 0 0 0 -{SHIN-RADIUS}" size=".006" mass=".019"/>
              <geom name="{name}foot" type="sphere" pos="0 0 -{SHIN-RADIUS}" size="{RADIUS}" mass=".003"/>
            </body>
          </body>
        </body>""")
        for joint in ('roll', 'pitch', 'knee'):
            motors.append(f'<motor joint="{name}{joint}" ctrlrange="{-STALL} {STALL}"/>')
    return f"""<mujoco model="Mini">
    <option timestep=".002" iterations="60" tolerance="1e-12"/>
    <default>
      <joint damping=".002" armature=".00003"/>
      <geom contype="1" conaffinity="2" friction=".85 .005 .001" solref=".008 1"/>
    </default>
    <worldbody>
      <geom type="plane" size="2 2 .1" contype="2" conaffinity="1"/>
      <body name="core" pos="0 0 .21">
        <freejoint/>
        <geom type="box" size=".035 .035 .02" pos="0 0 .025" mass="{payload}"/>
        {''.join(legs)}
      </body>
    </worldbody>
    <actuator>{''.join(motors)}</actuator>
    </mujoco>"""


def standing(payload, bend):
    """Place the feet under the COM, find springy contact depth and inverse statics."""
    m = mj.MjModel.from_xml_string(xml(payload))
    d = mj.MjData(m)
    knee = np.deg2rad(bend)

    def offset(pitch):
        d.qpos[7:] = [0, pitch, knee] * 2
        mj.mj_forward(m, d)
        return d.geom('Lfoot').xpos[0] - d.subtree_com[1, 0]

    offset(brentq(offset, -np.pi/2, 0))
    d.qpos[2] += RADIUS - d.geom('Lfoot').xpos[2]
    z = d.qpos[2]
    jac = np.zeros((3, m.nv))
    force = np.zeros(m.nv)
    for side in 'LR':
        mj.mj_jacGeom(m, d, jac, None, m.geom(side+'foot').id)
        force += jac[2] * m.body_mass.sum() * 9.81 / 2
    d.ctrl[:] = d.qfrc_bias[6:] - force[6:]
    if abs(d.ctrl).max() >= STALL:
        raise ValueError("standing torque exceeds stall")

    def residual(height):
        d.qpos[2] = height
        mj.mj_forward(m, d)
        return d.qacc[2]

    residual(brentq(residual, z-.005, z))
    return m, d


def feedback(m, d):
    """Local optimal state feedback around the supported equilibrium."""
    n = 2*m.nv
    a, b = np.empty((n, n)), np.empty((n, m.nu))
    mj.mjd_transitionFD(m, d, 1e-6, True, a, b, None, None)
    # Hold each torque command for a whole control frame.
    block = np.eye(n+m.nu)
    block[:n] = np.hstack((a, b))
    frame = np.linalg.matrix_power(block, TICKS)
    # Translation and absolute yaw need no restoring controller.
    idx = np.delete(np.arange(n), [0, 1, 5])
    A, B = frame[np.ix_(idx, idx)], frame[idx, n:]
    Q = np.diag([100, 10, 10] + [1]*6 + [.002]*m.nv)
    R = 1000*np.eye(m.nu)
    P = solve_discrete_are(A, B, Q, R)
    k = np.zeros((m.nu, n))
    k[:, idx] = np.linalg.solve(R+B.T@P@B, B.T@P@A)
    return k


def trial(m, ref, gain, cap, push, efficiency=1., seconds=3):
    d = mj.MjData(m)
    d.qpos[:] = ref.qpos
    eta = np.array([1., 1., efficiency]*2)
    state = np.empty(2*m.nv)
    peak, worst, sat = 0., 0., 0
    for i in range(round(seconds*50)*TICKS):
        if i % TICKS == 0:
            mj.mj_differentiatePos(m, state[:m.nv], 1., ref.qpos, d.qpos)
            state[m.nv:] = d.qvel
            command = (ref.ctrl - gain @ state) / eta
        # Linear motoring envelope. Opposing torque never exceeds static cap.
        available = np.minimum(cap, STALL*np.clip(
            1 - np.sign(command)*d.qvel[6:]/SPEED, 0, 1))
        motor = np.clip(command, -available, available)
        sat += int(np.any(abs(command) > available))
        d.ctrl[:] = eta * motor
        d.xfrc_applied[1, 0] = push if 250 <= i < 300 else 0.
        mj.mj_step(m, d)
        peak = max(peak, abs(motor).max())
        tilt = np.arccos(np.clip(d.xmat[1, 8], -1, 1))
        worst = max(worst, np.rad2deg(tilt))
        if (not np.isfinite(d.qpos).all() or d.qpos[2] < .8*ref.qpos[2]
                or worst > 30 or d.warning.number.any()):
            break
    ok = (d.time >= seconds-.001 and worst <= 30 and tilt < np.deg2rad(5)
          and abs(d.qpos[2]-ref.qpos[2]) < .005 and np.linalg.norm(d.qvel[:3]) < .03
          and d.ncon == 2 and all(m.geom(c.geom2).name.endswith('foot') for c in d.contact)
          and not d.warning.number.any())
    return int(ok), round(d.time, 3), round(worst, 2), round(peak, 5), round(sat/(i+1), 3)


def main():
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('body_g bend_deg hip_mm static_knee_Nm loaded_knee_Nm efficiency limit push_N pass seconds tilt_deg peak_Nm saturated'.split())
    for grams, bend in itertools.product((60, 120, 180), (10, 15, 20, 35, 50, 65)):
        m, ref = standing(grams/1000, bend)
        # Vertical load proxy only. No claim of lateral equilibrium on one foot.
        jac = np.empty((3, m.nv))
        mj.mj_jacGeom(m, ref, jac, None, m.geom("Lfoot").id)
        loaded = ref.qfrc_bias[8] - jac[2, 8]*m.body_mass.sum()*9.81
        k = feedback(m, ref)
        for eta, (name, cap), push in itertools.product(
                (1., .8), [('rated', RATED), ('stall', STALL)], (0., .003, -.003, .01, -.01, .1, -.1)):
            out.writerow([grams, bend, round(ref.qpos[2]*1000, 1), round(abs(ref.ctrl[2]), 5),
                          round(abs(loaded), 5), eta, name, push, *trial(m, ref, k, cap, push, eta)])


if __name__ == '__main__':
    main()
