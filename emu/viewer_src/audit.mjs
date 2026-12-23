// Run the actual browser policy, sensor pipeline and MuJoCo WASM without rendering.
import fs from 'node:fs';
import load from '@mujoco/mujoco';
import { EmuBrowserSim } from './src/sim.js';
import { ArrayFlowObserver, TerrainActorObserver } from './src/sensor.js';
import { PolicyRunner } from './src/policy.js';
import { LongRunner } from './src/long.js';
import { trialSettings } from './src/sim-math.js';
import { route } from './src/course.js';

const mj = await load();
function difference(a, b) {
  return Math.max(...Array.from(a, (v, i) => Math.abs(v - b[i])));
}
function trial(bundle, c, frames, mode) {
  const policy = bundle.gen3 ? new LongRunner(bundle) : new PolicyRunner(bundle);
  let parity = 0;
  for (let i = 0; i < c.raw.length; i++) {
    if (i) policy.observe?.(c.raw[i - 1], c.raw[i].slice(-90));
    parity = Math.max(parity, difference(policy.infer(c.raw[i]), c.motor[i]));
  }
  policy.reset?.();
  const field = route({ mode: 'kerb', approach: c.distance, rise: c.mm / 1000, seed: 736 });
  const xml = bundle.robot_xml.replace(/<geom\s+name="floor"[^>]*\/>/, field.xml);
  if (xml === bundle.robot_xml) throw Error('Missing floor');
  const model = mj.MjModel.from_xml_string(xml),
    data = new mj.MjData(model);
  try {
    const obs = c.raw[0],
      contract = bundle.observation.sensor_contract;
    const command = {
      vx: c.speed,
      vy: 0,
      yaw: 0,
      height: obs[313],
      pitch: obs[314],
      roll: obs[315],
      step_height: obs[316],
    };
    const sim = Object.assign(Object.create(EmuBrowserSim.prototype), {
      bundle,
      model,
      data,
      mujoco: mj,
      policy,
      command,
      commandTarget: { ...command },
      phase: c.phase,
      episodePhaseHz: c.hz,
      sensorNoise: true,
      terrainMode: 'flat',
      routeHeight: field.height,
      requestedYaw: 0,
      headingHold: false,
      headingKp: 1,
      shovePreview: {},
      shoveArrow: {},
      prevAction: new Float32Array(6),
      prevRawTarget: new Float32Array(6),
      deliveredCtrl: new Float32Array(6),
      history: Array.from({ length: 4 }, () => new Float32Array(90)),
      baseObsDim: 90,
      terrainObserver: new TerrainActorObserver(contract),
      arraySensor: new ArrayFlowObserver(contract),
      obs: new Float32Array(360),
      fallenFor: 0,
      controlFrames: 0,
      motorTravelRad: 0,
    });
    sim.arraySensor.random = sim.terrainObserver.random = trialSettings(c.group).random;
    if (mode === 'legacy' || mode === 'depth') {
      const read = sim.arraySensor.read.bind(sim.arraySensor);
      sim.arraySensor.read = (gravity, array) => {
        const packet = read(gravity, { ...array, age: 0 });
        if (mode === 'legacy' && !packet.groundConfidence) packet.depth = 0;
        if (array.valid.filter(Boolean).length < 6) {
          packet.velocity = [0, 0];
          packet.velocityConfidence = 0;
        }
        return packet;
      };
    }
    sim.resolveIds();
    data.qpos.set(c.qpos);
    data.qvel.set(c.qvel);
    mj.mj_forward(model, data);
    sim.headingTarget = sim.actualHeading();
    sim.terrainObserver.reset(sim.terrainActorPose(), model, data, sim.footGeomIds, sim.sensorNoise);
    sim.arraySensor.reset(sim.sensorPose(), model, data, sim.sensorNoise);
    const base = sim.buildBaseObs();
    sim.history.forEach((v, i) => {
      v.set(base);
      v.set(obs.slice(i * 90 + 40, i * 90 + 47), 40);
    });
    sim.flattenHistory();
    const initial = difference(sim.obs, obs);
    if (mode === 'history') {
      sim.history.forEach((v, i) => v.set(obs.slice(i * 90, i * 90 + 90)));
      sim.flattenHistory();
    }
    let peak = -Infinity,
      turn = false,
      delta = 0,
      first = 0,
      minUp = 1,
      landing = null;
    for (let k = 0; k < frames; k++) {
      sim.stepControl();
      if (!k) first = difference(sim.prevAction, c.motor[0]);
      if (k < c.motor.length) delta = Math.max(delta, difference(sim.prevAction, c.motor[k]));
      const x = data.qpos[0] - c.distance;
      peak = Math.max(peak, x);
      if (x >= 0 && landing === null) landing = k + 1;
      if (Math.cos(sim.actualHeading()) <= 0) turn = true;
      minUp = Math.min(minUp, sim.bodyRotation()[8]);
      if (sim.fallenFor > 0.18) break;
    }
    const alive = sim.fallenFor <= 0.18;
    const past = data.qpos[0] - c.distance;
    const result = {
      alive,
      past,
      peak,
      turn,
      minUp,
      landing,
      frames: sim.controlFrames,
      initial,
      first,
      delta,
      parity,
    };
    if (!Object.values(result).every((x) => typeof x !== 'number' || Number.isFinite(x)))
      throw Error('Invalid rollout');
    return result;
  } finally {
    data.delete();
    model.delete();
  }
}

for (const file of process.argv.slice(2)) {
  const { name, cases, actor, frames } = JSON.parse(fs.readFileSync(file, 'utf8'));
  const rows = [];
  for (const c of cases) {
    const { raw, motor, qpos, qvel, mjx, ...info } = c;
    const r = { ...info, name, mjx };
    for (const mode of ['legacy', 'depth', 'viewer', 'history']) {
      // Same noise stream for each actor, terrain and initial-history treatment.
      r[mode] = trial(actor, c, frames, mode);
    }
    rows.push(r);
    if (rows.length % 16 === 0) console.log(name, rows.length, '/', cases.length);
  }
  fs.writeFileSync(file + '.scores', JSON.stringify(rows));
}
