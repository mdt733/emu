import test from 'node:test';
import assert from 'node:assert/strict';
import { route } from '../src/course.js';

const params = { rise: 0.19, tread: 0.24, grade: 12, approach: 1.1, seed: 736 };

test('six physical stair treads agree with the profile at maximum rise', () => {
  const field = route({ ...params, mode: 'stairs' });
  assert.equal(field.xml.match(/<geom /g).length, 8);
  assert.equal(field.height(1.099), 0);
  for (let i = 0; i < 6; i++) {
    assert.ok(Math.abs(field.height(1.101 + i * 0.24) - (i + 1) * 0.19) < 1e-8);
  }
  assert.ok(Math.abs(field.height(4) - 1.14) < 1e-8);
  assert.equal(route({ ...params, mode: 'drop' }).height(1.11), -0.19);
});

test('trail repeats across actor changes and varies with seed', () => {
  const trail = { ...params, mode: 'trail' };
  const xml = route(trail).xml;
  assert.equal(xml, route(trail).xml);
  assert.notEqual(xml, route({ ...trail, seed: 737 }).xml);
});

import { ArrayFlowObserver, actorTerrainDistance } from '../src/sensor.js';
import fs from 'node:fs';
import load from '@mujoco/mujoco';

const actor = JSON.parse(
  fs.readFileSync(new URL('../../../showcase/champion.emupolicy', import.meta.url), 'utf8'),
);
const contract = actor.observation.sensor_contract;

test('mixed heights reject the grade without dropping usable depth or ignoring stale range samples', () => {
  const flow = new ArrayFlowObserver(contract);
  flow.ring = Array(4).fill({
    gyro: [0, 0, 0],
    flow: [-1, 0],
    flowGyro: [0, 0, 0],
    flowAge: 0,
    flowValid: true,
  });
  const array = {
    ranges: contract.tof4x4_rays_body.map((ray, i) => (i < 8 ? -0.29 : -0.37) / ray[2]),
    valid: Array(16).fill(true),
    age: 1,
  };
  const obs = flow.read([0, 0, -1], array);
  assert.equal(obs.groundConfidence, 0);
  assert.ok(Math.abs(obs.depth - 0.4) < 1e-6);
  assert.ok(Math.abs(obs.velocity[0] - 0.4) < 1e-6);
  assert.equal(obs.velocityConfidence, 0.875);
  array.valid = array.valid.map((_, i) => i === 9 || i === 10);
  assert.ok(Math.abs(flow.read([0, 0, -1], array).depth - 0.4) < 1e-6);
  array.valid[9] = false;
  assert.equal(flow.read([0, 0, -1], array).depth, 0);
});

test('heightfield samples change the actor ray and contact surface without moving ledges', async () => {
  const mj = await load();
  const field = route({ ...params, mode: 'trail', roughness: 0.024 });
  assert.deepEqual(field.tiles, route({ ...params, mode: 'trail' }).tiles);
  const p = { cx: 1.345, y: -0.228 };
  assert.ok(p);
  const ground = field.height(p.cx, p.y);
  const smooth = route({ ...params, mode: 'trail' });
  assert.ok(smooth.height(p.cx, p.y) > ground);
  assert.ok(Math.abs(field.height(1.100001, p.y) - field.height(1.099999, p.y) - params.rise) < 1e-5);
  const xml = actor.robot_xml
    .replace(/<geom\s+name="floor"[^>]*\/>/, field.xml)
    .replace('<worldbody>', field.assets + '<worldbody>');
  const m = mj.MjModel.from_xml_string(xml),
    d = new mj.MjData(m);
  try {
    field.install(m);
    mj.mj_forward(m, d);
    const ray = actorTerrainDistance(
      [p.cx, p.y, ground + 0.4],
      [0, 0, -1],
      m,
      d,
      [],
      null,
      field.raycast(mj, m, d),
    );
    assert.ok(Math.abs(ray - 0.4) < 1e-6);
    const geom = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM.value, 'route_7');
    const hit = mj.mj_rayHfield(m, d, geom, [p.cx, p.y, ground + 0.4], [0, 0, -1], null);
    assert.ok(Math.abs(hit - 0.4) < 1e-6, String(hit));
    const foot = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM.value, 'r_foot_ball');
    for (let j = 0; j < 3; j++) d.qpos[j] += [p.cx, p.y, ground + 0.014][j] - d.geom_xpos[3 * foot + j];
    mj.mj_forward(m, d);
    assert.ok(d.ncon > 0);
  } finally {
    d.delete();
    m.delete();
  }
});

import { guidance } from '../src/drive.js';
test('guidance corrects cross-track error and anticipates bends', () => {
  const command = (y, h = 0, c = () => 0) => guidance(0, y, h, c, 0.36);
  assert.deepEqual(command(0), { vx: 0.36, yaw: 0 });
  assert.ok(command(0.1).yaw < 0 && command(-0.1).yaw > 0);
  assert.ok(command(0, 0, (x) => x * 0.5).yaw > 0);
  assert.ok(command(0, 2 * Math.PI + 0.1).yaw < 0);
  assert.ok(command(0, Math.PI).vx < 0.2);
});

test('banks leave the lesson intact and raise both shoulders', () => {
  const settings = { ...params, mode: 'trail', roughness: 0.008 };
  const plain = route({ ...settings, banks: 0 }),
    banked = route(settings);
  for (const x of [0.01, 0.55, 1.095, 1.12, 3.01, 6.55]) {
    const y = plain.center(x);
    for (const sign of [-1, 1]) {
      const lift = (d) => banked.height(x, y + sign * d) - plain.height(x, y + sign * d);
      assert.equal(lift(0.39), 0);
      assert.ok(lift(0.85) > 0.025);
      assert.ok(lift(1.5) > lift(0.85));
      assert.ok(lift(2.7) > lift(1.5));
    }
  }
});

test('recycle actual heightfields over 100 metres and reverse with no change to live state', async () => {
  const mj = await load(),
    field = route({ ...params, mode: 'trail', roughness: 0.008, edges: 1 });
  const xml = actor.robot_xml
    .replace(/<geom\s+name="floor"[^>]*\/>/, field.xml)
    .replace('<worldbody>', field.assets + '<worldbody>');
  const m = mj.MjModel.from_xml_string(xml),
    d = new mj.MjData(m);
  try {
    field.install(m);
    const ray = field.raycast(mj, m, d);
    const count = m.nhfield;
    const visited = [];
    d.time = 42;
    const qpos = Array.from(d.qpos);
    for (let i = 0; i <= 200; i++) {
      const x = (i <= 100 ? i : 200 - i) + 0.07,
        y = field.center(x) + 0.16;
      const before = field.height(x, y);
      field.advance(x, m, d);
      mj.mj_forward(m, d);
      assert.equal(field.height(x, y), before);
      if (i <= 100) visited.push(before);
      else assert.ok(Math.abs(visited[200 - i] - before) < 1e-6);
      assert.ok(Math.abs(ray([x, y, before + 0.4], [0, 0, -1]) - 0.4) < 1e-5, String(i));
      const grid = field.grids.find((g) => x >= g.t.x && x < g.t.x + g.t.width);
      const id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM.value, 'route_' + grid.slot);
      assert.ok(Math.abs(mj.mj_rayHfield(m, d, id, [x, y, before + 0.4], [0, 0, -1], null) - 0.4) < 1e-5);
      assert.equal(field.grids.length, count);
      assert.equal(d.time, 42);
      assert.deepEqual(Array.from(d.qpos), qpos);
    }
  } finally {
    d.delete();
    m.delete();
  }
});

import { edgeOffset } from '../src/trail.js';
test('natural lips change physical range depth at different X for each foot', async () => {
  const mj = await load();
  for (const edges of [2, 3]) {
    const f = route({ ...params, mode: 'trail', banks: 0, bend: 0, hills: 0, grade: 0, edges });
    const xml = actor.robot_xml
      .replace(/<geom\s+name="floor"[^>]*\/>/, f.xml)
      .replace('<worldbody>', f.assets + '<worldbody>');
    const m = mj.MjModel.from_xml_string(xml),
      d = new mj.MjData(m);
    try {
      f.install(m);
      mj.mj_forward(m, d);
      const ray = f.raycast(mj, m, d);
      const offsets = [-0.25, 0, 0.25].map((y) => edgeOffset(params.seed, 1, y, edges));
      assert.ok(Math.abs(offsets[0] - offsets[2]) > 0.06);
      if (edges === 3) assert.ok(Math.abs(offsets[0] + offsets[2]) > 0.02);
      for (const y of [-0.25, 0, 0.25]) {
        const x = params.approach + edgeOffset(params.seed, 1, y, edges);
        for (const sign of [-1, 1]) {
          const hit = ray([x + 0.025 * sign, y, 0.4], [0, 0, -1]);
          const slant = ray([x + 0.025 * sign - 0.006, y + 0.003, 0.4], [0.02, -0.01, -1]);
          assert.ok(Math.abs(hit - slant) < 1e-5);
          assert.ok(Math.abs(hit - (sign > 0 ? 0.4 - params.rise : 0.4)) < 1e-5);
        }
      }
    } finally {
      d.delete();
      m.delete();
    }
  }
});
