import test from 'node:test';
import assert from 'node:assert/strict';
import { route, scenery, disposeScenery } from '../src/course.js';

test('rebuilding a trail strip leaves physical samples intact and reuses the soil texture', () => {
  const field = route({
    mode: 'trail',
    seed: 736,
    rise: 0.08,
    grade: 0,
    approach: 1.1,
    edges: 1,
    roughness: 0.008,
  });
  const grid = field.grids[7],
    samples = grid.data.slice();
  const world = scenery(field);
  const original = world.children[7];
  const ground = original.children[0];
  const { position, uv, normal } = ground.geometry.attributes;
  assert.equal(position.count, samples.length);
  assert.equal(uv.count, position.count);
  assert.equal(normal.count, position.count);
  for (let i = 0; i < samples.length; i += 73) {
    assert.ok(Math.abs(position.getZ(i) - (grid.low + grid.scale * samples[i])) < 1e-6);
  }
  const layout = (strip) =>
    strip.children.filter((m) => m.userData.decoration).map((m) => m.instanceMatrix.array);
  const before = layout(original);
  assert.ok(before.length >= 4);
  let disposed = false;
  ground.geometry.addEventListener('dispose', () => {
    disposed = true;
  });
  world.replaceStrip(grid);
  assert.ok(disposed);
  assert.equal(world.children.length, field.grids.length);
  const rebuilt = world.children.at(-1);
  assert.deepEqual(layout(rebuilt), before);
  assert.equal(rebuilt.children[0].material.map, ground.material.map);
  assert.deepEqual(grid.data, samples);
  disposeScenery(world);
});
