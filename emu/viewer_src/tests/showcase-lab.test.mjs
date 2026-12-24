import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { actorName, loadLabActors } from '../src/showcase.js';

const base = 'https://example.org/emu/';
const policy = readFileSync(new URL('../../../showcase/champion.emupolicy', import.meta.url), 'utf8');
const manifest = {
  schema: 1, mode: 'showcase', policy: 'policies/champion.emupolicy',
  label: JSON.parse(policy).source.run_name, trained: true,
};

test('Pages loads one approved actor from the project subpath', async () => {
  const requests = [];
  const { actors } = await loadLabActors(false, base, (url) => {
    requests.push(url.href);
    return requests.length === 1 ? Response.json(manifest) : new Response(policy);
  });
  assert.deepEqual(requests, [base + 'showcase.json', base + manifest.policy]);
  assert.equal(actors.length, 1);
  assert.equal(actorName(actors[0]).toLowerCase(), manifest.label.toLowerCase());
});

test('Pages refuses a preview or mismatched label without using the workstation API', async () => {
  for (const change of [{ trained: false }, { label: 'other' }, { policy: 'policies/other.emupolicy' }]) {
    const requests = [];
    await assert.rejects(loadLabActors(false, base, (url) => {
      requests.push(url.href);
      return requests.length === 1 ? Response.json({ ...manifest, ...change }) : new Response(policy);
    }), /reviewed champion|release manifest/);
    assert.ok(!requests.includes(base + 'actors.json'));
  }
});

test('local lab keeps recurrent actor identity and fails on missing server', async () => {
  const local = { gen3: { name: 'valley-1701' } };
  const { actors } = await loadLabActors(true, base, (url) => {
    assert.equal(url.href, base + 'actors.json');
    return Response.json([local]);
  });
  assert.equal(actorName(actors[0]), local.gen3.name);
  await assert.rejects(loadLabActors(true, base, () => new Response('<html>')), /unavailable/);
});
