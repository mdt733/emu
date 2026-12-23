import test from 'node:test';
import assert from 'node:assert/strict';
import { route } from '../src/course.js';

const params = {rise: .19, tread: .24, grade: 12, approach: 1.1, seed: 736};

test('six physical stair treads agree with the profile at maximum rise', () => {
  const field = route({...params,mode:'stairs'});
  assert.equal(field.xml.match(/<geom /g).length,8);
  assert.equal(field.height(1.099),0);
  for(let i=0;i<6;i++) {
    assert.ok(Math.abs(field.height(1.101+i*.24) - (i+1)*.19)<1e-8);
  }
  assert.ok(Math.abs(field.height(4)-1.14)<1e-8);
  assert.equal(route({...params,mode:'drop'}).height(1.11),-.19);
});

test('trail repeats across actor changes and varies with seed', () => {
  const trail = {...params,mode:'trail'};
  const xml = route(trail).xml;
  assert.equal(xml,route(trail).xml);
  assert.notEqual(xml,route({...trail,seed:737}).xml);
});
