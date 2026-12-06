import assert from 'node:assert/strict';
import {test} from 'node:test';
import {bridgeForce,previewQuery,sweepCases,bridgeVerdict} from '../src/bridge-preview.js';
test('bounded force and spatial/temporal release',()=>{
  for(const x of [.65,.70,1.18,1.25])assert.deepEqual(bridgeForce(50,x,0,.16,1,1,5),[0,0]);
  for(const age of [0,200,300])assert.deepEqual(bridgeForce(age,1,0,.16,1,1,5),[0,0]);
  assert.deepEqual(bridgeForce(50,1,0,.16,1,1,5),[1,2.5]);
  assert.deepEqual(bridgeForce(50,1,.16,.16,1,1,5),[0,2.5]);
  assert.deepEqual(bridgeForce(50,1,0,.16,0,0,5),[0,0]);
});
test('exact 0-100mm preview',()=>{
  for(const height of [0,60,100])assert.equal(previewQuery('?student=A-s9501&height='+height+'&up=1&forward=.75').height,height);
  assert.throws(()=>previewQuery('?student=../escape&height=60&up=1&forward=1'));
  assert.throws(()=>previewQuery('?student=A-s9501&height=101&up=1&forward=1'));
});
test('66 unique matched cases',()=>{
  const c=sweepCases();assert.equal(c.length,66);assert.equal(new Set(c.map(x=>JSON.stringify(x))).size,66);
  for(let h=0;h<=100;h+=10)for(const s of [true,false])assert.equal(c.filter(x=>x.height===h&&x.supported===s).length,3);
});
test('five consecutive support frames and survival',()=>{
  const fresh=()=>({age:0,streak:0,traversed:false,result:null});
  let s=fresh();for(let i=0;i<5;i++)assert.equal(bridgeVerdict(s,true,false),null);
  assert.equal(bridgeVerdict(s,false,true),'fall');
  s=fresh();for(let i=0;i<349;i++)assert.equal(bridgeVerdict(s,i<5,false),null);assert.equal(bridgeVerdict(s,false,false),'mission');
  s=fresh();for(let i=0;i<349;i++)bridgeVerdict(s,i%2===0,false);assert.equal(bridgeVerdict(s,false,false),'timeout');
});
