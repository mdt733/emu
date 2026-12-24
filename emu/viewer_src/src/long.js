import { PolicyRunner, decodeF32 } from './policy.js';

const sigmoid = (v) => 1 / (1 + Math.exp(-v));
function accumulate(x, w, y) {
  for (let i = 0; i < x.length; i++) {
    const row = i * y.length;
    for (let j = 0; j < y.length; j++) y[j] += x[i] * w[row + j];
  }
}

// Browser equivalent of emu.gen3. Never place the derived cue back into raw history.
export class LongRunner extends PolicyRunner {
  constructor(bundle) {
    super(bundle);
    this.gru = {};
    for (const [name, count] of Object.entries({
      inputs: 90 * 96,
      recurrent: 32 * 96,
      bias: 96,
      projection: 32 * 256,
    })) {
      const arr = decodeF32(bundle.gen3.gru[name]);
      if (arr.length !== count) throw Error('Unexpected Long memory shape');
      this.gru[name] = arr;
    }
    this.h = new Float32Array(32);
    this.reset();
  }
  reset() {
    this.h.fill(0);
    this.error = 0;
  }
  observe(previous, frame) {
    const gy = frame[1],
      gz = frame[2];
    const rate = -(gy * frame[4] + gz * frame[5]) / Math.max(0.25, gy * gy + gz * gz);
    const e = this.error + 0.02 * (previous[312] - rate);
    this.error = Math.atan2(Math.sin(e), Math.cos(e));
  }
  infer(obs) {
    const z = this.normalized;
    for (let i = 0; i < 360; i++) {
      const x = i === 323 ? Math.sin(this.error) : i === 324 ? Math.cos(this.error) : obs[i];
      z[i] = this.mask[i] > 0.5 ? Math.min(10, Math.max(-10, (x - this.mean[i]) / this.std[i])) : x;
    }
    const a = this.gru.bias.slice(),
      b = new Float32Array(96);
    accumulate(
      z.slice(-90).map((x) => Math.max(-5, Math.min(5, x))),
      this.gru.inputs,
      a,
    );
    accumulate(this.h, this.gru.recurrent, b);
    for (let j = 0; j < 32; j++) {
      const keep = sigmoid(a[j] + b[j]),
        gate = sigmoid(a[j + 32] + b[j + 32]);
      this.h[j] = keep * this.h[j] + (1 - keep) * Math.tanh(a[j + 64] + gate * b[j + 64]);
    }
    const first = this.layers[0].forward(z);
    accumulate(this.h, this.gru.projection, first);
    for (let j = 0; j < first.length; j++) first[j] = Math.tanh(first[j]);
    const out = this.layers[2].forward(this.layers[1].forward(first, true));
    for (let j = 0; j < 6; j++) this.action[j] = Math.max(-1, Math.min(1, out[j]));
    return this.action;
  }
}

// Terrain Lab and the inspector must select the same controller for a bundle.
export function createRunner(bundle) {
  return bundle.gen3 ? new LongRunner(bundle) : new PolicyRunner(bundle);
}
