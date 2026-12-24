import { soil } from './woodland.js';
import * as T from 'three';

const clamp = (x) => Math.max(0, Math.min(1, x));
const smooth = (x) => ((x = clamp(x)), x * x * (3 - 2 * x));

// Same unsigned lattice and frequencies as emu.relief.
export function noise(x, y, seed) {
  const i = Math.floor(x),
    j = Math.floor(y),
    u = smooth(x - i),
    v = smooth(y - j);
  function hash(a, b) {
    let n = Math.imul(a, 374761393) ^ Math.imul(b, 668265263) ^ Math.imul(seed, 982451653);
    n = Math.imul(n ^ (n >>> 13), 1274126177);
    return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
  }
  return (
    (1 - v) * ((1 - u) * hash(i, j) + u * hash(i + 1, j)) +
    v * ((1 - u) * hash(i, j + 1) + u * hash(i + 1, j + 1))
  );
}

// Mirrors emu.edges.offset with the lateral origin on the painted path.
export function edgeOffset(seed, edge, y, mode) {
  const k = ((((seed % 997) + 37 * edge) % 997) + 997) % 997,
    r = (k * 193 + 71) % 997;
  const kind = mode === 1 ? (r < 249 ? 0 : r < 600 ? 2 : 3) : mode;
  const sign = k % 2 ? -1 : 1;
  if (kind === 2) return sign * (0.24 + (0.26 * ((k * 73) % 997)) / 997) * Math.max(-0.3, Math.min(0.3, y));
  if (kind !== 3) return 0;
  const phase = sign * (0.28 + (0.58 * ((k * 43) % 997)) / 997);
  const freq = sign * (k % 3 === 0 ? -1 : 1) * (3.5 + (2.5 * ((k * 29) % 997)) / 997);
  return (0.15 * (Math.sin(y * freq + phase) - Math.sin(phase))) / (1 + Math.abs(Math.sin(phase)));
}

// Keep each vertical riser sharp by ending one grid and starting another.
export function trail({ seed, roughness, hills, bend, approach, rise, drop, grade, banks, edges = 0 }) {
  const center = (x) => bend * smooth(Math.abs(x) / 1.4) * Math.sin(1.34 * x + seed * 0.01);
  const width = 1.25,
    rows = 289,
    dy = 8 / (rows - 1),
    cols = edges ? 126 : 46,
    dx = width / (cols - 1),
    scale = 2.5;
  // Put the whole irregular lip inside a single physical grid. A half-cell
  // offset straddles the nominal lip rather than moving it a full sample.
  const inset = edges ? 0.205 : 0;
  function displacement(i, y) {
    return edgeOffset(seed, i + 1, y - center(approach + i * width), edges);
  }
  const grids = [],
    tiles = [];
  let xml = '',
    assets = '<asset>';
  // Each section is a function of its signed world index. Integrate the
  // grade in either direction from a retained neighbour to recover altitude.
  function section(index, edge, back = false) {
    const x = approach + index * width;
    const random = (salt) => noise(index, salt, seed);
    const runway = index < 0 && x + width > -0.2;
    const step =
      index === 0
        ? rise
        : runway || random(1) < 0.32
          ? 0
          : (random(2) < 0.5 ? -drop : rise) * (0.2 + 0.8 * random(3));
    const a = runway ? 0 : ((grade * Math.PI) / 180) * (2 * random(4) - 1);
    const dz = width * Math.tan(a);
    return { index, x: x - inset, width, a, step, dz, z: back ? edge - dz : edge + step };
  }
  function shoulder(index, x, y) {
    const d = Math.max(0, Math.abs(y - center(x)) - 0.5);
    const f = Math.min(1, d / 2);
    const lift = 0.09 * d + 0.055 * Math.max(0, d - 1);
    const shelf = (0.012 + 0.022 * noise(index, Math.sign(y - center(x)), seed)) * Math.min(3, d * 2);
    const crags = 0.085 * noise(3 * x, 3 * y, seed) + 0.045 * noise(15 * x, 15 * y, seed);
    return banks * (lift + shelf + f * crags);
  }
  function make(t, slot) {
    const low = t.z - 0.65;
    const data = new Float32Array(rows * cols);
    const previous = section(t.index - 1, t.z - t.step, true);
    for (let j = 0; j < rows; j++) {
      const lateral = j * dy - 4;
      const left = displacement(t.index, lateral),
        right = displacement(t.index + 1, lateral);
      for (let k = 0; k < cols; k++) {
        const x = t.x + k * dx,
          y = j * dy - 4;
        const ramp = smooth((Math.abs(x) - 0.12) / 0.38);
        const broad = hills * (2 * noise(0.66 * x, 0.66 * y, seed) - 1);
        const fine =
          roughness * (0.67 * noise(10 * x, 10 * y, seed) + 0.33 * noise(28 * x, 28 * y, seed) - 1);
        const local = k * dx - inset;
        const distance = local > width / 2 ? local - width : local;
        const shift = local > width / 2 ? right : left;
        const u = local - shift * (1 - smooth((Math.abs(distance) - 0.18) / 0.32));
        const source = u < 0 ? previous : t;
        const h =
          source.z +
          source.dz * (u < 0 ? 1 + u / width : u / width) +
          ramp * (broad + fine) +
          shoulder(source.index, x, y);
        data[j * cols + k] = clamp((h - low) / scale);
      }
    }
    return { t, slot, data, low, scale, cols, dx };
  }
  const origin = section(0, 0);
  tiles.push(origin);
  for (let i = -1; i >= -7; i--) tiles.unshift(section(i, tiles[0].z - tiles[0].step, true));
  for (let i = 1; i <= 10; i++) tiles.push(section(i, tiles.at(-1).z + tiles.at(-1).dz));
  for (const [slot, t] of tiles.entries()) {
    const g = make(t, slot);
    grids.push(g);
    assets +=
      '<hfield name="track_' +
      slot +
      '" nrow="' +
      rows +
      '" ncol="' +
      cols +
      '" size="' +
      width / 2 +
      ' 4 ' +
      scale +
      ' .45"/>';
    xml +=
      '<body name="track_body_' +
      slot +
      '" mocap="true" pos="' +
      (t.x + width / 2) +
      ' 0 ' +
      g.low +
      '"><geom name="route_' +
      slot +
      '" type="hfield" hfield="track_' +
      slot +
      '"/></body>';
  }
  assets += '</asset>';
  function install(model) {
    for (const g of grids) {
      model.hfield_data.set(g.data, model.hfield_adr[g.slot]);
      g.mocap = model.body_mocapid[model.body('track_body_' + g.slot).id];
    }
  }
  // Keep at least six metres behind and eleven ahead. Only a distant
  // mocap collider moves. The policy, clock and nearby contacts stay live.
  function advance(x, model, data, changed) {
    if (!Number.isFinite(x)) return;
    while (x > tiles[7].x + width || x < tiles[7].x - width) {
      const forward = x > tiles[7].x;
      const edge = forward ? tiles.at(-1) : tiles[0];
      const t = forward
        ? section(edge.index + 1, edge.z + edge.dz)
        : section(edge.index - 1, edge.z - edge.step, true);
      const old = forward ? grids.shift() : grids.pop();
      const g = make(t, old.slot);
      if (forward) {
        tiles.shift();
        tiles.push(t);
        grids.push(g);
      } else {
        tiles.pop();
        tiles.unshift(t);
        grids.unshift(g);
      }
      g.mocap = old.mocap;
      model.hfield_data.set(g.data, model.hfield_adr[g.slot]);
      data.mocap_pos.set([t.x + width / 2, 0, g.low], 3 * g.mocap);
      changed?.(g);
    }
  }
  function height(x, y = center(x)) {
    const { cols, data, low, scale, t } = grids.find((g) => x < g.t.x + g.t.width) || grids.at(-1);
    const a = clamp((x - t.x) / t.width) * (cols - 1),
      b = clamp((y + 4) / 8) * (rows - 1);
    const k = Math.min(cols - 2, Math.floor(a)),
      j = Math.min(rows - 2, Math.floor(b));
    const u = a - k,
      v = b - j,
      p = j * cols + k;
    // MuJoCo uses the lower-left to upper-right diagonal.
    return (
      low +
      scale *
        ((1 - Math.max(u, v)) * data[p] +
          Math.min(u, v) * data[p + cols + 1] +
          Math.abs(u - v) * data[p + (u > v ? 1 : cols)])
    );
  }
  // Query the first physical surface along a ray, including the near side
  // of a ledge when its top would lie beyond the sensor range.
  function raycast(mj, model, data) {
    const ids = tiles.map((_, i) => mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM.value, 'route_' + i));

    return (origin, dir) => {
      const x = origin[0],
        end = x + 1.5 * dir[0];
      // A vertical ray exactly along a grid line can miss the native
      // triangle and return the buried base. Use the same triangles directly.
      if (
        dir[0] === 0 &&
        dir[1] === 0 &&
        dir[2] < 0 &&
        Math.abs(origin[1]) <= 4 &&
        x >= tiles[0].x &&
        x <= tiles.at(-1).x + width
      ) {
        const distance = (height(x, origin[1]) - origin[2]) / dir[2];
        return distance > 0 ? distance : Infinity;
      }
      let best = Infinity;
      for (let i = 0; i < tiles.length; i++) {
        const t = tiles[i];
        if (t.x > Math.max(x, end)) break;
        if (t.x + t.width < Math.min(x, end)) continue;
        const d = mj.mj_rayHfield(model, data, ids[grids[i].slot], origin, dir, null);
        if (d > 0) best = Math.min(best, d);
      }
      return best;
    };
  }
  function ground(part = grids) {
    const pos = [],
      uv = [],
      colors = [],
      faces = [];
    for (const { t, cols, dx, data, low, scale } of part) {
      for (let j = 0; j < rows; j++)
        for (let k = 0; k < cols; k++) {
          const x = t.x + k * dx,
            y = j * dy - 4,
            p = pos.length / 3,
            z = low + scale * data[j * cols + k];
          const grass = smooth(
            (Math.abs(y - center(x)) - 0.41 + 0.22 * (noise(x * 3, y * 3, seed) - 0.5)) / 0.19,
          );
          const wall =
            edges && k > 0 && Math.abs(data[j * cols + k] - data[j * cols + k - 1]) * scale > 0.009;
          const light = wall
            ? 0.62
            : 0.55 + 0.45 * noise(x * 7, y * 7, seed) + 0.44 * noise(53 * x, 53 * y, seed);
          pos.push(x, y, z);
          uv.push(x + 0.32 * z, y + 0.21 * z);
          const shade =
            noise(1.16 * x, 0.93 * y, seed + 3) +
            0.37 * noise(5 * x, 5 * y, seed) +
            0.16 * noise(16 * x, 16 * y, seed);
          const sun = 0.52 + 0.8 * smooth((shade - 0.53) / 0.3);
          const tint = noise(x * 2, y * 2, seed + 10);
          const value = light * sun;
          colors.push(
            value * (0.55 - (0.47 - 0.12 * tint) * grass),
            value * (0.35 - (0.2 - 0.13 * tint) * grass),
            value * (0.185 - 0.15 * grass),
          );
          if (k && j) faces.push(p - cols - 1, p - cols, p, p - cols - 1, p, p - 1);
        }
      if (!edges && (t.step || banks)) {
        for (let j = 0; j < rows; j++) {
          const p = pos.length / 3,
            h = low + scale * data[j * cols];
          const y = j * dy - 4;
          const ledge = t.step + shoulder(t.index, t.x, y) - shoulder(t.index - 1, t.x, y);
          uv.push(t.x + h, y, t.x + h - ledge, y);
          pos.push(t.x, y, h, t.x, y, h - ledge);
          colors.push(0.35, 0.22, 0.105, 0.21, 0.12, 0.06);
          if (j) faces.push(p - 2, p - 1, p, p, p - 1, p + 1);
        }
      }
    }
    const geo = new T.BufferGeometry();
    geo.setAttribute('uv', new T.Float32BufferAttribute(uv, 2));
    geo.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
    geo.setIndex(faces);
    geo.computeVertexNormals();
    const mesh = new T.Mesh(
      geo,
      new T.MeshStandardMaterial({
        map: soil(),
        bumpMap: soil(),
        bumpScale: 0.0016,
        vertexColors: true,
        flatShading: true,
        side: T.DoubleSide,
      }),
    );
    mesh.receiveShadow = true;
    return mesh;
  }
  return {
    tiles,
    seed,
    assets,
    xml,
    install,
    ground,
    center,
    height,
    baseHeight: height,
    raycast,
    end: Infinity,
    grids,
    advance,
  };
}
