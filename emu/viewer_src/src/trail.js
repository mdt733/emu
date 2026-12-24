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

// Keep each vertical riser sharp by ending one grid and starting another.
export function trail(tiles, seed, roughness, hills, bend) {
  const center = (x) => bend * smooth(x / 1.4) * Math.sin(1.34 * x + seed * 0.01);
  const rows = 289,
    dy = 8 / (rows - 1),
    grids = [];
  let xml = '',
    assets = '<asset>';
  for (const [i, t] of tiles.entries()) {
    const cols = 1 + Math.ceil(t.width * 36),
      dx = t.width / (cols - 1);
    const data = new Float32Array(rows * cols);
    let low = Infinity,
      high = -Infinity;
    for (let j = 0; j < rows; j++)
      for (let k = 0; k < cols; k++) {
        const x = t.x + k * dx,
          y = j * dy - 4;
        const ramp = smooth((Math.abs(x) - 0.12) / 0.38);
        const broad = hills * (2 * noise(0.66 * x, 0.66 * y, seed) - 1);
        const fine =
          roughness * (0.67 * noise(10 * x, 10 * y, seed) + 0.33 * noise(28 * x, 28 * y, seed) - 1);
        const h = t.z + (t.dz * k) / (cols - 1) + ramp * (broad + fine);
        low = Math.min(low, h);
        high = Math.max(high, h);
        data[j * cols + k] = h;
      }
    const scale = Math.max(0.001, high - low);
    for (let k = 0; k < data.length; k++) data[k] = clamp((data[k] - low) / scale);
    grids.push({ cols, dx, data, low, scale, t });
    assets +=
      '<hfield name="track_' +
      i +
      '" nrow="' +
      rows +
      '" ncol="' +
      cols +
      '" size="' +
      t.width / 2 +
      ' 4 ' +
      scale +
      ' .45"/>';
    xml +=
      '<geom name="route_' +
      i +
      '" type="hfield" hfield="track_' +
      i +
      '" pos="' +
      (t.x + t.width / 2) +
      ' 0 ' +
      low +
      '"/>';
  }
  assets += '</asset>';
  function install(model) {
    grids.forEach(({ data }, i) => model.hfield_data.set(data, model.hfield_adr[i]));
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
      let best = Infinity;
      for (let i = 0; i < tiles.length; i++) {
        const t = tiles[i];
        if (t.x > Math.max(x, end)) break;
        if (t.x + t.width < Math.min(x, end)) continue;
        const d = mj.mj_rayHfield(model, data, ids[i], origin, dir, null);
        if (d > 0) best = Math.min(best, d);
      }
      return best;
    };
  }
  function ground() {
    const pos = [],
      colors = [],
      faces = [];
    for (const { t, cols, dx, data, low, scale } of grids) {
      for (let j = 0; j < rows; j++)
        for (let k = 0; k < cols; k++) {
          const x = t.x + k * dx,
            y = j * dy - 4,
            p = pos.length / 3,
            z = low + scale * data[j * cols + k];
          const grass = smooth(
            (Math.abs(y - center(x)) - 0.41 + 0.22 * (noise(x * 3, y * 3, seed) - 0.5)) / 0.19,
          );
          const light = 0.55 + 0.45 * noise(x * 7, y * 7, seed) + 0.44 * noise(53 * x, 53 * y, seed);
          pos.push(x, y, z);
          colors.push(
            light * (0.53 - 0.36 * grass),
            light * (0.35 - 0.105 * grass),
            light * (0.18 - 0.11 * grass),
          );
          if (k && j) faces.push(p - cols - 1, p - cols, p, p - cols - 1, p, p - 1);
        }
      if (t.step) {
        for (let j = 0; j < rows; j++) {
          const p = pos.length / 3,
            h = low + scale * data[j * cols];
          pos.push(t.x, j * dy - 4, h, t.x, j * dy - 4, h - t.step);
          colors.push(0.35, 0.22, 0.105, 0.21, 0.12, 0.06);
          if (j) faces.push(p - 2, p - 1, p, p, p - 1, p + 1);
        }
      }
    }
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
    geo.setIndex(faces);
    const mesh = new T.Mesh(
      geo,
      new T.MeshStandardMaterial({ vertexColors: true, flatShading: true, side: T.DoubleSide }),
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
    end: tiles.at(-1).x + tiles.at(-1).width - 1,
  };
}
