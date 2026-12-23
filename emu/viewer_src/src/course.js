import * as T from 'three';

function random(seed) {
  return () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
}

// A single description drives the physical XML, range rays, surface mesh and graph.
export function route({ mode, rise, tread, grade, approach, seed, roughness = 0 }) {
  const rand = random(seed),
    tiles = [];
  let x = -4,
    z = 0;
  function add(width, step, angle = 0) {
    z += step;
    const a = (angle * Math.PI) / 180,
      dz = width * Math.tan(a);
    tiles.push({ x, z, width, a, dz, step });
    x += width;
    z += dz;
  }
  add(4 + approach, 0);
  if (mode === 'stairs') for (let i = 0; i < 6; i++) add(tread, rise);
  if (mode === 'kerb' || mode === 'drop') add(1, mode === 'kerb' ? rise : -rise);
  if (mode === 'slope') add(6, 0, grade);
  if (mode === 'trail') {
    for (let i = 0; i < 20; i++) {
      const step = i === 0 ? rise : rand() < 0.32 ? 0 : (rand() < 0.5 ? -1 : 1) * rise * (0.2 + 0.8 * rand());
      add(0.65 + rand() * 0.9, step, grade * (rand() * 2 - 1));
    }
  }
  add(10, 0);
  const baseHeight = (u) => {
    const t = tiles.find((t) => u < t.x + t.width) || tiles.at(-1);
    return t.z + t.dz * Math.min(1, Math.max(0, (u - t.x) / t.width));
  };
  let xml = tiles
    .map(({ x, z, a, width, dz }, i) => {
      // Local +Z rotates towards -X on an uphill ramp.
      const pos = [x + width / 2 + 0.3 * Math.sin(a), 0, z + dz / 2 - 0.3 * Math.cos(a)];
      return (
        '<geom name="route_' +
        i +
        '" type="box" pos="' +
        pos.join(' ') +
        '" quat="' +
        [Math.cos(a / 2), 0, -Math.sin(a / 2), 0].join(' ') +
        '" size="' +
        [width / 2 / Math.cos(a), 4, 0.3].join(' ') +
        '"/>'
      );
    })
    .join('\n');
  // Fixed raised patches. Use a separate seed so the underlying trail
  // and all ledge locations remain identical when roughness changes.
  const patches = [],
    noise = random(seed + 872);
  if (mode === 'trail' && roughness > 0) {
    for (const t of tiles.slice(0, -1)) {
      const left = Math.max(0.3, t.x + 0.18),
        right = t.x + t.width - 0.18;
      for (let u = left; u < right; u += 0.19) {
        for (const lane of [-1, 0, 1]) {
          if (noise() < 0.33) continue;
          const cx = u + 0.08 * (noise() - 0.5),
            y = lane * 0.26 + 0.19 * (noise() - 0.5);
          const half = 0.038 + 0.045 * noise(),
            side = 0.04 + 0.065 * noise();
          const rise = roughness * (0.18 + 0.82 * noise()),
            a = t.a;
          // Extrude symmetrically around the local slope, with the lower
          // half buried. The upper face is exactly rise above the trail.
          const h = rise * Math.cos(a),
            z = baseHeight(cx);
          const yaw = noise() * Math.PI;
          const rotation = new T.Quaternion().setFromEuler(new T.Euler(0, -a, yaw, 'XYZ'));
          patches.push({ cx, y, z, half, side, h, a, rise, rotation, yaw });
          xml +=
            '<geom name="patch_' +
            patches.length +
            '" type="box" pos="' +
            [cx, y, z].join(' ') +
            '" quat="' +
            [rotation.w, rotation.x, rotation.y, rotation.z].join(' ') +
            '" size="' +
            [half, side, h].join(' ') +
            '"/>';
        }
      }
    }
  }
  const height = (u, y = 0) => {
    let top = baseHeight(u);
    for (const p of patches) {
      if (Math.abs(u - p.cx) > 0.14 || Math.abs(y - p.y) > 0.14) continue;
      const dx = (u - p.cx + p.h * Math.sin(p.a)) / Math.cos(p.a),
        dy = y - p.y;
      const c = Math.cos(p.yaw),
        s = Math.sin(p.yaw);
      if (Math.abs(dx * c + dy * s) <= p.half && Math.abs(dy * c - dx * s) <= p.side)
        top = Math.max(top, p.z + (u - p.cx) * Math.tan(p.a) + p.rise);
    }
    return top;
  };
  return { tiles, patches, xml, height, baseHeight, end: x - 1, seed };
}

export function scenery(route) {
  const root = new T.Group(),
    rand = random(route.seed + 53);
  const box = new T.BoxGeometry(),
    pine = new T.ConeGeometry(1, 1, 8),
    rock = new T.IcosahedronGeometry(1, 0);
  const pieces = new Map(),
    matrix = new T.Matrix4();
  function place(geom, color, x, y, z, w, d, h, pitch = 0, roll = 0, yaw = 0) {
    if (!pieces.has(geom)) pieces.set(geom, []);
    matrix.makeRotationFromEuler(new T.Euler(roll, pitch, yaw, 'ZYX'));
    matrix.scale(new T.Vector3(w, d, h)).setPosition(x, y, z);
    pieces.get(geom).push([matrix.clone(), new T.Color(color)]);
  }
  for (const p of route.patches) {
    const e = new T.Euler().setFromQuaternion(p.rotation, 'ZYX');
    const colour = [0xa28c70, 0x947e62, 0xb39a79, 0x837866][Math.floor((p.yaw * 4) / Math.PI)];
    place(box, colour, p.cx, p.y, p.z, 2 * p.half, 2 * p.side, 2 * p.h, e.y, e.x, e.z);
  }
  for (const t of route.tiles) {
    const { x, z, width, a, dz, step } = t,
      L = width / Math.cos(a);
    function strip(y, w, h, color) {
      place(
        box,
        color,
        x + width / 2 + 0.5 * h * Math.sin(a),
        y,
        z + dz / 2 - 0.5 * h * Math.cos(a),
        L,
        w,
        h,
        -a,
      );
    }
    strip(0, 1.16, 0.6, 0xb69b73);
    for (const side of [-1, 1]) strip(side * 2.29, 3.42, 0.6, 0x728753);
    if (step !== 0) {
      place(
        box,
        step > 0 ? 0xffb35c : 0x6adbc5,
        x + 0.013,
        0,
        z + 0.002 + 0.013 * Math.tan(a),
        0.026,
        1.16,
        0.003,
        -a,
      );
    }
    for (let i = 0; i < width * 280; i++) {
      const u = x + rand() * width,
        y = rand() * 1.15 - 0.575,
        s = 0.002 + rand() * 0.011;
      place(
        rock,
        rand() < 0.5 ? 0x967951 : 0xd6bc92,
        u,
        y,
        route.height(u, y),
        s,
        s * 0.7,
        0.0015,
        0,
        0,
        rand() * 6,
      );
    }
    for (let i = 0; i < width * 350; i++) {
      const u = x + rand() * width,
        y = (rand() < 0.5 ? 1 : -1) * (0.58 + rand() ** 2 * 2.8),
        v = route.height(u);
      const h = 0.025 + 0.095 * rand();
      place(
        pine,
        [0x758c3b, 0x9baf53, 0x506b36, 0xbcc76a][i % 4],
        u,
        y,
        v + h * 0.3,
        0.009,
        h,
        0.009,
        0,
        1.57 + 0.42 * (rand() - 0.5),
        rand() * 6,
      );
      if (i % 12 === 0) place(rock, i % 24 ? 0xfcd466 : 0xfff7d5, u, y, v + h * 0.74, 0.012, 0.012, 0.01);
    }
    for (let i = 0; i < width * 12; i++) {
      const u = x + rand() * width,
        y = (rand() < 0.5 ? 1 : -1) * (0.64 + rand() * 2),
        s = 0.03 + rand() * 0.115;
      place(
        rock,
        rand() < 0.5 ? 0x827967 : 0x978c79,
        u,
        y,
        route.height(u, y),
        s,
        s * 0.8,
        s * 0.63,
        0.2,
        0.2,
        rand() * 6,
      );
    }
  }
  for (let i = 0; i < 260; i++) {
    const x = rand() * (route.end + 16) - 8,
      y = (rand() < 0.5 ? 1 : -1) * (2.2 + rand() * 9),
      z = route.baseHeight(x) - 0.3,
      h = 1 + rand() * 4;
    place(box, 0x49362a, x, y, z, 0.09, 0.09, h);
    for (let j = 0; j < 3; j++) {
      let r = h * (0.225 - j * 0.044);
      place(
        pine,
        [0x204d3c, 0x30674d, 0x46805a][j],
        x,
        y,
        z + h * (0.5 + j * 0.21),
        r,
        h * 0.56,
        r,
        0,
        Math.PI / 2,
      );
    }
  }
  for (let i = 0; i < 65; i++) {
    const a = rand() * 6.28;
    place(rock, 0x527771, 6 + 16 * Math.cos(a), 16 * Math.sin(a), -3, 5, 5, 4 + rand() * 6);
  }
  place(box, 0x405c3d, 5, 0, -3.2, 70, 70, 0.4);
  for (const [geometry, items] of pieces) {
    const mesh = new T.InstancedMesh(
      geometry,
      new T.MeshStandardMaterial({ roughness: 1, flatShading: true }),
      items.length,
    );
    items.forEach(([m, c], i) => {
      mesh.setMatrixAt(i, m);
      mesh.setColorAt(i, c);
    });
    mesh.receiveShadow = true;
    root.add(mesh);
  }
  return root;
}
