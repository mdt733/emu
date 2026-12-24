import { foliage } from './woodland.js';
import { trail } from './trail.js';
import * as T from 'three';

function random(seed) {
  return () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
}

// A single description drives the physical XML, range rays, surface mesh and graph.
export function route({
  mode,
  rise,
  drop = rise,
  tread,
  grade,
  approach,
  seed,
  roughness = 0,
  hills = 0.035,
  bend = 0.24,
  banks = 1,
  edges = 0,
}) {
  const tiles = [];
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
  if (mode === 'trail')
    return trail({ seed, roughness, hills, bend, approach, rise, drop, grade, banks, edges });
  add(10, 0);
  const baseHeight = (u) => {
    const t = tiles.find((t) => u < t.x + t.width) || tiles.at(-1);
    return t.z + t.dz * Math.min(1, Math.max(0, (u - t.x) / t.width));
  };
  const xml = tiles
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
  return { tiles, xml, height: baseHeight, baseHeight, end: x - 1, seed, center: () => 0 };
}

export function disposeScenery(group) {
  group.traverse((m) => {
    if (m.isMesh) {
      m.dispose?.();
      m.geometry.dispose();
      m.material.dispose();
    }
  });
}
export function scenery(route) {
  if (route.grids) {
    const group = new T.Group(),
      slots = [];
    group.replaceStrip = (g) => {
      const previous = slots[g.slot];
      if (previous) {
        group.remove(previous);
        disposeScenery(previous);
      }
      const strip = scenery({
        ...route,
        grids: null,
        strip: g.t,
        tiles: [g.t],
        ground: () => route.ground([g]),
        seed: route.seed + Math.imul(g.t.index, 7919),
      });
      slots[g.slot] = strip;
      group.add(strip);
    };
    route.grids.forEach(group.replaceStrip);
    return group;
  }
  const root = new T.Group(),
    rand = random(route.seed + 53);
  const box = new T.BoxGeometry(),
    trunk = new T.CylinderGeometry(0.26, 0.55, 1, 8).rotateX(Math.PI / 2),
    pine = foliage(true),
    tuft = foliage(false),
    rock = new T.IcosahedronGeometry(1, 0);
  const pieces = new Map(),
    matrix = new T.Matrix4();
  function place(geom, color, x, y, z, w, d, h, pitch = 0, roll = 0, yaw = 0) {
    if (!pieces.has(geom)) pieces.set(geom, []);
    matrix.makeRotationFromEuler(new T.Euler(roll, pitch, yaw, 'ZYX'));
    matrix.scale(new T.Vector3(w, d, h)).setPosition(x, y, z);
    pieces.get(geom).push([matrix.clone(), new T.Color(color)]);
  }
  if (route.ground) root.add(route.ground());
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
    if (!route.ground) {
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
    }
    for (let i = 0; i < width * 136; i++) {
      const u = x + rand() * width,
        y = route.center(u) + rand() * 1.15 - 0.575,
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
    for (let i = 0; i < width * 285; i++) {
      const u = x + rand() * width,
        y = route.center(u) + (rand() < 0.5 ? 1 : -1) * (0.58 + rand() ** 2 * 2.8),
        v = route.height(u, y);
      const h = 0.025 + 0.095 * rand();
      place(
        tuft,
        [0x93b445, 0xb4bf50, 0x547f34, 0xe2bf5f, 0x6e9a38][i % 5],
        u,
        y,
        v - 0.005,
        h,
        h,
        h,
        0,
        0,
        rand() * 6,
      );
      if (i % 7 === 0) {
        const tint = [0xffbf28, 0xfff4c4, 0xc1a6ff][i % 3];
        for (let k = 0; k < 5; k++) {
          const a = k * 1.257;
          place(
            rock,
            tint,
            u + 0.008 * Math.cos(a),
            y + 0.008 * Math.sin(a),
            v + h - 0.005,
            0.009,
            0.005,
            0.004,
            0,
            0,
            a,
          );
        }
        place(rock, 0xffa80c, u, y, v + h, 0.006, 0.006, 0.005);
      }
    }
    for (let i = 0; i < width * 12; i++) {
      const u = x + rand() * width,
        y = route.center(u) + (rand() < 0.5 ? 1 : -1) * (0.64 + rand() * 2),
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
  // Jittered cells with a minimum gap, also across strip boundaries.
  const start = route.strip?.x ?? -5,
    count = route.strip ? 1 : Math.ceil((route.end + 10) / 1.25);
  for (let n = 0; n < count; n++)
    for (const side of [-1, 1])
      for (let row = 0; row < 7; row++) {
        if (rand() < 0.25) continue;
        const x = start + 1.25 * (n + 0.22 + 0.56 * rand()),
          y = side * (2.5 + row * 1.24 + 0.62 * rand()),
          z = Math.abs(y) > 4 ? (route.strip?.z ?? 0) - 0.95 : route.height(x, y) - 0.16,
          h = 2.6 + rand() * 4;
        place(trunk, 0x593c2e, x, y, z + h * 0.47, 0.025 * h, 0.025 * h, h, 0, 0, rand() * 6);
        place(pine, [0x265840, 0x376d42, 0x558146, 0x275a50][row % 4], x, y, z, h, h, h, 0, 0, rand() * 6);
      }
  if (route.strip) {
    const t = route.strip;
    place(box, 0x405c3d, t.x + t.width / 2, 0, t.z - 1.1, t.width, 48, 0.4);
  } else {
    for (let i = 0; i < 65; i++) {
      const a = rand() * 6.28;
      place(rock, 0x527771, 6 + 16 * Math.cos(a), 16 * Math.sin(a), -3, 5, 5, 4 + rand() * 6);
    }
    place(box, 0x405c3d, 5, 0, -3.2, 70, 70, 0.4);
  }
  for (const [geometry, items] of pieces) {
    const mesh = new T.InstancedMesh(
      geometry,
      geometry === tuft || geometry === pine
        ? new T.MeshLambertMaterial({ vertexColors: true, side: T.DoubleSide })
        : new T.MeshStandardMaterial({ roughness: 1, flatShading: true }),
      items.length,
    );
    items.forEach(([m, c], i) => {
      mesh.setMatrixAt(i, m);
      mesh.setColorAt(i, c);
    });
    mesh.userData.decoration = geometry !== box;
    mesh.castShadow = geometry === rock || geometry === tuft || geometry === trunk;
    mesh.receiveShadow = true;
    root.add(mesh);
  }
  return root;
}
