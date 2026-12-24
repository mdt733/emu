import * as T from 'three';

// One seamless, mipmapped sheet of soil grain shared across the rolling strips.
let grit;
export function soil() {
  if (grit) return grit;
  const n = 512,
    pixels = new Uint8Array(n * n * 4);
  let seed = 2731;
  const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const field = new Float32Array(n * n);
  for (const size of [16, 32, 64, 128, 256, 512]) {
    const tile = Float32Array.from({ length: size * size }, random);
    const at = (x, y) => tile[(y % size) * size + (x % size)];
    for (let i = 0; i < field.length; i++) {
      const u = ((i % n) * size) / n,
        v = (Math.floor(i / n) * size) / n,
        x = Math.floor(u),
        y = Math.floor(v);
      const row = (j) => at(x, j) * (1 - u + x) + at(x + 1, j) * (u - x);
      field[i] += (row(y) * (1 - v + y) + row(y + 1) * (v - y) - 0.5) * (size >= 128 ? 0.24 : 0.13);
    }
  }
  field.forEach((f, i) => {
    const c = Math.max(34, Math.min(255, 190 + 255 * f));
    pixels.set([c, c, c, 255], 4 * i);
  });
  grit = new T.DataTexture(pixels, n, n);
  grit.wrapS = grit.wrapT = T.RepeatWrapping;
  grit.generateMipmaps = true;
  grit.minFilter = T.LinearMipmapLinearFilter;
  grit.magFilter = T.LinearFilter;
  grit.anisotropy = 4;
  grit.needsUpdate = true;
  return grit;
}

// A tuft and a whole fir each compile to one small template. Colour gradients
// bake in the darker roots and the light passing through the tips.
export function foliage(tree) {
  const p = [],
    c = [];
  function triangle(a, b, d, l, m, n) {
    p.push(...a, ...b, ...d);
    for (const k of [l, m, n]) c.push(k, k, 0.93 * k);
  }
  if (tree) {
    for (let i = 0; i < 64; i++) {
      const a = i * 2.4,
        z = 0.19 + i * 0.012,
        r = (1 - z) * (0.19 + 0.063 * Math.sin(i * 37));
      const pt = (length, w, h) => [
        r * (length * Math.cos(a) - w * Math.sin(a)),
        r * (length * Math.sin(a) + w * Math.cos(a)),
        z + h,
      ];
      const top = pt(0.1, 0, 0.12),
        mid = pt(0.82, 0, 0.023);
      for (const s of [-1, 1]) {
        const flank = pt(0.76, 0.38 * s, -0.035);
        triangle(top, flank, mid, 0.39, 0.62, 1.18);
        // Fork the end of each branch into drooping fans.
        for (let j = 0; j < 4; j++) {
          const t = j / 4;
          const tip = pt(1.22 - 0.35 * t, (0.045 + 0.47 * t) * s, -0.034 - 0.028 * Math.sin(i * 7 + j * 4));
          triangle(
            pt(0.82 - 0.06 * t, 0.38 * t * s, 0.023 - 0.058 * t),
            pt(0.805 - 0.06 * t, 0.38 * (t + 0.25) * s, 0.009 - 0.058 * t),
            tip,
            1.18 - 0.56 * t,
            1.04 - 0.56 * t,
            0.8 + 0.25 * Math.sin(i + j),
          );
        }
        triangle(top, pt(0.02, 0, -0.028), flank, 0.39, 0.25, 0.62);
      }
    }
  } else {
    for (let i = 0; i < 9; i++) {
      const a = i * 2.4,
        h = 0.56 + 0.43 * Math.cos(i * 7),
        w = 0.034;
      const pt = (r, t, z) => [r * Math.cos(a) - t * Math.sin(a), r * Math.sin(a) + t * Math.cos(a), z];
      const l = pt(0.19, -w, h * 0.62),
        r = pt(0.19, w, h * 0.62);
      triangle(pt(0.05, -w, 0), pt(0.05, w, 0), l, 0.19, 0.19, 0.83);
      triangle(pt(0.05, w, 0), r, l, 0.19, 0.83, 0.83);
      triangle(l, r, pt(0.32 + i * 0.035, 0, h), 0.83, 0.83, 1.56);
    }
  }
  const geo = new T.BufferGeometry();
  geo.setAttribute('position', new T.Float32BufferAttribute(p, 3));
  geo.setAttribute('color', new T.Float32BufferAttribute(c, 3));
  geo.computeVertexNormals();
  return geo;
}

// Camera-centred backdrop. No distant terrain geometry or extra shadow pass.
export const woodlandFog = new T.FogExp2(0xbdd6cb, 0.135);
export function woodland(sim) {
  const sky = new T.Mesh(
    new T.SphereGeometry(40, 48, 24),
    new T.ShaderMaterial({
      side: T.BackSide,
      depthWrite: false,
      vertexShader: `varying vec3 ray;
    void main(){ray=position;gl_Position=projectionMatrix*vec4(mat3(viewMatrix)*position,1.);}`,
      fragmentShader: `varying vec3 ray;
    void main(){
      vec3 d=normalize(ray);
      float a=atan(d.y,d.x);
      float sun=max(0.,dot(d,normalize(vec3(1.8,2.4,3.42))));
      vec3 haze=vec3(.81,.87,.83)+vec3(.2,.105,.03)*pow(sun,8.);
      vec3 col=mix(haze,vec3(.18,.49,.78),smoothstep(0.,.73,d.z));
      col+=vec3(1.,.8,.45)*(.68*pow(sun,80.)+1.5*pow(sun,1200.));
      for(int j=0;j<3;j++){
        float i=float(j);
        float h=.155-.054*i+.038*sin(7.*a+i*4.)+.018*cos(19.*a+i)+.007*sin(64.*a)+.003*cos(191.*a);
        col=mix(col,mix(haze,vec3(.14,.35,.37),.22+.16*i),1.-smoothstep(h-.002,h+.002,d.z));
      }
      gl_FragColor=vec4(col,1.);
      #include <colorspace_fragment>
    }`,
    }),
  );
  sky.frustumCulled = false;
  sky.renderOrder = 100;
  const pollen = new T.BufferGeometry(),
    pos = new Float32Array(3 * 220);
  for (let i = 0; i < pos.length; i++) pos[i] = ((Math.sin(i * 739.2) * 724.27) % 1) * [3, 3, 1.3][i % 3];
  pollen.setAttribute('position', new T.BufferAttribute(pos, 3));
  const motes = new T.Points(
    pollen,
    new T.PointsMaterial({
      color: 0xffedbb,
      size: 0.006,
      opacity: 0.53,
      transparent: true,
      depthWrite: false,
    }),
  );
  const bounce = new T.DirectionalLight(0xc3dcff, 0.94);
  bounce.position.set(-2, -3, 1);
  sim.scene.add(sky, motes, bounce);
  const light = sim.keyLight;
  light.color.set(0xffe6bd);
  light.intensity = 3.1;
  light.shadow.normalBias = 0.002;
  light.shadow.radius = 2;
  sim.scene.children.find((m) => m.isHemisphereLight).intensity = 1.38;

  const motion = new T.Vector3();
  let time = 0;
  return (dt, x, y, z, enabled) => {
    motes.visible = enabled;
    if (!enabled) return;
    time += dt;
    motes.position.set(x, y, z);
    for (let i = 0; i < pos.length; i += 3) {
      pos[i] = T.MathUtils.euclideanModulo(pos[i] + dt * 0.067 + 3 - motion.x, 6) - 3;
      pos[i + 1] = T.MathUtils.euclideanModulo(pos[i + 1] + dt * 0.03 + 3 - motion.y, 6) - 3;
      pos[i + 2] =
        T.MathUtils.euclideanModulo(pos[i + 2] + dt * 0.035 * Math.sin(time + i) + 1.3 - motion.z, 2.6) - 1.3;
    }
    motion.set(x, y, z);
    pollen.attributes.position.needsUpdate = true;
  };
}
