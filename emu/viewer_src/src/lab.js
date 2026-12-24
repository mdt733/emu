import { loadLabActors, actorName } from './showcase.js';
import { guidance, stick } from './drive.js';
import { woodland, woodlandFog } from './woodland.js';

import { EmuBrowserSim } from './sim.js';
import { createRunner } from './long.js';
import { route, scenery, disposeScenery } from './course.js';

const $ = (id) => document.getElementById(id),
  num = (id) => Number($(id).value);
let atmosphere,
  details = true,
  joystick,
  sim,
  field,
  plants,
  actors,
  seed = 736,
  running = false,
  side = false,
  done = false;
const units = {
  drop: ' mm',
  banks: '%',
  hills: ' mm',
  bend: ' cm',
  roughness: ' mm',
  rise: ' mm',
  tread: ' mm',
  grade: '°',
  speed: ' m/s',
  approach: ' m',
};
function labels() {
  for (const id in units) $(id + 'Val').value = $(id).value + units[id];
  const mode = $('mode').value;
  $('grade').parentElement.hidden = !['trail', 'slope'].includes(mode);
  $('rise').parentElement.hidden = ['slope', 'flat'].includes(mode);
  $('tread').parentElement.hidden = mode !== 'stairs';
  for (const id of ['edges', 'drop', 'banks', 'hills', 'bend', 'roughness'])
    $(id).parentElement.hidden = mode !== 'trail';
  $('seed').disabled = mode !== 'trail';
}
function pause(on) {
  running = !on;
  $('run').textContent = done ? 'Retry' : running ? 'Pause' : 'Walk';
  $('state').textContent = done ? (sim.isFallen() ? 'Fell' : 'End of path') : running ? 'Walking' : 'Ready';
}
function frameCamera() {
  const [x, y, z] = sim.data.qpos;
  sim.controls.target.set(x + 0.34, y, z - 0.12);
  sim.camera.position.set(x + (side ? 0.34 : -1.03), y - (side ? 1.38 : 0.73), z + (side ? 0.04 : 0.28));
  sim.controls.update();
}
function clearPlants() {
  if (!plants) return;
  sim.scene.remove(plants);
  disposeScenery(plants);
}
function setDetails() {
  plants.traverse((m) => {
    if (m.userData.decoration) m.visible = details;
  });
  $('details').textContent = details ? 'Hide foliage' : 'Show foliage';
}
function drive() {
  const [x, y] = sim.data.qpos;
  field.advance?.(x, sim.model, sim.data, (g) => {
    plants.replaceStrip(g);
    if (!details) setDetails();
  });
  const mode = $('drive').value,
    speed = num('speed');
  const target =
    mode === 'auto'
      ? guidance(x, y, sim.actualHeading(), field.center, speed)
      : mode === 'manual'
        ? joystick.read(speed)
        : { vx: speed, yaw: 0 };
  sim.setDemoCommands({ ...target, vy: 0, pitch: 0 });
}
function restart() {
  if (field.advance && field.tiles[7].index !== 0) {
    setup();
    return;
  }
  joystick.release();
  Object.assign(sim.commandTarget, { vx: $('drive').value === 'manual' ? 0 : num('speed'), yaw: 0 });
  Object.assign(sim.command, sim.commandTarget);
  sim.reset();
}
function setup() {
  joystick.release();
  labels();
  const actor = actors[num('actor')];
  const mode = $('mode').value;
  const targets = actor.gen3?.targets;
  $('lesson').hidden = mode !== 'trail' || !targets;
  $('lesson').onclick = () => {
    $('rise').value = targets.height_mm;
    $('drop').value = targets.drop_mm;
    $('roughness').value = targets.texture_mm;
    $('grade').value = targets.slope_deg;
    $('hills').value = 0;
    setup();
  };
  field = route({
    mode,
    edges: num('edges'),
    drop: num('drop') / 1000,
    rise: num('rise') / 1000,
    tread: num('tread') / 1000,
    grade: num('grade'),
    banks: num('banks') / 100,
    hills: num('hills') / 1000,
    bend: num('bend') / 100,
    roughness: num('roughness') / 1000,
    approach: num('approach'),
    seed,
  });
  const xml = actor.robot_xml
    .replace(/<geom\s+name="floor"[^>]*\/>/, field.xml)
    .replace('<worldbody>', (field.assets || '') + '<worldbody>');
  if (xml === actor.robot_xml) throw Error('Missing H40 floor');
  const bundle = {
    ...actor,
    robot_xml: xml,
    control: {
      ...actor.control,
      default_commands: {
        ...actor.control.default_commands,
        vx: $('drive').value === 'manual' ? 0 : num('speed'),
      },
    },
  };
  sim.bundle = bundle;
  sim.policy = createRunner(bundle);
  sim.routeField = field;
  sim.routePilot = drive;
  sim.routeHeight = field.height;
  sim.headingHold = false;
  sim.depthConfig.enabled = false;
  sim.autoReset = false;
  sim.controlFrames = 0;
  sim.trialGroup = num('trial') < 0 ? null : num('trial');
  sim.loadModel();
  sim.scene.fog = woodlandFog;

  clearPlants();
  plants = scenery(field);
  sim.scene.add(plants);
  setDetails();
  sim.setAppearance({ grid: false, trail: false });
  $('name').textContent = actorName(actor);
  const steps = actor.gen3?.steps ?? actor.source.step;
  const architecture = actor.gen3 ? 'Long GRU' : 'Feedforward';
  $('info').textContent = [architecture, steps.toLocaleString('en-AU') + ' steps', 'Trail seed ' + seed].join(' · ');
  frameCamera();
  done = false;
  pause(true);
}
function toggle() {
  if (!sim) return;
  if (done) {
    restart();
    frameCamera();
    done = false;
  }
  pause(running);
}
function graph(x, lateral) {
  const ctx = $('profile').getContext('2d'),
    start = field.advance ? x - 2 : Math.max(-0.25, x - 2),
    end = start + 6;
  const heights = Array.from({ length: 500 }, (_, i) => field.height(start + i * 0.012, lateral));
  const low = Math.min(...heights) - 0.05,
    high = Math.max(...heights) + 0.05;
  const y = (z) => 126 - ((z - low) / (high - low)) * 104;
  ctx.clearRect(0, 0, 500, 148);
  ctx.beginPath();
  heights.forEach((v, i) => ctx.lineTo(i, y(v)));
  ctx.lineWidth = 3;
  ctx.strokeStyle = '#9addb8';
  ctx.stroke();
  ctx.lineTo(500, 148);
  ctx.lineTo(0, 148);
  ctx.fillStyle = '#284d49';
  ctx.fill();
  const px = ((x - start) / (end - start)) * 500;
  ctx.fillStyle = '#ffbe64';
  ctx.fillRect(px, 6, 3, 135);
  ctx.beginPath();
  ctx.arc(px, y(field.height(x, lateral)), 7, 0, Math.PI * 2);
  ctx.fill();
}
let last = 0;
function animate(now) {
  // Keep a paused lab from competing at full refresh rate with local training.
  if (!running && now - last < 1000 / 20) {
    requestAnimationFrame(animate);
    return;
  }
  const dt = Math.min(0.08, (now - last) / 1000);
  last = now;
  if (running) sim.advance(dt * num('rate'));
  const [x, y, z] = sim.data.qpos;
  if (
    running &&
    (sim.fallenFor > 0.18 || x > field.end || Math.abs(y) > 3.8 || (!field.advance && x < -3.8))
  ) {
    done = true;
    pause(true);
  }
  $('inputs').textContent =
    { auto: 'PATH ASSIST', straight: 'STRAIGHT', manual: 'MANUAL' }[$('drive').value] +
    ' · NN inputs\n' +
    sim.obs[310].toFixed(2) +
    ' m/s  ' +
    sim.obs[312].toFixed(2) +
    ' rad/s';
  if (field.advance) {
    const offset = y - field.center(x);
    const side = Math.abs(offset) < 0.005 ? '' : offset > 0 ? ' left' : ' right';
    $('inputs').textContent +=
      '\n' +
      (Math.abs(offset) > 0.5 ? 'Shoulder' : 'Trail') +
      ' · ' +
      Math.round(100 * Math.abs(offset)) +
      ' cm' +
      side;
  }
  $('x').textContent = x.toFixed(2) + ' m';
  $('v').textContent = sim.data.qvel[0].toFixed(2) + ' m/s';
  $('yaw').textContent = Math.round((sim.actualHeading() * 180) / Math.PI) + '°';
  $('clock').textContent = sim.data.time.toFixed(1) + ' s';
  const depth = sim.obs[308];
  $('depth').textContent = depth > 0 ? Math.round(depth * 1000) + ' mm' : 'No return';
  graph(x, y);
  atmosphere(dt, x, y, z, details);
  sim.render(dt);
  requestAnimationFrame(animate);
}
function fail(e) {
  $('note').hidden = false;
  $('note').textContent = e.message || String(e);
  console.error(e);
}
async function main() {
  for (let i = 0; i < 32; i++) $('trial').add(new Option('Trial ' + (i + 1), i));
  const loaded = await loadLabActors(import.meta.env.EMU_LOCAL_ACTORS, document.baseURI);
  actors = loaded.actors;
  actors.forEach((a, i) => $('actor').add(new Option(actorName(a), i)));
  $('actor').parentElement.hidden = actors.length === 1;
  if (loaded.manifest) {
    const { source_commit, source_url } = loaded.manifest;
    $('release').hidden = false;
    $('meadow').href = import.meta.env.DEV ? './index.html' : './meadow.html';
    if (source_url) {
      $('source').hidden = false;
      $('source').href = source_url + (source_commit ? '/tree/' + source_commit : '');
      $('source').textContent = 'Source ' + source_commit.slice(0, 8);
    }
  }
  sim = await EmuBrowserSim.create($('view'), actors[0], 'flat');
  atmosphere = woodland(sim);
  $('details').onclick = () => {
    details = !details;
    setDetails();
  };
  joystick = stick($('pad'), $('drive'), () => {
    if (!running && !done) toggle();
  });
  setup();
  $('note').hidden = true;
  $('run').disabled = $('reset').disabled = false;
  $('run').onclick = toggle;
  $('reset').onclick = () => {
    restart();
    done = false;
    pause(true);
    frameCamera();
  };
  $('camera').onclick = () => {
    side = !side;
    frameCamera();
    $('camera').textContent = side ? 'Perspective' : 'Side view';
  };
  $('seed').onclick = () => {
    seed++;
    setup();
  };
  $('speed').oninput = labels;
  for (const el of document.querySelectorAll('select:not(#rate):not(#drive),input:not(#speed)')) {
    el.oninput = labels;
    el.onchange = () => {
      try {
        setup();
      } catch (e) {
        fail(e);
      }
    };
  }
  function resize() {
    // Keep both feet clear of the stick on narrow screens.
    sim.camera.fov = $('view').clientWidth < 500 ? 64 : 48;
    sim.resize();
  }
  resize();
  window.addEventListener('resize', resize);
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && !e.repeat && !['BUTTON', 'SELECT'].includes(e.target.tagName)) {
      e.preventDefault();
      toggle();
    }
  });
  requestAnimationFrame(animate);
}
main().catch(fail);
