import {previewQuery,sweepCases} from './bridge-preview.js';
import './style.css';
import { parsePolicy } from './policy.js';
import { VirtualStick } from './joystick.js';
import { joystickToCommands, DemoHandoff, commandStickPositions } from './controls.js';
import { EmuBrowserSim } from './sim.js';
import { terrainHeightOffsetsCm } from './sensor.js';
import { CARPET_DEFAULT } from './training-carpet.js';
import { MEADOW_DEFAULTS, normalizedMeadowSettings } from './sensor-lab-carpet.js';
import {makeSpecialistScene,isStepScene,isSlopeScene,sceneRole,supportedFirstLip} from './specialist-scenes.js';
import { specialistLesson } from './training-inspector.js';
import { showcasePolicyUrl, isJsonResponse, isViewerConfig, readShowcaseManifest, assertShowcasePolicyResponse } from './showcase.js';

const $ = id => document.getElementById(id);
const canvas = $('view');
const statusEl = $('status');
const policyFile = $('policyFile');
const policySelect = $('policySelect');
const pauseBtn = $('pauseBtn');
const resetBtn = $('resetBtn');
const followToggle = $('followToggle');
const autoResetToggle = $('autoResetToggle');
const noiseToggle = $('noiseToggle');
const gridToggle = $('gridToggle');
const trailToggle = $('trailToggle');
const shadowToggle = $('shadowToggle');
const terrainMode = $('terrainMode');
const sceneMode=$('sceneMode'),sceneStatus=$('sceneStatus');
const sceneHeight=$('sceneHeight'),sceneGrade=$('sceneGrade');
const sceneDistance=$('sceneDistance'),sceneSpeed=$('sceneSpeed');
const sceneApproach=$('sceneApproach'),sceneCommandAxis=$('sceneCommandAxis');
const sceneRandomize=$('sceneRandomize');
const carpetPanel=$('carpetPanel');
const carpetDrive=$('carpetDrive'),carpetShoves=$('carpetShoves');
const carpetPushRate=$('carpetPushRate'),carpetTestShove=$('carpetTestShove');
let carpetExerciseClock=0;
let carpetLastExercise='';

// Meadow alone controls its geology; specialist physics comes from sceneMode.
let meadowSettings={...MEADOW_DEFAULTS};
const depthOn=$('depthOn'),depthTilt=$('depthTilt'),depthActorRays=$('depthActorRays');
const depthMount=$('depthMount'),depthHeight=$('depthHeight'),
      depthLateral=$('depthLateral'),depthYaw=$('depthYaw'),depthRays=$('depthRays'),depthSamples=$('depthSamples'),depthFootprint=$('depthFootprint');
const depthView=$('depthView');
const depthCells=Array.from({length:16},()=>{
  const cell=document.createElement('span');
  cell.className='depth-cell invalid';cell.textContent='—';
  $('depthGrid').appendChild(cell);return cell;
});
const headingHoldToggle = $('headingHoldToggle');
const headingGain = $('headingGain');
const cameraBtn = $('cameraBtn');
const cameraModes = ['orbit', 'chase', 'raw', 'level'];
let cameraMode = 'orbit';
function cameraLabel(mode) {
  return {orbit:'View: orbit', chase:'View: chase',
          raw:'View: POV', level:'View: level POV'}[mode];
}
function cameraDescription(mode) {
  return {orbit:'orbit camera', chase:'third-person chase camera behind and above robot',
          raw:'raw chassis POV', level:'visually levelled POV'}[mode];
}
const dropOverlay = $('dropOverlay');
const leftValues = $('leftValues');
const rightValues = $('rightValues');
const livePanel = $('livePanel');
// No Field destinations or background planner. The public showcase is a
// scripted, modest eastbound stroll using the same commands as manual H40.
// This is a demo, not an autonomous obstacle-navigation or step exam.
let demoActive=true;
const handoff=new DemoHandoff();
let navLastCommand={vx:0,vy:0,yaw:0,pitch:0};
let strollClock=Infinity;
function syncGoalMode(){
  if(sim){
    sim.autoReset=autoResetToggle.checked||demoActive;
  }
}
function applyAutonomousCommand(command){
  sim.setDemoCommands(command);
  navLastCommand={...command};
  updateStickLabels();
}
function meadowStroll(dt){
  if(!sim||sim.paused)return;
  strollClock+=Math.min(Math.max(dt,0),.10);
  if(strollClock<.25)return;
  strollClock=0;
  const speed=Math.max(0,Math.min(.23,Number(limits().vx_max)));
  applyAutonomousCommand({vx:speed,vy:0,yaw:0,pitch:0});
  $('demoKind').textContent='Eastbound stroll · '+speed.toFixed(2)+' m/s requested';
}
let liveRevision = null;
const preview=previewQuery(location.search);
const studentQuery=preview?'?student='+encodeURIComponent(preview.student):'';
let previewStarted=false;
let sweep=null,sweepIndex=0,sweepWait=0;
// A sweep is a frozen diagnostic. Ignore manual controls which can change the
// current physical fixture, force or policy while the recorded cases run.
const sweepLockedIds=new Set(['sceneMode','sceneHeight','sceneApproach','sceneDistance','sceneSpeed','sceneRandomize','sceneGrade','sceneCommandAxis','bridgeUp','bridgeForward','sceneNext','resetBtn','policySelect','policyFile','liveUpdate','liveDemo','noiseToggle','headingHoldToggle','headingGain','carpetDrive','carpetShoves','carpetTestShove','meadowShove','carpetPushRate','meadowPreset','meadowReset']);
for(const type of ['input','change','click'])document.addEventListener(type,event=>{
  if(sweep&&sweepLockedIds.has(event.target?.id)){event.preventDefault();event.stopImmediatePropagation();}
},true);
let livePolling = false;
let showcaseManifest = null;

const settingsDrawer = $('settingsDrawer');
const drawerBackdrop = $('drawerBackdrop');
const settingsOpen = $('settingsOpen');
const settingsClose = $('settingsClose');
function setSettingsOpen(open) {
  settingsDrawer.hidden = !open;
  drawerBackdrop.hidden = !open;
  settingsDrawer.setAttribute('aria-hidden', String(!open));
  settingsOpen.setAttribute('aria-expanded', String(open));
  if (open) settingsClose.focus();
  else settingsOpen.focus();
}
settingsOpen.addEventListener('click', () => setSettingsOpen(true));
settingsClose.addEventListener('click', () => setSettingsOpen(false));
drawerBackdrop.addEventListener('click', () => setSettingsOpen(false));
window.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !settingsDrawer.hidden) { setSettingsOpen(false); e.preventDefault(); }
});

let sim = null;
let bundle = null;
let policyLibrary = [];
let activePolicyIndex = -1;
let left = {x: 0, y: 0};
let right = {x: 0, y: 0};
let lastFrame = performance.now() / 1000;
let fpsEma = 0;
let lastTelemetry = 0;
let loading = false;
let lastResetGeneration = -1; // was an undeclared global: crashed initial actor load
let sceneCurrent = null;
let sceneTrial = 0;
let sceneClock = 0;
let sceneFootStreak = 0;
let sceneControlFrame = -1;
let sceneOutcomeWait = 0;
let sceneLastOutcome = 'Ready';
let sceneCounts = {attempts:0,successes:0,falls:0,timeouts:0};

function setStatus(text, kind='idle') {
  statusEl.textContent = text;
  statusEl.dataset.kind = kind;
}

function deg(rad) { return rad * 180 / Math.PI; }
function fmtSigned(x, n=2) { return `${x >= 0 ? '+' : ''}${x.toFixed(n)}`; }

function limits() {
  return bundle?.control?.command_limits ||
    {vx_min:-.2,vx_max:.6,vy_abs:.22,yaw_abs:1.5,pitch_abs_rad:.08};
}
function applyHeadingGain() {
  const kp=Number(headingGain.value);
  $('headingGainOut').textContent=kp.toFixed(1);
  sim?.setHeadingGain(kp);
}

function updateStickLabels() {
  if(sceneMode.value!=='meadow'&&carpetDrive.value==='lesson'&&sim){
    // Display trained specialist commands without allowing the centred
    // visual joystick to WRITE vx=0 into the policy's active instruction.
    const command=sim.commandTarget;
    const sticks=commandStickPositions(command,limits());
    leftStick.setDisplay(sticks.left.x,sticks.left.y);
    rightStick.setDisplay(sticks.right.x,sticks.right.y);
    leftValues.textContent=`vx ${fmtSigned(command.vx)} · vy ${fmtSigned(command.vy)}`;
    rightValues.textContent=`yaw ${fmtSigned(command.yaw)} · pitch ${fmtSigned(deg(command.pitch||0),1)}°`;
    return;
  }
  if(demoActive){
    const sticks=commandStickPositions(navLastCommand,limits());
    leftStick.setDisplay(sticks.left.x,sticks.left.y);
    rightStick.setDisplay(sticks.right.x,sticks.right.y);
    leftValues.textContent=`vx ${fmtSigned(navLastCommand.vx)} · vy ${fmtSigned(navLastCommand.vy)}`;
    rightValues.textContent=`yaw ${fmtSigned(navLastCommand.yaw)} · pitch ${fmtSigned(deg(navLastCommand.pitch||0),1)}°`;
    return;
  }
  const {vx,vy,yaw,pitch}=joystickToCommands(left.x,left.y,right.x,right.y,limits());
  leftValues.textContent=`vx ${fmtSigned(vx)} · vy ${fmtSigned(vy)}`;
  rightValues.textContent=`yaw ${fmtSigned(yaw)} · pitch ${fmtSigned(deg(pitch),1)}°`;
  sim?.setJoystickTargets(left.x,left.y,right.x,right.y);
}
function humanStickChange(side,x,y) {
  if(terrainMode.value==='carpet'&&carpetDrive.value==='lesson'&&
     (Math.abs(x)>.06||Math.abs(y)>.06)){
    carpetDrive.value='manual';syncCarpetExercise();
  }
  if(demoActive && (Math.abs(x)>.06||Math.abs(y)>.06))stopDemo();
  if(!demoActive){
    handoff.takeControl(performance.now()/1000);
    if(side==='left')left={x,y};else right={x,y};
    updateStickLabels();
  }
}
const leftStick=new VirtualStick($('leftStick'),(x,y)=>humanStickChange('left',x,y));
const rightStick=new VirtualStick($('rightStick'),(x,y)=>humanStickChange('right',x,y));

function metricText(x) {
  const n = Number(x);
  return Number.isFinite(n) && n >= 0 ? n.toFixed(3) : '—';
}

function updateResultCard() {
  const card = $('resultCard');
  const ev = bundle?.evaluation;
  if (!ev) { card.hidden = true; return; }
  card.hidden = false;
  $('resultRole').textContent = ev.role || ev.summary_name || bundle?.source?.run_name || 'held-out';
  $('resultBroad').textContent = metricText(ev.broad);
  $('resultHard').textContent = metricText(ev.screen_hard_recovery);
  $('resultGrowth').textContent = metricText(ev.screen_growth_headroom);
  $('resultRecovery').textContent = metricText(ev.recovery);
  $('resultWorst').textContent = metricText(ev.worst_direction);
  $('resultCal').textContent = metricText(ev.calibration_mae);
}

function refreshPolicySelect() {
  policySelect.innerHTML = '';
  policyLibrary.forEach((entry, i) => {
    const opt = document.createElement('option');
    opt.value = String(i);
    const src = entry.bundle.source || {};
    const seed = entry.bundle.evaluation?.seed;
    opt.textContent = `${seed != null ? `s${seed} · ` : ''}${src.run_name || entry.fileName}`;
    policySelect.appendChild(opt);
  });
  policySelect.hidden = policyLibrary.length < 2;
  if (activePolicyIndex >= 0) policySelect.value = String(activePolicyIndex);
}

async function activatePolicy(index) {
  const entry = policyLibrary[index];
  if (!entry || loading) return;
  loading = true;
  activePolicyIndex = index;
  setStatus(`Loading ${entry.fileName}…`, 'warn');
  pauseBtn.disabled = true;
  resetBtn.disabled = true;
  try {
    const hotSwap = sim && sim.canSwapPolicy(entry.bundle);
    if (hotSwap) sim.replacePolicy(entry.bundle);
    else {
      const nextSim = await EmuBrowserSim.create(canvas, entry.bundle);
      if (sim) sim.dispose();
      sim = nextSim;
    }
    bundle = entry.bundle;
    sim.setCameraMode(cameraMode);
    sim.setHeadingHold(headingHoldToggle.checked);
    applyHeadingGain();
    sim.setMeadowSettings(meadowSettings);
    sim.setTerrainMode('carpet');
    updateWorldTabs();
    updateDepthSettings();
    // Automatic stroll and lesson commands are mutually exclusive.
    if(demoActive)carpetDrive.value='manual';
    carpetExerciseClock=0;
    sim.follow = followToggle.checked;
    sim.autoReset = autoResetToggle.checked || demoActive;
    sim.sensorNoise = noiseToggle.checked;
    sim.setAppearance({grid: gridToggle.checked, trail: trailToggle.checked, shadows: shadowToggle.checked});
    updateStickLabels();

    const src = bundle.source || {};
    $('policyName').textContent = src.run_name || entry.fileName;
    $('policyStep').textContent = Number(src.step || 0).toLocaleString();
    if (showcaseManifest) {
      $('showcaseTitle').textContent = entry.isShowcase
        ? (showcaseManifest.trained ? 'CHAMPION POLICY' : 'UNTRAINED PREVIEW')
        : 'LOCAL POLICY';
      $('showcaseSubtitle').textContent = entry.isShowcase
        ? (showcaseManifest.trained ? 'Browser-local physics and inference · no account needed' : 'Viewer preview only. This is not a trained walking policy.')
        : 'Your own dropped policy — not the published model';
    }
    updateResultCard();
    refreshPolicySelect();
    pauseBtn.disabled = false;
    resetBtn.disabled = false;
    pauseBtn.textContent = 'Pause';
    setStatus(`Local MuJoCo/WASM · actor ${String(src.actor_sha256 || '').slice(0,10) || 'loaded'}`, 'ok');
    dragDepth = 0;
    dropOverlay.hidden = true;
    sim.resize();
    // An explicitly opened local .emupolicy also needs demo controls:
    // /api/initial-policy is not a live watcher or static Pages manifest.
    if (livePanel.hidden && !showcaseManifest) {
      livePanel.hidden = false;
      $('demoPanelTitle').textContent = 'DEMO CONTROLS';
      $('liveUpdate').closest('label').hidden = true;
      $('livePhase').textContent = 'Local policy';
      $('liveStep').textContent = Number(src.step || 0).toLocaleString();
      $('liveNote').textContent = 'Runs entirely in your browser';
      demoActive = $('liveDemo').checked;
    }
    lastResetGeneration=-1;
    syncGoalMode();
    syncCarpetExercise();
    // The original policy remains unchanged when switching spectator worlds.
    if(sceneMode.value!=='meadow')selectObservationWorld();
    return true;
  } catch (err) {
    console.error(err);
    setStatus(err?.message || String(err), 'error');
    return false;
  } finally {
    loading = false;
  }
}

async function addPolicyFiles(files) {
  const incoming = [...files];
  if (!incoming.length) return;
  setStatus(`Reading ${incoming.length} polic${incoming.length === 1 ? 'y' : 'ies'}…`, 'warn');
  let firstNew = -1;
  for (const file of incoming) {
    try {
      const parsed = parsePolicy(await file.text());
      const actor = String(parsed.source?.actor_sha256 || '');
      const duplicate = actor && policyLibrary.some(x => String(x.bundle.source?.actor_sha256 || '') === actor);
      if (duplicate) continue;
      if (firstNew < 0) firstNew = policyLibrary.length;
      policyLibrary.push({ fileName: file.name, bundle: parsed });
    } catch (err) {
      console.error(err);
      setStatus(`${file.name}: ${err?.message || String(err)}`, 'error');
    }
  }
  refreshPolicySelect();
  policyFile.value = '';
  if (firstNew >= 0) await activatePolicy(firstNew);
}

policyFile.addEventListener('change', () => {
  if (policyFile.files?.length) addPolicyFiles(policyFile.files);
});
policySelect.addEventListener('change', () => activatePolicy(Number(policySelect.value)));

pauseBtn.addEventListener('click', () => {
  if (!sim) return;
  sim.paused = !sim.paused;
  pauseBtn.textContent = sim.paused ? 'Resume' : 'Pause';
});
resetBtn.addEventListener('click', () => {if(!sim||sweep)return;sim.reset();if(previewStarted){sim.paused=false;pauseBtn.textContent='Pause'}});
cameraBtn.addEventListener('click', () => {
  cameraMode = cameraModes[(cameraModes.indexOf(cameraMode) + 1) % cameraModes.length];
  sim?.setCameraMode(cameraMode);
  cameraBtn.textContent = cameraLabel(cameraMode);
  cameraBtn.setAttribute('aria-label', `Camera: ${cameraDescription(cameraMode)}`);
});
function updateWorldTabs(){
  const meadow=sceneMode.value==='meadow';
  carpetPanel.hidden=false;
  document.body.dataset.world=meadow?'meadow':'specialist';
  $('modeLabel').textContent=meadow?'Infinite Meadow':'Training Carpet';
  $('drawerWorldTitle').textContent=meadow?'EMU · INFINITE MEADOW':'EMU · TRAINING CARPET';
  $('drawerWorldSubtitle').textContent=meadow
    ?'Natural terrain · free-roaming generalisation'
    :'Physical '+(sceneMode.selectedOptions[0]?.textContent||'specialist')+' drill';
  $('carpetDriveRow').hidden=meadow;
  $('autoResetRow').hidden=!meadow;
  $('meadowDifficultyPanel').hidden=!meadow;
  $('specialistScenePanel').hidden=meadow;
  $('sceneHeightRow').hidden=!isStepScene(sceneMode.value);
  $('sceneDistanceRow').hidden=!isStepScene(sceneMode.value);
  $('sceneGradeRow').hidden=!isSlopeScene(sceneMode.value);
  $('sceneApproachRow').hidden=!isStepScene(sceneMode.value);
  $('sceneCommandRow').hidden=sceneMode.value!=='command';
  $('carpetHudRow').hidden=false;
  $('carpetGrowthRow').hidden=!meadow;
  $('viewerExercise').textContent=meadow
    ?(demoActive?'Meadow stroll':'Generalised locomotion')
    :sceneMode.selectedOptions[0]?.textContent||'Specialist';
}

function refreshSceneStatus(){
  const mode=sceneMode.value;
  if(mode==='meadow')return;
  const count=sceneCounts;
  const scene=sceneCurrent;
  const physical=scene?.kind==='step'
    ?`Signed lip ${scene.lipM>=0?'+':''}${(scene.lipM*100).toFixed(2)}cm · ${(scene.distanceM*100).toFixed(1)}cm before x=1m · heading ${scene.approachDeg.toFixed(1)}°`
    :scene?.kind==='slope'
      ?`Physical ${scene.gradeDeg.toFixed(1)}° ${mode.replace('slope-','')} grade`
      :'Level physical terrain; actual learner commands and disturbances';
  sceneStatus.textContent=`Attempt #${sceneTrial+1} · ${sceneLastOutcome} · up ${$('bridgeUp').value}% / forward ${$('bridgeForward').value}% support
${physical}
Completed ${count.attempts} · supported step arrivals ${count.successes} · falls ${count.falls} · timeouts ${count.timeouts}
${sceneClock.toFixed(1)}s / ${sim?.bridgeTrial?(350*Number(bundle.control.control_dt||.02)).toFixed(1):(scene?.horizonS||15)}s · NN ${sim?.policy?'loaded':'ABSENT'} · inference ${sim?.controlFrames??0} · action |·| ${Math.hypot(...(sim?.prevAction||[])).toFixed(2)}
Velocity request ${sim?.commandTarget?.vx?.toFixed(2)??'--'}m/s
Viewer observation, NOT frozen MJX certification`;
}

function specialistCommandAt(seconds=0){
  const command=currentCarpetLesson().commandAt(seconds);
  const speed=Number(sceneSpeed.value),mode=sceneMode.value;
  if(isStepScene(mode)||isSlopeScene(mode)||mode==='resilience'||mode==='control')
    command.vx=speed;
  if(mode==='command'&&sceneCommandAxis.value!=='cycle'){
    const l=limits(),axis=sceneCommandAxis.value;
    command.vx=axis==='vx-pos'?Math.min(speed,l.vx_max):
      axis==='vx-neg'?-Math.min(speed,Math.abs(l.vx_min)):0;
    command.vy=axis==='vy-pos'?Math.min(speed,l.vy_abs):
      axis==='vy-neg'?-Math.min(speed,l.vy_abs):0;
    command.yaw=axis==='yaw-pos'?Math.min(speed,l.yaw_abs):
      axis==='yaw-neg'?-Math.min(speed,l.yaw_abs):0;
  }
  return command;
}

function beginSceneAttempt({fresh=false}={}){
  if(sceneMode.value==='meadow'||!sim)return;
  if(fresh){
    sceneTrial=0;
    sceneCounts={attempts:0,successes:0,falls:0,timeouts:0};
    sceneLastOutcome='Ready';
  }else sceneTrial++;
  sceneClock=0;sceneFootStreak=0;sceneControlFrame=-1;sceneOutcomeWait=0;
  sim.bridgeSupport={up:Number($('bridgeUp').value)/100,forward:Number($('bridgeForward').value)/100};
  sceneCurrent=makeSpecialistScene(sceneMode.value,{
    stepCm:Number(sceneHeight.value),gradeDeg:Number(sceneGrade.value),
    spawnCm:Number(sceneDistance.value),
    approachDeg:Number(sceneApproach.value),
    seed:Number(meadowSettings.seed??735),
    trial:sceneTrial,randomize:sceneRandomize.checked
  });
  // Preserve actor identity and start the frozen-policy episode with the
  // correct velocity instruction. Resetting while the previous Meadow
  // demo's command was zero looked like EMU had lost its neural policy.
  const actor=sim.policy;
  sim.prepareLessonBirth(specialistCommandAt(0));
  const oldGeneration=sim.resetGeneration;
  sim.setTrainingScenario(sceneCurrent);
  if(sim.policy!==actor)throw Error('Viewer switched or lost its policy');
  if(sim.resetGeneration===oldGeneration)sim.reset();
  lastResetGeneration=sim.resetGeneration;
  // The lab owns reset timing: capture the final failed or supported pose
  // before beginning the next birth, rather than MuJoCo auto-reset hiding it.
  sim.autoReset=false;
  carpetExerciseClock=0;
  refreshSceneStatus();
}

function selectObservationWorld(){
  updateWorldTabs();
  if(!sim)return;
  if(sceneMode.value==='meadow'){
    sim.bridgeObserve=false;sim.bridgeTrial=null;sweep=null;
    // Back to true free-roam: don't silently keep the last Academy lesson
    // running behind the hidden specialist movement selector.
    carpetDrive.value='manual';
    sceneCurrent=null;
    sim.setTrainingScenario(null);
    sim.autoReset=demoActive||autoResetToggle.checked;
  }else{
    if(demoActive)stopDemo();
    carpetDrive.value='lesson';
    carpetShoves.checked=sceneMode.value==='resilience';
    beginSceneAttempt({fresh:true});
  }
  syncCarpetExercise();
  updateStickLabels();
}

function startSweepCase(){
  const c=sweep?.[sweepIndex];if(!c)return;
  sceneMode.value='step-up';sceneHeight.value=String(c.height/10);sceneSpeed.value=String(c.speed);
  $('bridgeUp').value=String(c.up*100);$('bridgeForward').value=String(c.forward*100);
  $('bridgeUpOut').textContent=$('bridgeUp').value+'%';$('bridgeForwardOut').textContent=$('bridgeForward').value+'%';
  $('sceneHeightOut').textContent=(c.height/10).toFixed(1)+' cm';$('sceneSpeedOut').textContent=c.speed.toFixed(2)+' m/s';
  selectObservationWorld();sim.paused=false;pauseBtn.textContent='Pause';
  $('liveNote').textContent='CPU sweep '+(sweepIndex+1)+' / '+sweep.length+' · '+c.height+' mm · '+(c.supported?'full support':'unaided');
}
function updatePhysicalObservation(dt){
  if(!sim)return;
  if(previewStarted&&sim.bridgeTrial&&sceneMode.value==='step-up'){
    const t=sim.bridgeTrial;
    sceneClock=t.age*Number(bundle.control.control_dt||.02);
    if(t.result&&!t.reported){
      t.reported=true;sceneCounts.attempts++;
      const verdict=t.result==='mission'?'successes':t.result==='fall'?'falls':'timeouts';
      sceneCounts[verdict]++;sceneLastOutcome=t.result==='mission'?'TRAVERSED + survived 350 frames':t.result.toUpperCase();
      pauseBtn.textContent='Resume';
      if(sweep){
        const c=sweep[sweepIndex];
        window.parent.postMessage({kind:'emu-bridge-sweep',nonce:preview.nonce,student:preview.student,
          checkpoint:bundle.source.step,index:sweepIndex,total:sweep.length,height:c.height,
          supported:c.supported,speed:c.speed,success:t.result==='mission'},'*');
        sweepWait=.35;
      }
      refreshSceneStatus();
    }
    if(sweep&&t.reported&&sweepWait>0){
      sweepWait-=dt;
      if(sweepWait<=0){
        sweepIndex++;
        if(sweepIndex<sweep.length)startSweepCase();
        else{ $('liveNote').textContent='CPU sweep complete · pinned checkpoint '+bundle.source.step; sweep=null; }
      }
    }
    if(!t.result&&sim.controlFrames%5===0)refreshSceneStatus();
    return;
  }
  if(sim.paused||sceneMode.value==='meadow'||!sceneCurrent)return;
  if(sim.resetGeneration!==lastResetGeneration){
    // Covers manual Reset as well as any model refresh.
    lastResetGeneration=sim.resetGeneration;
    sceneClock=0;sceneFootStreak=0;sceneControlFrame=-1;
    sceneOutcomeWait=0;
  }
  if(sceneOutcomeWait>0){
    sceneOutcomeWait-=dt;
    if(sceneOutcomeWait<=0)beginSceneAttempt();
    return;
  }
  sceneClock+=dt;
  let verdict='';
  if(sim.fallenFor>=.3)verdict='falls';
  else if(isStepScene(sceneMode.value)){
    const feet=sim.footGeomIds.map(id=>{
      const offset=3*id;
      const x=Number(sim.data.geom_xpos[offset]);
      const y=Number(sim.data.geom_xpos[offset+1]);
      return {x,soleZ:Number(sim.data.geom_xpos[offset+2])-
        Number(sim.model.geom_size[offset]),
        groundZ:sim.park.sampleHeight(x,y)};
    });
    const good=supportedFirstLip({
      scenario:sceneCurrent,bodyX:Number(sim.data.qpos[0]),
      feet,fallen:sim.isFallen()});
    if(sceneControlFrame!==sim.controlFrames){
      sceneFootStreak=good?sceneFootStreak+1:0;
      sceneControlFrame=sim.controlFrames;
    }
    if(sceneFootStreak>=5)verdict='successes';
  }
  if(!verdict&&sceneClock>=sceneCurrent.horizonS)verdict='timeouts';
  if(verdict){
    sceneCounts.attempts++;
    sceneCounts[verdict]++;
    sceneLastOutcome=verdict==='successes'?'SUPPORTED two-foot arrival':
      verdict==='falls'?'FALL':'TIMEOUT';
    sceneOutcomeWait=.7;
    refreshSceneStatus();
  }else if(sim.controlFrames%5===0)refreshSceneStatus();
}

sceneMode.addEventListener('change',()=>{
  if(sceneMode.value==='step-down')sceneHeight.value='2';
  if(sceneMode.value==='step-up')sceneHeight.value='5';
  $('sceneHeightOut').textContent=Number(sceneHeight.value).toFixed(1)+' cm';
  try{selectObservationWorld();}
  catch(err){
    console.error('Specialist switch failed:',err);
    sceneStatus.textContent='WORLD SWITCH FAILED: '+String(err?.message||err)+
      '\nThe policy is preserved; review console errors.';
    setStatus('World switch: '+String(err?.message||err),'error');
  }
});
for(const [element,output,unit,digits] of [
  [sceneHeight,'sceneHeightOut',' cm',1],
  [sceneGrade,'sceneGradeOut','°',1],
  [sceneApproach,'sceneApproachOut','°',1],
  [sceneDistance,'sceneDistanceOut',' cm',1],
  [sceneSpeed,'sceneSpeedOut',' m/s',2]]){
  element.addEventListener('input',()=>{
    $(output).textContent=Number(element.value).toFixed(digits)+unit;
  });
  element.addEventListener('change',()=>{
    if(sceneMode.value!=='meadow')beginSceneAttempt({fresh:true});
  });
}
sceneRandomize.addEventListener('change',()=>{
  if(sceneMode.value!=='meadow')beginSceneAttempt({fresh:true});
});
$('sceneCommandAxis').addEventListener('change',()=>{
  if(sceneMode.value==='command')beginSceneAttempt({fresh:true});
});
$('sceneNext').addEventListener('click',()=>{if(sweep)return;beginSceneAttempt();if(previewStarted&&sim){sim.paused=false;pauseBtn.textContent='Pause'}});
for(const id of ['bridgeUp','bridgeForward']){
  $(id).addEventListener('input',()=>$(id+'Out').textContent=$(id).value+'%');
  $(id).addEventListener('change',()=>{if(sceneMode.value==='step-up')beginSceneAttempt({fresh:true})});
}

function currentCarpetLesson(){
  // Representative command schedules are bounded by the frozen actor's
  // exported command limits. They NEVER change any geometry or PPO teacher.
  const l=limits();
  const settings={...CARPET_DEFAULT,seed:meadowSettings.seed,
    vxHi:l.vx_max,vxLo:l.vx_min,vyMax:l.vy_abs,yawMax:l.yaw_abs,
    pushN:4,pushMaxForceN:4,resilienceDifficulty:.5};
  return specialistLesson(settings,sceneRole(sceneMode.value));
}
function syncCarpetExercise(){
  if(!sim||terrainMode.value!=='carpet'){
    sim?.setShovePreview({enabled:false,forceLimitN:0});
    return;
  }
  const lesson=currentCarpetLesson();
  sim.autoReset=sceneMode.value==='meadow'
    ?(demoActive||carpetDrive.value==='lesson'||autoResetToggle.checked)
    :false;
  // Optional physical shoves obey the unified Meadow settings, NOT
  // training specialist settings or an invisible teacher assignment.
  const strength=Number($('meadowShove').value)/100;
  sim.setShovePreview({
    enabled:carpetShoves.checked&&strength>0,
    forceLimitN:carpetShoves.checked?4*strength:0,
    intensity:strength,
    mode:carpetPushRate.value
  });
  if(carpetDrive.value==='lesson'&&demoActive)stopDemo();
  if(carpetDrive.value==='manual'){
    $('lessonCommand').textContent='Viewer command: manual joystick / keyboard';
    sim.setDemoCommands({vx:0,vy:0,yaw:0,pitch:0});
  }
}
function runCarpetLesson(dt){
  if(!sim||sim.paused||demoActive||carpetDrive.value!=='lesson')return;
  carpetExerciseClock+=Math.max(0,Math.min(.10,dt));
  sim.setDemoCommands(specialistCommandAt(carpetExerciseClock));
  const delivered=sim.commandTarget;
  const descriptor=`vx ${fmtSigned(delivered.vx)} · vy ${fmtSigned(delivered.vy)} · yaw ${fmtSigned(delivered.yaw)}`;
  if(descriptor!==carpetLastExercise){
    carpetLastExercise=descriptor;
    $('lessonCommand').textContent='Viewer command: '+descriptor;
  }
}
function updateCarpetShoveStatus(){
  if(!sim||terrainMode.value!=='carpet')return;
  const shove=sim.shoveTelemetry();
  const hz=shove.expectedHz;
  const expected=hz>0?`~${hz.toFixed(hz<.1?3:2)} shove starts/s (1 per ${(1/hz).toFixed(1)}s on average)`:'disabled';
  $('shoveRateNote').textContent=`Stochastic per-robot rate: ${expected}. ${shove.mode==='training'
    ?'Based on the actual GPU per-frame probability and estimated birth-task multiplier.'
    :shove.mode==='inspection'?'Viewer inspection multiplies GPU event odds by 8.'
    :'HIGH-FREQUENCY VIEWER DRILL — not the actual training frequency.'}`;
  $('carpetShoveState').textContent=shove.active
    ? `FORCE APPLIED · ${shove.force[0].toFixed(2)}N X, ${shove.force[1].toFixed(2)}N Y · amber arrow`
    :shove.recent?'Recent shove · muted arrow (force ended)'
    :`Random pushes: ${shove.enabled?'on':'off'} · cap ${shove.limit.toFixed(2)} N · task intensity ${shove.intensity.toFixed(3)}`;
}
carpetDrive.addEventListener('change',()=>{
  carpetExerciseClock=0;
  syncCarpetExercise();
});
carpetShoves.addEventListener('change',syncCarpetExercise);
const meadowPresets=Object.freeze({
  gentle:{hillPeakDeg:2,hillScaleM:12,stepUpM:0,stepDownM:0,
    stepFrequency:0,northGainPerM:.015},
  rolling:{...MEADOW_DEFAULTS},
  rugged:{hillPeakDeg:10,hillScaleM:8.5,stepUpM:.02,stepDownM:.02,
    stepFrequency:.28,northGainPerM:.022},
  extreme:{hillPeakDeg:15,hillScaleM:6.5,stepUpM:.04,stepDownM:.04,
    stepFrequency:.45,northGainPerM:.03}
});
const meadowControls=[
  ['hillPeakDeg','meadowHill',v=>v.toFixed(1)+'°'],
  ['hillScaleM','meadowSize',v=>v.toFixed(1)+' m'],
  ['stepUpM','meadowUp',v=>v.toFixed(1)+' cm',.01],
  ['stepDownM','meadowDown',v=>v.toFixed(1)+' cm',.01],
  ['stepFrequency','meadowSteps',v=>v.toFixed(0)+'%',.01],
  ['northGainPerM','meadowNorth',v=>v.toFixed(1)+'% / m',.01]
];
function renderMeadowControls(){
  for(const [key,id,fmt,conversion=1] of meadowControls){
    $(id).value=String(meadowSettings[key]/conversion);
    $(id+'Out').textContent=fmt(Number($(id).value));
  }
  $('meadowDifficultyInfo').textContent=
    'Natural hills regularly approach '+meadowSettings.hillPeakDeg.toFixed(1)+
    '° at the starting latitude, alternating from gentle valleys to ridges.'+
    ' North difficulty rises '+(meadowSettings.northGainPerM*100).toFixed(1)+
    '% per metre; south is easier; east and west vary the shapes at the same level.';
}
function applyMeadowControls(){
  const next={...meadowSettings};
  for(const [key,id,,conversion=1] of meadowControls)
    next[key]=Number($(id).value)*conversion;
  meadowSettings=normalizedMeadowSettings(next);
  $('meadowPreset').value='custom';
  renderMeadowControls();
  try{
    sim?.setMeadowSettings(meadowSettings);
    if(sim?.terrainMode==='carpet'&&sceneMode.value==='meadow')
      setStatus('Meadow updated · viewer-only reset, actor unchanged','ok');
    syncCarpetExercise();
  }catch(err){setStatus('Meadow terrain: '+String(err?.message||err),'error');}
}
for(const [key,id,fmt] of meadowControls){
  $(id).addEventListener('input',()=>{$(id+'Out').textContent=fmt(Number($(id).value));});
  $(id).addEventListener('change',applyMeadowControls);
}
$('meadowPreset').addEventListener('change',()=>{
  const preset=meadowPresets[$('meadowPreset').value];
  if(!preset)return; // 'custom' keeps the current physical settings
  meadowSettings=normalizedMeadowSettings({...MEADOW_DEFAULTS,...preset});
  renderMeadowControls();
  try{sim?.setMeadowSettings(meadowSettings);}
  catch(err){setStatus('Meadow terrain: '+String(err?.message||err),'error');}
  syncCarpetExercise();
});
$('meadowReset').addEventListener('click',()=>{
  meadowSettings={...MEADOW_DEFAULTS};
  $('meadowPreset').value='rolling';
  renderMeadowControls();
  sim?.setMeadowSettings(meadowSettings);
  syncCarpetExercise();
});
renderMeadowControls();
$('meadowShove').addEventListener('input',()=>{
  $('meadowShoveOut').textContent=$('meadowShove').value+'%';
});
$('meadowShove').addEventListener('change',syncCarpetExercise);
carpetPushRate.addEventListener('change',syncCarpetExercise);
carpetTestShove.addEventListener('click',()=>{
  if(sim&&terrainMode.value==='carpet'&&!sim.triggerShove())
    $('carpetShoveState').textContent='Increase Maximum shove above 0 N to test.';
});
function updateDepthSettings(){
  const c=bundle?.observation?.sensor_contract;
  $('actorDepthSource').textContent=c?.tof4x4_rays_body?.length===16
    ? 'Policy rays: physical 45°×45° VL53L8CX, 70° down and -30mm below torso (magenta). Green: adjustable diagnostic preview.'
    : 'Load the current h40 policy or sensor fixture to inspect its 16 physical rays.';
  $('depthTiltOut').textContent=depthTilt.value+'°';
  $('depthMountOut').textContent=depthMount.value+' mm';
  $('depthHeightOut').textContent=(Number(depthHeight.value)>=0?'+':'')+depthHeight.value+' mm';
  $('depthLateralOut').textContent=(Number(depthLateral.value)>=0?'+':'')+depthLateral.value+' mm';
  $('depthYawOut').textContent=(Number(depthYaw.value)>=0?'+':'')+depthYaw.value+'°';
  if(sim)sim.setDepthInspector({
    enabled:depthOn.checked,tilt:Number(depthTilt.value),
    forward:Number(depthMount.value)/1000,lateral:Number(depthLateral.value)/1000,
    height:Number(depthHeight.value)/1000,yaw:Number(depthYaw.value),
    showRays:depthRays.checked,
    showActorRays:depthActorRays.checked,
    showFootprint:depthFootprint.checked,
    subrays:depthSamples.value==='auto'?'auto':Number(depthSamples.value),
  });
}
for(const input of [depthOn,depthTilt,depthMount,depthHeight,depthLateral,depthYaw,depthRays,depthActorRays,depthFootprint,depthSamples])
  input.addEventListener('input',updateDepthSettings);
$('depthFootPreset').addEventListener('click',()=>{
  depthTilt.value='70';depthMount.value='0';depthHeight.value='-30';
  depthLateral.value='0';depthYaw.value='0';
  depthSamples.value='5';
  depthOn.checked=true;
  updateDepthSettings();
});
depthView.addEventListener('change',updateDepthGrid);
$('depthCopy').addEventListener('click',async()=>{
  const reading=sim?.depthReading;
  if(!reading){$('depthNote').textContent='No scan to copy yet';return;}
  const terrainHeightCm=terrainHeightOffsetsCm(reading);
  const info={
    sensor:'VL53L8CX 4x4 geometric preview; not hardware capture',
    policy:bundle?.source?.run_name||'unknown',
    terrain:terrainMode.value,
    obstacle:'current viewer terrain',
    tilt_down_deg:Number(depthTilt.value),
    mount_forward_mm:Number(depthMount.value),
    mount_vertical_mm:Number(depthHeight.value),
    mount_lateral_mm:Number(depthLateral.value),
    mount_yaw_deg:Number(depthYaw.value),
    valid_forward_reach_cm:reading.reachNearM==null?null:[
      Number((reading.reachNearM*100).toFixed(1)), Number((reading.reachFarM*100).toFixed(1))],
    depth_sample_rays:reading.subrays*16,
    trained_actor_pitch_rows_deg:bundle?.observation?.sensor_contract?.tof4x4_pitch_from_horizontal_deg,
    trained_actor_mount_body_m:bundle?.observation?.sensor_contract?.tof4x4_mount_body_m,
    trained_actor_rays_body:bundle?.observation?.sensor_contract?.tof4x4_rays_body,
    trained_actor_yaw_columns_deg:bundle?.observation?.sensor_contract?.tof4x4_yaw_deg,
    trained_actor_rays_visible:depthActorRays.checked,
    visual_footprint_rays:reading.footprintRays||0,
    scan_time_ms:Number(reading.costMs.toFixed(2)),
    displayed_as:depthView.value==='height'?'signed terrain elevation (cm)':'slant range (cm)',
    height_reference:'horizontal world plane at z=0 (visual diagnostic, not actor input)',
    height_colours_saturate_at_cm:15,
    terrain_height_cm:Array.from({length:4},(_,row)=>
      Array.from({length:4},(_,col)=>{
        const z=terrainHeightCm[row*4+col];
        return z===null?null:Number(z.toFixed(1));
      })),
    ranges_cm:Array.from({length:4},(_,row)=>
      Array.from({length:4},(_,col)=>{
        const i=row*4+col;
        return reading.valid[i]?Number((100*reading.ranges[i]).toFixed(1)):null;
      })),
    self_occluded_zones:reading.selfOccluded.map((v,i)=>v?i:null).filter(v=>v!==null),
    foot_occluded_zones:reading.footOccluded?.map((v,i)=>v?i:null).filter(v=>v!==null),
    bottom_row_foot_hits:reading.footHitCounts?.slice(12,16),
    mixed_edge_zones:reading.mixed.map((v,i)=>v?i:null).filter(v=>v!==null),
  };
  try {
    if(!window.navigator.clipboard?.writeText)throw new Error('Clipboard unavailable');
    await window.navigator.clipboard.writeText(JSON.stringify(info,null,2));
    $('depthNote').textContent='Copied sensor reading · paste it into chat';
  }catch(error){
    $('depthNote').textContent='Clipboard blocked · take a screenshot instead';
  }
});

function signedHeightText(cm){
  if(Math.abs(cm)<.05)return '0.0';
  return (cm>0?'+':'')+cm.toFixed(1);
}
function heightColor(cm){
  // Fixed +/-15cm colour scale. Actual height values remain unclipped.
  const strength=Math.min(1,Math.abs(cm)/15);
  if(Math.abs(cm)<.3)return 'hsl(170 32% 28%)'; // expected flat ground
  if(cm>0)return 'hsl('+(34-20*strength).toFixed(0)+' 68% '+(30+9*strength).toFixed(0)+'%)';
  return 'hsl('+(205+12*strength).toFixed(0)+' 65% '+(30+10*strength).toFixed(0)+'%)';
}
function updateDepthGrid(){
  const data=sim?.depthReading;
  const mode=depthView.value;
  const heights=data?terrainHeightOffsetsCm(data):null;
  let hits=0;
  depthCells.forEach((cell,i)=>{
    const valid=Boolean(data?.valid[i]);
    const blocked=valid&&data.selfOccluded[i];
    const footBlocked=Boolean(data?.footOccluded?.[i]);
    const height=heights?.[i]??null;
    cell.className=valid?'depth-cell':'depth-cell invalid';
    cell.removeAttribute('title');
    if(blocked){
      // Seeing the robot is not evidence of an elevated piece of terrain.
      cell.className+=' occluded';
      cell.textContent=footBlocked?'FOOT':'SELF';
      cell.style.background=footBlocked?'#865c19':'#855524';
      cell.title=footBlocked
        ? 'Foot blocks '+(data.footHitCounts?.[i]||0)+' of '+data.subrays+
          ' rays in this zone; do not interpret it as ground'
        : 'Robot part occludes this zone · no terrain height';
    }else if(valid){
      hits++;
      const cm=data.ranges[i]*100;
      cell.textContent=mode==='height'
        ?(height===null?'—':signedHeightText(height)):cm.toFixed(1);
      cell.title=(height===null?'Terrain unknown':signedHeightText(height)+' cm above flat z=0')+
        ' · raw '+cm.toFixed(1)+' cm';
      if(data.mixed[i]){
        // A yellow outline warns of a discontinuity without hiding the
        // sign of the measured height inside the cell.
        cell.className+=' mixed';
        cell.title+=' · mixed edge, interpret cautiously';
      }
      if(mode==='height'){
        cell.style.background=height===null?'':heightColor(height);
      }else{
        // Raw physical slant range remains available and unmodified.
        const fraction=Math.max(0,Math.min(1,(cm-5)/145));
        cell.style.background='hsl('+(174+fraction*52).toFixed(0)+' 42% '+(29+fraction*11).toFixed(0)+'%)';
      }
    }else{
      cell.textContent='—';
      cell.style.background='';
      cell.title='No valid terrain return';
    }
  });
  $('depthGrid').setAttribute('aria-label',mode==='height'
    ? 'Live 4 by 4 signed centimetres relative to horizontal flat ground z equals zero'
    : 'Live 4 by 4 raw line-of-sight range in centimetres');
  $('depthNote').textContent=!depthOn.checked
    ? 'Diagnostic off · champion unchanged'
    : !data?'Waiting for robot · no scan yet'
    : hits+'/16 visible terrain zones · '+(data.subrays*16)+' depth rays'+
      (data.footprintRays?' + '+data.footprintRays+' grid':'')+' · '+data.costMs.toFixed(1)+
      ' ms · '+(data.reachNearM==null?'no ground reach':
      'forward hit footprint '+(100*data.reachNearM).toFixed(0)+'–'+
      (100*data.reachFarM).toFixed(0)+' cm')+
      ' · '+(data.footOccluded
        ?(data.footOccluded.slice(12,16).join(',')==='false,true,true,false'
          ? '✓ bottom row: ground / FOOT / FOOT / ground'
          : 'bottom row foot masks: '+data.footOccluded.slice(12,16).map(v=>v?'F':'·').join(''))
        :'')+
      ' · '+(mode==='height'?'signed cm from flat z=0 (colour ±15 cm)':'raw slant cm');
}

headingHoldToggle.addEventListener('change',()=>sim?.setHeadingHold(headingHoldToggle.checked));
headingGain.addEventListener('input',applyHeadingGain);
followToggle.addEventListener('change', () => { if (sim) sim.follow = followToggle.checked; });
autoResetToggle.addEventListener('change', () => { if (sim) sim.autoReset = autoResetToggle.checked || demoActive; });
noiseToggle.addEventListener('change', () => { if (sim) sim.sensorNoise = noiseToggle.checked; });
const applyAppearance = () => {
  sim?.setAppearance({grid: gridToggle.checked, trail: trailToggle.checked, shadows: shadowToggle.checked});
};
for (const control of [gridToggle, trailToggle, shadowToggle]) control.addEventListener('change', applyAppearance);


window.addEventListener('resize', () => sim?.resize());
window.addEventListener('beforeunload',()=>sim?.dispose());

let dragDepth = 0;
window.addEventListener('dragenter', e => { e.preventDefault(); dragDepth++; dropOverlay.hidden = false; });
window.addEventListener('dragover', e => e.preventDefault());
window.addEventListener('dragleave', e => { e.preventDefault(); dragDepth = Math.max(0, dragDepth-1); if (!dragDepth) dropOverlay.hidden = true; });
window.addEventListener('drop', e => {
  e.preventDefault(); dragDepth = 0; dropOverlay.hidden = true;
  const files = [...(e.dataTransfer?.files || [])];
  if (files.length) addPolicyFiles(files);
});

// Desktop fallback: WASD = vx/vy, Q/E = yaw, R/F = pitch.
const held = new Set();
function updateKeyboard() {
  if(demoActive)return; // Never let idle key-up repaint autonomous sticks.
  let lx = 0, ly = 0, rx = 0, ry = 0;
  if (held.has('KeyA')) lx -= 1;
  if (held.has('KeyD')) lx += 1;
  if (held.has('KeyW')) ly += 1;
  if (held.has('KeyS')) ly -= 1;
  if (held.has('KeyQ')) rx -= 1;
  if (held.has('KeyE')) rx += 1;
  if (held.has('KeyR')) ry += 1;
  if (held.has('KeyF')) ry -= 1;
  if (lx || ly) leftStick.set(lx, ly);
  else if (leftStick.pointerId === null && [...held].some(k => ['KeyA','KeyD','KeyW','KeyS'].includes(k)) === false) leftStick.set(0,0);
  if (rx || ry) rightStick.set(rx, ry);
  else if (rightStick.pointerId === null && [...held].some(k => ['KeyQ','KeyE','KeyR','KeyF'].includes(k)) === false) rightStick.set(0,0);
}
window.addEventListener('keydown', e => {
  if (!settingsDrawer.hidden || ['INPUT','BUTTON','SUMMARY','SELECT'].includes(document.activeElement?.tagName)) return;
  if (['KeyW','KeyA','KeyS','KeyD','KeyQ','KeyE','KeyR','KeyF'].includes(e.code)) {
    if (demoActive) stopDemo();
    if(terrainMode.value==='carpet'&&carpetDrive.value==='lesson'){
      carpetDrive.value='manual';syncCarpetExercise();
    }
    held.add(e.code); updateKeyboard(); e.preventDefault();
  } else if (e.code === 'Space' && sim) {
    sim.paused = !sim.paused; pauseBtn.textContent = sim.paused ? 'Resume' : 'Pause'; e.preventDefault();
  } else if (e.code === 'Backspace' && sim) { sim.reset(); e.preventDefault(); }
});
window.addEventListener('keyup', e => { held.delete(e.code); updateKeyboard(); });

function updateTelemetry(now, dt) {
  if (!sim || now - lastTelemetry < 0.10) return;
  lastTelemetry = now;
  const t = sim.telemetry();
  $('fps').textContent = fpsEma ? fpsEma.toFixed(0) : '—';
  $('height').textContent = `${(t.height*1000).toFixed(0)} mm${t.fallen ? ' · FALL' : ''}`;
  $('vxRead').textContent = `${fmtSigned(t.vx)} / ${fmtSigned(t.cmd.vx)}`;
  $('vyRead').textContent = `${fmtSigned(t.vy)} / ${fmtSigned(t.cmd.vy)}`;
  $('yawRead').textContent = `${fmtSigned(t.yaw)} / ${fmtSigned(t.cmd.yaw)}`;
  $('yawRequestRead').textContent = `${fmtSigned(t.requestedYaw)} ${demoActive ? '· stroll' : '· manual'}`;
  $('headingRead').textContent=t.headingHold
    ? `${fmtSigned(deg(t.headingTarget),0)}° / ${fmtSigned(deg(t.headingActual),0)}°`
    : 'direct yaw-rate';
  const s = t.slope;
  $('slopeRead').textContent = !s.supported ? 'No terrain underfoot'
    : s.flat ? '0.0° · level' : `${s.degrees.toFixed(1)}°`;
  const worldY=Number(sim.data?.qpos?.[1]??0);
  const local=sim.park?.physics==='streaming-heightfield'&&sceneMode.value==='meadow'
    ?sim.park.difficultyAt(worldY):null;
  $('carpetGrowth').textContent=local
    ? Math.round(100*local.difficulty)+'% difficulty · '+
      local.slopeDeg.toFixed(1)+'° hill peaks · '+
      Math.abs(worldY).toFixed(1)+'m '+(worldY>=0?'N':'S')
    :'—';
  if(sceneMode.value!=='meadow'&&sceneCurrent){
    $('carpetHudTerrain').textContent=sceneCurrent.kind==='step'
      ?`Academy signed lip ${(sceneCurrent.lipM*100).toFixed(2)}cm · x=1m`
      :sceneCurrent.kind==='slope'
        ?`Physical grade ${sceneCurrent.gradeDeg.toFixed(1)}° · ${sceneMode.value}`
        :'Level physical specialist course';
  }
  if(local)$('carpetHudTerrain').textContent=
    local.slopeDeg.toFixed(1)+'° natural hill peaks · +'+
    Math.round(local.stepUpM*1000)+'/−'+Math.round(local.stepDownM*1000)+
    ' mm max';
  $('slopeArrow').hidden = !s.supported || s.flat;
  $('slopeArrow').style.transform = `rotate(${s.arrowDegrees.toFixed(1)}deg)`;
  $('leanRead').textContent = `${fmtSigned(deg(t.robotLean),1)}°`;
  $('pitchRead').textContent = `${fmtSigned(deg(t.pitch),1)}° / ${fmtSigned(deg(t.cmd.pitch),1)}°`;
  updateDepthGrid();
  updateCarpetShoveStatus();
}

function frame(ms){
  requestAnimationFrame(frame);
  try{
    const now=ms/1000,dt=Math.max(0,Math.min(.1,now-lastFrame));
    lastFrame=now;
    if(dt>0){
      const fps=1/dt;
      fpsEma=fpsEma ? .92*fpsEma+.08*fps : fps;
    }
    if(sim){
      const manual=held.size>0||leftStick.pointerId!==null||
        rightStick.pointerId!==null||Math.hypot(left.x,left.y)>.06||
        Math.hypot(right.x,right.y)>.06;
      if(sceneMode.value==='meadow'&&!demoActive&&handoff.shouldResume(now,manual))startDemo();
      if(demoActive&&sceneMode.value==='meadow')meadowStroll(dt);
      runCarpetLesson(dt);
      sim.advance(dt);
      updatePhysicalObservation(dt);
      sim.render(dt);
      updateTelemetry(now,dt);
    }
  }catch(error){
    console.error('Meadow frame error:',error);
    if(demoActive)stopDemo();
    setStatus('Meadow frame error: '+String(error?.message||error),'error');
  }
}
function stopDemo(){
  demoActive=false;
  handoff.takeControl(performance.now()/1000);
  $('liveDemo').checked=false;
  syncGoalMode();
  sim?.setHeadingHold(headingHoldToggle.checked);
  $('demoKind').textContent='Manual control';
  leftStick.setDisplay(left.x,left.y);
  rightStick.setDisplay(right.x,right.y);
  updateStickLabels();
  updateWorldTabs();
}
function startDemo(){
  if(!sim)return;
  if(sceneMode.value!=='meadow'){
    sceneMode.value='meadow';
    selectObservationWorld();
  }
  demoActive=true;
  handoff.resume();
  $('liveDemo').checked=true;
  carpetDrive.value='manual';
  strollClock=Infinity;
  left={x:0,y:0};right={x:0,y:0};
  syncGoalMode();
  sim.setHeadingHold(headingHoldToggle.checked);
  $('demoKind').textContent='Walking east through the meadow';
  updateStickLabels();
  updateWorldTabs();
}
$('liveDemo').addEventListener('change',()=>{
  if($('liveDemo').checked)startDemo();else stopDemo();
});
async function pollLive() {
  if (livePolling) return;
  livePolling = true;
  try {
    const response = await fetch('/api/live/status'+studentQuery, {cache:'no-store'});
    if (!response.ok) throw new Error(`Status HTTP ${response.status}`);
    const state = await response.json();
    const showingFallback = Boolean(sim && policyLibrary[activePolicyIndex]?.isFallback);
    $('livePhase').textContent = state.phase || (showingFallback ? 'Champion fallback' : 'Awaiting checkpoint');
    $('liveStep').textContent = state.step == null ? '—' : Number(state.step).toLocaleString();
    const note = state.note || (state.available ? 'Latest validated checkpoint ready' : 'Waiting for first checkpoint');
    if(previewStarted){if(sweep||!$('liveUpdate').checked)return;}
    $('liveNote').textContent = showingFallback ? 'Showing champion until a live policy loads. ' + note : note;
    if (!state.available || !state.revision || state.revision === liveRevision ||
        !$('liveUpdate').checked || loading) return;
    const policyResponse = await fetch('/api/live/policy'+studentQuery, {cache:'no-store'});
    if (!policyResponse.ok) throw new Error(`Policy HTTP ${policyResponse.status}`);
    const parsed = parsePolicy(await policyResponse.text());
    const actualRevision = `${parsed.source.step}:${parsed.source.actor_sha256}`;
    // A policy may advance between the two requests; only accept its own id.
    const idx = policyLibrary.findIndex(e => e.isLive);
    const entry = {fileName:'LIVE · latest checkpoint', bundle:parsed, isLive:true};
    let target = idx;
    if (idx < 0) { target = policyLibrary.length; policyLibrary.push(entry); }
    else policyLibrary[idx] = entry;
    const ok = await activatePolicy(target);
    if (ok){
      liveRevision = actualRevision;
      if(preview&&!previewStarted){
        previewStarted=true;
        $('liveUpdate').checked=false; // freeze weights for this preview
        sceneMode.value='step-up';sceneHeight.value=String(preview.height/10);
        sceneDistance.value='22';sceneSpeed.value='.16';sceneApproach.value='0';sceneRandomize.checked=false;
        $('bridgeUp').value=String(preview.up*100);$('bridgeForward').value=String(preview.forward*100);
        $('bridgeUpOut').textContent=$('bridgeUp').value+'%';$('bridgeForwardOut').textContent=$('bridgeForward').value+'%';
        $('sceneHeightOut').textContent=(preview.height/10).toFixed(1)+' cm';
        sim.bridgeObserve=true;noiseToggle.checked=false;sim.sensorNoise=false;headingHoldToggle.checked=false;sim.setHeadingHold(false);
        if(preview.sweep){sweep=sweepCases();sweepIndex=0;startSweepCase();}
        else{selectObservationWorld();sim.paused=false;pauseBtn.textContent='Pause';}
        if(!sweep)$('liveNote').textContent='Pinned '+preview.student+' checkpoint '+parsed.source.step+' · new CPU preview (not original MJX episode)';
      }
    }
  } catch (err) {
    $('liveNote').textContent = `Live feed: ${err?.message || String(err)}`;
    console.error(err);
  } finally {
    livePolling = false;
  }
}

async function startShowcaseFeed() {
  // Relative URLs intentionally support GitHub Pages project subpaths.
  const manifestResponse = await fetch(new URL('./showcase.json', document.baseURI), {cache:'no-store'});
  const manifest = await readShowcaseManifest(manifestResponse);
  showcaseManifest = manifest;
  $('modeLabel').textContent = 'Infinite Meadow · public showcase';
  $('showcaseBanner').hidden = false;
  $('showcaseTitle').textContent = manifest.trained ? 'CHAMPION POLICY' : 'UNTRAINED PREVIEW';
  $('showcaseSubtitle').textContent = manifest.trained
    ? 'Browser-local physics and inference · no account needed'
    : 'Viewer preview only. This is not a trained walking policy.';
  $('showcaseNote').hidden = false;
  const buildLabel = manifest.source_commit ? ` · Viewer build ${manifest.source_commit.slice(0, 8)}` : '';
  $('showcaseNote').textContent = (manifest.trained
    ? 'A scripted Meadow stroll, not a held-out locomotion evaluation.'
    : 'Preview weights are untrained. A trained champion has not been published yet.') + buildLabel;
  if (manifest.source_url) {
    $('sourceLink').href = manifest.source_url;
    $('sourceLink').hidden = false;
  }
  setStatus('Fetching bundled policy…', 'warn');
  const file = await fetch(showcasePolicyUrl(manifest, document.baseURI), {cache:'no-store'});
  assertShowcasePolicyResponse(file);
  const parsed = parsePolicy(await file.text());
  policyLibrary.push({fileName:manifest.label, bundle:parsed, isShowcase:true});
  const ok = await activatePolicy(policyLibrary.length - 1);
  if (!ok) throw new Error('Showcase policy could not be started');
  demoActive=manifest.trained&&manifest.autoplay;
  if(demoActive){carpetDrive.value='manual';strollClock=Infinity;}
  handoff.resume();
  $('liveDemo').checked=demoActive;
  // The public playground gets the same demo controls as the live watcher.
  livePanel.hidden = false;
  $('demoPanelTitle').textContent = 'DEMO CONTROLS';
  $('liveUpdate').closest('label').hidden = true;
  $('livePhase').textContent = manifest.trained ? 'Published champion' : 'Untrained fixture';
  $('liveStep').textContent = Number(parsed.source?.step || 0).toLocaleString();
  $('liveNote').textContent = manifest.trained
    ? 'Static, published policy — no training server required'
    : 'Demo fixture: explore the controls, not the walking performance';
  $('demoKind').textContent = demoActive?'Walking east through the meadow':'Manual control';
  sim.autoReset = autoResetToggle.checked || demoActive;
  syncGoalMode();
  return true;
}

async function startViewerFeed() {
  try {
    // Local Python server takes precedence, including when a previously built
    // static showcase manifest happens to be present in webviewer_dist.
    const loopback = ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
    if (loopback) {
      const response = await fetch('/api/viewer-config', {cache:'no-store'});
      // The Vite preview SPA fallback responds with index.html and HTTP 200
      // for /api/viewer-config. Only actual JSON can identify our Python API.
      if (isJsonResponse(response)) {
        const config = await response.json();
        if (!isViewerConfig(config)) {
          throw new Error('Invalid EMU local viewer API configuration');
        }
        if (config.initial_policy && !config.live) {
          if(config.sensor_lab){
            // Standalone CPU calibration. The model is h40 and the actor
            // inference is DISABLED; do not mislabel this a trained gait.
            terrainMode.value='carpet';
            sceneMode.value='meadow';
            meadowSettings=normalizedMeadowSettings({...MEADOW_DEFAULTS,
              hillPeakDeg:0,stepUpM:0,stepDownM:0,stepFrequency:0,
              northGainPerM:0});
            renderMeadowControls();
            demoActive=false;
            $('liveDemo').checked=false;
            autoResetToggle.checked=true;
            carpetDrive.value='manual';
            carpetShoves.checked=false;
            depthOn.checked=true;depthTilt.value='70';
            depthMount.value='0';depthHeight.value='-30';
            depthLateral.value='0';depthYaw.value='0';
            depthSamples.value='5';
            depthActorRays.checked=true;
            depthRays.checked=true;
            depthFootprint.checked=true;
            $('sensorDetails').open=true;
          }
          const file = await fetch('/api/initial-policy', {cache:'no-store'});
          if (file.ok) {
            const parsed = parsePolicy(await file.text());
            policyLibrary.push({fileName:config.sensor_lab?'H40 SENSOR LAB — UNTRAINED':'Preloaded policy',bundle:parsed});
            await activatePolicy(policyLibrary.length-1);
            if(config.sensor_lab){
              // Start in neutral calibration pose. User can click Run
              // physics; there is no h40-trained policy on this computer.
              sim.paused=true;
              pauseBtn.textContent='Run physics';
              livePanel.hidden=true;
              updateWorldTabs();
              updateDepthSettings();
              $('modeLabel').textContent='40 cm CPU SENSOR LAB — no trained gait';
              setStatus('40cm H40 · CPU Meadow sensor calibration · neural actor OFF','ok');
              $('depthNote').textContent=
                'Mount: 70° down, 0mm forward, -30mm below torso, zero yaw/sideways. Scan actual feet and terrain to confirm your zone pattern.';
            }
          }
        }
        if (config.live) {
          // The watcher updates only the policy; the spectator chooses
          // its own visible physical world and never auto-edits geology.
          livePanel.hidden = false;
          demoActive=$('liveDemo').checked;
          if(demoActive){carpetDrive.value='manual';strollClock=Infinity;}
          syncGoalMode();
          // Studio supplies a known champion AND a live watcher. Initialize
          // the scene before polling checkpoints: an empty or slow watcher
          // must not leave an uninitialized black canvas.
          if (config.initial_policy && !preview) {
            try {
              const file = await fetch('/api/initial-policy', {cache:'no-store'});
              if (!file.ok) throw new Error(`Initial policy HTTP ${file.status}`);
              const parsed = parsePolicy(await file.text());
              policyLibrary.push({fileName:'CHAMPION · waiting for live checkpoint',bundle:parsed,isFallback:true});
              if (!await activatePolicy(policyLibrary.length-1))
                throw new Error('Champion fallback could not be started');
              $('livePhase').textContent = 'Champion fallback';
              $('liveNote').textContent = 'Showing champion until a live policy loads.';
            } catch (err) {
              // A broken fallback must not prevent the live watcher from
              // recovering when a valid training checkpoint appears.
              console.error('Live viewer fallback:', err);
              setStatus(`Fallback: ${err?.message || String(err)}`, 'error');
            }
          }
          await pollLive();
          setInterval(pollLive, 12000);
        }
        return;
      }
    }
    await startShowcaseFeed();
  } catch (err) {
    console.error('Viewer startup:', err);
    setStatus(`Startup: ${err?.message || String(err)}`, 'error');
  }
}

applyHeadingGain();
startViewerFeed();
requestAnimationFrame(frame);
