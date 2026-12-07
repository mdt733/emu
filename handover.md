# EMU handover — School of Specialists V2 (7 December 2026)

## Launch correction (19:52 Sydney)
All eight exact L parent checks and both 4096-world acceptance passes
succeeded on f6adbe594000 (38,601 and 38,498 world steps/s). Launch
stopped before discovery: B-s9501 trajectories.json SHA256 was mistyped
(57 hex characters rather than 64). Corrected from actual V1 archive
bytes and original sealed library receipt; all 12 trajectory file pins
match the archive and its CRC is clean. Historical copy now also checks
the sealed receipt and happens before expensive GPU acceptance. Added
pin-format regression check. No learning recipe change or checkpoint
mutation; relaunch via Get update & run in a new source-pinned study.
Reverse-state GPU integration remains untested.

## Evidence and purpose
V1 completed all 12 students, 704643072 new world steps, 28 independent
exams, no failed arms. Source e08b29a2cc72e5c4cab4aae30c9458001b5fe212.
L overall 88.22%, A 81.30%; globally raising std .10->.22 hurt resilience.
Three independent full-horizon 80mm traversals in A/X. 27 recorded
successful short-climb trajectories, zero applied external wrench; these
remain historical evidence, not guaranteed hardware feasibility.
Both L checkpoint/actor/config hashes pinned; uploaded V1 config byte
digests matched their receipt. All historical source trajectories are
pinned individually. Main/champion untouched.

## Launch and budget
Studio Get update & run selects specialist-lab-v2.
Parent root ~/emu-data/studies/movement-discovery-lab-v1-e08b29a2cc72.
Two L generalists x four treatments, 4096 worlds, 320 PPO updates each,
304611328 -> 346554368, 335544320 additional generalist steps.
Four isolated specialists (A/X teacher, each reverse and fresh-only),
128 worlds x 32 rollout x 96 updates x 4 stages = 6291456 specialist
steps total, separate from generalist lineage. Two CEM searches 27648
first-life candidates, same V1 geometry 32,40,48,60,80,100mm x3 speeds.
20 matched standard independent exam suites, plus 10 speed panels
(each 252 assigned independent worlds, 32–100mm, .10/.16/.25m/s).
Rough time budget ~3–4h subject to GPU compilation and capture audits.
Expected results-specialist-lab-v2.zip.

## Faculty and reverse learning
Frozen A-s9502 and X-s9502 search with unchanged six-servo limits and
zero external wrench. V1 27 historical successful clips are preserved
and used alongside fresh successful clips for targeted imitation.
Each clip selects from 50 frames before first sustained foot contact
to 30 after both feet individually confirmed for five frames.
For reverse PPO, rerun the successful candidate on the exact fixture,
capture full live EnvState before the action: MJX data, sensor/actuator
delays, hist, phase, terrain recycler, RNG, task and episode counters.
Check capture against regenerated pre-action qpos, qvel and obs; reject
dead/reset/assisted/mismatching captures. Reuse on-device within same
env, same world fixture only. No invented poses. Failed regeneration
worlds start at frame zero and are explicitly counted. Reset uses
captured state with fresh future RNG; original age kept, timeout at
original frame350; PPO bootstrap uses true next physical obs. Existing
reward plus bounded forward progress, no applied force or residual.
Fixed 96-update stages: after both sustained contacts, after first
sustained contact, 20 frames before first sustained contact, fresh.
Matched forward-only control uses same actor, fresh critic/optimizer,
reward, RNG, update budget and stage reset cadence, only fresh births.
Each specialist uses .10 exploration floor, frozen source normalizer.
Four fresh exam seeds 70401..70404, no residual/oracle/saved state;
report original vs forward vs reverse on same births. Fresh validated
reverse successes alone form reverse demo library, not suffix rollouts.
Preserve raw traces, targeted frame indexes, capture errors, candidate
outcomes and specialist weights (non-executable NPZ), not full MJX banks
on disk. Exact-state capture is regenerated from pinned source and
trajectory metadata. No claim bitwise equality across GPU builds.

## Generalists
A unchanged L variable clearance school. B targeted demonstration MSE
.30. C reverse specialist demonstration MSE .30. D both balanced
libraries .30 each (averaged across replay examples, not summed). All
continue exact L optimizer, governor, field, normalizer, teacher and
varied clearance; no migration of teacher, no global exploration hike.
Each 305M parent authenticated by SHA256 and metadata; same original
recipe except target/run-dir/device/resume. Replay pins saved in run
and checkpoints, verified on resume. Missing reverse library skips
C/D rather than pretending to test it; A/B continue. A/B can use prior
historical clips if new search fails. Recovery teacher D-s9501 archived,
not used this round, to isolate climbing transfer. No direct reverse
resets in generalists and no multi-network deployment router.
Two standard exam seeds9890/9891, plus speed panel70381/70382. No
added residual or height oracle on exam; 100mm only diagnostic geometry.
No approach-angle variation in new exam; existing varied classroom
approaches retained. Goals are research targets, not promotion gates.
Case failures logged and remaining independent cases continue. Fatal
ancestry or 4096-world baseline/combined GPU preflight stops training.
Archive includes evidence and explicit failed/skipped case reports.
No automated promotion. Local CPU checks of the new contact/phase/targeted
frame math passed on all 27 archived historical clips (3344 targeted
frames) and all 24 recorded library hashes. Both original L config
hashes verified. JIT 128-world nested state selection and rejection of
four-frame contact tested with synthetic arrays, not real MJX data.
GPU integration and full repository tests not executed in this environment.
Restart Studio from latest revision for specialist phases and ETA.

---

# EMU handover — Movement Discovery Lab V1 (7 December 2026)

V6 completed at 245891072; varied B descendants are parents. Both V6 B
configs and parent receipt hashes verified against uploaded results.
Action exploration std was .10000000894 (floor) throughout recorded
metrics. V6 had 38 unaided 48mm classroom missions but regressions in
independent slope and stair competence. Do not just continue curriculum.

## Launch and budget
Studio Get update & run selects movement-discovery-lab-v1. Parent is
~/emu-data/studies/ks150-live-skill-scaffold-v6-6da62a69f501.
Twelve learners, 4096 worlds, 448 updates each, 245891072 -> 304611328,
704643072 additional world steps. Two V6 B parents (9501/9502), immutable.
Training only ~4.6–4.9h at V6 rates; compilation, search, 28 independent
exam suites and packaging add overhead. Workday budget roughly 6–8h,
not guaranteed. No change to main/champion and no automatic promotion.

## Search
Two frozen actors, 18 cells (32/40/48/60/80/100mm x .10/.16/.25 m/s),
64 candidates/cell x12 CEM rounds = 27,648 first-life attempts across
both parents. Real prism fixture extension to 100mm ONLY in this
diagnostic. Baseline live actor still balances; 9 knots at 20 control
frames apart, residual bounds .45 normalized servo request; first/last
zero and residual ends at frame160. Motor limits remain enforced. No
external force. Candidate score prioritizes survival + 5-frame near
traversal (each foot supported for 5 frames, upright aligned at +10cm),
also strict +60cm exam traversal and physical gates. Search is not an
autonomous-policy result. Freeze 4 elites/cell, compare with unchanged
actor and height-informed clearance command on discovery replay plus 4
new reset seeds. Trace all 128 worlds in bounded GPU batches. Preserve
up to 24 safe, full-life successful >=40mm trajectories/parent, including
real raw 360 observations, action, qpos/qvel, contact/force and sensor
telemetry. No imitation of height-oracle results. Separately record
healthy original actor behaviour in 16 familiar tasks including slopes,
downhill, flat walking, lateral/yaw/stand. Max 8192 anchor rows/parent.
Search population arrays, scored outcomes and selected trajectories saved.

## Six arms x two matched seeds
A unchanged scaffold-transfer school.
E raise effective Gaussian action std floor .10 -> .22, PPO likelihood
unchanged mathematically. Not temporally correlated PPO.
L practice lift commands .012/.036/.060m independently sampled; reference
and ordinary lessons unchanged. Not a privileged full-state teacher.
D .30-weighted actor imitation MSE of validated successful trajectory rows
in addition to PPO; no replay samples in on-policy likelihood/value loss.
R .30-weighted actor rehearsal of original parent on familiar tasks.
X E+L+D+R. All keep optimizer/normalizer/governor/field and learned
assistance doses; L/X clear pending teacher evidence for changed command
distribution, preserve dose history. For all replay arms, raw obs
normalized by CURRENT normalizer. Sample up to256 replay rows/minibatch;
fixed library hashes bound to checkpoint/run metadata and checked on resume.
Empty successful library means inactive D, explicit zero rows; never fake
examples. Failed search skips dependent arms, continues A/E/L. Failed
independent cases recorded and other cases continue. Fatal ancestry or
GPU acceptance failure stops before training. No automatic restart of
catastrophic abort. User may inspect logs. Two held-out exam seeds 9880,
9881, 2 parents +12 descendants each: 28 pulse/signed stair suites.
Compare per-task own-parent and matched A. Training-only and search
outcomes remain distinct from independent competence.

## Validation
Mandatory local preflight: production CLI authenticates all 12 starts,
ordinary scaffold-transfer GPU acceptance and combined varied-lift,
raised-exploration/replay gradient smoke (12 updates each, no checkpoint).
Search validates measured heights/grades and retained trace forces.
Local tests: exact movement_search.py Git blob b0e202155316ef1ea1a9473feefcc633edf02a3f
passed population/refinement, physical score ordering, compiled 1152-world
residual interpolation/release and JAX replay loss/gradient checks. V6 ZIP
CRC and both checkpoint/actor/config pins reconcile with receipts; raw
config hashes independently verified. Full new repo tests committed, not
executed here. GPU integration and full repository test suite cannot be run here;
actual local checkpoints and CUDA remain prerequisites.
Reverse reset curriculum (full EnvState incl. sensor delay, contacts,
phase, terrain recycler) and a privileged neural teacher are not
implemented in this campaign. Captured trajectories prepare for that work.
Result: results-movement-discovery-lab-v1.zip. Read campaign-status.json
first; archive may contain explicit failed/skipped cases. No binary
checkpoints in archive. Restart Studio from new revision for lab ETA;
older Studio may launch new manifest but mislabel search phase.

---

# EMU handover — Movement Transfer School V6 (6 December 2026)

### 18:46 GPU acceptance correction

All four exact V5 parent checks passed on 79678489f93e. Unchanged A
profile completed all twelve GPU updates (37,985 world-steps/s steady).
B reset created the requested varied positions, but smoke_gpu_carpet.py
still asserted every uphill birth was at (.78,.50). Fix only the smoke
assertion and add audit_reset_geometry: check reference positions remain
fixed, verify every practice position and heading against its own birth
variant, validate cohort identity and require both nominal and varied
births. Later rollout, physical force, observer and teacher checks remain
mandatory. Eight isolated regression cases passed against exact helper
blob 40c553eb55e0177ffb6543f0524d3747c7436675 and test blob
d8ca580342aa68f8e5ce96e58cacb58374c03fb3. Corrected GPU integration not
yet run. No PPO student training started; no parent or learning recipe
changes. Get update & run creates a fresh source-pinned study; do not
resume the failed revision. Both acceptance profiles rerun.


V5 source 95a8c91a5a8c0f8421438e41a489579e4644eaba completed all four
students, 133 archive entries CRC clean. V5 adaptive zero-dose late
practice mission rates: 28mm84.6%,30mm75.5%,32mm54.7%,34mm26.2%,
38mm9.6%,48mm0.7% (one success). Three graduated classrooms. Independent
204M adaptive uphill93/400 vs ordinary74/400; at36mm adaptive1/20 vs
ordinary6/20; no 40mm+ traversals. Transfer, not just classroom mastery,
is the next controlled question. No champion promotion.

V6 forks A-s9501 and A-s9502 from their exact V5 final checkpoints,
each into unchanged A and varied B. Source-pinned V5 parent directory:
~/emu-data/studies/ks150-live-skill-scaffold-v5-95a8c91a5a8c.
Four 4096x32 students, each 320 updates,203948032->245891072,
total167772160 new steps; frozen midpoint224919552; fresh exam seed9876.
The prior W students remain archived but aren't continued this round.
A retains complete teacher state; B retains dose levels and repair
history, increments generation and clears pending evidence, confirmations
and regression counters because its birth distribution changes. Both
restore optimizer, normalizer, curriculum, health and field. Fresh
rollout episodes, not bitwise continuation. Parent pins from V5 receipts.
No reward changes, no dose ladder change, no curriculum height change.

B practice only: 50% nominal exact22cm approach, y=.5m, yaw0; 50% uniform
among 26 nonnominal combinations of approach18/22/28cm, lateral offset
-8/0/+8cm, yaw-6/0/+6deg. Existing random phase, joint noise and three
speeds .10/.16/.25 unchanged. Reference births and all ordinary lessons
untouched. Geometry still exact1m physical seam. Birth code and pose
audited at first frame, stable across rollouts. Original physical
assistance caps and spatial/time envelope remain. New transfer_windows.csv
separates nominal/varied, supported/zero terminal missions and raw
variant outcomes are preserved. A/B paired independent exams at204M,
225M,246M; midpoint examined after training. Existing teacher can adapt
to harder distribution. 12.5% dose steps and graduated-height
reallocation intentionally deferred to isolate generalisation.

Studio: same live curves and CPU preview; supports new profile. Existing
UI can launch V6, but restart from new worktree for corrected midpoint ETA.
Local isolated tests executed against exact Git blobs 9abb09c49bd9bd231d865bfff1d59153e36e26cb
(transfer helper) and 61ee639afafafbf674baef90c8cc762c3a4de8fc (continuation
contract). CPU JAX compiled 4096-world assignment agrees with NumPy;
all 27 poses unique, audit rejects altered geometry and life identity;
real archived V5 teacher tables migrate without changing doses/history.
All six registered parent digests reconcile with V5 receipts (actual
config bytes verified); both A/B recipe comparisons using the archived
configs passed and rejected seed/share/age changes. Checkpoint/actor
binaries remain local. Full integration and GPU acceptance not executed
here; mandatory local preflight covers both profiles including real
transfer birth audits and nominal/varied coverage.
Main/champion unchanged, no automatic promotion.

---

# EMU handover — Continuous Movement Bridge V5 (6 December 2026)

V4 source 80ea7595b9d8cff5f92152bc45857262c58e2443 completed all four
students. Original V4 study directory is immutable input:
~/emu-data/studies/ks150-live-skill-scaffold-v4-80ea7595b9d8.
Exact final checkpoint, actor artifact and training config hashes for each
student registered in emu/scaffold_continuation.py from uploaded V4 receipts.
No automatic promotion. Main and champion untouched.

V5 continues W-s9501, A-s9501, A-s9502, W-s9502, each from own 162004992
checkpoint, 320 updates x4096x32 ->203948032 (167772160 additional steps
total), same training seeds, same reward, robot, 28/30/32/34/38/48mm practice,
35% zero dose, spatial force envelope, same adaptive teacher thresholds.
No finer dose or additional intervention this pass: test continuation
before changing school. Full policy/value, optimizer, normalizer, saved
governor, health, capability field and adaptive scaffold teacher state
(including evidence, generations and rollback dose history) restored.
Exact new/old recipe comparison ignoring runtime path, target and device.
No old recovery checkpoint imported across source; new study earns one.
Rollout environments and RNG are process-local, so this is checkpoint
continuation, not bitwise uninterrupted execution. No parent files mutated.

Baseline exams of all four exact V4 endpoint policies, frozen midpoint
182976512 and final203948032, same fresh independent exam seed9875. Midpoint
snapshot taken during training, independently examined AFTER final training
to avoid modifying the learner. Compare each student against own baseline
and against matched W, including difference in improvement. V5 archive
includes frozen midpoint receipts, raw examinations, dose evidence and final
adaptive teacher state. Existing V4 independent exam seed9874 remains
historical evidence, not directly pooled with new exam.

Studio manifest: ks150-live-skill-scaffold-v5, result
results-live-skill-scaffold-v5.zip. Old V4 UI can launch V5 via Get update &
run; for correct new parent/midpoint ETA and progress use new source UI
worktree. Same browser sweep and graph implementation as V4. Acceptance
runs both real 4096-world profile checks. Full GPU continuation and parent
checkpoint bytes need operator machine; exact parent/config/dose validation
must pass before training. Local validation: V4 ZIP CRC clean and all 50
available endpoint/training receipt hashes for the four students checked.
All 12 registered checkpoint/config/actor digests reconciled with the
uploaded receipts; fixed a transcription error in A-s9501 actor hash
before publication. Exact candidate continuation helper Git blob
ca4d5d89e85c733a96067c29eacb54aa1def16dc tested on all four archived
configuration records via generated dataclasses: allowed target/path
extension and rejected seed, practice share and off-grid target changes;
midpoint and exam identity checks passed. New full-repo regression tests
are committed but not executed here. No checkpoint binary or GPU execution
here; mandatory production CLI preflight validates actual local parents.

---

# EMU handover — Movement Bridge School V4 (6 December 2026)

Current launch manifest: ks150-live-skill-scaffold-v4, results-live-skill-scaffold-v4.zip.
V3 source f18025c06b0d63935d67f4436630866c9da6776d completed. Pooled pulse
parent/control/adaptive 3155/3108/3463 of4096; seeds control/adaptive
1465/1611 and 1643/1852. Signed uphill 60/66/76 of400, downhill
153/142/209 of400. Adaptive 28mm11/20, 32mm2/20, 36mm0/20, none higher.
At 48mm final zero-dose 0 top contacts/78 tries; 64/80 similarly absent.
Late near-cliff unaided reference regression despite broad gains. No promotion.

V4 matched W/A forks from original 120061952 parents seeds9501/9502,
4096x32,320 updates each, 162004992 target, 167772160 additional world
steps, independent exam seed9874. Both arms practice 28/30/32/34/38/48mm,
instead of 8/20/32/48/64/80. Existing reference 20/28/29/30/31/32mm stays
untouched; V4 devotes 35% of adaptive practice births to exactly zero dose,
35% baseline,15% reduced vertical,15% reduced forward. Dose reviews require
20 completed lives per distinct dose, two fresh blocks, same mission gates.
Changes bundled; cannot attribute outcome to any one change. Taller 64/80mm
not part of this focused training pass. No separate sentinel-triggered repair
implemented; monitor reference regression, keep original dose repair.
Adaptive help multiplied by spatial envelope clip(min((x-.70)/.12,
(1.18-x)/.10),0,1): ramps .70-.82m, full through1.08m, releases by1.18m.
Original age envelope and calibrated max forces unchanged; telemetry records
pre-step x and audits the new force envelope. Neither teacher nor viewer
changes actor observation, motor authority, model or rewards.

Studio: recent contiguous same-epoch completed classroom windows (up to8);
supported series means nonzero BIRTH dose pooled, zero means entire episode
unaided. No unmeasured height is plotted as 0%. Click measured points or
slider any 0–100mm. Preview uses selected student's latest validated saved
checkpoint and then pins it; no champion fallback for requested student.
Nonzero click chooses most common observed exact dose; unmeasured supported
height uses full caps. Browser MuJoCo/WASM spectator uses matching nominal
V4 force envelope, exact height, no training GPU. New trial not original GPU
episode replay. Optional full-range sweep uses frozen selected policy,
11 heights x 3 commands (.10/.16/.25m/s) x 2 support modes =66 trials.
Browser five-frame two-foot arrival proxy plus 350-frame survival, not
identical to trainer collision/gate implementation; separate chart and counts.
Viewer refreshes source when study changes. Local validation: four Node tests on exact bridge-preview.js blob
5b381d727be5cb2da305232d3381102cfe5b6619 (force/release, preview inputs,
66 unique cases and verdict); five pytest tests on exact curve helper blob
2e43af2f2e7d4814f81516a08b274cfd25b7e2d7 (four actual V3 student windows
reconcile all six heights and reject torn records, epoch/gap test); NumPy
force isolation and spatial release check on exact scaffold_school.py blob
35d32132cb3f47827a97237ba97e39cbb19e80df. Browser/WebGL integration and GPU
preflight still require operator machine; no claim of a rendered run here.
Main and champion frozen.

IMPORTANT: Studio UI is itself a pinned server process. After V3 finished,
close old Studio (Ctrl-C), fetch latest branch into a NEW detached worktree
and start its scripts.studio using existing ~/emu/.venv Python, --repo ~/emu.
Then Get update & run. Existing controller can fetch V4 training without
restart but cannot serve the new graph until restarted. No need to change main.

---

# EMU handover — Live Skill School

**Updated 6 December 2026 — Adaptive Scaffold School V3.** Current launch
manifest is the authoritative entry point. Main and champion frozen.

## Current next experiment: Adaptive Scaffold School V3

### 6 December 07:44 setup failure and registration fix

Operator log from 72b82f19bf23: W-s9501 fork verification passed;
A-s9501 rejected at emu/run.py:215 before GPU acceptance or PPO.
Cause: separate CLI configuration validator had omitted scaffold-adaptive
from the .25 share-cap and discovery-profile lists. Use the shared
UPHILL_PROFILES / DISCOVERY_PROFILES / uphill_share_cap registry across
CLI, one_run_config, environment and GPU smoke; also enforce scaffold
practice presence at the host boundary. No learning or model change.
The regression now exercises all four generated study CLI arguments
through the actual parser and one_run_config, plus invalid share and
conflicting teacher flags. Full CLI test is committed but not executed
locally. Isolated local harness copied the candidate share registry and
actual one_run_config uphill validation block verbatim: 16 pytest cases
passed (all nine profiles at their caps, rejecting excess practice,
invalid adaptive shares, missing practice/observer, conflicting teacher
flags and unknown profile). This is not the whole CLI, source import
or GPU integration test. Use Get update & run (new source-pinned root),
not Resume last run on the failed revision. Original checkpoint unchanged.


V2 completed on 5 December, source 7360525e630dee5877315274e2289d5288259681.
Both uploaded ZIPs are identical; archive CRC clean, 80 entries. Actual
robot mass .50598006kg, nominal weight 4.96366439N, excluded body mass
4159.99990463kg, legacy overestimate 8222.6677. Full caps 2.48183219N
up and .99273288N forward. All four students completed. Independent
pulse parent/W/S at seeds9501 1608/1530/1532, 9502 1543/1623/1826 of2048.
Pooled3151/3153/3358 of4096. Signed uphill parent/W/S55/72/68 of400;
down144/167/193 of400. At32mm W4/20, S1/20; S one36mm traversal, no
taller independent traversal. Broad improvement largely one seed;
no promotion. Tall practice crossings occurred with correctly
calibrated assistance, but vanished with the fixed fade. Assistance
is not established unaided mastery.

V3 registers W control vs A adaptive from the original authenticated
A/120M parents 9501 and 9502, 320 updates each, 4096 worlds x32 rollout,
120061952->162004992, total167772160 new steps; independent exam seed9873.
Same uniform wide practice heights 8/20/32/48/64/80mm, three speeds,
ordinary lessons and dense recovery as V2. No change to model, rewards,
observations, optimizer, torque cap or motor authority. Compare W/A
within V3; V2 is historical evidence not a third matched treatment.

Each case starts with up/forward gain levels4/4. Gain ladder 0,.25,.5,
.75,1 of the already corrected respective force caps. Independent
folded birth RNG allocates 50% baseline,15% one lower vertical level,
15% one lower forward level,20% zero both. Duplicate doses merge
when an axis is already zero. Birth code stores case-specific generation
and both levels; changes affect new births only. Existing within-life
25-frame ramp and release at age200 unchanged. A zero-dose life has
no assistance at ANY age. No force for ordinary or sentinel lessons.
Dose probes are independent marginal axis tests, not full factorial.
At least 30 completed lives for every distinct current dose, two fresh
nonoverlapping blocks at >=60% full mission AND >=80% current baseline
mission rate before promotion to a reduced dose. Prefer proven zero,
else one-axis reduction. If confirmed new baseline drops below40% on
two fresh blocks, restore previous dose. No stale old-generation votes.
No imposed global fade or guarantee of graduation; all final independent
exams are completely unaided. Late zero-dose practice remains required
for sealing. Keep the catastrophic abort guard and actual weight audit.

Teacher state included in checkpoint/resume/rollback. Observer audits
birth code continuity, absolute force envelope, scope and actual wrench;
raw dose counts include approach, contact, support, bilateral, traversal,
mission and survival. Sealing checks dose totals against original
practice counts. ZIP adds scaffold_doses.csv and raw teacher decisions.
GPU preflight exercises both profiles; adaptive first six updates
with mixed doses, then zero for new births; old lives keep their
birth dose. Local isolated core test suite: six tests passed, including
4096-world compiled CPU JAX assignment equivalence, independent
axis decisions, generation exclusion, restoration, mission gating,
and two-axis absolute force with JIT NumPy equivalence. Exact local
Git blob hashes verified for core e4808ba1195fd72e066cf9b5e8fc1167c4289ebd,
force helper e818d29d8f88d7786c0028d46efbca86bcc10623 and test suite
b8f8d3bf77a58b9419037541a7b87c6f1a9a155d.
Full repository and actual MuJoCo/MJX GPU integration not executed here.
No automatic launch, no main/champion change. Use Studio's Get update
& run after selecting V3. Expected results-live-skill-scaffold-v3.zip.

---

## Historical handover through 5 December

**Updated 5 December 2026 — Scaffold V1 force defect; corrected V2.** Read this first when resuming the project in a
new conversation. This file is the current research entry point, not an
instruction to launch training. Check the live branch head before editing;
the source IDs below identify implementation/evidence milestones.

## Read first — current status (5 December)

**Goal: a good school, not a selected good student.** Main and champion
frozen. Keep one focused branch. Cold School V1 and Transfer Lab
completed; Discovery School V1 has also completed. Movement Discovery and Physical Capability Lab V1 completed; Support Transfer Lab V1 completed; Live NN Scaffold School V1 completed but INVALID as a calibrated intervention; corrected V2 registered. Frozen NN Scaffold Lab remains available at f8c7562; no results yet. Use the branch HEAD and
launch.json as the authoritative source; historical source IDs below
are evidence, not launch instructions. Do not rerun Simplicity merely
to update Studio. Read the next section before changing anything.

### Latest result: Live NN Scaffold School V1 — invalid force scale

Archive results-live-skill-scaffold.zip,4191548 bytes,80 entries, CRC
clean. Source ba3b3816c2f3f9263803692f0c58a1089a8a4be3. 80 available
receipt file hashes and 6 pulse ZIP hashes passed (overlapping checks);
38 absent ancestor file references. 4 students,320 updates each,
41943040 frames/student,167772160 total,40 raw windows/student,
one epoch0 segment each, zero recorded rollback/NaN skip. Reconstructed
1920 cliff CSV rows,24960 raw gate/frame comparisons exact. Paired
configs differ only run_dir and skill_uphill_profile.
Final measured PPO 41730–42986/s, elapsed1042–1080s/student.

Independent pulse parent/W/S seed9501 1628/1549/494 of2048;
9502 1545/1530/78. Pooled3173/3079/572 of4096. Families:
command734/740/115 of768; control511/512/65 of512; resilience440/427/1
of512; slope553/484/203 of768; steps425/410/141 of1024;
transition510/506/47 of512. Survival3793/3982/3152. Signed traversal
up63/41/4 of400; down152/112/14 of400. No S +32mm or greater
independent traversal; one W +36mm. Strict2/1/0 of800.
Independent catastrophic loss both S seeds; no promotion.

Practice per phase hold/fade/zero (completed attempts,recorded
practice frames,approach,first contact,bilateral,traversal,mission,survive):
W hold3926,957902,1682,1342,1174,1047,1043,2332;
fade3530,1055767,1901,1414,1253,1098,1097,2824;
zero2392,780967,1235,1030,871,753,752,2118.
S hold4322,12764,0,0,0,0,0,0;
fade5861,611121,0,0,0,0,0,77;
zero6745,808595,3376,2762,542,87,76,1032.
S hold 8441 assisted frames, fade493675, zero0. No new traversals
during either assisted phase. Hold frames/terminal ratio2.95,
not exact lifetime due to boundary/partial lives. At >=48mm zero
phase S3439 attempts,702 first contacts,30 bilateral,1 traversal
at64mm,0 missions,47 survived. W no tall traversal. 64mm single
event not established independent skill, died; not a reason to
promote. Reference mission hold/fade/zero W1069/3968,1789/3670,
1456/2356; S774/3992,1327/6891,120/6007. Sampled fall rates
rise near fade end (~148M): S9502 max1.0, final.542; S9501
final.181. Final forward frontier W1.228/1.314, S.431/.060m/s.
No Studio log, no actor/checkpoint binaries.

Root defect found by source inspection: bw=sum(mj_model.body_mass)
included ALL compiled bodies, including eight .325m³ mocap
terrain prisms with inferred mass at default1000kg/m³ density.
The nominal robot weight from Physical Lab fixture is4.96366N.
V1 intended up .50BW (~2.48N), forward .20BW (~.993N);
actual absolute force absent in archive. Likely gross overestimate
(e.g. 2600kg prism mass if compiled with default density),
must verify compiled mass on actual machine; do not assert exact
legacy force from ratio telemetry. Ratio checks shared the wrong
denominator. Same defect in frozen NN scaffold diagnostic source
f8c7562; if run, treat old result as invalid calibrated force.
No conclusion that physical scaffolding is intrinsically harmful.
No training from damaged S checkpoints.

### Historical registered design: Live NN Scaffold School V2 (5 December)

Correct both training and frozen paths to explicit torso descendant
mass, cross-check compiler subtree mass; compare compiled mass
against original generated robot XML; require .40-.65kg and
9.7-9.9m/s². Record exact robot/world/excluded mass, gravity,
legacy overestimate and actual absolute force caps in preflight
console and every training observer header; final sealing checks
header and original-source mass. Keep intervention schedule and
same A/120M parents, seeds, 320 updates, ordinary lessons, caps and
teacher-only force semantics. New source-pinned root and ZIP
results-live-skill-scaffold-v2.zip, exam seed9872.
Abort S on >=40 easy (8/20mm) completed practice attempts in
current observer window with <5% approach AND <5% survival
during assisted period; also abort on >=100 unassisted sentinel
attempts with <20% survival. This is a catastrophic experiment
watchdog, not a learning reward or graduation gate. Flush raw
evidence before abort; do not auto-resume broken study.
Full MuJoCo/MJX preflight and training still pending.
Local exact Git blobs ed79cd1f5a06aa4c60e94b1b74e6ad452dfc8c90,
875515681dd33d3e9e006b53e03de8cd0f6eddc4,
48a90858ff9332b484a57c86fa98de845625ed49 hash-matched and tested:
2 pytest tests passed (0.08s). Synthetic hierarchy includes heavy
terrain bodies; validates subtree exclusion, absolute force units,
wrong mass rejection and catastrophe guard. MuJoCo unavailable here;
actual world mass, force and GPU integration remain unverified.
Durable scaffold_abort.json prevents blind restart of aborted V2.

### Historical V1 registered design (5 December)

Operator explicitly requested actual training, not only frozen tests.
Register two matched arms W/S on both original authenticated A/120M
parents 9501/9502, 4096 worlds x32 rollout, 320 PPO updates/student.
120061952 ->162004992, 41943040 new world frames per student,
167772160 total, exam seed9871. W scaffold-control, S scaffold-train.
Same wide discovery practice heights8/20/32/48/64/80mm and sampled
.10/.16/.25m/s, lift .012m, identical reference/ordinary lessons,
dense uniform recovery, conditional .25/.25 uphill birth allocation.
No changes to fall cost, motor limits, geometry, actor observation,
reward coefficients, action distribution, normalizer or optimizer
algorithm. Parent NN and optimizer restored by existing fork path.
No change to historical default teacher packet shape; append one
gain only for these profiles. No privileged actor input.

S teacher-only gain 1 through135790592 (120 updates), linear fade
to0 at151519232 (240 updates), final10485760 frames (80 updates)
with no assistance whatsoever. W gain always0. Assistance ONLY
fixed practice ids6..11: upward cap .50 nominal BW and +X cap
.20 nominal BW scaled by velocity-command shortfall. Compound
intervention, cannot isolate unloading vs push. Episode age ramp
0..25 frames, hold to150, fade to exact0 at200; remaining150 frames
fully released if survives350. No torque or lateral support, no
motor command blending; NN responsible for active balance.
Applied before MJX substeps alongside existing pushes. Verify
actual wrench from pre-reset physical frame, ignoring rolled-back
nonfinite state. Force normalized to source nominal mass, not
randomized effective body weight. Any assisted crossing is NOT
independent competence. Raw observer checks scope/force envelope,
per-height counts assisted/zero-gain/after-release frames and new
traversal events. Event after release may rely on earlier assistance;
zero-gain event near age boundary may belong to earlier aided life.
Interpret only late full-zero windows (allow350-frame washout) and
independent final exam as unaided acquisition evidence. Frame counts
not equal attempt counts; don't label conditional births frame quota.
No adaptive schedule or guarantee of successful movement.

GPU preflight both profiles12 updates each; S positive gain first6,
then exact0 in remaining6, W zero throughout. Final independent pulse
and signed physical matrix same standard examination as previous
school, no scaffolding. Compare paired seeds and retention. Avoid
promoting selected best student. If no acquisition, investigate
shorter approaches or staged residual movement guidance; don't
blindly increase force. Main/champion frozen. No frozen NN Scaffold
Lab result required, but preserve completed evidence if it arrives.
Result results-live-skill-scaffold.zip, parent ks150-abc-unattended-v2.
Actual GPU training pending. Training host checks each rollout gain
against the absolute age before observing it; sealing requires actual
positive assisted practice evidence in S and late zero-gain practice
in both arms. Local exact Git blobs 782bb0e867edc68012439e790a37fd09643811a1
and c6155b178085f5417ccc78f1848bbd41ffd35c5f copied and hash-checked.
3 pytest tests passed (0.51s), including compiled 4096-world CPU JAX
force helper equivalence, gain boundaries, masking and release.
Full trainer, observer, smoke and exporter not run locally; MuJoCo,
Optax and Flax unavailable. Existing Studio preflight may show
one 12-update substage at a time. No claim of GPU acceptance yet.

### Previous registered diagnostic: Live NN Scaffold Lab V1 (5 December)

Operator correctly reminded us that ball feet are dynamically unstable.
Do NOT replace the learned balance controller with an open-loop
script or demand static standing on top. Use existing frozen NN for
all six motor requests every frame. First investigate temporary physical
assistance without motor blending, new actor inputs, new reward or PPO.
Scripted support transfer proved reachable assisted movement, NOT
that frozen actor will use it. A failed frozen experiment does not
exclude learning with scaffolding.

Six authenticated Movement graduates, three matched modes each,
128 worlds, 126 assigned (original 20 heights 4..80mm x6 at .25m/s
plus six flat controls occupying old padding slots), seed9870,
350 control frames. Control no force, unload upward .25 nominal BW,
engage same plus positive forward force up to .15 BW proportional
to world vx shortfall from .25m/s. No lateral force or applied moment.
Nominal BW from source CPU model, not per-world randomized mass.
Ramp in 25 frames, plateau to100, taper to exact zero at index150;
200 zero-assistance frames after release, 4s. No reset assistance.
Original actor sensors, normalizer, target span, delay, motor cap,
physics, reward and command untouched. Diagnostic-only optional force
in exact fixture path, standard train/exam omit argument. No force
in actor channels. Even engage can physically push robot; do not
label assisted crossing as unaided autonomous acquisition.

Measure actual requested/applied wrench; check scope and force caps,
record first-life foot-contact flags and release origin. Require
both feet independently verified 5 consecutive real top-contact
frames (may be during assistance), then 5 consecutive healthy
upright/aligned/support frames beyond seam+10cm AND >=10cm forward
advance from release position. Full-horizon survival also required
for post-release mission. Separate post-release reconfirmed bilateral,
first contact after release, early contact, progress, impulses, fall,
historical traversal. Continued locomotion, not static arrival.
All assigned per-world CSV plus compact raw evidence NPZ and selected
mechanical traces. No PPO. Comparison uses fixed matched reset keys,
not bitwise counterfactual guarantee. Flat controls help interpret
unload disruption. At most 2268 assigned first lives. No assisted
result qualifies as historical independent exam. If frozen actor
does not engage, next teach physical exploration with bounded support
or residual motion hints; do not assume merely pushing is sufficient.
If assistance enables useful movements, test gradual fade during PPO
and independent retention/transfer across specialties, cold school
eventually. Main/champion frozen.

Use magic button, parent movement root
ks150-live-skill-movement-v1-5766d06bff83, result results-nn-scaffold.zip.
Local validation: exact three helper/reducer/test Git blobs
59b55ef6c2c8c28a1964fddd4fdda6702b1ccfb1,
a7c3bdb41b417a53f30d2f57c8c67345937ce71b,
f657314adfd3e34bdcc5031c1c7d87342da4370f tested in an isolated harness.
Two pytest tests passed (0.08s), plus JAX CPU compiled all three
350 x128 force schedules, matched NumPy and exact release zeros.
No local full repository or MJX/GPU integration run; actual force
retention in simulator state and all physical outcomes remain to
be tested by registered campaign. Original no-force path omits the
new argument entirely. No training or qualification result claimed.

### Latest completed evidence: Support Transfer Lab V1 (5 December)

results-support-transfer.zip 22001123 bytes,31 entries, CRC clean,
source 323b84940ba4ecd9d7c9ccc8436c9698efd24b6f, current model SHA
21b5856b...f470. 7 height panels,112 trials,49966 recorded frames,
sum sealed case time16.765s (not complete Studio elapsed).
21/21 receipt hashes pass; concatenated panel CSVs exactly match
summary.csv. Independently checked recorded frame counts, torque
caps, assistance force/moment caps, exact zero wrench at zero aid,
and reconstructed final release verdicts from raw NPZ traces.
No actor or PPO. No Studio log; actual dashboard ETA unverified.

All112 terminated body_contact_or_fall, no release success.
Aid 1/.5/.25/0 (28 trials each): lead contact28/28/14/0;
lead loaded0/0/14/0; bilateral top28/22/2/0; release0 all.
70 trials reached release stage,28 died in shift_to_trailing,
4 lift_trailing,6 place_trailing,4 center_and_hold.
All zero-aid runs die at frame53 (1.06s) regardless of height,
before lifting the lead foot; they are essentially repeated
initial-balance tests, not independent tall-step challenges.
At 25% aid, 65mm lateral shift reaches release on all14 trials,
35mm shift fails earlier in all14. Mirrored right/left results
are essentially identical under deterministic symmetric setup.
Bilateral top at .25 only 2/4 at8mm. At .5 both top4/4 at
0/8/20/32,2/4 at48/64/80. Full aid all heights4/4 bilateral.
80mm lead-loaded2/4 at .25 aid, peak lead normal fraction .73708.
This is vertical compressive normal proxy, not measured resultant
contact force. Full aid can carry much weight; no loaded milestone
at higher aid does NOT imply worse actual motor capability.

No recorded actuator saturation >=95% in any of the 49966 frames,
all six joints zero saturation. Max absolute recorded torque
.882146Nm (90.0% rated), zero-aid subset max .55306Nm (56.4%).
Measured last reported force, not substep max. Thus these particular
slow scripted failures are not associated with sampled motor saturation.
Do not extrapolate to dynamic loaded climb or electrical capability.

Representative 80mm/right/65mm shift/full-aid frame540:
torso x .09137,z .46288, upright .9993, top loads1.547/1.182N,
vertical aid2.232N, BW4.96366N. Frame590 aid exactly zero,
top loads2.723/2.272N, upright .9986, torso z .4543.
Frame600 upright .9886, x .0526; frame610 upright .9047,x-.0390;
frame620 upright .3803,x-.2269,z .2406, fall. Both feet briefly
carry full weight, but standing equilibrium unstable without active
balance feedback. This is not successful unsupported climbing.
At 80mm quarter-aid/65mm shift right trial frame341 lead top3.523N
(~71% BW), trailing normal0, vertical assistance1.518N; trailing
foot fails to complete transfer and torso falls during release.

Flat zero-aid/right/35mm shift: root starts x-.12,z.40, at
frame25 x-.096,z.387; frame40 x+.004,z.367,upright.935;
frame53 x+.255,z.156,upright.362. Stance feet near x-.123 at
frame40. Fall begins during nominal settle phase, not climb.
IK residual near zero for desired torso pose is NOT actual balance:
script solves joint angles at planned upright pose, applies unloaded
gravity/passive compensation, no closed-loop torso pitch/roll/
angular velocity/COM stabilization through stance leg. Harness
contains the only explicit root attitude/position feedback.
Likely cause is unstable open-loop standing; not proven unique cause.
Full support release fails in opposite direction (backwards) for
representative tall trial. Existing trained PPO walking remains
evidence that unsupported dynamic balance is possible on this model.

Next: build and qualify a closed-loop balance controller BEFORE
another climb sweep. First free-root flat standing and small lateral
weight shifts; use actual root attitude/rates/COM/support/contact
feedback to alter bounded stance motor targets. Check sign and
authority of pitch/roll corrections, loaded force/torque compensation
rather than unloaded-only, actual foot contacts and joint motion.
Use zero-aid hold, perturbation recovery and single-leg load gates;
do not progress to tall climb until flat control demonstrably works.
Consider learned balance policy as baseline/teacher or residual if
script cannot match dynamic stabilization; don't assume static
standing is required for climbing. Keep external aid recorded and
zero on qualification. Then reintroduce low/medium/tall real steps
and only then PPO acquisition scaffolding. No model/actuator changes
justified by these trials. Main/champion frozen; no new launch code
in results review.

### Completed launch contract: Support Transfer Lab V1 (5 December)

Mechanics/acquisition diagnostic, zero PPO, no main/champion or canonical
model changes. Use exact current generated model and original free root,
add real static box step at x=0 in CPU fixture (not prism qualification).
Same motor cap .980665Nm, six position target spans, delayed delivery,
springs, mass, joint ranges. No teleport after initial reset. Privileged
scripted IK on a separate scratch data object at the desired torso pose,
with actual passive shin flex. Stance commands drive planned weight shift,
not only external harness motion. Unloaded
gravity/passive torque compensation; not learned controller, not teaching
actor privileged height, not claim sim2real. Original rod contact model
still simplified. No actor weights loaded or edited.

Seven panels 0/8/20/32/48/64/80mm, 16 trials per height: two lead feet,
two planned lateral shifts (.035/.065m), four torso assistance caps
1/.5/.25/0. Full duration 640 control frames per attempted trial
(early termination on fall). External force cap 1.5*aid*bodyweight,
orientation moment cap .12*aid*bodyweight (Nm); actual applied wrench
logged, cap fraction NOT percentage bodyweight carried. Zero arm has
no external wrench ever. Release arm ramps aid to zero during first
half of final stage then requires 25 consecutive final healthy
zero-aid frames, true upper-surface contact on both feet, >=.8 BW
normal load, elevated upright torso and low translational speed.
This is a standing release, not continuous autonomous walking.
Stages settle, shift, lift, reach, place, transfer, lift/reach/place
trailing, center/hold, release. Compare flat control; if even flat
fails, don't infer mechanical climbing impossibility from script.
Individual top normal loads, lead contact and lead-loaded gate,
bilateral upper support, release, joint commands/actual/torques,
strut lengths, IK error, assistance force/moment all recorded.
Contact normal vertical proxy excludes tangential components.
Script failure is NOT proof of mechanical infeasibility; refine
trajectory/weight shift or control only on evidence. If successful,
use as acquisition scaffold and then independently verify transfer
to unaided normal sensor policy, not permanent assistance.

Parent root ks150-physical-lab-v1-0325bea6b71d authenticated
fixture receipt; no prior policy needed. Results-support-transfer
ZIP includes summary and complete per-trial traces, case hashes.
ETA via seven height panels, direct console estimates and Studio.
No GPU or PPO. Full CPU simulation execution pending locally.
Control-frame time discontinuity is marked physics_reset and fails the
trial. Trace includes requested and delivered targets, actual wrench,
max assistance and contiguous torque saturation. Zero aid receipt
validated against actual max wrench. Release evaluated only in release
stage, not earlier standing on the upper surface. Independent panel
validation rechecks motor targets, torque caps, assistance and final
release gates from saved trace arrays. Parent fixture receipt hash
pinned to actual uploaded Physical Lab archive.

Local validation: exact Git blob 3432bbd8f83b620cb124594967224a9d5faf987d
and test blob 7b7a2df037d0f91484ee6025d5e735a9fe2062f4 copied into
isolated NumPy harness with stubbed progress imports; 3 pytest tests
passed (0.07s). Covered mirrored trajectories, lift/reach/release
knots, cap math, release timing, zero aid and registered trial budget.
No MuJoCo installation in assistant container, so actual CPU physical
trials, IK/contact controller, full runner and Studio integration not
executed locally. No feasibility claim beyond previous supported test.

### Latest completed evidence: Physical Capability Lab V1 (5 December)

results-physical-lab.zip 8195219 bytes,133 entries, CRC clean.
Source 0325bea6b71d05416a682c3d32cfb234eb891598; all19 case
receipts match progress,112/112 file SHA256 checks pass. All18
panel manifests match registered six Movement actor digests,
first-life only, no optimizer updates. Actor binaries not bundled.
Recorded case wall sum487.06s (8m07s), fixture .4s, first two
panels71.3/72.3s, subsequent20.7–22.4s. No Studio log, no
independent actual ETA display verification.

Supported torso CPU MuJoCo3.17 fixture, model21b5856b...f470,
identical .980665Nm caps. Static geometry policy target envelope
14/30 targets within2mm, full physical ROM30/30; all 3 targets
at80mm and .10/.14/.18m forward reachable in policy envelope.
At80mm x=.18 static sole error .062mm, required hip pitch -.01756Nm,
knee -.59471Nm, equilibrium target -.46256/-.21317rad. At .22/.24m
policy geometric errors34.35/54.15mm; full ROM .22/.24 both <1mm
but equilibrium pitch command outside policy span. Full ROM is
kinematic only. In actual supported swing,15/18 targets held within5mm
final10 frames; only 8/20/32mm at180mm forward missed. At80mm
100/140/180mm forward final sole heights80.254/79.788/79.610mm,
mean last10 frame errors1.361/1.405/1.304mm; peak heights
97.525/97.462/97.405mm. Zero hip pitch or knee >=95% recorded
torque frames in all18 supported tests. This establishes available
unloaded movement under existing caps, not unsupported dynamic
80mm climb, actual collision clearance or loaded weight transfer.
No basis to declare spring prevents unloaded swing.

Frozen dynamic panels each720 trials, flat/.16/.25 uphill,
valid healthy first-life frames252000/250502/248791.
Any motor>=95% cap frames195013/192969/197388 (77.39/77.03/79.34%);
all six simultaneous4/22/43. Per motor saturation percentages,
right roll,pitch,knee,left roll,pitch,knee:
flat5.28,17.76,46.49,6.90,12.41,49.81;
.16 5.30,13.40,50.11,6.77,11.28,53.74;
.25 6.06,16.62,51.01,7.35,13.87,53.08.
Frame-weighted mean absolute delivered-to-actual joint angle
error degrees flat3.14,5.26,13.04,3.36,4.58,12.82;
.16 3.22,4.70,13.48,3.33,4.25,13.19;
.25 3.36,5.20,13.69,3.46,4.72,13.32.
Longest contiguous observed knee saturation max27 frames (.54s),
flat max21 (.42s). Last reported control-frame force only, not
substep peak or electrical power. Ordinary gait is already
torque-limited frequently, but causality of failure not established.
Flat survival720/720; .16 709/720; .25 695/720.
Uphill leading/bilateral/traversal .16 251/201/115,
.25 278/170/115. 36 attempts per height per speed.
32mm .16 lead/traversal0/0 vs .25 21/5; 36mm .25 lead4,
40mm .25 lead1, no traversals >=36mm. No lead >=44mm.
Median best root forward progress (initial x=.78, lip1.0):
flat1.557m; at28mm .16/.25 .880/1.473m;
32mm .006/.649m;36 .009/.037;48 .001/.038;
64 .001/.014;80 .001/.010. At80 maximum root advance
.002/.048m, no near-lip sole clearance. At48/64/80 across both
speeds near-lip foot-frame counts39/18/31, zero clear above upper
surface. Most policies do not physically approach taller lip,
rather than attempting a committed high swing and failing under load.
83 selected representative traces; illustrative not unbiased sample.
At80 representative median start .78m, median max root .782/.794m,
median end .692/.631m for .16/.25. Don't infer intent from retreat.
Raw sensor validity/ToF data available, not yet reconstructed ray
intersection or proof of recognition.

Next: controlled physical support-transfer lab, progressively unload
external torso support and place foot using real contact with a step,
test standing-load transfer/raising trailing foot with rated forces.
Preserve current model and target limits; scripted motion successful
under support is not autonomous competence. Also isolate frozen
perception response to obstacle geometry and mean vs sampled actor
under classroom reset (still open). Goal is a feasible motor sequence
with useful acquisition lessons, not another height distribution
or arbitrary lift-command sweep. If transfer feasible, explore graded
physical scaffolding with full release and no privileged actor
channels; protect independent general locomotion. If loaded transfer
fails, diagnose per-joint load, springs, posture, torque/speed and
support before proposing model changes. Historical 80mm recipe
still unverified. No new launch or training treatment in review.

### Completed launch contract: Physical Capability Lab V1

No PPO, no physics/reward changes in free-moving evaluator, no champion
promotion. Current model SHA 21b5856b...f470. Physical joint limits
roll +/-25deg, pitch +/-50deg, knee -55/+95deg. Actor target span only
.38/.48/.58 rad (21.8/27.5/33.2deg); delivered prior-frame request
is torque-limited at .980665Nm, not guaranteed actual position.
H40 diagonal geometry with 191mm horizontal/vertical half-link
components, fixed neutral torso .40m, zero roll/flex: approximate
planar max forward sole reach .189m within position envelope, less
than the .22m spawn distance before lip. 80mm high x=.18m is
geometrically reachable in that simplified pose. Not proof of dynamic
feasibility or actual servo reach; need to advance/load transfer.
Current model hip roll spring 2Nm/rad retained; knee 150N/m
preloaded rocker equivalent. Compare historical 80mm model before
drawing mechanical conclusions.

Registered root parent ks150-live-skill-movement-v1-5766d06bff83.
Six final frozen actor hashes pinned from uploaded Movement ZIP.
One CPU fixture: actual generated XML with freejoint removed (externally
supported torso only); unchanged spring/actuator ranges and force caps.
Compare static 2D foot reach at 8/20/32/48/64/80mm and .10/.14/.18/.22/.24m
under policy position envelope and full physical ROM. Cross-check
MuJoCo forward kinematics and calculate no-contact required pitch/knee
torque, equilibrium target, strut length. Actual bounded servo swing
test on fixed torso, flat floor, virtual foothold (not physical lip);
18 targets, lift/reach/hold, track actual foot sole and loads. Fixed
torso support makes it deliberately easier; no dynamic climb proof.
Full physical ROM sweep is geometry ONLY; never widen policy span
or motor force in dynamic fixture or evaluator.

18 frozen panels: each of six Movement students, flat .25m/s,
uphill .16/.25m/s, 128 worlds,120 assigned (20 heights*6), 350 frames,
seed9870. Same real prism examiner; no scoring changes except extra
trace diagnostic, explicitly not qualification. At most 2160 assigned
first lives, no actor/normalizer updates. Export per-world torque
saturation by actuator, duration, tracking error, per-joint range,
lip-relative foot bottom, sensor validity. Keep deterministic raw
selected trajectories (first contact/no contact at six heights;
flat baseline), no terminal reset data. Raw pre-decision ToF and
command vs post-integration force/position are labelled. No claim of
true obstacle detection, substep peak or electrical power. Same-world
flat and stairs are diagnostic, not exact numerical counterfactuals.
No sampled action or live classroom reset comparison yet.

Results results-physical-lab.zip. 19 cases, diagnostic ETA based on
case wall times, directly printed in console. Manifest target_step=1
is legacy Studio placeholder not training. New companion knows cases.
Local checks: 2 pytest cases passed in 0.07s on extracted candidate
planar reach and trace-reduction helpers (not a full clone). Verified
neutral position, ~189mm forward envelope, 80mm-high 180mm-forward
placement within 2mm grid error, >50mm error at 240mm forward;
synthetic first-life masking, individual saturation, cap rejection and
near-lip clearance counts. Six artifact hashes read directly from
Movement ZIP. Full MuJoCo CPU fixture, MJX scan, integrated runner and
WSL/browser execution pending (MuJoCo/Optax/Flax unavailable locally).
Partial ZIP includes bounded trace NPZ if size allows. Main/champion frozen.

### Latest completed evidence: Movement Discovery V1 (30 November)

Archive results-live-skill-movement.zip 5969970 bytes,109 entries,
CRC clean, source 5766d06bff8353bbd7ed169cb594a93ae2ed863f.
110 available file-map SHA256 checks plus 8 pulse ZIP checks pass
(overlapping checks, not unique files); 38 ancestor references absent.
Reconstructed all 93328 movement_windows.csv records from raw observer
JSONL cells; exact match including epoch and denominator. All six at
151519232,240 updates each,188743680 new frames, zero recorded rollback
or NaN skips. Paired configs differ only run_dir and skill_uphill_profile.
Final PPO 41865–42730/s, elapsed 783–850s/student. Stage1–5 credit zero.
No Studio timing log or checkpoint binaries bundled.

Pulse parent/W/L/O mission counts per seed (2048 each):
9501 1593/1583/1582/1533;9502 1551/1653/1522/1680.
Pooled family counts parent/W/L/O: command729/734/726/737 of768,
control510/510/512/510 of512,resilience439/492/491/506 of512,
slope550/545/463/502 of768,step407/443/400/447 of1024,
transition509/512/512/511 of512. Overall3144/3236/3104/3213
of4096. Survival3772/3942/3989/4031. L worse than W both seeds,
O inconsistent overall, highest resilience; no convincing broad benefit.
Signed traversals parent/W/L/O of200 per direction per seed:
9501 uphill26/24/35/31,down82/64/75/66;
9502 uphill32/39/19/30,down74/77/32/109.
Pooled up58/63/54/61,down156/141/107/175.
At +32mm0/2/3/1 of20; none >=36mm. Strict destination4/1/1/1
of800 combined signed trials; known slip bias.

Wide practice >=48mm W/L/O attempts3896/3757/3811,
controlled approach402/508/323,first contact10/11/15,
sustained support8/10/14,bilateral0/1/0,traversal0/0/0.
Total11464 attempts,36 first contacts,one bilateral,zero traversals.
At 32mm W/L/O attempts1217/1243/1230,contact254/280/333,
traversal107/122/130,survival1134/1171/1140. Within L at32mm
12/36/60mm requested lift: traversal39/407,42/418,41/418.
Late reference >=145227776 traversal W/L/O:
20mm226/241,171/215,215/232;28mm182/243,144/239,162/210;
29mm150/216,129/231,161/233;30mm141/256,94/241,135/236;
31mm106/267,71/243,85/221;32mm36/242,53/246,50/255.
No reliable taller obstacle breakthrough or broad transfer.

Approach frame diagnostics W/L/O practice denominators
1061039/1016140/1063804. Clearance >=32mm counts8370/8116/7699,
>=48mm968/1167/895,>=64mm193/249/155,>=80mm54/73/42.
Within L lift commands12/36/60mm denominators335236/332914/347990;
>=48mm268/412/487,>=64mm40/109/100,>=80mm8/27/38.
Rare high clearance responds modestly to command, not successful
footholds. Proxy max terrain-relative foot-body distance minus18mm,
not actual foot sole clearance across lip or sustained swing.
>=95% torque W/L/O practice919975/883170/928885
(86.71/86.91/87.32%). References1432132/1346719/1268765
of1656164/1571369/1455225 (86.47/85.70/87.19%).
8mm practice 86.32/85.77/86.98%,80mm88.99/90.73/90.25%.
Source servo_effort_metrics: max over six actuators of abs measured
MuJoCo actuator force / hard rated motor force limit. Not six motors
simultaneously saturated; not electrical power, temperature, proof
of infeasibility or causal attribution. Joint pressure>.05 zero in
all recorded approach frames; mean soft proxy over six joint angles,
not evidence no individual joint hits limit. ToF all rays valid
practice54.06/58.56/50.92%; not proof of terrain detection.
O removed direct payments on all1063804 observed practice approach
frames, zero on its1455225 reference frames. W/L zero removals.
No actual ordinary-world reward telemetry in this CSV; preflight
asserts scope. O not outcomes-only.

Conclusion: pause repeated mature reward/distribution sweeps.
User reports historical 80mm climbs at expense of ordinary gait,
not reproduced under current KS150 profile. Treat mechanics and
movement acquisition as competing explanations. Next recommended
bounded diagnostic: authenticate historical successful recipe/model
if available; inspect current actual joint ROM, knee strut force
and geometry, servo target vs delivered position, per-joint load
and saturation duration, foot sole/lip-relative path and support,
at 8/20/32/48/64/80mm using frozen policies and physical controlled
reachability tests (no actuator cap relaxation in qualification).
Distinguish swing reach, support/load transfer, perception and
control; compare frozen classroom vs examiner and sampled vs mean
actions if feasible. An isolated scripted/kinematic foothold test
would establish reachability only, not dynamic feasibility.
Do not equate max torque telemetry with hard physical ceiling.
If viable motion demonstrable, build graded acquisition lessons
and consolidate to ordinary inputs; if mechanically limited, isolate
model/actuator cause before changing physics. Keep walking retention,
speed variation, independent historical exams and cold-school
qualification as ultimate goal. No new launch or training code
changed in results review. Main/champion untouched.

### Completed launch contract: Movement Discovery V1

Audit confirmed foundation schedule changes lesson allocation, NOT
the eight baseline reward weights. At 150M direct clearance .16 and
smoothness .12 remain, as do gait-style proxies in posture/contact/
locomotion. Do not claim outcomes-only training. User's long-term
0–20M gait, 20–40M transition, >=60M outcomes-only goal still open.

W/L/O matched A/120M parent pairs (9501/9502), 4096 worlds, 240
updates/student, target151519232, total188743680 new steps, exam9869.
W repeats wide discovery. L independently samples existing lift
command 12/36/60mm, uniformly, only practice; never derives command
from actual terrain height. O retains 12mm command and removes
only direct weighted clearance/smoothness payments in practice,
without redistribution. O is a local ablation, not outcomes-only.
Both reference and ordinary rewards unchanged, no reduced fall
penalty, no new privileged actor input, no physics change.
Both test mechanisms separately, not their interaction. Same
8/20/32/48/64/80mm practice, .10/.16/.25 m/s, 350-frame horizon;
sentinel 20/28/29/30/31/32mm at .16, 12mm command, same conditional
birth shares, dense recovery, no adaptive allocation. L can form
54 height/speed/lift cells; analyze actual exposure, not assume
equal frame budgets. Independent exams use ordinary commands; L
must transfer without requested extra lift to claim autonomy.

Raw live JSONL includes movement_approach_frame/{gate}/{bin}
bin=cohort_id*9+speed_index*3+lift_index (cohort_id 0..5 ref,
6..11 practice, speeds .10/.16/.25, lift .012/.036/.060).
Root x .65..1m, nondiverged frames only. Threshold counts for
swing-clearance proxy >=32/48/64/80mm, peak torque ratio>=.95,
joint pressure>.05, all ToF rays valid, removed style payment>0.
Not full foot trajectories, not direct obstacle detection or
per-episode maximum. Terminal cells {reference,practice}_uphill_
movement/{gate}/{bin} use height_index*9+speed_index*3+lift_index.
Physical gates and survival separated. Existing cliff CSV reports
height/speed; movement_windows.csv decodes lift strata and separates
frame vs completed-episode denominators, with totals validation. Preflight all three
profiles, check physical births, 360 input contract, reward scope
and genuine 12-update PPO. No GPU run yet. Local 2 isolated CPU/NumPy/JAX tests passed (1.45s),
using extracted candidate helpers; test file matched Git blob
6fe64b613e44bcba3e3bddeb05f92fdb731bb0b1. Full integration, new CSV
export, actual contacts and PPO not executed locally; missing MuJoCo,
Optax, Flax. 60mm lift command is a deliberate stretch outside the
usual command distribution; shared policy/normalizer effects remain.

Use same parent roots, main and champion frozen. Results:
results-live-skill-movement.zip. Frozen classroom/exam mean vs
sampled test and full movement/ToF geometry diagnostic still open.
No claim 80mm physical success until observed on current model.

### Latest completed evidence: Discovery School V1 (29 November)

results-live-skill-discovery.zip 3425199 bytes, 80 entries, CRC clean.
Source 5f7d149e98b3f6531161795a7ab22f2da67b43d8. All 78 file-map
checks and 6 pulse ZIP checks passed (84 checks, overlapping files).
Checkpoint/actor binaries absent; not independently hashable here.
Four students, all 151519232, 125829120 additional steps total, zero
recorded rollback and NaN gradient skips. Paired configs differ only
run_dir and skill_uphill_profile. Final PPO 39528–41603/s, elapsed
795.6–893.2s/student. No Studio log in ZIP. Zero stage1–5 payments.

Independent pulse parent/U/W (9868, 2048 each):
9501 1614/1672/1576; 9502 1525/1571/1558.
Pooled 3139/3243/3134 of4096. Family counts:
command730/747/741 of768; control510/512/512 of512;
resilience436/445/493 of512; slope529/550/446 of768;
steps427/478/430 of1024; transition507/511/512 of512.
Survival3795/3921/3980 of4096. W loses overall both pairs,
resilience improves and survival rises, but slope/step mission
competence declines vs U. Do not equate survival with compliance.

Signed traversals parent/U/W of200 per direction per seed:
9501 up27/49/10 down64/78/59;
9502 up29/30/33 down80/88/47.
Pooled up56/79/43, down144/166/106.
+32mm 0/1/5 of20; none >=36mm. W slightly improves upper edge
relative to U, but loses broad stair competence. Strict destination
parent/U/W 0/1/3 of800 combined signed trials. Historical examiner
slip bias remains; no claim of stronger practical mission based on
strict destination count.

Wide practice all windows by height: n, controlled approach, first
contact, first sustained support, bilateral, traversal, mission,survival:
8 1235,1232,1235,1234,1110,1025,1024,1234;
20 1225,1221,1221,1215,1054,953,953,1199;
32 1256,659,283,257,166,104,98,1140;
48 1210,245,7,4,1,0,0,965;
64 1240,196,9,7,0,0,0,395;
80 1274,144,11,9,0,0,0,59.
3724 >=48mm attempts, 27 first contacts, one bilateral, zero traversals.
Speed .10/.16/.25 counts at32: attempts426/430/400, approach30/236/393,
contact1/55/227, traversals0/28/76, survived423/410/307.
At48 approaches0/2/243 and contact0/0/7;
64 approaches0/3/193 and contacts0/0/9;
80 approaches0/1/143 and contacts1/0/10. Faster command more likely
to engage; no tall traversals. Do not infer intention from avoidance.
W actual practice frames .03135/.03182 of each student's global
budget vs U .04024/.04037 despite matched conditional birth shares.
W tall practice frames at48/64/80: 374409/212090/95976 of62914560
total W frames; only ~1.085% across tall steps, .153% at80.
Falls end episodes quickly; birth quotas are not equal experience
quotas. Frame/complete-birth ratios affected by partial lives.

Late reference windows >=145227776: traversal pass/attempt U vs W,
20 237/264 vs209/237;28 159/235 vs188/252;
29 134/230 vs161/241;30 107/243 vs131/258;
31 77/231 vs88/231;32 40/225 vs40/231.
32 per seed U/W 9501 40/106 vs30/103,9502 0/119 vs10/128.
All reference U/W 2525/7311 vs2788/7459.
Recovery reference U/W1547/2013 vs1521/2038, practice787/1020
vs744/1002. Narrow fixed recovery proxy does not track broad resilience.

Interpretation: widening exposure is not enough to discover new motor
skills. No evidence of 80mm feasibility under CURRENT KS150 config;
operator's earlier 80mm success is credible but may be another mechanical
or reward recipe. Need establish why first-contact bottleneck persists.
Source audit: live_skill_uphill.uphill_task sets T.step_height=.012
for EVERY fixed uphill lesson, even 80mm. This is an existing actor
command (environment._base_obs), not actual terrain height. rewards.py
_physical_qualities clips raw_swing at target; environment normalizes
phase lift proxies by same target. May saturate incentive for large
clearance and bias existing gait. Not a hard physical limit or proven
cause. Actual age-dependent shaping strength must be audited before
changing rewards. User intended outcomes-only after60M; verify current
recipe rather than assume. Do not put privileged exact lip height into
actor observation; if varying existing step-height command, use a
realizable external command and evaluate transfer with ordinary inputs.

Recommended next: movement-discovery diagnostic before another
training sweep. Compare frozen classroom vs examiner and mean vs
sampled action, examine actual pre-lip foot trajectories, clearance,
ToF coverage, joint ROM/torque saturation and support transfer,
separate avoidance/fall. If needed compare old successful 80mm
mechanical/lesson recipe after authenticating source. Test targeted
movement exploration with foothold acquisition, achievable graded
intermediate tasks and bounded practice frame budget, not larger
sparse success bonuses or blindly increasing difficult births. Keep
ordinary maintenance, independent walking outcomes, distinct forward
travel/commanded arrival and unchanged historical exam panel.
No new code/manifest in results review. Main/champion frozen.

### Completed launch contract: Discovery School V1 — separate frontier from discovery

Operator recalls earlier EMU climbing 80mm (unreliably, at expense
of ordinary walking). Treat as credible historical observation, not
verified under current KS150 profile. Current fixed practice has
five of six heights in 28–32mm, ordinary Academy cap 55mm and
ordinary stair cap 40mm. A reliable frontier is not physical ceiling.
Do not turn a 4mm bottleneck into the objective of the entire school.

Architecture: preserve ordinary locomotion, recovery, command, slopes,
transitions and control; fixed sentinel reference is measurement, not
a limit on exploration; practice samples below/at/far beyond reliable
frontier. Retain old independent exams. Future teacher should measure
a joint height/speed/approach capability surface, allocate limited
discovery, consolidate successes, maintain all competencies, and
evaluate continuous movement vs explicit commanded arrival separately.
No assumption every tall lip can be climbed safely or reliably.

Mechanism test U/W from two authenticated A/120M parents, 4096 worlds,
240 updates each, target151519232, total125829120, exam seed9868.
Both uniform, same .25/.25 conditional fixed uphill births, dense
uniform recovery .50/.25. Reference stays 20/28/29/30/31/32mm at
.16m/s for both. U practice identical to reference. W practice
8/20/32/48/64/80mm uniformly, independent birth speed .10/.16/.25.
Same 350-frame fixed lesson, .22m approach, existing physical
milestones and reward, full fall penalty. No adaptive uphill or
recovery in either arm; do not use height-indexed teacher on
nonmatching practice and reference arrays. Preserve .055 ordinary
terrain/Academy configured caps and .04 ordinary school cap; W exact
practice fixture overrides the general earned envelope up to .080
(as in existing exact real-prism 80mm examiner), NEVER governor
promotion or changed model. Reference/ordinary cohorts unchanged
by this override. Report actual height and speed separately in raw
live observer and cliff_windows.csv; Studio pairs reference/practice
height labels. GPU preflight checks actual 80mm physical births,
all 18 height-speed cells, no credit, normal recovery and rollout
integrity. No physical success required for random-actor preflight.

Primary endpoints independent signed capability by height, pulse
mission balance and survival; inspect 32–80mm discovery vs loss of
flat gait/specialties. Exposure distribution is a combined treatment,
not isolated speed-vs-height ablation. If W helps, reintroduce
teacher only with actual joint evidence, then qualify cold starts.
Do not promote single graduate. Frozen classroom-vs-exam mean/
sampled diagnostic remains open; this study is a deliberate change
of priority from microcliff tuning based on operator's bigger goal.
Results results-live-skill-discovery.zip. No new reward or robot
physics, no main/champion change. Full GPU verification pending.

Local validation: extracted candidate height/speed/assignment helpers
(not a full repository checkout) passed 2 CPU pytest/JAX tests. In
4096 all-eligible births, 2068 ordinary / 1030 reference / 998 practice,
all 18 practice cells populated (36–74 births each), reference and
ordinary height/command inputs unchanged. Full observer, launcher,
PPO/MJX physical fixture and GPU tests not executed locally; MuJoCo,
Optax and Flax unavailable. Actual task speed and geometry assertions
in preflight must pass. New manifest, separate arm-specific practice
contract and CSV stratification checks. Prior ETA controllers get new
companion to label differing practice/reference heights; not verified
in Windows. Old 8770 interface may still display narrow labels.

### Latest completed evidence: Transfer Lab V1 (29 November)

Archive results-cold-transfer.zip, 1463922 bytes, 109 entries, CRC clean,
source a8abea4ffdd0bafb2d9f9eec8f5acc2d6e71e4c6. All 21 case receipts
match progress record; 84/84 receipt file hashes match. All 18 exam
manifest actor digests match registered six frozen graduates, no optimizer
updates in exams, first life only. Reconstructed all 720 curve rows
from 7200 raw world records at two horizons; exact match.
Recorded case wall sum 1135.54s (18m56s), not full campaign wall time:
first exam 131.34s, other 17 53.21–57.61s, three audits 21.87–22.27s.
No Studio log, no verification of browser/ETA display.

For steps 4–32mm inclusive, 960 assigned trials per speed, pooled six
students. Columns: lead, both feet, near +10cm, controlled +60cm,
5-frame destination without slip, strict destination, survival.
0.10 at350: 775,452,351,0,4,0,959; at1200:
789,785,680,321,347,85,957.
0.16 at350: 854,696,557,393,423,7,959; at1200:
862,803,653,464,439,8,956.
0.25 at350: 945,611,376,379,329,2,942; at1200:
947,614,377,399,329,2,941.
All 2400 trials per speed incl taller heights, at1200:
near 680/653/398, controlled 321/464/413, relaxed destination
347/439/338, strict 85/8/2, survival 1989/1965/1780.
Same-trajectory horizon measurements not independent attempts.
Near and far have different physical predicates, not nested gates.

Controlled traversal within 1200 frames, per height (120 attempts
per speed; speeds .10/.16/.25):
4mm 49/67/53; 8 52/67/61; 12 59/75/51; 16 49/67/69;
20 50/66/56; 24 45/55/46; 28 17/59/35; 32 0/8/28;
36 0/0/14; >=40 none. Speed matters: slow allows more time but
doesn't engage the 32mm lip even at 1200; .25 gets 107/120 lead
contacts and 52/120 bilateral at32, .16 gets 23 and22, .10 zero.
Survival at32 119/117/110 of120. At .16, near gate at32 is only
3/120 at350 and14/120 at1200 vs ~54–58% late live classroom.
Therefore stricter far gate and insufficient time alone cannot
explain transfer; same nominal speed/near gate still weak.
Live training PPO samples actions, frozen matrix uses clipped actor
mean (confirmed source). Academy and examiner birth/task/command/
normalizer/sensor and termination paths may also differ. Need
isolate stochastic vs mean action and training vs exam reset/task
distribution on frozen policies, not assume which causes gap.
No explicit stopping command or speed threshold in strict destination
predicate; it requires 5 consecutive aligned/supported/upright/
clean/low-slip frames within +/-7cm X and +/-12cm Y. Relaxing only
slip yields 347 vs85,439 vs8,338 vs2 at 1200; pronounced speed bias.
Not evidence robot should stop to complete forward velocity command.
Retain old official exams unchanged for historical comparability;
separately report continuous movement and explicit stop mission
when stop is actually commanded.

U/H controlled at1200 pooled all heights by speed:
155/166,220/244,191/222 of1200; H modest lead at all speeds.
At32 .16 U/H 1/7 of60, .25 13/15 of60.
At .16 <=32mm far by seed U/H: 82/75,81/84,57/85 of160.
Not universal paired win. Only six frozen training replicates.

Repro audit all 3 completed 262144 steps, seed9601, 4096 worlds,
2 updates each. U vs U-repeat configs differ only run_dir;
U vs H also skill_adaptive_uphill. All initial params/optimizer/
observations/RNG hashes equal; U/H lesson packet differs as expected.
Final params, optimizer, normalizer hashes all differ even U vs
U-repeat. Audit final reward_mean .122813/.122808/.122832,
fall_rate .982434 each, vx_mean .436505/.436499/.436501,
zero recorded rollback/NaN skips. Tiny aggregate differences,
bitwise inequality not evidence of large early divergence nor
proof of specific GPU kernel cause. Repeated matched seeds are
statistical replicates, not exact counterfactual trajectories.
Short audit doesn't isolate magnitude at 40M; no evidence of
broken initialization. Source confirms uniform and adaptive
practice use same categorical RNG stream before intervention.

Next recommendation: bridge the frozen training/exam distributions
before another large training run. Test actual frozen classroom
reset and command protocol vs examiner, with mean vs sampled actions
in separately marked diagnostics, and retain no-reward fixed reference.
Then develop a diversified speed/approach/distance lesson and
distinct continuous-traversal vs commanded stop missions; promote
no school based on current result. Keep no privileged actor inputs,
main/champion frozen. Consider speed variation in all terrain
specialties, not simply increasing one fixed speed. No new code or
manifest changes in this review.

### Completed launch contract: Transfer Lab V1 (no graduate training)

Magic button launches scripts.cold_transfer against the exact completed
cold study root ks150-live-skill-cold-v1-6052964d9169. Authenticate all
six 160M actor exports against local training and endpoint receipts.
Pin each actor artifact digest to the uploaded Cold V1 archive, not merely
local receipts. Do not modify these actors or checkpoints. For each frozen graduate
run 3 speeds (.10/.16/.25 m/s), 512 worlds, 20 heights x 20 attempts,
seed 9867, 1200 frames with 350-frame snapshot from SAME trajectory.
Long first-life limit 1201. This is diagnostic, NOT an official exam;
new batch size/replicate indexing differs from prior signed matrix.
18 cases, 7200 assigned uphill first lives. Same real prism geometry.
Near nursery-like +10cm gate (5 frames, .25m lane, .55rad heading,
support and at least one top contact), ordinary +60cm controlled
traversal, strict destination, and strict destination without slip
predicate (5 consecutive frames). Official exam predicates unchanged.
Compare near and far as nested-intent but not logically nested gates
because requirements differ. No new reward. The strict examiner does
NOT explicitly command a stop; it requires 5 consecutive supported,
aligned low-slip frames inside ±7cm X, ±12cm Y around +60cm.
The classroom terminates much earlier, with wider lane/heading.

Repro audit: U, identical U repeat, H, seed9601, same cold recipe,
4096 worlds, 2 updates each (786432 total audit steps only).
Hash initial network/optimizer/observations/RNG and lesson packet,
final learned arrays and normalizer (not timestamped checkpoint bytes).
Source correction: uniform/adaptive already share categorical draw
with exact uniform probabilities; not a known RNG sampling bug.
Adaptive flag changes compiled paths and packet representation.
Two-update equality does NOT prove 40M repeatability; divergence
localizes early differences but not necessarily their cause.
No graduate PPO updates, no promotion. New module writes case status
and timing; monitor/console ETA uses measured case durations; old UI
may mislabel budget/progress; use 8772 or console. Archive
results-cold-transfer.zip contains raw world rows, two-age curves,
audit fingerprints and receipts; actor/checkpoint binaries stay local.
GPU run pending, no invented results.

Validation: exact local copies of cold_transfer_contract.py and
test_cold_transfer_contract.py (git blob cb0b262eccb77e03e6a1f7649b428e6efd0b9648
and a3c2a90e7b27535547a4ac74712b7ddebb0b5c80 before minor progress label
change) passed all four isolated unittest cases. Six actor SHA256 values
read directly from the uploaded Cold V1 ZIP. GPU evaluator changes,
bounded audit, full runner and browser path not executed locally.
Diagnostics are 18 frozen evaluation cases and 3 short audit jobs,
not a full school training campaign. Diagnostic runner prints its own
ETA after every sealed case, independently of compatibility monitor.
Partial export includes case JSON/CSV; binaries excluded.

### Latest completed evidence: Cold School V1 (29 November)

Archive results-live-skill-cold.zip, 14547296 bytes, 237 entries,
CRC clean, source 6052964d9169c6cc06eee335f5a0aca5bf31a61f.
279 available endpoint/training/matrix/pulse receipt hash checks
matched (overlap possible); all 18 milestone checkpoint digest
references match the final training receipts. No binaries bundled,
so checkpoint bytes not independently hashed here. Six students,
all zero-age observer lineage, no recorded ancestor or resume in
run_meta, one segment each, no torn tails, zero recorded rollbacks
and nan_grad_skips_total. Paired configs differ only run_dir and
skill_adaptive_uphill. 1221 updates/student, 960233472 total steps.
Final wall rates 39525–41451/s, PPO 41180–43179/s.
Training elapsed per student 3861–4049s; aggregate ~6.6h training,
not full campaign wall time. No Studio log in archive, so actual
ETA accuracy and browser monitor access remain unverified.

Independent pulse mission counts U/H (6144 per age):
40M 1855/1138, 80M 4121/4339, 120M 4549/4729, 160M 4727/4799.
Per seed 9601/9602/9603, U/H (2048 each):
40M 713/417,428/249,714/472;
80M 1364/1487,1366/1435,1391/1417;
120M 1516/1572,1554/1535,1479/1622;
160M 1520/1566,1659/1595,1548/1638.
Final H-U +72/6144 (+1.17pp); H wins two of three seeds.
Final pooled family U/H counts: command 1098/1106 of1152,
control 758/767 of768, resilience 663/696 of768,
slope 774/801 of1152, step 666/662 of1536,
transition 768/767 of768.
At 80M slope 542/658, step 367/454; 120M slope 716/818,
step 593/640. At 40M H behind in all three seeds; no uphill
reference/practice frames yet, no teacher milestone rewards until
after 80M. At 80M H already leads before first actual diagnosis.
Do NOT attribute earlier divergence or all later gains causally to
the adaptive tutor. Nominally same seed and configs except teacher
flag does not prove identical numerical trajectory. Audit initial
state hashes, PRNG, inactive teacher parameter paths and short
repeatability before claiming matched developmental causal benefit.
Do not infer specific cause from these archives.

Independent signed stair traversal U/H of600 per direction:
40M up22/29 down57/55; 80M up43/77 down76/125;
120M up70/95 down147/171; 160M up93/105 down194/176.
Final uphill per seed U/H 27/40,41/31,25/34; downhill
60/56,89/75,45/45. At +32mm U/H 2/3 of30; +36mm 0/2;
none >=40mm. All seven >=32mm successful traversals survived,
none completed destination.
Final strict destination completions U/H uphill 2/3, downhill
1/0 (each arm 1200 signed missions total, 3/1200 each).
Do not conflate traversal and stable destination arrival.
Raw final uphill U/H counts: both feet 147/164, goal line
after both 147/160, goal X window after both 108/124,
goal_window_after_both 84/99, aligned 82/99,
safe except slip 82/99, all gates seen 67/88,
five-frame traversal 93/105, strict completion 2/3.
Downhill U/H both feet 288/301, goal line 288/300,
goal_window_after_both 168/160, all gates seen 148/137,
traversal194/176, strict completion1/0. Need audit exact
destination semantics (window, speed/stop, stability duration,
lane, slip, horizon). No claim these counts alone isolate cause.
Separate mission followthrough/transfer from physical ability.

Live uphill references U/H 25991/26137 episodes, mission
12788/15157, frame totals 8952020/8937999 (~1.86% global).
Late windows start >=150000000; traversal counts/attempts
20/28/29/30/31/32mm:
U 406/515,405/537,352/525,345/500,323/507,254/471;
H 437/515,433/543,347/478,343/480,359/544,286/496.
32mm U/H controlled approach 453/471 vs478/496,
contact407/471 vs445/496, bilateral321/471 vs365/496,
survival444/471 vs468/496. 32mm traversal per seed U/H
69/147 vs84/157,87/167 vs101/175,98/157 vs101/164;
H wins the first two late reference comparisons and narrowly loses the
third (61.6% vs 62.4%), modest pooled gap
53.9 vs57.7%. Actual teacher first start at 82.84/83.89/82.84M,
33 starts, 76 fades, 5 stalled pauses, 3 cooldown completes.
17000 positive stage payments (stage1/2/3/4/5 =
0/2614/6768/2470/5148), total reward 53515.
Zero U payments. H teacher moved from engagement to later
traversal/bilateral, not permanently stuck at approach.

Recommendation: H remains a candidate, not a promoted school.
Prioritize reproducibility audit and frozen-policy diagnostic
of classroom-to-independent transfer before more billion-step
experiments. Short matched inactive-tutor CPU/GPU repeatability
checks and matched speed/horizon/destination gate ablations on
the existing six frozen final policies (local binaries) can
avoid retraining. Examine follow-through and command adherence,
distinguish overly strict destination definition from actual
robot failure. If training gap confirmed, teach continuing
the requested mission beyond a crossed lip, use diverse
unassisted references, preserve general skills and exact held-out
exams. Do not introduce a new treatment or change launch in
this review. Main/champion frozen.

### Completed launch contract: Cold School V1 — qualification of the school itself

Three fresh paired random initialization seeds 9601,9602,9603,
U (uniform uphill) vs H (adaptive uphill), both with identical dense
uniform recovery .50/.25 and uphill .25/.25 on the established engagement
profile (20/28/29/30/31/32mm). Park adaptive recovery and fall relief.
No inherited actor/critic/optimizer, normalizer, teacher or curriculum.
Same original 20M foundation, gradual specialist blend, Academy intro
60M, start 80M, ramp to 100M. Reference eligibility remains conditional
on mature specialist/Academy births; no forced stair lessons in foundation.
U/H differ only adaptive uphill. Teacher diagnoses from live fixed
reference evidence; no independent exam feedback. Existing ordinary
recovery, terrain curriculum, health and rollback unchanged.

4096 x 32, 1221 updates per student, final 160038912, total 960233472
world steps. Three frozen intermediate policies at 40108032, 80084992,
120061952; final 160038912. Single uninterrupted training target per
student; intermediate checkpoint only, no GPU exam during training.
After final freeze run matched pulse and signed staircase exams at
each age, seed 9867. This provides learning curves and transfer/
retention, without stage restarts or examiner-driven teaching.
No ancestor policy read. parent_root is legacy manifest compatibility
only (old controller requires directory and both placeholders).
Resume only same-source own checkpoints; milestones outside normal
checkpoint discovery. Resume before milestone overwrites abandoned
snapshot at the new crossing. Resume past missing milestone fails. Milestone is saved before the
normal latest/rotating checkpoint at that boundary; its SHA256 is
sealed in the final training receipt.
All 24 endpoint pairs of exam panels will be sealed with hashes; comparison.csv
has step column, no parent score. Keep checkpoint binaries local.

Results: results-live-skill-cold.zip. No automatic promotion. At ~40k
world steps/s training alone ~6.7h, plus compilation and 48 exam
panels; substantial variation possible. This is a larger overnight
study; compare all three pairs and learning curves, no cherry picking.
All six full GPU students and 24 frozen examinations have now completed; see the latest evidence above.

ETA: operator reported seeing no ETA in original dashboard. Old 8770
server has cached HTML/API, cannot be hot-reloaded through old button.
Runner now prints actual readiness for the separate 8772 browser
monitor and forecasts in the original live console on real progress
changes, even if monitor fails. No extra terminal. Monitor recognizes
cold launch has no parent exams and includes all four exam ages.
Cause of prior missing display not established from archive.
Main/champion untouched.

Validation: locally copied exact cold_school_contract.py and
test_cold_school_contract.py; Git blob hashes matched
a3b9fdf9c520a5c0bf48c8d2c030696e522ee057 and
1a73b8cb2a1a2bb14f5277ad36f3ad25f7212e07. Both unittest tests passed.
An extracted copy of the new progress() function passed a synthetic
cold-start/8-panel transition test. The cold plan registration and ETA
unit tests are committed; full integration and live GPU not executed.
No repository clone or CUDA available in the assistant environment.
Original Studio cannot hot-reload its old phase model; on 8770 the
live console is the ETA fallback and the legacy phase label may be
wrong (parent examinations). Use 8772 for the corrected graphs.
The readiness probe verifies tokened status for the current source,
not just an HTTP response. ETA-v1 controllers also get the new
companion; only eta-v2-cold controllers skip it. No cause of the prior
missing UI established. No guarantee of Windows port access.

### Latest completed evidence: Simplicity School (29 November)

Archive results-live-skill-simplicity.zip (4670880 bytes, 112 entries,
CRC clean), source af29fc8ffc67982bdbb96c78c6506526f8ae9ff0.
114 available file-map hash checks, plus 8 pulse receipt checks and
2 parent-config registration checks passed (overlapping checks, not
124 unique files). 38 ancestral file references not bundled.
All six students completed 151519232, 240 updates/student, 188743680
new world steps. GPU acceptance receipt present. Zero recorded rollback
or NaN gradient skips; one segment/epoch 0 per student, no torn tails.
Paired configs differ only run_dir, skill_adaptive_uphill,
skill_novice_fall_relief. Final PPO rate 41986–43210 world steps/s,
training process elapsed 765–830s/student; all healthy compared with
Retention's two slow students. No evidence about actual UI/ETA accuracy
or companion availability in this ZIP; ask operator rather than assume.

Matched independent pulse mission counts parent/U/H/B (2048 each):
9501 1607/1618/1641/1587; 9502 1548/1635/1645/1659.
Pooled per family parent/U/H/B:
command 733/744/747/740 of768; control 511/512/512/511 of512;
resilience 438/464/491/451 of512; slope 553/556/540/575 of768;
step 409/468/487/458 of1024; transition 511/509/509/511 of512.
Overall 3155/3253/3286/3246 of4096. H beats U overall in both seeds,
resilience 244 vs 218 and 247 vs 246, but modest overall effect.
B vs H mixed overall, slopes better pooled, resilience and steps worse.
Independent signed stair traversals parent/U/H/B of200 per direction:
9501 up 27/18/36/24, down 73/59/75/57;
9502 up 34/20/38/43, down 87/71/105/94.
H vs U pooled uphill 74 vs 38, downhill 180 vs 130, both seeds
improve both directions. H exceeds parent pooled, but U regresses
on signed stairs despite improved pulse missions. Only two training
replicates; H is a promising candidate recipe, not a promotion.
At +32mm parent/U/H/B=0/0/1/4 of20, +36mm=0/1/1/0 of20.
All seven child successes at >=32mm were 9501, survived, in-lane
and upright traversal, NONE completed destination; none >=40mm.
Do not equate five-frame traversal with full destination mission.

Live reference uphill total 22004 across all arms. Late windows
start >=145227776, traversal count/attempts by height 20/28/29/30/31/32:
U 234/262,177/232,155/231,132/240,95/244,39/241;
H 237/267,168/228,187/247,141/239,129/265,59/243;
B 213/249,163/238,122/217,107/236,71/237,41/245.
32mm controlled approach U/H/B 75.9/70.0/51.0%, first contact
32.4/49.4/35.1%, traversal 16.2/24.3/16.7%, survival 95.9/96.7/98.0%.
Per-seed 32mm traversal U/H/B: 9501 35/121,47/121,40/107;
9502 4/120,12/122,1/138. Adaptive H improves both vs U on late 32mm.
Seed sensitivity remains pronounced.
Recovery reference attempts U/H/B=2023/2017/2032, passes
1533/1539/1542; practice 995/984/992, passes 766/777/752.
Reference recovery nearly tied despite independent resilience disparity.

H assisted births 5252, payments 3907, reward sum 12966;
B assisted births 5407, payments 3909, reward sum 12921.
H teacher started 124256256/125304832, fades 15/6; B started
124256256 both, fades 14/3, B9502 two stalled pauses.
U zero assisted births/payments. Practice falls U/H/B=429/460/474.
B 285 relieved falls (92/193), original equivalent cost 55819.50,
actual 27654.99, relief 28164.51. U/H zero relief; all recorded
practice falls zero divergence. Freedom did not reliably improve
engagement, and may harm broader competence; do not claim that
failure tolerance is universally bad. Only explicit penalty tested,
not foregone continuation value.

Next recommended direction: keep H as candidate, park novice relief
and adaptive recovery, no new layers yet. Test repeatability and
transfer on additional independent training seeds and/or a matched
cold-start qualification, with same physical contract and a simple
uniform comparison. Mature parent forks are mechanism tests, not
evidence of a good school from scratch. Diagnose remaining gap
between live 10cm traversal and independent destination (60cm)
before escalating heights/bonuses. Avoid tuning to one fixed exam
seed or selecting best student. No automatic promotion. No new
code or manifest changes in this review.

Operator wants one magic button, not extra terminals. Legacy controller
on 8770 cannot hot-reload its API/HTML. The new runner starts a
read-only ETA companion automatically at http://localhost:8772/.
Original controller remains authoritative for Stop/Resume/final ZIP.
Companion closes at runner exit. New ETA-aware controllers skip it.
See docs/STUDIO.md. Never update an active pinned worktree or restart
a GPU run to refresh the UI. New ETA separates current vs future
student throughput and includes compile/exam/packaging time.
Current GPU/browser integration requires operator evidence.



Validation of this update: copied exact studio_bridge.py and
test_studio_bridge.py (blob hashes f93133dfff7978c7c883837bcb9f8ba5a54962cc
and 32290773c1173a98540997de6a33f8ca19f676d9) to local isolated harness.
Both unit tests passed. A real temporary Git repository and detached
worktree also verified discovery of the original repo/state, start of a
dummy child, and child termination on context exit. This does not
exercise the actual HTTP server or WSL browser. New study plan, updated
future-rate estimator, archive export and GPU preflight not executed
end-to-end locally. The operator should click the original magic button,
then use the automatic 8772 monitor if the controller is legacy. The
existing 8770 controller and completed Retention archive remain intact.

### Earlier completed evidence: Retention School

Archive results-live-skill-retention.zip (4696051 bytes, 116 entries,
CRC clean), source b8656ad3219a66da3f51cc15728890a24869bd0f.
118/118 available receipt hashes match; 38 referenced ancestor files
not bundled. All six students completed 151519232, zero recorded
rollback/nonfinite gradient skips, no torn observer tails.
Final PPO throughput B9501/F9501 22901/18991, other four
41192–42969 steps/s. Cause unknown, don't infer GPU problem.

Matched independent pulse counts parent/F/B/T (2048 per seed):
9501 1608/1598/1652/1523; 9502 1539/1626/1623/1669.
Pooled family counts parent/F/B/T:
command 736/736/732/745 of768; control 510/512/512/512 of512;
resilience 428/481/468/472 of512; slope 550/509/577/507 of768;
step 415/474/474/446 of1024; transition 508/512/512/510 of512.
Overall 3147/3224/3275/3192 of4096. All three improved resilience
vs matched parents; dense B and T did not outperform F on resilience.
B best overall, mainly slopes; T inconsistent by seed.
Reference recovery completed F/B/T=601/1957/1973, passes 451/1507/1544;
practice 600/999/1038, passes 462/757/840.
B/T ~980 reference attempts/student, actual ~0.47% of global frames;
F ~300, ~0.14%. Most cases 3–4 closed evidence blocks.
T9501 6 acquisition, 5 uniform, 19 waiting decisions; T9502
5 acquisition, 4 uniform, 21 waiting. **No repair decisions**.
T9501 four mastered reference cases, T9502 zero; B9502 three,
B9501 zero. Not a demonstrated retention treatment; recovery reference
is narrow signed longitudinal kick, not all resilience tasks.

Late reference windows starting >=145227776, traversal successes
over attempts, heights 20/28/29/30/31/32mm:
F 204/222,218/256,167/234,132/227,83/214,48/224;
B 193/210,172/240,134/225,109/202,107/250,57/219;
T 220/235,185/266,142/263,113/246,93/231,60/239.
Independent signed uphill totals per seed parent/F/B/T:
9501 32/34/33/32; 9502 29/44/33/36 (200 each).
Downhill 9501 69/67/78/55; 9502 69/106/70/93.
At +32mm F/B/T 3/2/1 of20; no traversals at >=36mm.
Live progress does not establish independent transfer.
No promotion: two seeds only, exam seed changed across studies.
Next test remove complexity before adding a shared budget controller.
If simpler U/H wins, favour simpler school; later qualify cold
starts with multiple seeds, matched independent exams and retention
across all competencies. Don't confuse references with independent exams.

## Current repository and owner direction

Repository: [mdt733/emu](https://github.com/mdt733/emu).
Active research branch: `research/ks150-live-skill-school-v1`,
[draft PR #106](https://github.com/mdt733/emu/pull/106), based on PR #105.
The current registered implementation is Simplicity School V1; use the
branch HEAD and launch.json as the source of truth. Historical source IDs
below are pinned evidence, not launch instructions. Keep work on this branch. No merge, champion replacement,
Pages publication or hardware qualification without explicit owner approval.
[Previous handover (23 Nov)](https://github.com/mdt733/emu/blob/372bb57bc59ab7ca4bcfb0f99d4460ff23d3c646/handover.md)
preserves older history. See issue #62 and docs/RESEARCH_FINDINGS.md for
historical context; do not assume their older roadmap supersedes this one.

The owner wants a single unified robot that learns individual skills,
retains them, and transfers them. Prioritize educational quality and
efficient GPU use over elaborate CI rituals. CI is a watchdog, not the
scientific objective. The owner explicitly wants **4096 simultaneous
environments** (previous 2048 gave diminishing throughput returns),
live feedback from those same training worlds, and independent exams
only at meaningful checkpoints. When a campaign is ready, provide one
unattended, source-pinned launch and a complete results archive; avoid
routine approval stops and babysitting. Do not claim a GPU run happened
unless the operator actually ran it or its evidence is available.

## Immutable physical and deployment constraints

- One six-actuator H40 robot, one PPO actor/critic/optimizer, 360 inputs
  (four-frame sensor history, IMU, optical flow, 4x4 ToF, proprioception
  and movement command), 256/256 hidden sizes, six motor position outputs.
  No teacher labels, privileged world XY, extra networks or exam geometry
  in the actor. All ordinary, reference and practice worlds train PPO.
- Research uses `EMU_PHYSICAL_PROFILE=h40-spring-only`, calibrated
  KS150 passive knee rocker, model SHA256
  `21b5856b7a248e5d5b988e2735255d57ec79bae1a7cab0bcb72f481bfc36f470`.
  Real rolling 2x2 carpet, eight MJX triangular prism colliders.
  Do not conflate research physics with protected original `h40`.
- Main champion stays unchanged: original 120M seed735 actor,
  source `301d18b7b1cd1b165e6578fc53f9f8cda94fb680`, actor SHA256
  `d4e35f814baef5e46afa6e96e942c86ab100ef25a4ae1913c76bbdb22615e673`.
  Browser Infinite Meadow is a demo, not the independent physical exam.
  Simulation evidence is not hardware validation.
- 4096 worlds x 32 rollout frames = 131072 experiences/update.
  16 minibatches preserve 8192 samples/minibatch vs 2048 x 32 / 8.
  Four PPO epochs unchanged. Policy updates per fixed step budget halve;
  actual sustained throughput and learning efficiency still need measuring.

## What the completed A/B/C study taught us

Completed source: `7b6c3f9e10b9b6ad2f7302dad00d9d25bbd5d574`,
PR #105 `research/h40-developmental-cross-stairs-v1`.
Operator's WSL study root:
`~/emu-data/studies/ks150-abc-unattended-v2`.
Final evidence: `results-140m.zip` (previously supplied in chat; not
assumed accessible in a new chat or committed to Git). Full checkpoint
binaries and actor exports live on the operator's machine, not in this ZIP.
Ask the operator for the archive if exact raw measurements are needed.
Do not invent a file path in a new session or assert files remain available.

A = original school; B = shared stairs; C = B + registered broad
mission refresher. Training seeds 9501 and 9502, discovery exam seeds
6901/6902, final holdout 7901/7902 (held out of this campaign's teaching
decisions, not necessarily unseen project-wide). All six students completed
140,050,432 steps each; 840,302,592 total, 30/30 stages at 90/100/110/120/140M.
Both C students received real refreshers at 110M. The prior chat verified
included stage hashes and actual intervention telemetry.

Final compact mission pass percentages (pooled two training seeds and two
final exam seeds, descriptive, not independent replicate counts):

| Mission | A | B | C |
|---|---:|---:|---:|
| Command | 95.77 | 98.57 | 94.99 |
| Resilience | 84.67 | 78.61 | 71.97 |
| Slope | 69.21 | 83.72 | 60.42 |
| Steps | 44.09 | 54.35 | 32.86 |
| Transition | 99.71 | 98.63 | 99.80 |
| Control | 100 | 98.44 | 100 |

B was already substantially ahead at 90M before meaningful shared-stair
exposure; do NOT attribute its final advantage causally to treatment.
A improved stair scores more consistently. C's recovery dropped during
extra practice (9501 -13.1pp, 9502 -39.8pp at 110→120M), while slope
improved. Broad specialty practice did not reliably preserve the actual
missing recovery task. Need matched from-parent comparisons. Only two
independent training seeds per arm.

The persistent uphill bottleneck: zero controlled held-out traversals
in 1560 attempts at 32mm and above, all earned 55mm downhill, uphill
frontiers only 3–3.5mm. At 28mm, ~96% leading-foot placement, ~53%
independent bilateral contact, ~14% five-frame traversal (120 trials per
height across six students); at 32mm leading contact itself fell sharply.
Contact is not measured weight transfer. All 96 deep 60s standing trials
survived and passed balance; none passed bounded standing. Distinguish
survival, physical movement and precision; assess observability before
teaching absolute XY station keeping.

Historical 13-arm lab PR #104 used full-state 120M seed736 forks and
130/140/160M exams. Exact per-arm results were not recovered; prior root
`~/emu-data/studies/ks150-stair-school-go-v2/results.zip`. Do not claim
specific hypothesis effects without the raw archive.

## Implemented in PR #106 (read before changing)

Detailed evolving specification:
[research/KS150_LIVE_SKILL_SCHOOL_V1.md](research/KS150_LIVE_SKILL_SCHOOL_V1.md).
Its phases 1–4 describe the earlier slices; the current handover supersedes
older statements saying teacher memory resets or uphill is static-only.

| Component | Module / integration |
|---|---|
| Passive counts | emu/live_skill_observer.py; environment.py + capability_field.py + training.py |
| Fixed recovery | emu/live_skill_reference.py |
| Mastery and regression | emu/live_skill_ledger.py |
| Recovery practice | emu/live_skill_teacher.py |
| Physical stair gates | emu/live_skill_stairs.py |
| Exact uphill births and credit | emu/live_skill_uphill.py |
| Offline uphill diagnosis | emu/live_skill_uphill_review.py |
| NEW adaptive uphill teacher | emu/live_skill_uphill_teacher.py |
| Recipe / CLI / packet | emu/training_config.py, emu/run.py, emu/cli.py, emu/contracts.py |
| Resume + rollback | emu/training.py, emu/checkpoint_io.py |
| Tests / bounded GPU checks | tests/test_live_skill_observer.py, scripts/live_skill_smoke.py, scripts/smoke_gpu_carpet.py |

Observer: approximately 1M-step sparse JSONL windows under
`RUN/live_skills/segment-*.jsonl`; actual counts, signed difficulty and
frame exposure; uses existing real contacts and capability event machines.
New process/rollback log segments separate raw evidence. Incomplete
episodes never fabricated. Command windows are not complete missions;
relative recovery bins and terminal slope grade are observational, not
fixed physical tasks. No extra simulation or actor. Prior isolated host
observer test ~0.55ms/update synthetic 4096-world rollout; not actual GPU
overhead.

Recovery: six signed longitudinal offsets [-.40,-.25,-.10,+.10,+.25,+.40]
m/s, fixed .16m/s forward command, flat real prisms, sensor scale 1,
step command .012m, no extra random pushes/velocity carryover. 150 control
frames/3s or failure, 25 consecutive good tracking frames + survival
required for mission. Opt-in flags:
`--live-skill-observer --skill-reference-recovery-share .15
--skill-practice-recovery-share .15 --skill-adaptive-recovery`.
Shares are conditional on eligible mature RESILIENCE births, not all
worlds; total <=.30, practice <=.15. Fixed reference uniform; separate
practice uniform unless adaptive flag. Two supported mastery blocks,
repeated regression, min 40 attempts, descriptive Wilson screening;
half maintenance, gradual <=5pp weight change per review. No extra
recovery reward. Teacher state includes closed/pending evidence, clock,
weights, saved with learner. External research forks start fresh teacher;
same-run resume/rollback restores saved teaching state. Log history is
not replayed as learning memory.

Uphill: six exact positive heights 4/8/12/20/28/32mm, actual single real
seam, birth 22cm before edge, .16m/s request, sensor scale 1, no carryover,
350 frames/7s or failure. Reference and practice each max .15 of
eligible mature Academy births. Independent physical first contact,
first sustained foothold, each foot five consecutive top-contact frames,
five-frame traversal beyond lip, traversal+survival. No torso-crossing
requirement for first-foot contact. Reference/practice distinct from
legacy Academy/steady promotion evidence. Static practice reward stages
`none|first_support|bilateral|traversal`; bonus 4 once per life on new
milestone, practice only, never failure frame. CLI flags
`--skill-uphill-reference-share .15 --skill-uphill-practice-share .15
--skill-uphill-stage none`.

**Adaptive uphill implementation (isolated CPU validation passed; GPU pending):**
`--skill-adaptive-uphill` selects per-height practice stage and bonus
from unchanged reference evidence. Six cases, separate practice draw,
teacher packet appends six weights + six stage IDs + six bonuses.
Stage/bonus latched at episode birth; never change mid-life. Repeated
supported gaps of >=15pp with preceding gate >=30%, target <=80% choose
first support/bilateral/traversal. Half uniform maintenance; <=5pp
allocation movement per review. Reference gate lower Wilson bound >=.70
on two blocks fades reward 4→3→2→1→0; fresh disjoint pairs required for
each fade. Two teacher states are saved/restored in the same learner
checkpoint. This is an initial hypothesis; not proof of mastery.
No contact deficit or post-traversal survival bonus is automatically
selected. Three disjoint block pairs without a 5pp improvement pause
credit; one fresh pair clears cooldown, another fresh pair can restart.
Teacher schema v2. Uniform/adaptive use the same initial RNG stream.
Post-fade retention and actual physical learning still need validation.

## 27 November update — EMU Studio + PPO neutral reset fix

The operator attempted pinned pilot-v2 (df4d624f). All six actual
cross-source checkpoint verification calls passed, and the real
4096-world combined GPU geometry preflight passed recovery birth
isolation (285 reference / 298 practice), exact signed uphill births
(594 / 641), 8 convex prisms, recycler clearance and two physics frames.
PPO construction failed before any research students trained, because
make_trainer calls env.reset({}) and the new practice vector defaults
were all zeros. Commit d922dd1a fixes params_array: omitted entire
enabled teacher vectors are uniform / zero credit; explicit partial
or invalid vectors remain rejected. Exact production host packet
regression test added. Corrected combined PPO preflight has not run.

User requested a Micro-Moth-like web UI and Git-driven launch standard.
Implemented root launch.json (schema emu.launch.v1), scripts/studio.py
(stdlib local control centre), scripts/studio.html (responsive dashboard,
live console, learner charts, evidence windows, teachers, CPU viewer,
results ZIP). See docs/STUDIO.md for contract and security boundaries.
Get update & run explicitly fetches trusted research branch, reads
manifest and starts exact commit in detached worktree. Each SHA gets
a separate study root; resume last run reuses its original source.
No shell commands from manifest or browser. Source and old study
directories untouched. Loopback port 8770; existing CPU viewer 8771.
Tests added for local launch/resume/HTTP guard and fixed packet; exact
HTML script parses, no browser rendering or end-to-end Studio tests
executed in assistant container. The user can run the local stdlib
Studio tests before starting. Actual GPU run still pending. Do not
start another GPU campaign manually while Studio runs its own.

The current manifest registers pilot-v3 with same six-student budget,
same parent hashes, new source-derived directory:
~/emu-data/studies/ks150-live-skill-pilot-v3-<SHA12>/.
Use Studio instead of the old v2 commands below. The previous section
is retained as historical runner rationale. Next: fix only real
preflight blockers, collect results and review learning; preserve main.

## Exact point to continue

The unattended pilot runner is implemented in
`scripts/live_skill_pilot.py`. The 26 Nov launch review supersedes
the earlier launch commit 794f90aa. It removes duplicate trainer
fixed exams for the explicitly registered observer pilot (cadence 0),
combines both active mature lesson families in one 4096-world GPU
preflight of 12 PPO updates, and adds per-case live evidence coverage
to final receipts. A torn unterminated raw JSONL tail is retained,
identified and excluded from counts; invalid complete lines are still
errors. Never pool overlapping restart or rollback segments blindly.
Ordinary legacy training defaults remain unchanged.

The two original A/120M stage receipts and config SHA256s were
rechecked directly against the uploaded A/B/C archive; the full
checkpoint and actor bytes are operator-local and are authenticated
on launch. The matched 120061952 age is aligned at 131072 steps.
U/R/H, 40 PPO updates each, 5242880 extra steps/student, total
31457280, final 125304832, seed 9861 matched independent parent/final
pulse and signed staircase exam. No routine external exams or
manual teacher approvals. A local test of source-copied runner
control-flow functions with mocked children passed six fork checks,
interruption/resume, one sealed combined preflight, correct treatment
order, immutable study registration, separate epochs and torn-tail
handling. Repository tests are added in tests/test_live_skill_pilot.py.
This is not a full executable trainer or real GPU test; MuJoCo,
Optax and Flax are unavailable in the local analysis container.

**Scientific budget warning:** From A's sparse 110–120M training
metrics, each 2048-world rollout completed on average about 3.65–4.18
RESILIENCE episodes and 18.88–19.53 Academy episodes. Applying the
new conditional 15% uniform reference share to historical counts
over 5.24M world-steps suggests only ~7–8 recovery and ~38–39 uphill
attempts per case, before altered short episode durations and new
process births. These are rough exposure estimates, not predictions.
40 trials per evidence block and two supported blocks remain intact.
This is a small feasibility pilot; it may deliver too few actual
adaptive decisions to measure teaching efficacy. Do not lower
mastery thresholds, reinterpret no treatment as no benefit, or
silently extend one arm. Consider a larger matched or more focused
follow-up only after actual frame exposure/attempt evidence.

Run from a clean pinned research worktree with the existing WSL venv
and Spring-only profile. Use a fresh v2 root because the source and
recipe changed since the previous proposed command:

```bash
python -m scripts.live_skill_pilot \
  --root "$HOME/emu-data/studies/ks150-live-skill-pilot-v2" \
  --parent-root "$HOME/emu-data/studies/ks150-abc-unattended-v2"
```

Upload `~/emu-data/studies/ks150-live-skill-pilot-v2/results-live-skill-pilot.zip`
when complete; preserve local checkpoints. The actual source pin is the
current reviewed branch head or a later explicitly reviewed commit,
not the earlier 794f90aa. If preflight fails, capture the console log;
do not bypass physics checks. No real PR #106 GPU acceptance or pilot
completion is known. Next action: run the bounded preflight and pilot
on the operator's GPU, then review actual exposure, teacher actions,
transfer and retention before adding more teaching features.

## Validation and launch status

Historical isolated host tests reported passing: observer counts, recovery
selection/velocity/settling, checkpoint teacher replay, first-lip gates,
fixed uphill assignment and static once-only credit. These were synthetic
NumPy/JAX tests, not end-to-end MJX. Prior chat reported 323 reference and
320 practice births for a 4096-world synthetic uphill assignment. New adaptive uphill validation (hash-matched exact modules):
four fades 4→3→2→1→0, restoration and rollback snapshot, stall/cooldown,
no-contact guard, 291 fixed and 339 practice cohort assignments preserved;
28mm practice 55→203, one-time credit, exact initial uniform/adaptive
4096-element assignment match. No real GPU run of PR #106 is known. Only the registered small U/R/H pilot is prepared for unattended launch; no champion promotion.
The operator's machine previously supported 4096 worlds; no sustained
throughput measurement on this new code is available. The latest full CI
status is not asserted.

Use the existing WSL repository venv (often `~/emu/.venv/bin/python`),
a clean pinned worktree, and `EMU_PHYSICAL_PROFILE=h40-spring-only`.
Do not run the old A/B/C commands on this new branch. The previous
successful A/B/C archive and all checkpoints must remain preserved.
If a run is started on a frozen source, don't change its source mid-run
or silently overwrite study registration. Provide one launch block
only after the actual runner and relevant preflight are reviewed.

## Suggested opening message for a new chat

"Continue my EMU Live Skill School project. Read the root handover.md
on mdt733/emu branch research/ks150-live-skill-school-v1 (PR #106),
then research/KS150_LIVE_SKILL_SCHOOL_V1.md and current source. Resume
at the exact next-work section; don't restart the design or change main.
The matched pilot runner is implemented; physical GPU acceptance is pending.
Continue from actual run evidence or any observed blocker. Focus on efficient
4096-world live education and one unattended matched experiment."

Update this file at meaningful completion points so a fresh chat can
resume without relying on remembered messages. Keep precise measured
evidence and test limitations explicit. The goal is the best teaching
method, not merely more steps, more exams or more commits.

## Studio progress and live diagnostic export (27 November)

Operator's v3 log confirmed all fork checks, combined birth/geometry
checks and the first real 4096 x 32 PPO update (131072 steps; 86.84s
including compile). No later acceptance update or research student
training is established by that log. Do not infer completion or failure
from silence. Studio now separates total student training from current
phase (fork checks, GPU acceptance, parent exams, training, student exams,
packaging). Old acceptance logs only establish a lower bound; new smoke
prints each completed update, new trainer prints each observed rollout.
Output age and process lock are shown without claiming GPU health.

Final ZIP remains the sealed runner output. Partial ZIP is always available
once a job exists, containing a bounded console log and available metrics,
lesson JSONL, manifests and exam evidence; omitted oversized files are
listed. No checkpoint or actor binaries. Partial snapshot is explicitly
marked incomplete and not a sealed result. A hash-matched copy of
studio_progress.py passed local tests covering the operator's old log,
retry boundaries, per-update progress, phase transitions, archive CRC,
partial JSONL and exclusion of checkpoints. Browser/HTTP integration
and actual corrected full GPU run remain unverified.

A read-only monitor can run alongside the original Studio on port 8772:
`python -m scripts.studio --repo "$HOME/emu" --monitor --port 8772`
from the updated Studio checkout using the existing EMU venv. It reads
the same state receipts and does not launch, stop or modify the pinned
job. Keep the old controlling terminal open while it is active. Once
idle, the new checkout can replace the old controller on port 8770.
Do not click Get update & run to merely refresh a running job: it selects
a new source/study. Resume last run preserves the original pin.

## Operator reported overnight acceptance stall (27 November)

The operator confirmed the v3 attempt remained at the first real PPO
update overnight and treats it as broken. The exact cause is not yet
established; no further trace was supplied. Review found that smoke
retained obsolete full MJX state, previous-policy state, raw observation
matrix and previous rollout arrays across the next update. Commits
9b44c80c and 2a718c5c release these references, reuse one host diagnostic
transfer in live smoke, log dispatch/synchronization/observer phases and
allocator counters, and arm faulthandler watchdogs (900s initialization
and first update, 300s subsequent updates and final checks; exit with
traceback rather than silent overnight wait). Acceptance criteria,
physics, teacher policies and 4096-world budget unchanged. Real GPU
validation still required; this is a plausible memory-pressure fix,
not a verified diagnosis. Stop the failed job in its existing Studio,
wait for the process to exit, then use Get update & run. The new Git
source automatically has a new isolated study directory. Original
failed evidence remains. Do not use Resume last run for this fix.
Older Studio can fetch and launch the new experiment; the Studio UI
itself is loaded from its bootstrap checkout and requires the newer
controller/monitor checkout for progress/partial ZIP features.


## Completed Live Skill School pilot — 27 November 2026

**Actual run succeeded.** Source dc6bd19923c3d03e873f816a6c51d466515517a1,
study ~/emu-data/studies/ks150-live-skill-pilot-v3-dc6bd19923c3.
Operator uploaded results-live-skill-pilot.zip (3.3 MB, 110 entries,
ZIP CRC clean; all 88 receipt-referenced file SHA256s matched).
Combined GPU acceptance receipt present. Six students all final
125304832, five complete live windows each, one epoch/segment each,
5242880 world steps each (31457280 total), no recorded rollback or
nonfinite gradient skip. Final sustained PPO rates 31779–32569/s,
sum of six trainer wall times 1189s excluding external exams/acceptance.
Configs within each matched parent differ only by run_dir and the two
adaptive flags. Full checkpoint and actor binaries not in archive.

**Neither adaptive treatment actually activated.** Both R teachers
made five uniform-maintenance reviews each; both H teachers closed
only one block per height, no events, all zero stage/bonus. All final
weights exactly uniform. Thus endpoint variation is not evidence of
adaptive teaching benefit/harm. Two independent parent seeds only.

Reference coverage: recovery 43–54 completed attempts per student
(4–14 per case), uphill 388–412 total (57–77 per case). Actual
recovery reference share ~0.13–0.17% frames, practice ~0.17–0.19%;
uphill reference ~2.66–2.97%, practice ~2.81–2.95%. Conditional
birth percentages are NOT global experience quotas. Two 40-attempt
blocks insufficient for both teachers. Avoid lowering evidence criteria.

Pooled matched pulse mission pass % (one independent exam seed 9861,
two parents, 4096 attempts each across all tasks):
| Mission | Parent | U | R | H |
|---|---:|---:|---:|---:|
| Command |95.18|96.48|96.22|95.44|
| Control |99.80|99.41|99.61|99.22|
| Resilience |85.55|79.69|86.33|83.20|
| Slope |72.79|73.83|65.36|70.96|
| Step |39.84|43.36|42.38|39.84|
| Transition |99.02|98.44|98.83|98.63|
| All |77.00|77.47|76.49|76.29|

Signed matrix traversal up parent/U/R/H = 71/67/60/67 of 400 each;
down 160/141/161/153 of 400 each. At >=32mm uphill zero of 260
per group (780 student trials). Academy frontier 3–3.5mm up,55mm down.
Live uphill pooled reference counts across six students:
height, attempts, approach, first_contact, first_support, bilateral,
traversal, mission, survival:
4,388,388,388,388,362,338,338,388
8,363,363,363,363,338,317,317,363
12,416,416,413,413,390,369,369,415
20,413,413,411,407,367,335,335,385
28,412,412,276,240,154,103,101,271
32,409,40,1,1,1,0,0,392
Reference traversal gate is near lip (10cm beyond); matrix is 60cm
beyond seam and vx .25 vs .16 live. Do not equate rates.

Raw independent matrix across six final students, 60 trials/height:
28mm median best forward progress 1.320m, 56/60 leading contact,
33/60 both feet,11/60 traversal,45/60 survived. 32mm median forward
progress .080m,2/60 leading contact,0 bilateral/traversal,57/60 survived.
Approach collapse/avoidance or inability to engage is a hypothesis,
not verified intent or mechanism. 28mm weight-transfer/bilateral
support deficit distinct from 32mm approach deficit. Inspect actual
sensor/command/reward trajectory, toe path, signed displacement and
yaw before prescribing new shaping. 32mm high survival is NOT mastery.

Next recommendation (not implemented or launched): matched focused
28mm practice intervention with enough reference births to actually
activate, plus short 28–32mm approach diagnosis (e.g. 28/29/30/31/32)
to localize cliff; keep held-out exam unchanged, separate recovery
repair study with explicit global exposure target rather than tiny
conditional birth share. Approximate recovery reference 2% world-frame
budget could yield ~700 150-frame trials per 5.24M steps, ~116/case
if uniform/full horizons; actual occupancy and block timing need
measurement. Retain all ordinary training, same budgets/parent,
minimum 40 attempts and two disjoint blocks. No champion promotion
or automatic conclusion about adaptive teachers. Evidence not yet
committed as raw archive; request operator ZIP again if needed.


## Cliff School — focused next experiment (28 November 2026)

Implemented on the existing PR #106 branch. New Studio manifest
`ks150-live-skill-cliff-v1` (commit 3c0caf41), launching
`scripts.live_skill_pilot --classroom cliff`. The completed pilot is
preserved at its exact old source/root; main and champion unchanged.
User can click **Get update & run** in the existing Studio. A new
source-derived root is created. Do not resume the old pilot into this
study. Final archive is `results-live-skill-cliff.zip`.

Design: same two authenticated original A120M full-state parents and
matching training seeds, U (uniform practice) vs H (adaptive uphill).
Four sequential students, order U/H for 9501, H/U for 9502, 4096 worlds,
100 PPO updates each = 13,107,200 additional steps/student; target
133,169,152; total 52,428,800. Exact combined GPU preflight uses the
new cliff profile and same .25/.25 conditional Academy birth shares.
Original ladder remains default for other recipes. Fixed reference
heights (20,28,29,30,31,32) mm; all reference/practice births have same
task/physical distribution before adaptive decisions. 20mm maintenance,
five heights around observed cliff. Recovery reference/practice unchanged
at .15/.15 conditional RESILIENCE births, no adaptive recovery arm.
All worlds train PPO. Half Academy births remain ordinary. Actual
global frame share is measured, not guaranteed. Independent matched
pulse and signed matrix endpoints use fresh registered exam seed 9862,
same examiner geometry and scoring; no duplicate trainer exams.

Preserve minimum 40 completed attempts/block, two supported blocks,
bounded prerequisite bonus and fading. No new approach bonus or reward
for simply stopping near a lip. Teacher checkpoint schema v3 binds
profile to physical heights; never restore ladder evidence as cliff
evidence. This tests combined adaptive allocation+prerequisite credit,
not their separate causal contributions. If insufficient evidence
or zero intervention, explicitly report that rather than claiming no effect.

Passive cliff diagnostics: for each fixed reference case, actual
post-step root x<.85m (seam x=1m), record finite world-X velocity
forward >.05m/s, retreat <-.05m/s, slow |vx|<=.05m/s, yaw alignment
|heading|<=.35 rad and command within .02m/s of .16. Frame-denominator
statistics, not independent episodes; include retreat frames. Existing
approach/contact/bilateral/traversal/survival mission gates retained.
New compact cliff_windows.csv preserves separate raw windows, epoch,
height, cohort, frame exposure and physical gates; no blind pooling
across rollback. Studio source displays added diagnostics (existing
bootstrap can launch; UI upgrade itself requires new checkout).
Archive reinspection: 28mm vs 32mm median horizontal speed .222 vs
.084m/s, support .954 vs .984, speed MAE .066 vs .239. Not proof of
intentional avoidance. No full sensor/toe trajectory trace yet.

Validation: hash-matched exact uphill assignment module passed JAX CPU
4096 test with 2048 eligible worlds, 513 reference/539 practice IDs,
all reference IDs and practice membership unchanged when weights
shifted, 28mm practice 96→322. Exact teacher module tested with copied
Block and allocation constants: two weak blocks selected bilateral
at 28mm, no false support credit at 32mm with zero contact, all four
fades and exact checkpoint replay; wrong physical profile rejected.
New repository tests cover observer frame/episode separation and
runner plan. Those full tests, end-to-end trainer/runner and actual
cliff CUDA preflight have not been executed here. Container GitHub DNS
unavailable, no local MuJoCo/Optax/Flax. The mandatory operator-side
preflight remains authoritative. No training launched by this turn.

Next: collect cliff results, diagnose approach cliff before prescribing
approach shaping, evaluate actual dose and adaptive activation versus
matched uniform. Separate recovery exposure experiment still pending:
design a global experience target and bounded feedback allocation,
not merely increase conditional recovery birth probability. Do not
mix its treatment into this uphill comparison or claim global frame
control has already been implemented.


## Studio live viewer fallback fix (28 November)

The owner reported a black scene with joysticks/settings visible. Source
inspection found the live startup branch ignored the supplied initial policy
(`config.initial_policy && !config.live`); an empty live watcher therefore
never created the simulator. Browser startup now loads the supplied champion
before polling, labels it as fallback, and continues polling even if fallback
loading fails. Existing live checkpoint validation and training remain unchanged.
The viewer-only change does not alter launch.json, teacher or physics. A
running study remains pinned; do not restart training to apply a viewer fix.
The already-running old viewer can load showcase/champion.emupolicy manually.
A browser/WASM acceptance check on the operator's machine remains necessary.


## Completed Cliff School — 28 November 2026

Operator uploaded results-live-skill-cliff.zip (2,755,520 bytes, 81
entries, CRC clean, 62 receipt-referenced file SHA256s verified).
Source 71d61544f9e73683b93c252734b885adcff9823c, root
~/emu-data/studies/ks150-live-skill-cliff-v1-71d61544f9e7.
Four students completed 133169152, 100 updates/13107200 new steps each;
52428800 total. Combined GPU acceptance receipt present; no reported
rollback or nan_grad_skips_total. Each run has one observer segment,
epoch 0, no torn tails. Config pairs differ only in run_dir and
skill_adaptive_uphill. Last reported train_steps_per_sec ~16.7k for
U9501 versus ~41.5–41.8k for other three; no cause established.

Exposure: 6434 reference and 6342 practice uphill episodes; 255–284
reference completions per height/student. Actual reference frame share
4.15–4.42%, practice 4.04–4.40%; not global 25% allocations.
Recovery reference 128–138 per student for H9501/U9502/H9502
(see raw receipts for exact counts), still too sparse for two blocks
per case. No adaptive recovery treatment.

One actual teacher intervention: H9502 selected stage 2 bilateral
support at 28mm, 125304832 (40 updates into 100). Its practice birth
weight rose from 1/6 to .466667 by 132644864, bonus remained 4, no
fade/pause. In last three complete windows (start >=129499136),
28mm practice frame share within practice cohort was 38.9% vs U9502
16.9%. Actual payment counts not exported; do not claim bonus delivery
frequency from stage alone. H9501 never selected any stage; weights
uniform and bonus zero throughout, despite ample exposure. It is an
inactive teacher, not evidence that shaping caused its improvement.

Pooled live fixed references (all four evolving learners; not endpoint
or independent replicates):
height mm, n, approach %, first contact %, sustained first support %,
both feet %, traverse %, survive %, forward/reverse/slow before approach %:
20,1097,100,99.2,98.8,91.4,83.0,95.4,99.3/0.0/0.6
28,1069,99.9,79.7,73.1,56.6,43.8,79.1,68.9/9.2/22.0
29,1080,97.0,52.2,47.7,35.0,25.0,84.4,43.5/19.8/36.7
30,1070,80.9,29.2,25.8,18.9,13.8,93.8,35.2/26.7/38.1
31,1068,53.4,10.9,9.6,5.9,4.5,96.8,34.1/33.9/32.0
32,1050,24.2,3.2,2.7,1.6,1.0,97.8,36.3/38.2/25.4
Pre-approach command maintained 100% rounded for all heights.
These are pooled frame ratios, not independent observations or
evidence of intention. Heading aligned 99.7/74.0/52.8/57.1/61.6/67.5%.
At 32mm H9501 alone traversed 10/263 overall, 9/67 in late windows;
all other students zero. This was without intervention. All four
improved live 28mm traversal from early to late (windows ending <=
125304832 vs starting >=129499136): U9501 45/119 ->41/71,
H9501 48/113 ->54/69, U9502 22/117 ->23/75, H9502 25/124 ->36/67.
No endpoint 32mm independent traversal by any student.

Independent matched seed 9862 signed matrix traversal counts
(each direction 200 per learner):
seed, direction, parent/U/H:
9501 up 30/31/26, down 81/74/69
9502 up 27/9/40, down 79/57/133
At 28mm uphill, 9501 parent/U/H=1/1/1 of 10;
9502=0/0/4 of 10. >=32mm all zero (verify raw matrix for any
other height before claiming larger breakthroughs).
Pulse missions pooled across two learners per arm (4096 attempts):
parent/U/H total 3142/3138/3268; per family percentages
command 94.66/96.22/97.27, control 99.41/99.61/100,
resilience 85.74/87.50/92.38, slope 69.92/64.45/68.23,
step 40.92/42.58/49.02, transition 99.80/99.61/99.61.
Per seed total: 9501 1607/1578/1529 of 2048; 9502
1535/1560/1739 of 2048. Seed9502 H improved substantially but
one active treatment replicate, combined allocation+bonus, and
inactive H9501 differs from matched U even without intervention.
Cannot yet establish causal efficacy or generalization. No promotion.

Owner emphasized the goal is a good school, not a good student.
Use mature matched forks to test mechanisms cheaply, then require
fresh randomly initialized multi-seed learners under an autonomous
school to establish sample efficiency, retention, transfer,
consistency and reduced human intervention. Do not bake the specific
28–32mm ladder or 120M checkpoint into the eventual school.

Next recommendation, not yet implemented: teacher must diagnose
approach/contact gaps, not just support after contact. First audit
reward/physical trajectory (heading, toe path, tracking, survival
versus forward progress) and instrument actual per-stage payment
counts and practice births. Test a general prerequisite engagement
lesson with conservative fade and matched controls (separate
allocation-only from shaping when practical); avoid rewarding merely
standing near an obstacle or reckless falls. Consider reference
coverage/retention by physical difficulty, not a handpicked cliff.
Recovery global exposure study remains separate. Keep launch manifest
unchanged until a new experiment is genuinely ready. Viewer-only
fix at 166c38a4 does not invalidate this pinned completed study.


## Engagement classroom implementation (28 November)

Next bounded study retains the same physical heights and two authenticated
parents, with a new opt-in engagement profile. U is uniform; H has the
expanded adaptive teacher. Stage IDs 1–3 retain their meaning; 4 is a
controlled moving approach (forward world speed >.05, aligned heading,
upright, supported, no bad contact), 5 is actual first destination top
contact. Both are once per life, practice only, never on failure frames.
Contact is not assumed to require torso approach. Two supported blocks,
40 attempts minimum, existing fade/stall/cooldown and maintenance floor.
The old cliff/ladder teacher is preserved. No global reward or physics
changes, no new policy input. Frame reward contrast (total PPO reward and
locomotion component) and stage-specific births, frames and actual bonus
payments are exported by height; these are descriptive, not causal.

160 PPO updates/student = 20,971,520 new steps each, four students,
83,886,080 total; target 141,033,472. Exam seed 9863, same independent
examiner. New manifest engagement-v1; output results-live-skill-engagement.zip.
Do not resume prior Cliff School into this study. This comparison evaluates
combined expanded allocation and shaping, not a separate allocation-only
ablation. Frozen height grid remains an experimental diagnostic, not the
ultimate autonomous school curriculum. GPU acceptance and full repository
tests pending on operator machine. No training launched here.

Validation before publication: hash-matched exact candidate
live_skill_uphill_teacher.py and live_skill_stairs.py executed in a local
CPU harness with source-copied Block/constants, gate helpers and payment
function. Three tests passed (approach -> contact, both four-step fades,
checkpoint replay/profile guard, preserved original no-contact behaviour,
stall cooldown, rejected reverse/turned/reference/failure/repeat credit).
4096-world JAX CPU JIT check produced 1345 expected first-event payments
and zero repeated payments. This is synthetic, not MJX physics. The
candidate also fixes the telemetry name to reward_weighted_locomotion
(the existing environment exports weighted payments under that prefix),
seals the engagement profile on raw windows and adds repository observer
and runner regression tests. Full observer integration tests, production
PPO and real GPU acceptance are still pending; container cannot clone
GitHub and has no MuJoCo/Optax/Flax. Studio preflight exercises the actual
production path before accepting training. Do not treat test success as
evidence that the educational intervention works. The longer budget was
selected to increase the opportunity for actual teaching and fading; it
does not guarantee enough disjoint mastery pairs.


## Completed Engagement School — 28 November 2026

Operator archive results-live-skill-engagement.zip, source 87f54fd7,
81 entries, CRC clean; 86 file hash comparisons across training, matrix,
endpoint and pulse receipts passed. Four students completed 141033472,
160 updates / 20971520 additional world steps each; 83886080 total.
GPU combined acceptance receipt present. No rollback or skipped NaN
gradients; final reported train_steps_per_sec 41029–41912.
Single observer segment / epoch 0 per student. 9813 fixed uphill
reference and 9813 practice completed episodes (reference counts
U9501/H9501/U9502/H9502=2453/2449/2497/2414; practice
2452/2476/2442/2443). Actual global frame share ~3.91–4.15%
reference, ~3.92–4.15% practice.

Both teachers prescribed lessons at 124256256. H9501: first contact
at 29/31mm, controlled approach at 32mm; later bilateral at 28mm and
contact at 30mm. H9502: contact at 29mm, approach at 31mm; later
contact at 28/30mm and approach at 32mm. H9501 faded contact at 29mm
4->3 at final update. H9502 faded contact at 28mm 4->3->2.
No fully faded lessons or stall pauses. Both mastered 20mm reference
mission. Actual births / payments / sum of reward for stage 2,4,5:
H9501 302/231/924, 361/180/720, 1003/471/1884;
H9502 0/0/0, 645/247/988, 975/627/2418. Combined 3286 assisted
births, 1756 actual payments, 6934 reward units. U zero credit.

Late windows start >=135790592 (pooled two students per arm):
height mm, U/H attempts, U/H controlled approach %, first contact %,
bilateral %, traversal %, survival %:
20 201/184 100/100 100/100 96.5/97.8 90.0/92.4 99.0/100
28 193/186 99.0/99.5 99.5/96.2 85.5/84.4 68.9/71.0 92.2/92.5
29 186/180 98.9/98.3 86.6/83.3 69.9/66.7 52.2/57.2 91.9/96.1
30 183/198 91.3/94.9 61.7/66.2 45.9/51.0 33.9/31.8 91.8/92.4
31 207/189 71.0/73.5 29.0/34.4 16.9/22.8 10.6/16.9 96.1/95.2
32 189/220 46.0/49.1 4.2/8.2 1.6/3.6 1.1/2.7 98.9/98.6.
Early windows end <=124256256: 32mm U/H controlled approach
13.3/11.9%, contact and traversal zero. Both arms learn; no robust
causal or transfer benefit. 32mm reference approach definition differs
from prior Cliff study (controlled gate), so do not directly compare.

Reward contrast pooled by actual pre-approach reference frame count:
height mm; forward/reverse/slow total mean reward:
20 2.333/NA/2.691 (only 111 slow frames)
28 2.505/2.488/2.894
29 2.728/2.552/2.890
30 2.913/2.600/2.873
31 3.064/2.631/2.855
32 3.160/2.628/2.833 (191924/202917/141385 frames).
At 32mm weighted locomotion means .987/.518/.667.
Forward generally pays more at hardest heights, yet retreat remains
common. Frame rewards do not establish action-conditional expected
return or fall risk. Direct early fall penalty source 65 + .1 *
max(0,700-age), in addition to losing future reward on termination.
Even at end of 350-frame fixed classroom life a fall costs ~100;
one +4 milestone is small relative to this. Hypothesis: failure
economics, not just missing positive incentive. Need explicitly test
practice-only attenuation while keeping real failure/reset and unchanged
references, ordinary training and independent exams; may also need to
address foregone continuation reward, not just explicit penalty.
User emphasized self-preservation belongs after learning skill limits,
not before exploration. Skill maturity, not absolute policy age.

Independent matched fresh seed 9863 pulse mission totals parent/U/H:
9501 1623/1624/1543, 9502 1576/1643/1720, each 2048.
Pooled family counts parent/U/H:
command 730/739/736 of 768; control 509/512/511 of 512;
resilience 435/463/470 of 512; slope 562/570/562 of 768;
step 455/471/474 of 1024; transition 508/512/510 of 512.
Overall 3199/3267/3263 of 4096; essentially tied U vs H.
Signed stair traversal parent/U/H of 200 each:
9501 uphill 22/33/26, downhill 76/56/62;
9502 uphill 25/34/27, downhill 76/73/84.
28mm uphill 9501 2/4/2, 9502 2/3/4; all zero at >=32mm.
No adaptive promotion. Prior exam seed differed, use within-study
matched comparison rather than direct delta to earlier Cliff exam.
Next proposed experiment: same parent and matched training protocol,
isolate novice failure-cost treatment from milestone shaping, ideally
include uniform, engagement and engagement+reduced-fall-cost arms.
Don't change global reward or launch manifest before registering and
testing the new mechanism. No new training treatment implemented here.


## Freedom School V1 (28 November)

Registered three matched arms, U (uniform), H (existing engagement),
F (identical H plus direct novice fall cost relief). Original two A/120M
parents, 160 updates each, six students = 125829120 new world steps,
target 141033472, matched independent exam seed 9864. No new geometry,
actor inputs, optimizer or global reward changes. Existing engagement
height profile, reference/practice distributions and teacher remain.
F only: actual practice birth with active prerequisite stage and bonus
b pays fraction 1-.90*b/4 of original explicit early-fall penalty.
b=4,3,2,1,0 => .10,.325,.55,.775,1. This uses existing birth-latched
lesson support as a local maturity proxy, not age or proof of total
task mastery. No relief before diagnosis, during cooldown or when the
lesson is inactive. Physics divergence always pays full original cost.
Real falls still terminate, reset and lose continuation return.
No compensation for lost future reward, no reward for falling. Treat
reset exploitation / rapid failure as a failure mode to test rather
than assuming it is impossible. H vs F isolates enabling relief
(including the resulting adaptive feedback), not separately a different
teacher allocation policy. U anchors ordinary practice.

All engagement arms publish actual baseline penalty, actual paid
penalty, relief, and divergence. Observer aggregates counts, actual
relieved falls, both cost sums and fall age sums per stage, cohort,
height. Raw windows and cliff_windows.csv retain those denominators.
GPU preflight must observe both relieved and full-cost terminal
falls and verify actual payment equals expected before accepting.
Original global reward, references, independent exam untouched.
New manifest ks150-live-skill-freedom-v1; results-live-skill-freedom.zip.
No training launched in this chat. Full GPU acceptance pending.


Validation: copied the exact candidate penalty helpers and original constants
into an isolated CPU harness; ran the candidate test_novice_fall_relief.py
(blob hash d1f021ced05f34d50628c68e93ae202a327540b7 matched GitHub).
Both NumPy and JAX CPU tests passed (4096-world jitted payment check).
Not a full repository test or real physics test. Added a synthetic
observer fall-payment test and archive checks for invalid or out-of-arm
relief; these integration tests are committed but not locally executed.
GPU smoke is mandatory and must check relieved and ordinary terminal
falls. The 10% floor was selected as a deliberately strong single
treatment after the prior modest +4 bonus failed to beat uniform practice;
not a proven optimal value. No changes to lost continuation return.


## Completed Freedom School V1 — 28 November 2026

Archive results-live-skill-freedom.zip (4219002 bytes, 111 entries,
CRC clean), pinned source dad0d048ae86e92fc6b7d0303b16232c8179003c.
114 available receipt-referenced hashes matched; 38 ancestral files
listed in stage receipts intentionally not included in the archive
(cannot independently verify those bytes here). Both packaged parent
config hashes match registration. Combined GPU acceptance receipt present.
All six students reached 141033472, 160 updates / 20971520 new steps
per student, 125829120 total. Final throughput 41233–42611 world
steps/s; no rollback or NaN gradient skips; per-arm paired configs
differ only in run_dir and the registered adaptive/relief flags.
Fixed uphill reference counts U/H/F 4895/4910/4946, practice
4887/4873/4937. Approx 4.04–4.10% of global frames for each cohort.

Actual practice falls U/H/F=355/340/373, of which 0/0/200 received
relief; 98 and 102 in the two F students. F full-cost counterfactual
sum 43551.70, actual 22935.85 (20615.85 direct penalty units avoided);
all recorded uphill practice falls had zero divergence. F relief
at 20/28/29/30/31/32mm=0/27/75/39/37/22. F assisted births 3200,
actual positive milestone payments 1874; H assisted births 3265,
payments 2474. F practice fall fraction 7.56%, H 6.98%, U 7.26%;
F mean age at fall 182.4 frames, H 174.2, U 171.5. No clear evidence
of rapid-reset exploitation; no large increase in actual risk-taking.
F relieved falls only ~4.05% of completed practice episodes. No
change to lost continuation return. Teacher milestone bonus remains
a proxy for maturity, not task mastery. All adaptive students mastered
20mm reference mission, none fully faded all assistance. H fade
events 7+2, F 2+1; no stall pauses.

Late unassisted references (window start >=135790592), pooled U/H/F
traversal percent by mm:
20 78.0/90.2/90.5; 28 67.3/80.4/67.8; 29 54.7/65.4/62.9;
30 52.0/56.3/37.5; 31 33.3/41.5/19.0; 32 20.0/24.6/4.0.
At 32mm, controlled approach U/H/F 62.4/65.1/38.8; actual top
contact 37.6/35.9/10.0; survival 98.0/96.9/99.0. H versus F at
32mm per seed: 43.3 vs 6.2% (9501), 3.3 vs 1.9% (9502).
Pre-approach forward/reverse/slow frame fractions U 34.9/33.6/31.4,
H 35.7/34.3/30.0, F 35.2/36.2/28.5. F did not cure obstacle
engagement; both reference and practice traversal pooled were worse
than H. These are changing-policy in-training measures, not frozen
exam replicates.

Independent pulse mission counts (parent/U/H/F):
9501 1590/1542/1455/1595; 9502 1538/1557/1555/1639, each 2048.
Pooled counts by family:
command 721/725/734/743 of 768;
control 508/511/512/511 of 512;
resilience 434/480/458/376 of 512;
slope 529/462/437/583 of 768;
step 426/410/357/510 of 1024;
transition 510/511/512/511 of 512.
Overall 3128/3099/3010/3234 of 4096. F beat H by 224 missions
(+5.47pp), U by 135 (+3.30pp), parent by 106 (+2.59pp).
Slope and step improve in both paired F versus H comparisons, but
resilience drops in both (9501 H222 -> F159, 9502 H236 -> F217).
Resilience survival H467 -> F479; poor mission competence, not
merely more falls. U survival 486. The F treatment has a meaningful
tradeoff and must not be promoted as a whole school.

Independent signed stairs traversed_5frame counts parent/U/H/F of
200 per direction:
9501 up 23/45/26/29, down 81/55/55/66;
9502 up 25/33/30/42, down 79/68/53/89.
At +32mm U/H/F successes of 20=3/4/1 (only F9502 passed);
none at +36mm or higher. Use within-study matched seed 9864
comparisons; don't directly compare counts from prior exam seeds.

Interpretation: selective relief changes optimization and broad
transfer, but did not solve hard uphill engagement. H vs F tests
the relief-enabled teacher including feedback-mediated changes in
assignments, not fixed identical per-world treatment. Only two
training replicates. The large recovery loss despite good survival
is an example of missing cross-skill retention. Fixed recovery
references remain sparse (F 9501 199, F9502 203 across six cases,
29–45 per case), too little for two 40-attempt blocks/case. Do not
automatically escalate relief or reward for attempts. Proposed next:
improve general teacher evidence allocation and a conservative
retention budget; protect previously acquired skills using fixed
references, and use supported deterioration to trigger repair.
Audit continuation-return economics before testing a separate
intervention. Keep matched controls and independent exam. User's
goal remains a good school from cold starts, not selection of a
good final seed. No code/launch changes or promotion in this review.


## Retention School V1 — next matched experiment

Keep the Freedom recipe including novice penalty relief in ALL three
arms. F repeats its original .15/.15 recovery reference/practice
birth shares; B raises to .50/.25, with uniform practice; T uses
exactly B's budget and fixed tasks but activates the existing
recovery teacher. These shares are conditional on eligible mature
resilience births, not global frames. At least 25% remain ordinary
even in B/T. Fixed reference is still a 3s flat signed kick/settle
task; it is not the whole resilience specialty. No independent
exam feedback to training. The larger exposure tests whether it
is a useful proxy and whether more experience or adaptive allocation
is helpful. Do not claim retention merely because a reference improves.

240 updates per student, 31,457,280 additional steps, target 151,519,232,
six students = 188,743,680 steps, new independent exam seed 9865.
Same A/120M parents and all other treatments held fixed. The longer
budget (vs Freedom 160) was selected to improve the chance of four
40-attempt blocks per recovery case (two mastery, two regression).
Freedom archives had ~200 reference episodes/student at .15 share
and 160 updates; naive scaling to .50 and 240 gives ~1000/student,
~167/case, not a guaranteed count. No parent mastery inferred from
a different independent exam. If a reference never establishes
mastery, acquisition is possible but a repair decision is not.
F is a matched longer-run control, not the earlier completed student.

Recovery teacher now changes allocation only on newly closed blocks
and requires fresh evidence from a selected case before increasing
or decreasing a targeted dose. Existing 50% uniform practice floor,
.05 per-review weight change, Wilson mastery/repair thresholds,
checkpoint history and rollback semantics remain. No extra policy
inputs, no new reward, no physics change. Expanded share validation
is common to CLI and environment; no new configuration fields.
GPU preflight exercises the denser recovery share alongside Freedom
uphill lessons. Recovery windows CSV exposes actual global frames,
attempts, passes, closed blocks, mastery anchors and repair status;
raw teacher logs preserved. Manifest retention-v1.
Primary contrast T vs B; secondary B vs F. Independent resilience
mission plus other specialties and signed stairs must be reviewed.
A full school still needs more representative fixed references in
every specialty and a cross-specialty budget controller; this is
a narrow mechanism test, not that finished controller.


Validation before publication: local isolated CPU harness used exact
candidate teacher and ledger blobs (68b1b11afa96557d00b4593abb873d7b491d685f
and 1a82eb082296297ea0f36764cb7008dc80b67492; git hash-object matched)
with extracted unchanged reference constants and new share validator.
Two pytest tests passed: mastery/repair, no stale-dose escalation,
recovery of uniform allocation, share bounds, checkpoint replay/rollback.
The extracted recovery CSV function was also exercised on the real prior
Freedom ZIP; 720 rows and all 1,204 reference trials accounted for.
Full repository integration, actual GPU preflight and new-study launcher
execution remain untested locally; MuJoCo/Optax/Flax unavailable.
Studio source displays fresh cases, block counts and statuses when using
the updated UI bootstrap. Old UI still supports the generic manifest.
No training launched, no champion promotion. Main remains frozen.


## Studio ETA / progress upgrade (28 November)

UI/runner timing only; retention training recipe and launch.json unchanged.
See docs/STUDIO.md. Existing active job remains pinned; read-only monitor
on 8772 can observe it without stopping the original controller.


Validation: hash-matched exact studio_eta.py and test_studio_eta.py
executed locally with unittest; four tests passed (remaining workload,
wall-rate measurement, receipt transitions, resume, retry and stopped
states). Retrospective check using all 14 training metrics series from
Cliff, Engagement and Freedom: at midpoint of logged training rows the
median absolute remaining-training-time error was 1.49s (0.68%); range
covered 13/14, maximum error 435s. At three-quarter point median absolute
error was 0.61s (0.46%); range covered 14/14, maximum error 266s.
The slow Cliff run is a reminder that large throughput changes can
invalidate any estimate. This tests training-only predictions, not
end-to-end completion forecasts or browser/GPU integration. The complete
new UI has not been exercised in the operator's browser or live WSL job.
