# EMU — consolidated school (single learner)

**Release candidate; one cold-start qualification, not an experiment tournament.** The six-arm registration at 28860e0 was superseded before validation; its exact source remains in Git. Main and the published champion remain frozen pending evidence.

## Research knowledge retained

School of Specialists V2 (source 2fe05ec778322ee0af84f8d06cb4a84c848198c4) B arm: 87.21% independent pooled mission success, 45% 48mm and 25% 60mm traversal; occasional 80mm autonomous traversal. Search discovered one 100mm successful simulated movement using bounded servo-request residuals, **not** an independently autonomous 100mm climb. Its 7944 targeted observation/action frames (64 validated historical/new trajectories) are now reusable education. No trained weights, optimizer, governor or teacher state from any earlier student are inherited. The original library and B config canonical digests were reverified directly against the supplied V2 ZIP.

## Launch correction

The first b288bf4 cold run completed 20,054,016 steps (24.2% reported falls, mean episode length 619 frames), restored the validated final checkpoint and began the 120M phase. It failed on the first periodic metrics append because the newly active replay loss introduced a CSV column. The correction reserves lab_replay_loss in every consolidated-school row, including the empty-memory foundation; other run schemas remain unchanged. No training math changed. Relaunch on the corrected source in a new pinned study; old data remains intact. The 20M foundation must be repeated rather than bypassing source-provenance checks. GPU stage transitions beyond 20M remain unverified.

## Default launch

Studio Get update & run: consolidated-school-v2, one school-s9701, 4096 worlds, exact target 260046848. No other student or control arm. CLI wrapper: bash scripts/run_h40_school_wsl.sh plan|preflight|gpu-smoke|all|report. Expected results-consolidated-school-v2.zip.

The permanent teaching asset is ~/emu-data/studies/_faculty/targeted-climbs-v1.npz (or _faculty beside the selected study root). On first launch the runner copies it from the previous V2 study discovery/faculty/demo.npz, or extracts that exact member from the V2 results ZIP. Requires SHA256 6a2ef5bc3c5fa9ba99c512105500fcc6362eaaa1ec9dcf5c96f1ff6197718a86 and 7944 finite 360-input/six-action rows. Missing or altered faculty fails before GPU training, never silently switches to a different education. Once cached, no previous study is needed. No historical checkpoint is opened. Preserve this small asset when cleaning old data.

## One school, four phases

- 0–20,054,016: fresh random actor, foundation and ordinary locomotion, no imitation.
- 20,054,016–120,061,952: original targeted faculty with 0.30 imitation coefficient, live PPO and adaptive classroom.
- 120,061,952–180,092,928: first CEM refresh from this learner's sealed actor, up to 4220 extra validated frames. Exact practice ladder 28/32/40/48/60/80mm.
- 180,092,928–260,046,848: second CEM refresh, append within cap 16384; practice ladder 32/48/60/72/80/100mm. Every original teaching row and accepted earlier refresh row remains. Empty/failed searches recorded; use previous verified memory.
- First two phases use the proven 28/30/32/34/38/48mm practice ladder. Reference remains 20/28/29/30/31/32mm; ordinary terrain caps are unchanged. Teacher dose/history/pending evidence follows identical physical heights across stage boundaries, new heights start at existing full permitted scaffold. Fresh physical episodes at boundaries prevent mixing births. All height identities recorded and reconciled in observer coverage. Third GPU acceptance variant tests 100mm real practice and combined replay/clearance before training.

Same physical/teaching recipe as B (canonical config digest pinned), h40-spring-only six-servo torque limits and 360-input policy, variable 12/36/60mm foot clearance, adaptive assistance and varied approaches. Exploration floor 0.10. No reverse resets, no global exploration increase. All phases continue the same weights, optimizer, normalizer, governor, teacher, field and health. Fresh physics episodes at stage boundaries; not bitwise uninterrupted. Immutable within-stage memory and stage-local recovery checkpoint paths (read/write now consistent). Mature catastrophic lesson guard delayed until 120M; physical/nonfinite/health checks remain. Two optional 13,824-candidate searches, four standard exam suites (development seeds 9898/9899; final 9900/9901) and one final 252-world speed panel with recorded representative autonomous clips. Development and final exam results never train the learner. Approx 2–3 hours at prior measured rates; compilation/exam overhead uncertain.

## Qualification and next step

Absolute goals retained: >=88% overall, >=97% resilience, >=85% slope, >=99% control, >=45% 48mm and >=25% 60mm crossing AND survival, 80mm safe traversal in each final exam seed. Report actual scores even if below targets; no guaranteed 260M graduation. The speed panel includes 42 independent unaided 100mm trials across two seeds and three speeds. Report short/long survival-qualified counts separately; repeatable 100mm requires a long crossing in each seed. Search success alone is not autonomous mastery. This is a stretch goal beyond the prior autonomous results, not a mandatory parity gate. No automatic main promotion. One fresh seed is a first qualification, not a statistical demonstration across seeds. If it works, review against main and hardware limitations, then promote deliberately. If it falls short, inspect what it missed before deciding on continuation; no preplanned extra tournament.

## Code and operations

emu/school.py owns the recipe and memory contract, emu/movement_memory.py selects targeted frames, scripts/consolidated_school.py owns the lifecycle, scripts/school_runtime.py owns acceptance. Historical runs remain source-pinned in Git; the unfinished reverse-capture work stays on research/climb-school-recordings-wip. Read-only /recordings in Studio uses actual recorded MJX frames and schematic rendering, not another simulation. ETA counts one learner and two searches. Restart Studio from the current revision when updating UI; old worktrees remain intact. Main and checked-in showcase actor unchanged. GPU cold-stage transitions and full CI require local verification; no claim of completed training.
