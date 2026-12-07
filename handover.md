# EMU — consolidated school (single learner)

**Release candidate; one cold-start qualification, not an experiment tournament.** The six-arm registration at 28860e0 was superseded before validation; its exact source remains in Git. Main and the published champion remain frozen pending evidence.

## Research knowledge retained

School of Specialists V2 (source 2fe05ec778322ee0af84f8d06cb4a84c848198c4) B arm: 87.21% independent pooled mission success, 45% 48mm and 25% 60mm traversal; occasional 80mm autonomous traversal. Search discovered one 100mm successful simulated movement using bounded servo-request residuals, **not** an independently autonomous 100mm climb. Its 7944 targeted observation/action frames (64 validated historical/new trajectories) are now reusable education. No trained weights, optimizer, governor or teacher state from any earlier student are inherited. The original library and B config canonical digests were reverified directly against the supplied V2 ZIP.

## Default launch

Studio Get update & run: consolidated-school-v2, one school-s9701, 4096 worlds, exact target 160038912. No other student or control arm. CLI wrapper: bash scripts/run_h40_school_wsl.sh plan|preflight|gpu-smoke|all|report. Expected results-consolidated-school-v2.zip.

The permanent teaching asset is ~/emu-data/studies/_faculty/targeted-climbs-v1.npz (or _faculty beside the selected study root). On first launch the runner copies it from the previous V2 study discovery/faculty/demo.npz, or extracts that exact member from the V2 results ZIP. Requires SHA256 6a2ef5bc3c5fa9ba99c512105500fcc6362eaaa1ec9dcf5c96f1ff6197718a86 and 7944 finite 360-input/six-action rows. Missing or altered faculty fails before GPU training, never silently switches to a different education. Once cached, no previous study is needed. No historical checkpoint is opened. Preserve this small asset when cleaning old data.

## One school, three phases

- 0–20,054,016: fresh random actor, foundation and ordinary locomotion, no imitation.
- 20,054,016–120,061,952: original targeted faculty with 0.30 imitation coefficient, live PPO and adaptive classroom.
- 120,061,952–160,038,912: retain EVERY original demonstration row; one existing CEM movement search using the learner's sealed own actor, append at most 8440 validated new frames to cap 16384. If search fails or discovers nothing, explicitly record it and continue using the original library, not fabricated examples.

Same physical/teaching recipe as B (canonical config digest pinned), h40-spring-only six-servo torque limits and 360-input policy, variable 12/36/60mm foot clearance, adaptive assistance and varied approaches. Exploration floor 0.10. No reverse resets, no global exploration increase. All phases continue the same weights, optimizer, normalizer, governor, teacher, field and health. Fresh physics episodes at stage boundaries; not bitwise uninterrupted. Immutable within-stage memory and stage-local recovery checkpoint paths (read/write now consistent). Mature catastrophic lesson guard delayed until 120M; physical/nonfinite/health checks remain. One optional 13,824-candidate search, three standard exam suites (development seed 9899; final 9900/9901) and one final 252-world speed panel with recorded representative autonomous clips. Development and final exam results never train the learner. Approx 1–2 hours at prior measured rates; compilation/exam overhead uncertain.

## Qualification and next step

Absolute goals retained: >=88% overall, >=97% resilience, >=85% slope, >=99% control, >=45% 48mm and >=25% 60mm crossing AND survival, 80mm safe traversal in each final exam seed. Report actual scores even if below targets; no guaranteed 160M graduation. The speed panel includes 100mm diagnostics; search success alone is not autonomous mastery. No automatic main promotion. One fresh seed is a first qualification, not a statistical demonstration across seeds. If it works, review against main and hardware limitations, then promote deliberately. If it falls short, inspect what it missed before deciding on continuation; no preplanned extra tournament.

## Code and operations

emu/school.py owns the recipe and memory contract, emu/movement_memory.py selects targeted frames, scripts/consolidated_school.py owns the lifecycle, scripts/school_runtime.py owns acceptance. Historical runs remain source-pinned in Git; the unfinished reverse-capture work stays on research/climb-school-recordings-wip. Read-only /recordings in Studio uses actual recorded MJX frames and schematic rendering, not another simulation. ETA counts one learner and one search. Restart Studio from the current revision when updating UI; old worktrees remain intact. Main and checked-in showcase actor unchanged. GPU cold-stage transitions and full CI require local verification; no claim of completed training.
