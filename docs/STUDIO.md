# EMU Studio

**Consolidated candidate:** the default launch is `consolidated-school-v2`. Open **Recorded MJX climbs** (or `/recordings`) for actual stored physical traces. This page is independent of the CPU playground and can be opened during GPU training. Intermediate `final.pkl` is a sealed stage, not overall graduation. Restart the Studio server from the new source to load the updated UI. See [handover](../handover.md) for exact stages and qualification.


Local browser control centre for EMU research, inspired by Micro Moth.
The existing Python/MJX trainer and source-locked checkpoint lifecycle
remain authoritative. The visual playground is the existing CPU/browser
MuJoCo viewer; it is not the frozen physical GPU examiner.

## Open on WSL

Use the existing EMU venv and a clean pinned worktree. Run
`python -m scripts.studio --repo "$HOME/emu"` from that worktree, then
open http://127.0.0.1:8770/ in Windows. The Python executable must be
the existing EMU venv executable. No new server packages are required.
The optional embedded physics viewer uses port 8771 and the existing
viewer build/npm dependencies. The viewer watches the current study's
saved checkpoints; before any are available it uses the protected
showcase champion. It is not a stream of live training world physics.
The Studio itself remains in the foreground; its child output is
logged rather than mixed into the terminal. Ctrl-C requests interruption.

## Versioned launch contract

`launch.json` at the root of the trusted research branch has schema
`emu.launch.v1`. It supplies a stable study identifier, title/description,
Python module under scripts.*, argument vector, parent study slug,
expected ZIP filename, world count, student list, parent/target ages
and physical profile. Two exact placeholders are permitted:
`{study_root}` and `{parent_root}`. No shell expansion or eval.
The module must exist in the selected commit.

Check for update fetches only
`origin/research/ks150-live-skill-school-v1` (using FETCH_HEAD from
the explicit fetch). It reads and validates the manifest directly
from that commit. Run selected creates/reuses a detached worktree at
`~/.local/share/emu-studio/checkouts/<full SHA>`, verifies clean
source and the same manifest, then invokes the existing venv Python
with `-m module` and the registered argument array. Get update & run
performs both actions after one explicit click. It does not pull,
merge or edit main, the current developer checkout, or an active
training worktree. The study directory is automatically named
`~/emu-data/studies/<manifest-id>-<SHA12>` to prevent a different
source resuming a previous registration. Resume last run reads the
original pinned manifest and uses its original study directory.
This does not change the strict parent/model/checkpoint verification
inside the runner. Future experiments update the manifest and module
in Git; v1 bootstrap stays compatible with the same contract. A future
manifest schema change requires a Studio bootstrap update.

The launcher trusts executable code in the owner's named GitHub repo
and branch, not arbitrary third-party manifests. It is NOT a sandbox
for untrusted Python. Local HTTP only (127.0.0.1), Host/Origin and
per-process token checks for control requests, no arbitrary commands
or paths from the browser. Do not expose it to the network. A local
file lock guards Studio-managed GPU jobs, not manually launched
training in other terminals. Stop sends SIGINT to its own process
group; it does not promise a new checkpoint at interruption.
If the server was killed while a child remains, it will not start
another Studio-managed job while the inherited GPU lock is held.
External jobs are not controllable by Studio. Logs and selection/job
receipts are under `~/.local/share/emu-studio/`.

## Dashboard semantics

The selected source can differ from the running/last source. Student
progress and charts refer to that running/last job. Training age is
relative to the registered parent. An endpoint receipt marks a student
sealed; final checkpoint without endpoint means exams pending. Latest
reference/practice mission counts are from a single latest complete
JSONL window and epoch, not pooled across restarts or rollbacks. Zero
attempts display a dash. Actual measured training metrics are read
from metrics.csv; the browser never fabricates scores. Teacher
decision panels show the recorded latest decision. The ZIP is served
only from the registered path; checkpoints stay local.

## Historical incidents

Prior launch fixes, old ETA implementations and experimental study details are preserved at the [previous source revision](https://github.com/mdt733/emu/blob/2fe05ec778322ee0af84f8d06cb4a84c848198c4/docs/STUDIO.md). The consolidated runner is the only active default.

## Recording gallery and stage progress

The recording gallery reads retained first-life MJX frames on demand, without opening CUDA or running browser physics. Search residuals and autonomous examination clips are distinguished. The renderer is schematic, with recorded positions and telemetry; it does not recreate every prism or collision. Refresh to see newly sealed recordings. ETA uses stage receipts, observed training rate, and provisional search/exam overhead. A forecast exception does not break status or controls. If using the old server, restart from the selected revision rather than updating only the training worktree.
