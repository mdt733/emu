# Maintaining EMU

Use a separate branch for each research question. Keep model changes, teacher decisions and scoring rules distinguishable in review. Include a regression test for the behaviour you change.

## Checks

From an activated development environment with Node 24 installed, run these from the repository root.

```bash
python -m pip install -e '.[dev]'
npm ci --prefix emu/viewer_src
bash scripts/check.sh --full
JAX_PLATFORMS=cpu PYTHONPATH="$PWD" python scripts/probe_carpet_prism_mjx.py --worlds 4 --frames 2
```

The [source audit](../scripts/audit_core_dependencies.py) checks Python module ownership, local imports and documentation links. The [school tests](../tests/test_school.py) exercise the real CLI, checkpoint ancestry, demonstration arrays and the match between the released robot and viewer. Full training requires CUDA.

## Before a browser release

```bash
python scripts/verify_showcase_release.py
python scripts/prepare_showcase.py --policy showcase/champion.emupolicy --source-commit "$(git rev-parse HEAD)"
npm run build --prefix emu/viewer_src
python scripts/verify_showcase_release.py --verify-dist --expect-source-commit "$(git rev-parse HEAD)"
```

Inspect the built viewer manually. Check the selected policy, reset, steering, depth overlay and a step-up scene. Changing the controller or sensor model requires new parity checks. Never edit a policy's embedded XML to force an examination to accept it.

## Repository boundaries

The demonstration library is a deliberate exception to the raw-output ignore rules. Do not commit optimizer state, local paths, logs or movement recordings. The [research snapshot](https://github.com/mdt733/emu/tree/8781b550084fe9509d0d3e85649dfea071a6a5e7) retains the old Studio experiments, specialist studies, paired training and their launchers. Use the matching revision to inspect or resume an old study.
