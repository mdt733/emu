# Maintaining EMU

## Check a branch

Use Python 3.13 and Node 24. Run these commands from the repository root with the [development environment](INSTALL.md) active.

```bash
python -m pip install -e '.[dev]'
npm ci --prefix emu/viewer_src
bash scripts/check.sh --full
python -u -m scripts.gen3 valley-smoke
```

The [source audit](../scripts/audit_core_dependencies.py) checks module ownership, imports and documentation links. The [Gen3 tests](../tests/test_gen3.py) cover memory, curriculum, evidence and browser parity. The CPU smoke run performs 12 PPO updates and short exams. Its scores cannot establish walking ability. For a focused contact check, run `JAX_PLATFORMS=cpu PYTHONPATH="$PWD" python scripts/probe_carpet_prism_mjx.py --worlds 4 --frames 2`.

## Preview a Pages release

From a clean checkout of the revision under review, run the following commands. Only the static build belongs on Pages.

```bash
python3 scripts/verify_showcase_release.py
python3 scripts/prepare_showcase.py --policy showcase/champion.emupolicy --source-url https://github.com/mdt733/emu --source-commit "$(git rev-parse HEAD)"
npm run build --prefix emu/viewer_src
python3 scripts/verify_showcase_release.py --verify-dist --expect-source-commit "$(git rev-parse HEAD)"
python3 -m http.server 8767 --bind 127.0.0.1 --directory emu/viewer_src/dist
```

| Build | Entry point | Actor source |
|---|---|---|
| Prepared static site | `dist/index.html` and `dist/meadow.html` | Approved policy and manifest |
| Local study viewer | `dist-gen3/lab.html` | Local server on port 8766 |
| Python inspector | `--mode inspector` | Python viewer on port 8765 |

Open [the preview](http://127.0.0.1:8767/). Check the policy name, source revision, Walk, Reset, manual steering and a curved step. Open Meadow inspector and check the depth overlay. The static site needs no local actor endpoint. The verifier checks the entry scripts and exact approved policy bytes and rejects extra policies and local checkpoints.

## Changing the robot

The [release record](RELEASE_READINESS.md) applies to Coach-735. Publishing a different robot is a separate decision from changing the viewer.

1. Review the [matched results](../GEN3.md#compare-the-graduates) and retain the chosen checkpoint, training revision, evidence and hashes. Preserve Coach as the reference for the Gen2 and Gen3 exam loaders before changing the champion path.
2. Produce a reviewed inference export with the robot model, sensor contract, normalization, actions and all recurrent weights. The current local Gen3 bundle lacks public release provenance. It cannot be substituted for the approved file.
3. Validate the recurrent tensor shapes and export identity in the release verifier. Compare Python and browser actions on identical observations, including memory reset, then check closed-loop transfer. Never edit the embedded model to pass an exam.
4. Update the benchmark, approval, release record and README together after review. Rebuild and verify the static site.

## Manual deployment

After review and merge, open **Actions → EMU Playground (GitHub Pages) → Run workflow**. Choose **main**. The [workflow](../.github/workflows/emu-playground.yml) rejects other branches and verifies the reviewed build before deployment. Check the published site in a fresh tab. A merge alone does not deploy the site.

## Repository boundaries

Keep checkpoints, private paths, recordings and run logs outside Git. The Gen2 [demonstration library](../school/targeted-climbs-v1.npz) is a training input. The [earlier research tree](https://github.com/mdt733/emu/tree/8781b550084fe9509d0d3e85649dfea071a6a5e7) preserves Studio experiments. The [Gen3 archive](https://github.com/mdt733/emu/tree/1e8ba1bf182956c1927afbbec68118d6fbeec9ae) preserves the original transfer audit, superseded launchers and smoke tools.
