"""One resumable Mini experiment. Keep exam starts separate from PPO."""

import argparse
import fcntl
import hashlib
import json
import time
import zipfile
from pathlib import Path

import jax
import jax.numpy as j
import mujoco
import numpy as np
from learn import engine, init, optimizer
from world import LIFE, NAMES


def evaluate(p, n, frames, births, collect, rhythm=0.0, seed=93871):
    key = jax.random.PRNGKey(seed)
    level = j.float32(1.0)
    state = births(jax.random.split(key, n), level, j.arange(n) % len(NAMES))
    rows = []
    for _ in range((LIFE + frames - 1) // frames):
        state, (_, metrics) = collect(
            p, state, key, level, j.bool_(True), j.float32(rhythm)
        )
        rows.append(jax.device_get(metrics))
    done, fall, x, both, touch, load, y, frontier = [
        np.concatenate(a)[:LIFE] for a in zip(*rows)
    ]
    # Exclude every replacement life, even when a new birth succeeds.
    live = np.cumsum(done, axis=0) - done == 0
    survive = ~(live & fall).any(0) & live[-1]
    distance = np.where(live, x, 0).max(0)
    landed = (~touch[:-1] & touch[1:]).sum(0)
    moving = (x[-1] - x[-51] > 0.055) & (touch[-50:].any(2).mean(0) > 0.35)
    # Reject a two-foot bounce masquerading as walking.
    single = touch & ~touch[:, :, ::-1]
    strides = (single.sum(0) >= 5).all(1)
    success = (
        (frontier[-1] > 0.48)
        & strides
        & survive
        & both[-1]
        & moving
        & (x[-1] > 0.65)
        & (landed >= 2).all(1)
    )
    success[::9] = (survive & (np.max(np.hypot(x, y), axis=0) < 0.08))[::9]
    paired = ((~touch[:-1] & touch[1:]) & live[1:, :, None]).any(0).all(1)
    progress = np.where(live, frontier, 0).max(0)
    report = {}
    for i, name in enumerate(NAMES):
        mask = slice(i, None, 9)
        report[name] = {
            "starts": len(success[mask]),
            "median_seconds": float(np.median(live[:, mask].sum(0)) * 0.02),
            "both_relanded": int(paired[mask].sum()),
            "advanced_20cm": int((progress[mask] > 0.20).sum()),
            "median_feet_m": round(float(np.median(progress[mask])), 4),
            "pass_count": int(success[mask].sum()),
            "over_rated_fraction": round(
                float(
                    (live[:, mask] & (load[:, mask] > 1)).sum() / live[:, mask].sum()
                ),
                4,
            ),
            "survived": int(survive[mask].sum()),
            "median_peak_m": round(float(np.median(distance[mask])), 3),
        }
    return report


def save(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--out", type=Path, default=Path.home() / "emu-data/studies")
    args = parser.parse_args()
    if not args.smoke and jax.default_backend() != "gpu":
        raise SystemExit(
            "No JAX GPU. Activate the EMU CUDA environment or use --smoke."
        )
    n, frames, total, block, interval = (
        (9, 8, 4, 2, 2) if args.smoke else (576, 64, 2048, 32, 256)
    )
    source = Path(__file__).resolve().parent
    digest = hashlib.sha256(
        b"".join(
            (source / f).read_bytes()
            for f in ("bench.py", "world.py", "learn.py", "train.py")
        )
    ).hexdigest()
    root = (
        args.out / f"mini-{'smoke' if args.smoke else 'gpu'}-{args.seed}-{digest[:12]}"
    )
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    summary = root / "Mini-results.zip"
    print(
        root,
        jax.devices(),
        f"4 learners × {total * n * frames:,} transitions",
        flush=True,
    )
    engines = {}
    arms = ["round-direct", "shoe-direct", "round-rhythm", "shoe-rhythm"]

    def publish():
        tmp = summary.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.glob("*.json")) + sorted(root.glob("actor-*.npz")):
                z.write(path, path.name)
        tmp.replace(summary)

    def run(name, stop):
        shoes = name.startswith("shoe")
        rhythm = float(name.endswith("rhythm"))
        checkpoint = root / f"{name}.npz"
        if shoes not in engines:
            engines[shoes] = engine(n, frames, shoes)
        collect, update, births = engines[shoes]
        key, sub = jax.random.split(jax.random.PRNGKey(args.seed))
        p = init(sub)
        opt = optimizer.init(p)
        key, sub = jax.random.split(key)
        state = births(jax.random.split(sub, n), j.float32(0), j.full(n, -1))
        tree = jax.tree.structure((p, opt, key, state))
        log = []
        start = 0
        level = 0.0
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as a:
                p, opt, key, state = tree.unflatten(
                    [j.asarray(a[f"a{i}"]) for i in range(tree.num_leaves)]
                )
                log = json.loads(str(a["history"]))
                start = log[-1]["updates"]
                level = log[-1]["next_level"]
            if int(opt[1][0].count) != 16 * start:
                raise RuntimeError("Optimizer update count mismatch")
        if start >= stop:
            return 0
        print(
            f"{name} | {start} → {stop} updates | first block includes compilation",
            flush=True,
        )
        for i in range(start, stop, block):
            tic = time.monotonic()
            old = p[0][-1][0]
            metrics = []
            for _ in range(block):
                key, a, b = jax.random.split(key, 3)
                state, (batch, out) = collect(
                    p, state, a, j.float32(level), j.bool_(False), j.float32(rhythm)
                )
                p, opt, stats = update(p, opt, b, state, batch, out[0])
                metrics.append(stats)
            stats = np.asarray(j.stack(metrics))
            change = float(j.linalg.norm(p[0][-1][0] - old))
            if not np.isfinite(stats).all() or not np.isfinite(change) or change <= 0:
                raise RuntimeError(
                    "Nonfinite or frozen PPO update. Previous checkpoint retained."
                )
            end = i + block
            rate = block * n * frames / (time.monotonic() - tic)
            row = {
                "updates": end,
                "steps": end * n * frames,
                "level": level,
                "reward": float(stats[:, 1].mean()),
                "resets_per_1000": float(stats[:, 2].mean() * 1000),
                "actor_delta": change,
                "steps_per_second": rate,
            }
            print(
                f"{name} {row['steps']:,} | terrain {level:.0%} | resets/1k {row['resets_per_1000']:.2f} | Δ {change:.4g} | {rate:,.0f}/s | block group ETA {(stop - end) * n * frames / rate / 60:.1f} min",
                flush=True,
            )
            if end % interval == 0:
                # Different starts for curriculum decisions and final reporting.
                probe = evaluate(p, n, frames, births, collect, rhythm, 61000 + end)
                row["probe"] = probe
                level = promote(level, probe["flat"])
                print("Flat:", probe["flat"], "next terrain", level, flush=True)
                if end == total:
                    row["exam"] = evaluate(p, n, frames, births, collect, rhythm)
                    print(
                        "Held out:",
                        {k: v["pass_count"] for k, v in row["exam"].items()},
                        flush=True,
                    )
                if end in (total // 2, total):
                    save(
                        root / f"actor-{name}-{end:04d}.npz",
                        **{f"a{i}": v for i, v in enumerate(jax.tree.leaves(p))},
                    )
            row["next_level"] = level
            log.append(row)
            info = {
                "source": digest,
                "seed": args.seed,
                "jax": jax.__version__,
                "mujoco": mujoco.__version__,
                "device": str(jax.devices()[0]),
                "smoke": args.smoke,
                "arm": name,
                "history": log,
            }
            path = root / f"{name}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(info, indent=2, allow_nan=False))
            tmp.replace(path)
            save(
                checkpoint,
                history=json.dumps(log),
                **{
                    f"a{i}": v
                    for i, v in enumerate(jax.tree.leaves((p, opt, key, state)))
                },
            )
            publish()
        return stop - start

    fresh = 0
    for stop in range(interval, total + 1, interval):
        for name in arms:
            fresh += run(name, stop)
    for name in arms:
        row = json.loads((root / f"{name}.json").read_text())["history"][-1]
        if (
            row["updates"] != total
            or "exam" not in row
            or not (root / f"actor-{name}-{total:04d}.npz").exists()
        ):
            raise RuntimeError(f"Incomplete {name}")
    publish()
    print(
        f"Four learners verified. {fresh * n * frames:,} NEW PPO steps. Share {summary}",
        flush=True,
    )


def promote(level, flat):
    fraction = flat["pass_count"] / flat["starts"]
    if fraction >= 0.25:
        return min(1.0, level + 0.25)
    if fraction < 0.10:
        return max(0.0, level - 0.25)
    return level


if __name__ == "__main__":
    main()
