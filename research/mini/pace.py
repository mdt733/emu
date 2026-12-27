"""Round Rhythm continuation. No shoe geometry, body or motor changes."""

import argparse
import fcntl
import hashlib
import json
import time
import zipfile
from pathlib import Path

import jax
import jax.numpy as j
import learn
import numpy as np
import optax
from train import save
from world import LIFE, observe, reset

PARENT = "f4f7bce7e1544a218a17bb306456ded442c3e591067354b95e6c85b648fa5acf"
LABELS = [
    "flat15",
    "flat20",
    "flat24",
    "rough",
    "rise3",
    "rise6",
    "drop4",
    "up2",
    "down2",
    "kick",
    "mixed",
    "stand",
]
TRAINER = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(5e-5, eps=1e-5))


def parent(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != PARENT:
        raise ValueError(
            f"Wrong parent at {path}. Expected Round Rhythm 2048, seed 1701."
        )
    tree = jax.tree.structure(learn.init(jax.random.PRNGKey(0)))
    with np.load(path, allow_pickle=False) as f:
        return tree.unflatten([j.asarray(f[f"a{i}"]) for i in range(tree.num_leaves)])


def birth(key, plan, exam):
    # Identical exam starts across arms, independent of the teacher.
    pace, terrain, trim, vision, fast = plan
    u = jax.random.uniform(jax.random.fold_in(key, 33), (6,))
    task = j.where(
        exam >= 0,
        exam,
        j.where(u[0] < 0.06, 11, j.where(u[1] < 0.42, 1, 3 + j.int32(8 * u[2]))),
    )
    kind = j.array([1, 1, 1, 4, 5, 5, 7, 2, 3, 1, 8, 0])[task]
    difficulty = j.array([1, 1, 1, 1, 0.5, 1, 0.5, 0.4, 0.4, 1, 0.6, 1])[task]
    difficulty *= j.where(exam >= 0, 1.0, terrain * (0.3 + 0.7 * u[3]))
    r = reset(key, difficulty, kind)
    speed = j.where(
        task == 11,
        0.0,
        j.where(
            exam >= 0,
            j.where(
                task == 1,
                0.20,
                j.where(task == 2, 0.24, j.where((task >= 3) & (fast > 0), 0.20, 0.15)),
            ),
            0.12 + u[4] * (0.05 + 0.09 * pace),
        ),
    )
    kick = j.where(task == 9, j.where(u[5] < 0.5, -1.0, 1.0) * 0.05 * difficulty, 0.0)
    # Apply the shorter hip sweep only at higher requested speeds.
    adjust = trim * j.clip((speed - 0.15) / 0.05, 0.0, 1.0)
    t = j.concatenate((r.track.at[0].set(speed), j.array([adjust, kick, vision])))
    r = r._replace(track=t)
    return r._replace(history=j.tile(observe(r), 4))


def reward(old, new, reward, fall, load):
    # Credit shared landing progress, limit repeated overload and discourage coasting.
    delta = j.clip(new.frontier - old.frontier, 0, 0.07)
    moving = old.track[:, 0] > 0
    gain = j.where(moving, 65 * delta, 0.0)
    return j.where(fall, -3.0, reward + gain - 0.025 * j.maximum(load - 1.0, 0.0) ** 2)


def exam(p, env, n, frames, trim, seed, vision=0.0, fast=0.0):
    collect, _, births = env
    key = jax.random.PRNGKey(seed)
    plan = j.array([1.0, 1.0, trim, vision, fast], dtype=j.float32)
    state = births(jax.random.split(key, n), plan, j.arange(n) % len(LABELS))
    targets = np.asarray(state.track[:, 0])
    rows = []
    for _ in range((LIFE + frames - 1) // frames):
        state, (_, metrics) = collect(p, state, key, plan, j.bool_(True), j.float32(1))
        rows.append(jax.device_get(metrics))
    done, fall, x, both, touch, load, y, feet = [
        np.concatenate(a)[:LIFE] for a in zip(*rows)
    ]
    alive = np.cumsum(done, axis=0) - done == 0
    survived = alive[-1] & ~(alive & fall).any(0)
    independent = ((touch & ~touch[:, :, ::-1]).sum(0) >= 5).all(1)
    gait = independent & (((~touch[:-1]) & touch[1:]).sum(0) >= 2).all(1)
    moving = (x[-1] - x[-51] > 0.055) & (touch[-50:].any(2).mean(0) > 0.35)
    walks = survived & gait & moving & both[-1] & (feet[-1] > 0.48) & (x[-1] > 0.65)
    speed = np.where(walks, np.minimum(x[-1], feet[-1]) / 7, 0.0)
    passed = walks & (speed >= 0.75 * targets)
    passed[targets == 0] = (survived & (np.max(np.hypot(x, y), axis=0) < 0.08))[
        targets == 0
    ]
    report = {}
    for i, label in enumerate(LABELS):
        k = slice(i, None, len(LABELS))
        report[label] = {
            "n": len(speed[k]),
            "survive": int(survived[k].sum()),
            "walk": int(walks[k].sum()),
            "pass": int(passed[k].sum()),
            "mean_mps": round(float(speed[k].mean()), 5),
            "over": round(
                float((alive[:, k] & (load[:, k] > 1)).sum() / alive[:, k].sum()), 4
            ),
            "peak_rms_ratio": round(
                float(
                    np.sqrt(
                        np.where(alive[:, k], load[:, k] ** 2, 0.0).sum()
                        / alive[:, k].sum()
                    )
                ),
                4,
            ),
        }
    return report


def inputs(state):
    # Ideal gravity-aligned forward ground samples, in 10 mm units.
    # The old actor initially ignores all four extra channels.
    def sample(r):
        t = r.track
        x = r.q[0] + j.array([0.0, 0.04, 0.08, 0.12, 0.16])
        c = j.cos(t[1])
        idx = j.sum(x[:, None] / c >= t[2] + j.array([0.0, 0.16, 0.32, 0.48]), axis=1)
        z = x * j.tan(t[1]) + t[4:9][idx] / c
        return (z[1:] - z[0]) * 100 * t[11]

    return j.concatenate((state.history, jax.vmap(sample)(state)), axis=1)


def extend(p):
    def pad(net):
        w, b = net[0]
        return [(j.pad(w, ((0, 4), (0, 0))), b), *net[1:]]

    return pad(p[0]), pad(p[1]), p[2]


def score(report):
    # Use only development trials to choose snapshots. Protect established flat gait.
    flat = np.mean([report[k]["mean_mps"] for k in LABELS[:3]])
    trail = np.mean([report[k]["mean_mps"] for k in LABELS[3:-1]])
    load = np.mean([report[k]["peak_rms_ratio"] for k in LABELS[:-1]])
    return float(
        flat
        + 1.5 * trail
        - 0.02 * load
        - 0.1 * (1 - report["flat15"]["walk"] / report["flat15"]["n"])
    )


def advance(plan, report):
    pace, terrain, trim, vision, fast = plan

    def fraction(k):
        return report[k]["walk"] / report[k]["n"]

    pace = np.clip(pace + (0.15 if fraction("flat20") >= 0.75 else -0.1), 0.15, 1)
    trail = np.mean([fraction(k) for k in LABELS[3:-1]])
    terrain = np.clip(terrain + (0.12 if trail >= 0.15 else -0.05), 0.18, 1.0)
    return [float(pace), float(terrain), trim, vision, fast]


def main():
    base = Path.home() / "emu-data/studies"
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--parent",
        type=Path,
        default=base / "mini-gpu-1701-0776215ff0ed/actor-round-rhythm-2048.npz",
    )
    cli.add_argument("--out", type=Path, default=base)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if not args.smoke and jax.default_backend() != "gpu":
        raise SystemExit("JAX GPU required for the full study.")
    if not args.parent.is_file():
        raise SystemExit(
            f"Missing {args.parent}. Restore actor-round-rhythm-2048.npz from the previous Mini-results.zip."
        )
    original = extend(parent(args.parent))
    here = Path(__file__).parent
    sha = hashlib.sha256(
        b"".join(
            (here / f).read_bytes()
            for f in ("bench.py", "world.py", "learn.py", "train.py", "pace.py")
        )
    ).hexdigest()
    root = args.out / f"pace-{'smoke' if args.smoke else 'gpu'}-{sha[:12]}"
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    n, frames, rounds, period, block = (
        (12, 4, 1, 2, 2) if args.smoke else (576, 64, 8, 256, 32)
    )
    arms = {
        "original-sweep": (0.0, 0.0),
        "short-sweep": (0.10, 0.0),
        "preview": (0.10, 1.0),
    }
    print(
        root,
        jax.devices(),
        f"{len(arms) * n * frames * rounds * period:,} planned PPO steps. Parent verified. Compiling and examining.",
        flush=True,
    )
    env = learn.engine(
        n, frames, birth=birth, trainer=TRAINER, shaping=reward, inputs=inputs
    )
    collect, update, births = env

    def assess(p, trim, vision):
        return {
            name: exam(p, env, n, frames, trim, 32193, vision, fast)
            for fast, name in enumerate(["normal", "fast"])
        }

    def publish():
        with zipfile.ZipFile(root / "pack.tmp", "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.glob("*.json")) + sorted(root.glob("best-*.npz")):
                z.write(f, f.name)
        (root / "pack.tmp").replace(root / "Pace-results.zip")

    def write(name, info):
        tmp = root / "report.tmp"
        tmp.write_text(json.dumps(info, indent=2, allow_nan=False))
        tmp.replace(root / (name + ".json"))
        publish()

    if not (root / "baseline.json").exists():
        write(
            "baseline",
            {
                "source": sha,
                "parent": PARENT,
                "smoke": args.smoke,
                "device": str(jax.devices()[0]),
                "original": assess(original, 0.0, 0.0),
                "trim_only": assess(original, 0.10, 0.0),
            },
        )

    def run(name, stop):
        trim, vision = arms[name]
        plan = [0.45, 0.35, trim, vision, 0.0]
        p = best = original
        key, sub = jax.random.split(jax.random.PRNGKey(811))
        state = births(jax.random.split(sub, n), j.array(plan), j.full(n, -1))
        opt = TRAINER.init(p)
        tree = jax.tree.structure((p, best, opt, key, state))
        history = []
        ck = root / (name + ".npz")
        if ck.exists():
            with np.load(ck, allow_pickle=False) as a:
                p, best, opt, key, state = tree.unflatten(
                    [j.asarray(a[f"a{i}"]) for i in range(tree.num_leaves)]
                )
                history = json.loads(str(a["history"]))
                plan = history[-1]["next"]
        start = len(history) * block
        if int(opt[1][0].count) != 16 * start:
            raise RuntimeError("Optimizer and progress disagree")
        if start >= stop:
            return 0
        for i in range(start, stop, block):
            tic = time.monotonic()
            old = p[0][-1][0]
            metrics = []
            for _ in range(block):
                key, a, b = jax.random.split(key, 3)
                state, (batch, out) = collect(
                    p, state, a, j.array(plan), j.bool_(False), j.float32(1)
                )
                p, opt, stats = update(p, opt, b, state, batch, out[0])
                metrics.append(stats)
            change = float(j.linalg.norm(p[0][-1][0] - old))
            stats = np.asarray(j.stack(metrics))
            if not np.isfinite(stats).all() or not np.isfinite(change) or change <= 0:
                raise RuntimeError("Invalid update. Retaining previous checkpoint.")
            end = i + block
            rate = n * frames * block / (time.monotonic() - tic)
            row = {
                "updates": end,
                "plan": plan,
                "actor_delta": change,
                "rate": rate,
                "reward": float(stats[:, 1].mean()),
            }
            print(
                f"{name} {end * n * frames:,} steps | pace {plan[0]:.0%} relief {plan[1]:.0%} | Δ {change:.4f} | {rate:,.0f}/s | {(stop - end) * n * frames / rate / 60:.1f} min to probe",
                flush=True,
            )
            if end % period == 0:
                report = exam(p, env, n, frames, trim, 8772, vision, 1.0)
                row["probe"] = report
                row["score"] = score(report)
                if row["score"] > max(
                    (r.get("score", -99) for r in history), default=-99
                ):
                    best = p
                plan = advance(plan, report)
                print(
                    "Development flat20",
                    report["flat20"],
                    "rough",
                    report["rough"],
                    flush=True,
                )
            row["next"] = plan
            history.append(row)
            if end == rounds * period:
                row["held_out"] = assess(best, trim, vision)
            if end % period == 0:
                save(
                    root / f"best-{name}.npz",
                    **{f"a{k}": v for k, v in enumerate(jax.tree.leaves(best))},
                )
            write(name, history)
            save(
                ck,
                history=json.dumps(history),
                **{
                    f"a{k}": v
                    for k, v in enumerate(jax.tree.leaves((p, best, opt, key, state)))
                },
            )
        return stop - start

    fresh = 0
    for i in range(1, rounds + 1):
        for name in arms:
            fresh += run(name, i * period)
    for name in arms:
        log = json.loads((root / (name + ".json")).read_text())
        if "held_out" not in log[-1] or not (root / f"best-{name}.npz").exists():
            raise RuntimeError(name)
    publish()
    print(
        f"{fresh * n * frames:,} NEW PPO steps. Three arms verified. Share",
        root / "Pace-results.zip",
    )


if __name__ == "__main__":
    main()
