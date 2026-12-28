"""Continue the selected Preview actor with matched changes to the school."""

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
import pace
import world
from train import save
from world import LIFE

PARENT = "d48afd7fdc556e1a82d4d037d4728e79ca15c43adb45732da3d5c1d066409711"
# torque penalty, imperfect preview, roll slew penalty, slow context
ARMS = {
    "control": (0, 0, 0, 0),
    "economy": (1, 0, 0, 0),
    "sensor": (0, 1, 0, 0),
    "combined": (1, 1, 0, 0),
    "roll": (1, 1, 1, 0),
    "context": (1, 1, 0, 1),
}
TASKS = pace.LABELS + ["rise10", "stairs", "restart", "fast30"]
MOTORS = ["L_roll", "L_pitch", "L_knee", "R_roll", "R_pitch", "R_knee"]
# Track 0:12 follows Pace. Additional columns are local to this experiment.
COST, NOISE, ROLL, MEM, TASK, COMMAND, SALT = range(12, 19)
DELAY = slice(19, 23)
READING = slice(23, 27)
CONTEXT = slice(27, 35)


def parent(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != PARENT:
        raise ValueError("Expected the original Pace best-preview.npz")
    base = pace.extend(learn.init(jax.random.PRNGKey(0)))
    with np.load(path, allow_pickle=False) as a:
        p = jax.tree.structure(base).unflatten(
            [j.asarray(a[f"a{i}"]) for i in range(13)]
        )

    def pad(net):
        w, b = net[0]
        return [(j.pad(w, ((0, 8), (0, 0))), b), *net[1:]]

    return pad(p[0]), pad(p[1]), p[2]


def preview(r):
    t = r.track
    x = r.q[0] + j.arange(5) * 0.04
    c = j.cos(t[1])
    idx = j.sum(x[:, None] / c >= t[2] + world.CUTS, axis=1)
    z = x * j.tan(t[1]) + t[4:9][idx] / c
    return (z[1:] - z[0]) * 100


def birth(key, plan, exam):
    pace_level, terrain, cost, noise, roll, mem = plan
    u = jax.random.uniform(jax.random.fold_in(key, 789), (6,))
    task = j.where(exam >= 0, exam, j.where(u[0] < 0.24, 1, j.int32(u[1] * 16)))
    kind = j.array([1, 1, 1, 4, 5, 5, 7, 2, 3, 1, 8, 0, 6, 5, 1, 1])[task]
    level = j.where(exam >= 0, 1.0, terrain * (0.25 + 0.75 * u[2]))
    difficulty = (
        level
        * j.array([1, 1, 1, 1, 0.5, 1, 0.5, 0.4, 0.4, 1, 0.6, 1, 10 / 12, 1, 1, 1])[
            task
        ]
    )
    r = world.reset(key, difficulty, kind)
    target = j.where(
        exam >= 0,
        j.where(
            task == 0, 0.15, j.where(task == 2, 0.24, j.where(task == 15, 0.30, 0.20))
        ),
        0.12 + u[3] * (0.08 + 0.12 * pace_level),
    )
    target = j.where(task == 11, 0.0, target)
    # Three consecutive rises 16 cm apart. Last pad extends the landing.
    track = j.where(
        task == 13,
        r.track.at[5:9].set(j.array([1.0, 2.0, 3.0, 3.0]) * 0.005 * level),
        r.track,
    )
    kick = j.where(task == 9, j.where(u[4] > 0.5, 1.0, -1.0) * 0.05 * level, 0.0)
    trim = 0.1 * j.clip((target - 0.15) / 0.05, 0.0, 1.0)
    t = j.concatenate(
        (
            track.at[0].set(target),
            j.array([trim, kick, 1.0, cost, noise, roll, mem, task, target, u[5]]),
            j.zeros(16),
        )
    )
    r = r._replace(track=t)
    initial = preview(r)
    r = r._replace(track=t.at[DELAY].set(initial).at[READING].set(initial))
    return r._replace(history=j.tile(world.observe(r), 4))


def inputs(s):
    ideal = jax.vmap(preview)(s)
    t = s.track
    packet = j.where(t[:, NOISE, None] > 0, t[:, READING], ideal)
    return j.concatenate([s.history, packet, t[:, CONTEXT] * t[:, MEM, None]], 1)


def transition(springs=None):
    advance = world.make_step(instrument=True, springs=springs)

    def step(r, a, rhythm):
        t = r.track
        nxt, base, done, fall, load = advance(r, a, rhythm)
        # At age k+1 the observation contains the sample from k-1, delayed 40 ms.
        key = jax.random.fold_in(jax.random.PRNGKey(j.int32(t[SALT] * 1e7)), nxt.age)
        u = jax.random.uniform(key, (5,))
        noisy = j.where(
            u[4] < 0.08, j.zeros(4), j.round(t[DELAY] * 10 + 2 * u[:4] - 1) / 10
        )
        signals = j.concatenate(
            [nxt.v[:3] * 2, nxt.v[3:6] / 5, nxt.contacts.astype(float)]
        )
        t = t.at[READING].set(noisy).at[DELAY].set(preview(r))
        t = t.at[CONTEXT].set(0.95 * t[CONTEXT] + 0.05 * j.clip(signals, -4, 4))
        pause = (t[TASK] == 14) & (nxt.age >= 100) & (nxt.age < 200)
        t = t.at[0].set(j.where(pause, 0.0, t[COMMAND]))
        nxt = nxt._replace(track=t)
        nxt = nxt._replace(history=nxt.history.at[-3].set(t[0] * 5))
        return nxt, base, done, fall, load

    return step


def reward(old, new, base, fall, load):
    mean_square = load[:, 0] / 10
    duty = load[:, 1] / 10
    gain = j.where(
        old.track[:, 0] > 0, 65 * j.clip(new.frontier - old.frontier, 0.0, 0.07), 0.0
    )
    peak = j.max(mean_square, axis=1)
    effort = 0.055 * j.mean(mean_square, 1) + 0.065 * j.mean(duty, 1) + 0.015 * peak
    stop = j.where(
        old.track[:, 0] == 0, 0.55 * j.exp(-80 * j.sum(new.v[:, :2] ** 2, 1)), 0.0
    )
    # Charge sharp roll corrections without changing the deployed servo loop.
    roll_delta = (new.action[:, ::3] - old.action[:, ::3]) / 0.10
    base = base - old.track[:, ROLL] * 0.10 * j.mean(roll_delta**2, axis=1)
    return j.where(
        fall,
        -3.0,
        base
        + gain
        + stop
        - 0.025 * j.maximum(j.sqrt(peak) - 1, 0.0) ** 2
        - old.track[:, COST] * effort,
    )


def engine(n, frames):
    return learn.engine(
        n,
        frames,
        birth=birth,
        trainer=pace.TRAINER,
        shaping=reward,
        inputs=inputs,
        transition=transition(),
    )


def motor_report(load, alive):
    # Shape [frames, worlds, (sum of squared ratios, ticks over rated, joules), motor].
    sums = np.where(alive[:, :, None, None], load, 0.0).sum((0, 1), dtype=float)
    rms = np.sqrt(sums[0] / (10 * alive.sum()))
    duty = sums[1] / (10 * alive.sum())
    return {
        "rms": rms.round(4).tolist(),
        "over": duty.round(4).tolist(),
        "abs_work_J_per_start": (sums[2] / alive.shape[1]).round(5).tolist(),
    }


def evaluate(p, env, n, frames, settings, seed, noisy):
    collect, _, births = env
    cost, _, roll, mem = settings
    plan = j.array([1.0, 1.0, cost, noisy, roll, mem], dtype=j.float32)
    key = jax.random.PRNGKey(seed)
    state = births(jax.random.split(key, n), plan, j.arange(n) % len(TASKS))
    targets = np.asarray(state.track[:, 0])
    rows = []
    for _ in range((LIFE + frames - 1) // frames):
        state, (_, metrics) = collect(p, state, key, plan, j.bool_(True), j.float32(1))
        rows.append(jax.device_get(metrics))
    done, fall, x, both, touch, load, y, feet = [
        np.concatenate(a)[:LIFE] for a in zip(*rows)
    ]
    return grade(state, targets, (done, fall, x, both, touch, load, y, feet))


def grade(state, targets, rows):
    done, fall, x, both, touch, load, y, feet = rows
    n = len(targets)
    alive = np.cumsum(done, axis=0) - done == 0
    survive = alive[-1] & ~(alive & fall).any(0)
    gait = (((~touch[:-1]) & touch[1:]).sum(0) >= 2).all(1) & (
        ((touch & ~touch[:, :, ::-1]).sum(0) >= 5).all(1)
    )
    moving = (x[-1] - x[-51] > 0.055) & (touch[-50:].any(2).mean(0) > 0.35)
    walk = survive & gait & moving & both[-1] & (feet[-1] > 0.48) & (x[-1] > 0.65)
    stairs = np.arange(n) % 16 == 13
    walk &= ~stairs | (feet[-1] > np.asarray(state.track[:, 2]) + 0.42)
    speed = np.where(walk, np.minimum(x[-1], feet[-1]) / 7, 0.0)
    passed = walk & (speed >= 0.75 * targets)
    stand = targets == 0
    passed[stand] = (survive & (np.max(np.hypot(x, y), axis=0) < 0.08))[stand]
    restart = np.arange(n) % 16 == 14
    drift = np.hypot(x[119:200] - x[119], y[119:200] - y[119]).max(0)
    passed[restart] = (
        walk & (x[99] > 0.14) & (drift < 0.08) & (x[-1] - x[199] > 0.28)
    )[restart]
    report = {}
    for i, label in enumerate(TASKS):
        k = slice(i, None, len(TASKS))
        report[label] = {
            "n": len(speed[k]),
            "survive": int(survive[k].sum()),
            "walk": int(walk[k].sum()),
            "pass": int(passed[k].sum()),
            "mean_mps": round(float(speed[k].mean()), 5),
            "motors": motor_report(load[:, k], alive[:, k]),
        }
    return report


def fraction(report, keys, metric="pass"):
    return float(np.mean([report[k][metric] / report[k]["n"] for k in keys]))


TRAIL = TASKS[3:11] + ["rise10", "stairs"]


def score(report):
    flat = fraction(report, ["flat15", "flat20", "flat24", "fast30"])
    trail = fraction(report, TRAIL)
    control = fraction(report, ["stand", "restart"])
    load = np.mean(
        [max(report[k]["motors"]["rms"]) for k in ["flat20", "flat24", "rough"]]
    )
    return float(0.35 * flat + 0.5 * trail + 0.15 * control - 0.06 * max(0.0, load - 1))


def advance(plan, report):
    speed, terrain, *rest = plan
    fast = fraction(report, ["flat24", "fast30"], "walk")
    trail = fraction(report, TRAIL, "walk")
    return [
        float(np.clip(speed + (0.10 if fast >= 0.7 else -0.08), 0.2, 1)),
        float(np.clip(terrain + (0.08 if trail >= 0.35 else -0.06), 0.4, 1)),
        *rest,
    ]


def main():
    base = Path.home() / "emu-data/studies"
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--parent",
        type=Path,
        default=base / "pace-gpu-c5d05239e865/best-preview.npz",
    )
    cli.add_argument("--out", type=Path, default=base)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if not args.smoke and jax.default_backend() != "gpu":
        raise SystemExit("JAX GPU required for the full study.")
    if not args.parent.is_file():
        raise SystemExit(
            f"Missing {args.parent}. Restore best-preview.npz from Pace-results.zip."
        )
    original = parent(args.parent)
    here = Path(__file__).parent
    sha = hashlib.sha256(
        b"".join(
            (here / f).read_bytes()
            for f in (
                "bench.py",
                "world.py",
                "learn.py",
                "train.py",
                "pace.py",
                "endurance.py",
            )
        )
    ).hexdigest()
    root = args.out / f"endurance-{'smoke' if args.smoke else 'gpu'}-{sha[:12]}"
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    n, frames, rounds, period, block = (
        (16, 32, 1, 2, 2) if args.smoke else (576, 64, 12, 256, 32)
    )
    arms = ARMS
    print(
        root,
        jax.devices(),
        f"{len(arms) * n * frames * rounds * period:,} planned PPO steps. Parent verified. Compiling and examining.",
        flush=True,
    )
    env = engine(n, frames)
    collect, update, births = env

    def assess(p, settings):
        return {
            name: evaluate(p, env, n, frames, settings, 82042, noisy)
            for noisy, name in enumerate(["ideal", "delayed"])
        }

    def publish():
        with zipfile.ZipFile(root / "pack.tmp", "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.glob("*.json")) + sorted(root.glob("best-*.npz")):
                z.write(f, f.name)
        (root / "pack.tmp").replace(root / "Endurance-results.zip")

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
                "motor_order": MOTORS,
                "arms": ARMS,
                "preview": assess(original, ARMS["control"]),
            },
        )

    def run(name, stop):
        settings = arms[name]
        plan = [0.55, 0.60, *settings]
        p = best = original
        key, sub = jax.random.split(jax.random.PRNGKey(811))
        state = births(jax.random.split(sub, n), j.array(plan), j.full(n, -1))
        opt = pace.TRAINER.init(p)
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
                report = evaluate(p, env, n, frames, settings, 19071, 1.0)
                row["probe"] = report
                row["score"] = score(report)
                if row["score"] > max(
                    (r.get("score", -99) for r in history), default=-99
                ):
                    best = p
                plan = advance(plan, report)
                print(
                    "Delayed preview | flat20 walks",
                    report["flat20"]["walk"],
                    "rough",
                    report["rough"]["walk"],
                    "score",
                    row["score"],
                    flush=True,
                )
            row["next"] = plan
            history.append(row)
            if end == rounds * period:
                row["held_out"] = assess(best, settings)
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
        f"{fresh * n * frames:,} NEW PPO steps. Six arms verified. Share",
        root / "Endurance-results.zip",
    )


if __name__ == "__main__":
    main()
