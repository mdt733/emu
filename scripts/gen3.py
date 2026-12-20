"""Paired Gen3 pilot. Run from a clean checkout with python -m scripts.gen3 run."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "showcase/champion.emupolicy"
WORLDS, FRAMES, ROUNDS = 384, 640, 10
ARMS = ("reset", "memory", "single")
SEEDS = (735, 736)
EXAM = 910038
CASES = (
    "flat",
    "stop_go",
    "bend",
    "grade",
    "up40",
    "up80",
    "down",
    "rolling",
    "rough",
    "push",
    "broken",
    "surprise",
)
SUMMARY = "EMU-gen3-summary.zip"


def routes(seed, n, single=False):
    """Return a fixed-shape physical course and a command schedule per world."""
    from emu.terrain_carpet_mjx import PROFILE_HALF

    rng = np.random.default_rng(seed)
    case = np.arange(n) % len(CASES)
    cmd = np.zeros((n, 3), np.float32)
    cmd[:, 0] = rng.uniform(0.30, 0.44, n)
    middle = cmd.copy()
    middle[case == 1] = 0
    middle[case == 2, 2] = rng.choice([-0.12, 0.12], (case == 2).sum())
    grade = np.zeros(n, np.float32)
    grade[case == 3] = 10
    grade[case >= 7] = rng.integers(3, 10, (case >= 7).sum())
    push = np.zeros(n, np.int32)
    push[case >= 9] = rng.choice([-1, 1], (case >= 9).sum())
    lips = np.zeros((n, 7), np.int32)
    lips[case == 4, 0] = 40
    lips[case == 5, 0] = 80
    lips[case == 6, 0] = -55
    for k, limit in enumerate((16, 35, 28, 48, 24), 7):
        mask = case == k
        lips[mask] = rng.integers(-limit, limit + 1, (mask.sum(), 7))
    # Tall ledge after two unremarkable steps. Reserve the tallest for the exam.
    lips[case == 11, 2] = 80 if seed == EXAM else 60
    if single:
        lips[:, 1:] = 0
    indices = np.clip(np.arange(-PROFILE_HALF, PROFILE_HALF), 0, 7)
    profile = np.pad(lips.cumsum(axis=1), ((0, 0), (1, 0)))[:, indices]
    return cmd, {
        "profile": profile.astype(np.float32) / 1000,
        "grade": grade,
        "group": np.arange(n, dtype=np.int32),
        "middle": middle,
        "push": push,
        "start": rng.integers(35, 310, n, dtype=np.int32),
        "approach": rng.uniform(0.14, 0.46, n).astype(np.float32),
    }


def build(n):
    from emu.policy_export import load_exported_actor_for_exam
    from emu.trails import trials
    from scripts.probes import evaluator

    actor = load_exported_actor_for_exam(BASE)
    return evaluator(
        *actor,
        np.zeros(n),
        np.zeros((n, 3)),
        trail_rows=trials(1)[:1] * n,
        return_matrix=True,
    )


def rollout(engine, seed, n, frames, adapter=None, single=False):
    import jax

    from emu.terrain_carpet_mjx import PROFILE_HALF

    fn, args = engine
    cmd, course = routes(seed, n, single)
    start = perf_counter()
    out = fn(
        *args,
        cmd,
        np.ones(n, bool),
        jax.random.PRNGKey(seed),
        frames,
        course=course,
        adapter=adapter,
    )
    jax.block_until_ready(out)
    seconds = perf_counter() - start
    if not np.allclose(
        out["actual_lip_m"], course["profile"][:, PROFILE_HALF + 1], atol=0.0005, rtol=0
    ):
        raise RuntimeError("Measured seam differs from requested course")
    return out, seconds


def save(path, weights, state, history):
    import jax

    arrays = jax.tree.leaves((weights, state))
    if not all(np.isfinite(x).all() for x in map(np.asarray, arrays)):
        raise RuntimeError("Non-finite training state")
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, *arrays, history=json.dumps(history, allow_nan=False))
    tmp.replace(path)


def restore(path, weights, state):
    import jax

    if not path.exists():
        return weights, state, []
    leaves, tree = jax.tree.flatten((weights, state))
    with np.load(path, allow_pickle=False) as z:
        arrays = [z[f"arr_{i}"] for i in range(len(leaves))]
        if any(
            a.shape != b.shape or a.dtype != b.dtype for a, b in zip(arrays, leaves)
        ):
            raise ValueError("Checkpoint incompatible")
        p, opt = tree.unflatten(arrays)
        return p, opt, json.loads(str(z["history"]))


def train(engine, root, arm, seed, n, frames, rounds):
    import jax

    from emu import gen3 as model

    name = f"{arm}-{seed}"
    path = root / (name + ".npz")
    p = model.init(jax.random.PRNGKey(seed))
    p, opt, history = restore(path, p, model.optimizer.init(p))
    remember = float(arm != "reset")
    print(f"{name} | {len(history)}/{rounds} PPO rounds already saved", flush=True)
    for i in range(len(history), rounds):
        birth = 10000 * seed + i
        noise, shuffle = jax.random.split(jax.random.PRNGKey(birth + 50000000))
        out, elapsed = rollout(
            engine, birth, n, frames, (p, remember, 1.0, noise), single=arm == "single"
        )
        batch = out["samples"]
        start = perf_counter()
        previous = p["head"][:, :6]
        p, opt, loss = model.update(p, opt, batch, remember, shuffle)
        loss = float(loss)
        update_time = perf_counter() - start
        delta = float(np.linalg.norm(p["head"][:, :6] - previous))
        valid = int(batch["live"].sum())
        if not delta > 0 or not valid:
            raise RuntimeError("No actor learning or no valid samples")
        history.append(
            {
                "name": name,
                "round": i + 1,
                "steps": n * frames,
                "valid": valid,
                "loss": loss,
                "actor_delta": delta,
                "simulation_s": elapsed,
                "update_s": update_time,
            }
        )
        save(path, p, opt, history)
        eta = (rounds - i - 1) * (elapsed + update_time) / 60
        print(
            f"{name} {i + 1}/{rounds} | {valid:,} live frames | actor Δ {delta:.5f}"
            f" | {n * frames / elapsed:,.0f} steps/s | arm ETA ~{eta:.1f} min",
            flush=True,
        )
    np.savez(
        root / (name + "-adapter.npz"),
        **p,
        remember=remember,
        base_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
    )
    return (p, remember, 0.0, jax.random.PRNGKey(0)), history


def scores(name, out):
    """Keep course outcomes separate from the first ledge and from route fidelity."""
    data = {k: np.asarray(v) for k, v in out.items() if k != "samples"}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Non-finite exam")
    rows = []
    for i, live in enumerate(data["survived"]):
        case = CASES[i % len(CASES)]
        good = bool(
            live
            and not data["trail_turn"][i]
            and data["mean_support"][i] >= 0.4
            and data["bad_contact_fraction"][i] <= 0.02
            and data["final2s_horizontal_speed_mps"][i] >= 0.12
        )
        # A commanded pause consumes a third of the walk. Judge the three
        # requested motions directly so ignoring the stop cannot win on distance.
        mission = data["trail_x"][i] >= 3.4
        if case == "stop_go":
            mission = (
                data["transition_initial_vx_mps"][i] >= 0.15
                and data["transition_stop_speed_mps"][i] <= 0.10
                and data["transition_final_vx_mps"][i] >= 0.15
            )
        rows.append(
            {
                "model": name,
                "case": case,
                "world": i,
                "survived": int(live),
                "finish": int(good and mission),
                "initial_vx": float(data["transition_initial_vx_mps"][i])
                if live
                else None,
                "final_vx": float(data["transition_final_vx_mps"][i]) if live else None,
                "walkaway": int(data["walkaway_supported"][i]),
                "turned": int(data["trail_turn"][i]),
                "frames": int(data["first_life_frames"][i]),
                "peak_m": float(data["best_forward_progress_m"][i]),
                "end_x": float(data["trail_x"][i]) if live else None,
                "offset_m": abs(float(data["trail_y"][i])) if live else None,
                "speed_mae": float(data["speed_mae_mps"][i]),
                "yaw_mae": float(data["yaw_mae_rad_s"][i]),
                "stop_speed": float(data["transition_stop_speed_mps"][i])
                if live and case == "stop_go"
                else None,
                "work_j": float(data["positive_servo_shaft_work_j"][i]),
                "slip": float(data["mean_stance_slip_proxy"][i]),
            }
        )
    return rows


def describe(rows, baseline):
    def avg(k, subset=rows):
        vals = [r[k] for r in subset if r[k] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    if [r["world"] for r in rows] != [r["world"] for r in baseline]:
        raise ValueError("Mismatched exams")
    diff = [a["finish"] - b["finish"] for a, b in zip(rows, baseline)]
    return {
        "model": rows[0]["model"],
        "n": len(rows),
        "finished": sum(r["finish"] for r in rows),
        "gained": diff.count(1),
        "lost": diff.count(-1),
        "survived": sum(r["survived"] for r in rows),
        "up80_walkaway": sum(r["walkaway"] for r in rows if r["case"] == "up80"),
        "up80_trials": sum(r["case"] == "up80" for r in rows),
        "offset_m": avg("offset_m"),
        "peak_m": avg("peak_m"),
        "speed_mae": avg("speed_mae"),
        "yaw_mae": avg("yaw_mae"),
        "stop_speed": avg("stop_speed", [r for r in rows if r["case"] == "stop_go"]),
        "work_j": avg("work_j"),
        "slip": avg("slip"),
    }


def situations(records, baseline):
    """Each scenario gets its own paired count so averages cannot hide regressions."""
    result = []
    for case in CASES:
        reference = [r for r in baseline if r["case"] == case]
        for name in dict.fromkeys(r["model"] for r in records):
            rows = [r for r in records if r["case"] == case and r["model"] == name]
            result.append({"case": case, **describe(rows, reference)})
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def study(root, revision, smoke):
    import jax

    from emu import gen3 as model

    n, frames, rounds = (12, 32, 1) if smoke else (WORLDS, FRAMES, ROUNDS)
    seeds = SEEDS[:1] if smoke else SEEDS
    budget = n * frames * rounds * len(ARMS) * len(seeds)
    print(f"Gen3 {revision} | {budget:,} scheduled training steps | {root}", flush=True)
    print("Building MJX and warming both kernels. No PPO updates yet.", flush=True)
    engine = build(n)
    key = jax.random.PRNGKey(0)
    zero = (model.init(key), 1.0, 0.0, key)
    for label, adapter in (("Coach", None), ("GRU", zero)):
        print(f"Compiling {label} rollout...", flush=True)
        rollout(engine, 810, n, frames, adapter)
    _, single_s = rollout(engine, 811, n, frames, single=True)
    _, route_s = rollout(engine, 811, n, frames)
    _, recurrent_s = rollout(engine, 811, n, frames, zero)
    rate = route_s / recurrent_s
    timing = {
        "single_s": single_s,
        "route_s": route_s,
        "recurrent_s": recurrent_s,
        "relative_rate": rate,
        "meets_target": rate >= 0.85,
    }
    print(
        f"Warm steps/s | single {n * frames / single_s:,.0f} | mixed {n * frames / route_s:,.0f}"
        f" | mixed + memory collection {n * frames / recurrent_s:,.0f} ({rate:.1%})",
        flush=True,
    )
    if rate < 0.85:
        print("Throughput below 85% target. Continuing pilot and recording the miss.")
    out, _ = rollout(engine, EXAM, n, frames)
    baseline = scores("Coach-735", out)
    print(f"Coach-735 | finished {sum(r['finish'] for r in baseline)}/{n}", flush=True)
    records = baseline.copy()
    summaries = [describe(baseline, baseline)]
    log = []
    previous = 0
    for seed in seeds:
        for arm in ARMS:
            path = root / f"{arm}-{seed}.npz"
            if path.exists():
                with np.load(path) as z:
                    previous += len(json.loads(str(z["history"])))
            adapter, history = train(engine, root, arm, seed, n, frames, rounds)
            log.extend(history)
            variants = {f"{arm}-{seed}": adapter}
            if arm == "memory":
                variants[f"memory-{seed}-erased"] = (adapter[0], 0.0, 0.0, key)
            for name, candidate in variants.items():
                out, _ = rollout(engine, EXAM, n, frames, candidate)
                rows = scores(name, out)
                records.extend(rows)
                result = describe(rows, baseline)
                summaries.append(result)
                print(
                    f"{name} | finished {result['finished']}/{n}"
                    f" | gained {result['gained']} lost {result['lost']} vs Coach",
                    flush=True,
                )
    if sum(r["steps"] for r in log) != budget:
        raise RuntimeError("Incomplete training ledger")
    report = {
        "revision": revision,
        "smoke": smoke,
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "base_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
        "steps": budget,
        "valid": sum(r["valid"] for r in log),
        "timing": timing,
        "exam_seed": EXAM,
        "summaries": summaries,
    }
    folder = root / "SEND-THIS"
    folder.mkdir(exist_ok=True)
    write_csv(root / "training.csv", log)
    write_csv(root / "exam.csv", records)
    write_csv(root / "comparison.csv", summaries)
    write_csv(root / "situations.csv", situations(records, baseline))
    (root / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    archive = folder / SUMMARY
    tmp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for file in (
            "training.csv",
            "exam.csv",
            "comparison.csv",
            "situations.csv",
            "results.json",
        ):
            z.write(root / file, file)
        for arm in ARMS:
            for seed in seeds:
                file = f"{arm}-{seed}-adapter.npz"
                z.write(root / file, file)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise RuntimeError("ZIP verification failed")
    tmp.replace(archive)
    print(
        f"Verified {len(log)} rounds | {budget:,} steps ({report['valid']:,} live)"
        f" | {(len(log) - previous) * n * frames:,} new this invocation"
    )
    print(f"Results verified | {archive} ({archive.stat().st_size:,} bytes)")


def completed(root, revision):
    archive = root / "SEND-THIS" / SUMMARY
    if not archive.exists():
        return False
    with zipfile.ZipFile(archive) as z:
        report = json.loads(z.read("results.json"))
        expected = WORLDS * FRAMES * ROUNDS * len(ARMS) * len(SEEDS)
        files = {"training.csv", "exam.csv", "comparison.csv", "situations.csv"}
        files.update(f"{arm}-{seed}-adapter.npz" for arm in ARMS for seed in SEEDS)
        if (
            report["revision"] != revision
            or report["steps"] != expected
            or report["smoke"]
            or not files.issubset(z.namelist())
            or z.testzip()
        ):
            raise RuntimeError(f"Conflicting results in {archive}")
    print(f"Already complete | {expected:,} steps verified | zero new training")
    print(f"Results verified | {archive} ({archive.stat().st_size:,} bytes)")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "smoke", "run"))
    mode = parser.parse_args().mode
    os.chdir(ROOT)
    if mode == "plan":
        print(
            f"{ARMS} × {SEEDS} × {ROUNDS} rounds × {WORLDS} worlds × {FRAMES} frames"
            f" = {len(ARMS) * len(SEEDS) * ROUNDS * WORLDS * FRAMES:,} steps. Plan only."
        )
        return
    smoke = mode == "smoke"
    if not smoke and subprocess.check_output(["git", "status", "--porcelain"]):
        parser.error("GPU studies require a clean checkout")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    root = Path.home() / "emu-data/studies" / f"gen3-{revision[:12]}"
    if not smoke and completed(root, revision):
        return
    if smoke:
        import tempfile

        root = Path(tempfile.mkdtemp(prefix="emu-smoke-"))
        print("CPU wiring check only. Ignore route scores at 32 frames.")
    os.environ.update(
        EMU_PHYSICAL_PROFILE="h40-spring-only", XLA_PYTHON_CLIENT_PREALLOCATE="false"
    )
    lock = Path.home() / ".local/share/emu-studio/gpu.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as guard:
        if not smoke:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from emu.ppo import configure_jax, require_backend

        configure_jax("cpu" if smoke else "cuda")
        require_backend(smoke)
        root.mkdir(parents=True, exist_ok=True)
        study(root, revision, smoke)


if __name__ == "__main__":
    main()
