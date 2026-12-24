"""Overnight Gen3 study. Run from a clean checkout with python -m scripts.gen3 run."""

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
WORLDS, UPDATES = 1024, 16
BLOCK = WORLDS * 64 * UPDATES
EXAM_WORLDS, FRAMES = 384, 640
SECONDS = 8 * 3600
MAX_STEPS = 210_000_000
ROSTER = ("reference-735", "free-735", "free-1701")
LIMITS_MM = (-120, -90, -70, 80, 90, 100, 110, 115, 130, 150, 170, 190)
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


def routes(seed, n):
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
    lips[case == 11, 2] = 80
    indices = np.clip(np.arange(-PROFILE_HALF, PROFILE_HALF), 0, 7)
    profile = np.pad(lips.cumsum(axis=1), ((0, 0), (1, 0)))[:, indices]
    start = rng.integers(35, 310, n, dtype=np.int32)
    approach = rng.uniform(0.14, 0.46, n).astype(np.float32)
    final = cmd.copy()
    # A bend followed by countersteering. On the test panel the shove
    # arrives later and the turn is sharper than in practice.
    mask = (case == 8) | (case == 9)
    middle[mask, 2] = rng.choice([-1, 1], mask.sum()) * 0.16
    final[mask, 2] = -middle[mask, 2]
    middle[mask, 0] *= 0.75
    start[case == 9] = rng.integers(330, 470, (case == 9).sum())
    return cmd, {
        "final": final,
        "profile": profile.astype(np.float32) / 1000,
        "grade": grade,
        "group": np.arange(n, dtype=np.int32),
        "middle": middle,
        "push": push,
        "start": start,
        "approach": approach,
        "walk_edge": np.ones(n, np.float32),
    }


def runups(n):
    """Twelve copies of each birth with the same speed, noise and start pose."""
    from emu.terrain_carpet_mjx import PROFILE_HALF

    if n % 12:
        raise ValueError("Run-up exam needs groups of 12")
    cmd, course = routes(EXAM + 1, n)
    group = np.arange(n, dtype=np.int32) // 12
    first = group * 12
    cmd = cmd[first]
    edge = (1 + np.arange(n) % 2).astype(np.float32)
    height = np.tile(np.repeat([0, 28, 32, 36, 48, 80], 2), n // 12)
    x = np.arange(2 * PROFILE_HALF) - PROFILE_HALF
    profile = (x[None, :] >= edge[:, None]) * height[:, None]
    course.update(
        group=group,
        walk_edge=edge,
        middle=cmd,
        final=cmd,
        approach=course["approach"][first],
        profile=profile.astype(np.float32) / 1000,
    )
    course["grade"].fill(0)
    course["push"].fill(0)
    return cmd, course


def limits(n):
    """All heights within a group share a reset, speed and short approach."""
    from emu.terrain_carpet_mjx import PROFILE_HALF

    cmd, course = runups(n)
    height = np.tile(LIMITS_MM, n // len(LIMITS_MM)).astype(np.float32)
    course["profile"][:] = 0
    course["profile"][:, PROFILE_HALF + 1 :] = height[:, None] / 1000
    course["walk_edge"].fill(1)
    return cmd, course


def limit_exam(engine, root, label, weights, n, frames, remember):
    path = root / (label + "-heights.json")
    if path.exists():
        return json.loads(path.read_text())["rows"]
    panel = limits(n)
    out, _ = rollout(engine, n, frames, weights, remember, panel)
    cols = (
        "actual_lip_m",
        "lead_foot_top",
        "walkaway_supported",
        "trail_turn",
        "survived",
        "best_forward_progress_m",
    )
    values = {k: np.asarray(out[k]) for k in cols}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Non-finite height sweep")
    rows = [
        dict(
            model=label,
            group=i // 12,
            height_mm=LIMITS_MM[i % 12],
            approach_m=float(panel[1]["approach"][i]),
            speed_mps=float(panel[0][i, 0]),
            **{k: v[i].item() for k, v in values.items()},
        )
        for i in range(n)
    ]
    atomic_json(path, {"rows": rows})
    print(
        label
        + " | supported walk-aways per height | "
        + " ".join(
            f"{h}mm {sum(x['walkaway_supported'] for x in rows if x['height_mm'] == h)}/{n // 12}"
            for h in LIMITS_MM
        ),
        flush=True,
    )
    return rows


def approach_exam(engine, root, label, weights, n, frames, remember):
    from emu.terrain_carpet_mjx import PROFILE_HALF

    path = root / (label + "-runups.json")
    if path.exists():
        return json.loads(path.read_text())["rows"]
    panel = runups(n)
    _, course = panel
    out, _ = rollout(engine, n, frames, weights, remember, panel)
    data = {
        k: np.asarray(out[k])
        for k in (
            "best_forward_progress_m",
            "lead_foot_top",
            "both_feet_top_five",
            "walkaway_supported",
            "survived",
            "trail_turn",
            "first_life_frames",
            "trail_x",
        )
    }
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Non-finite run-up exam")
    poses = np.asarray(out["pose"])
    if not np.isfinite(poses).all():
        raise ValueError("Invalid recorded pose")
    rows = []
    for i in range(n):
        distance = float(course["walk_edge"][i] - 1 + course["approach"][i])
        peak = float(data["best_forward_progress_m"][i])
        trace = poses[: int(data["first_life_frames"][i]), i]
        edge = course["walk_edge"][i]
        turned = np.flatnonzero(np.cos(trace[:, 2]) <= 0)
        recovery = (
            np.flatnonzero(
                (np.cos(trace[:, 2]) > 0.9) & (np.arange(len(trace)) > turned[0])
            )
            if len(turned)
            else []
        )
        error = trace[:, 2] - trace[:, 3] + trace[:, 4]
        # Save a preselected panel, including failures. X is relative to the ledge.
        replay = []
        if course["group"][i] < 8:
            points = trace[::5][:, [0, 1, 2, 5, 6]].copy()
            points[:, :2] -= [edge, 0.5]
            replay = np.rint(points * [1000, 1000, 1000, 1, 1]).astype(int).tolist()
        rows.append(
            {
                "model": label,
                "group": int(course["group"][i]),
                "height_mm": round(
                    float(course["profile"][i, PROFILE_HALF + 2]) * 1000
                ),
                "runup": "long" if distance > 1 else "short",
                "distance_m": distance,
                "turn_distance_m": float(edge - trace[turned[0], 0])
                if len(turned)
                else None,
                "turn_s": float(turned[0] + 1) * 0.02 if len(turned) else None,
                "realigned_s": float(recovery[0] - turned[0]) * 0.02
                if len(recovery)
                else None,
                "reverse_s": float((np.diff(trace[:, 0]) < -0.001).sum()) * 0.02,
                "gyro_mae_rad": float(
                    np.abs(np.arctan2(np.sin(error), np.cos(error))).mean()
                )
                if len(trace) and label != "Coach-735"
                else None,
                "trace": replay,
                "speed_mps": float(panel[0][i, 0]),
                "peak_m": peak,
                "near": int(peak >= distance - 0.1),
                "lead": int(data["lead_foot_top"][i]),
                "both_five": int(data["both_feet_top_five"][i]),
                "walk": int(data["walkaway_supported"][i]),
                "survived": int(data["survived"][i]),
                "turned": int(data["trail_turn"][i]),
                "frames": int(data["first_life_frames"][i]),
                "end_x": float(data["trail_x"][i]) if data["survived"][i] else None,
            }
        )
    atomic_json(path, {"rows": rows})
    for runup in ("short", "long"):
        subset = [
            row for row in rows if row["height_mm"] == 80 and row["runup"] == runup
        ]
        print(
            f"{label} | {runup} run-up 80 mm walk-away {sum(row['walk'] for row in subset)}/{len(subset)}"
            f" | turned away {sum(row['turned'] for row in subset)}/{len(subset)}",
            flush=True,
        )
    return rows


def build(n, textured=False, natural_edges=False):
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
        textured=textured,
        natural_edges=natural_edges,
    )


def rollout(engine, n, frames, weights, remember, panel=None):
    import jax

    from emu.terrain_carpet_mjx import PROFILE_HALF

    fn, (_, packet, _, _) = engine
    params, mean, std = weights
    cmd, course = routes(EXAM, n) if panel is None else panel
    course = {
        "bank": np.zeros(n, np.float32),
        "edge_mode": np.zeros(n, np.int32),
        "texture_m": np.zeros(n, np.float32),
        **course,
    }
    start = perf_counter()
    out = fn(
        params,
        packet,
        mean,
        std,
        cmd,
        np.ones(n, bool),
        jax.random.PRNGKey(EXAM),
        frames,
        course=course,
        adapter=np.asarray(remember, dtype=np.float32),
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
        # The examiner also records how many apparent successes the old
        # lateral cutoff would discard. It never changes physical climb credit.
        heading = float(data["heading_mae"][i]) if "heading_mae" in data else None
        turn = (
            float(data["turn_response"][i])
            if live and "turn_response" in data
            else None
        )
        back = (
            float(data["return_response"][i])
            if live and "return_response" in data
            else None
        )
        if case in ("bend", "rough", "push"):
            mission = mission and live and heading <= 0.30 and turn >= 0.06
            if case != "bend":
                mission = mission and back >= 0.08
        rows.append(
            {
                "model": name,
                "heading_mae": heading,
                "turn_response": turn,
                "return_response": back,
                "wide_finish": int(good and mission and abs(data["trail_y"][i]) > 0.75),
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
        vals = [r[k] for r in subset if r.get(k) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    if [r["world"] for r in rows] != [r["world"] for r in baseline]:
        raise ValueError("Mismatched exams")
    diff = [a["finish"] - b["finish"] for a, b in zip(rows, baseline)]
    return {
        "model": rows[0]["model"],
        "n": len(rows),
        "wide_finishes": sum(r.get("wide_finish", 0) for r in rows),
        "heading_mae": avg("heading_mae"),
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


def contrasts(records, names):
    """Compare schools within seeds. Coach is irrelevant to these differences."""
    groups = {}
    for row in records:
        groups.setdefault(row["model"], []).append(row)
    result = []
    for name in names:
        arm, seed = name.split("-")
        reference = ("free-" if arm in ("recover", "texture") else "reference-") + seed
        if arm == "valley":
            reference = "texture-" + seed
        pairs = [(name, name + "-erased")]
        if arm != "reference":
            pairs.append((name, reference))
        if name + "-mid" in groups:
            pairs.append((name, name + "-mid"))
        for candidate, control in pairs:
            if control not in groups:
                continue
            for case in ("all", *CASES):

                def panel(label, case=case):
                    return [
                        r for r in groups[label] if case == "all" or r["case"] == case
                    ]

                a, b = panel(candidate), panel(control)
                info = describe(a, b)
                result.append(
                    {
                        "candidate": candidate,
                        "control": control,
                        "case": case,
                        "n": len(a),
                        "gained": info["gained"],
                        "lost": info["lost"],
                        "net": info["gained"] - info["lost"],
                        "survival_delta": info["survived"]
                        - sum(r["survived"] for r in b),
                        "speed_error_delta": round(
                            info["speed_mae"] - describe(b, b)["speed_mae"], 4
                        ),
                    }
                )
    return result


def write_replays(root, rows):
    sample = [row for row in rows if row["trace"]]
    if not sample:
        raise RuntimeError("Missing walk traces")
    template = Path(__file__).with_name("walks.html").read_text(encoding="utf-8")
    payload = json.dumps(sample, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (root / "walks.html").write_text(
        template.replace("__WALKS__", payload), encoding="utf-8"
    )


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def roster():
    return list(ROSTER)


def remaining_rounds(seconds, round_s, names, counts):
    """Only admit a full matched cycle, including any unfinished cycle."""
    # Final, erased, midpoint and run-up per learner, plus two Coach panels.
    exams = len(names) * 5 + 6
    if "valley-1701" in names:
        # Five additional terrain panels for both learners, Coach and Free.
        # Each has 384 x 640 frames, roughly one quarter of a PPO block.
        exams += 5
    available = int(max(0, seconds - 420) / (round_s * 1.04)) - exams
    return min(MAX_STEPS // BLOCK, (available + sum(counts)) // len(names))


def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def learner(name, root, fresh):
    import jax.numpy as jnp

    _, seed = name.split("-")
    p, opt, key = fresh(int(seed))
    norm = (jnp.zeros(360), jnp.ones(360), jnp.float32(0.0001))
    return restore(root / (name + ".npz"), (p, norm), (opt, key))


def train_one(engine, root, name, state, n, updates, depth):
    import jax
    import jax.numpy as jnp

    from emu import gen3 as model
    from emu import training_config as cfg
    from emu.ppo import PPOState
    from emu.training_health import TrainingHealth

    env, _, update = engine
    arm, seed = name.split("-")
    (p, norm), (opt, key), history = state
    i = len(history)
    start = perf_counter()
    prev = history[-1] if i else {}
    lr = prev.get("lr", cfg.PPO_LR_SCALE_INIT)
    progress = min(1.0, i / max(1, 0.85 * depth))
    from emu.passage import advance

    def next_band(key, prefix, cap):
        return advance(
            prev.get(key, 12),
            prev.get(prefix + "attempts", 0),
            prev.get(prefix + "walk", 0),
            cap,
        )

    up_limit, down_limit = (80, 55) if arm == "reference" else (190, 120)
    lesson = model.lessons(
        progress,
        "recover" if arm == "recover" else "free",
        next_band("height_mm", "", up_limit),
        next_band("drop_mm", "drop_", down_limit),
    )
    if arm in ("texture", "valley"):
        lesson["texture_m"] = 0.008 * np.clip((progress - 0.15) / 0.6, 0.0, 1.0)
    if arm == "valley":
        lesson["bank"] = float(lesson["texture_m"] / 0.008)
    packet = env.params_array(lesson)
    # Deliberate block boundary. Reset live worlds and memory together. PPO
    # bootstraps the last transition before reset. No stale worlds on resume.
    es = env.reset_jit(jax.random.PRNGKey(int(seed) * 10000 + i), packet)
    h = (jnp.zeros((n, model.WIDTH)), model.memory_mask(), jnp.zeros(n))
    s = PPOState(p, opt, es, env.obs(es), key, h)
    flags = jnp.zeros((n, 6), dtype=bool)
    samples = []
    for _ in range(updates):
        s, norm, m, flags = update(s, packet, norm, jnp.float32(lr), flags)
        m = jax.device_get(m)
        lr = TrainingHealth.adjust_learning_rate(
            lr,
            approx_kl=float(m["approx_kl_final"]),
            target_kl=cfg.PPO_TARGET_KL,
            factor=cfg.PPO_LR_ADJUST,
            min_scale=cfg.PPO_LR_SCALE_MIN,
            max_scale=cfg.PPO_LR_SCALE_MAX,
        )
        samples.append(m)
    means = {k: float(np.mean([m[k] for m in samples])) for k in samples[0]}
    change = float(np.linalg.norm(s.params["pi"][-1]["w"] - p["pi"][-1]["w"]))
    recurrent_change = float(
        np.linalg.norm(s.params["gru"]["inputs"] - p["gru"]["inputs"])
    )
    if not change > 0 or not recurrent_change > 0:
        raise RuntimeError(f"{name} missing actor or GRU updates")
    falls = means["falls"] * 1000
    for field in ("attempts", "approach", "lead", "both", "walk"):
        for key in (field, "drop_" + field):
            means[key] = sum(int(m[key]) for m in samples)
    for field in (
        "path_frames",
        "shoulder_start_frames",
        "outside_frames",
        "returned_frames",
        "facing_away_frames",
        "path_metres",
        "before_frames",
        "slow_frames",
        "backward_frames",
        "before_falls",
        "path_falls",
        "paid_falls",
        "up_crossings",
        "down_crossings",
        "later_crossings",
    ):
        means[field] = sum(float(m[field]) for m in samples)
    expected = round(n * lesson["academy_episode_probability"]) / n
    if abs(means["academy"] - expected) > 1e-5:
        raise RuntimeError("Stair frame allocation mismatch")
    row = dict(
        name=name,
        round=i + 1,
        steps=n * 64 * updates,
        actor_delta=change,
        gru_delta=recurrent_change,
        lr=lr,
        slope_deg=float(lesson["slope_max_deg"]),
        bank=lesson.get("bank", 0.0),
        texture_mm=float(1000 * lesson.get("texture_m", 0.0)),
        level=lesson["steady_difficulty"],
        height_mm=round(1000 * lesson["academy_height_up_m"]),
        drop_mm=round(1000 * lesson["academy_height_down_m"]),
        share=expected,
        total_s=perf_counter() - start,
        **means,
    )
    history.append(row)
    weights = (s.params, norm)
    state = (s.opt_state, s.key)
    save(root / (name + ".npz"), weights, state, history)
    print(
        f"{name} block {i + 1} | {(i + 1) * row['steps']:,} steps | actor Δ {change:.4f}"
        f" | {falls:.2f} falls/1k | +{row['height_mm']:.0f}/-{row['drop_mm']:.0f} mm | texture {row['texture_mm']:.1f} mm | banks {row['bank']:.0%} | paths {means['academy']:.1%}"
        f" | outside {means['outside_frames'] / max(1, means['path_frames']):.1%}"
        f" | facing away {means['facing_away_frames'] / max(1, means['path_frames']):.1%}"
        f" | up {means['walk']}/{means['attempts']} down {means['drop_walk']}/{means['drop_attempts']}"
        f" | later lips {means['later_crossings']:.0f}"
        f" | {row['steps'] / row['total_s']:,.0f} steps/s incl PPO",
        flush=True,
    )
    return weights, state, history


def policy(weights):
    p, (mean, var, _) = weights
    return {"pi": p["pi"], "gru": p["gru"]}, mean, np.sqrt(np.asarray(var))


def examine(engine, root, label, weights, n, frames, remember):
    path = root / (label + "-exam.json")
    if path.exists():
        return json.loads(path.read_text())
    start = perf_counter()
    out, _ = rollout(engine, n, frames, weights, remember)
    rows = scores(label, out)
    result = {"rows": rows, "seconds": perf_counter() - start}
    atomic_json(path, result)
    print(f"Exam {label} | {sum(r['finish'] for r in rows)}/{n} finished", flush=True)
    return result


def study(root, revision, smoke, recovery=False, textured=False, valley=False):
    import jax

    from emu import gen3 as model
    from scripts import candidate

    saved = None if smoke else candidate.preserve()
    if not saved and not smoke:
        print(
            "Round 4 weights not found. Continuing with new seeds and Coach only.",
            flush=True,
        )
    n, updates = (8, 2) if smoke else (WORLDS, UPDATES)
    block = n * 64 * updates
    clock = root / "schedule.json"
    schedule = (
        json.loads(clock.read_text())
        if clock.exists()
        else {
            "revision": revision,
            "elapsed": 0.0,
            "names": [],
            "phase": "training",
            "midpoint": 0,
        }
    )
    if schedule["revision"] != revision:
        raise RuntimeError("Conflicting study revision")
    start = perf_counter()
    prior = schedule["elapsed"]

    def tick():
        schedule["elapsed"] = prior + perf_counter() - start
        atomic_json(clock, schedule)
        return SECONDS - schedule["elapsed"]

    title = (
        "Natural ledges"
        if valley
        else "Physical texture"
        if textured
        else "Delayed progress"
        if recovery
        else "Round 5 | Higher ledges"
    )
    print(
        f"Gen3 {title} | Long memory | {revision} | {root} | {n} worlds × {updates} PPO updates/block",
        flush=True,
    )
    print("Building MJX. The first PPO round includes compilation.", flush=True)
    engine = model.classroom(n, textured=textured, centered=valley)
    expected = ["free-1701", "recover-1701"] if recovery else roster()
    if textured:
        expected = ["free-1701", "texture-1701"]
    if valley:
        expected = ["texture-1701", "valley-1701"]
    names = schedule["names"] or expected
    if names != expected:
        raise RuntimeError("Conflicting study design")
    states = {name: learner(name, root, engine[1]) for name in names}
    initial = sum(len(s[2]) for s in states.values())
    if initial:
        print(f"Restored {initial} completed training blocks", flush=True)
    # The first block includes compilation. Time the next two blocks.
    for name in names:
        if not states[name][2]:
            states[name] = train_one(
                engine, root, name, states[name], n, updates, schedule.get("depth", 1)
            )
            tick()
    if not schedule["names"]:
        cost = max(states[k][2][-1]["total_s"] for k in names[1:])
        schedule.update(
            names=names,
            calibration_s=cost,
            depth=3
            if smoke and textured
            else max(2, remaining_rounds(tick(), cost, names, [0] * len(names))),
        )
        tick()
    print("Matched learners | " + ", ".join(names), flush=True)
    mid = schedule["midpoint"]
    while schedule["phase"] == "training":
        counts = [len(states[k][2]) for k in names]
        recent = [
            h["total_s"]
            for _, _, hist in states.values()
            for h in hist[-4:]
            if h["round"] > 1
        ]
        cost = (
            float(np.median(recent))
            if len(recent) >= len(names)
            else schedule["calibration_s"]
        )
        left = tick()
        target = (
            (3 if textured else 1)
            if smoke
            else remaining_rounds(left, cost, names, counts)
        )
        # Always finish a cycle interrupted by a power loss or timing drift.
        target = max(max(counts), target)
        print(
            f"Remaining {left / 3600:.2f} h | estimated {target} rounds each"
            f" ({target * block:,} steps/learner) including time for exams",
            flush=True,
        )
        if min(counts) == max(counts):
            if not mid and min(counts) >= max(2, target // 2) and min(counts) < target:
                mid = min(counts)
                for name in names:
                    save(root / (name + "-mid.npz"), states[name][0], (), [])
                schedule["midpoint"] = mid
                tick()
            if min(counts) >= target:
                schedule.update(phase="exams", rounds=target)
                tick()
                break
        for name in names:
            if len(states[name][2]) == min(counts):
                states[name] = train_one(
                    engine,
                    root,
                    name,
                    states[name],
                    n,
                    updates,
                    schedule.get("depth", 1),
                )
                tick()

    # Training ends before Coach or any held-out trial is opened.
    del engine
    jax.clear_caches()
    n, frames = (12, 32) if smoke else (EXAM_WORLDS, FRAMES)
    print("Training complete. Compiling the independent physical exam.", flush=True)
    engine = build(n, textured=textured, natural_edges=valley)
    coach, _, mean, std = engine[1]
    # A zero projection leaves Coach's first layer unchanged.
    gru = jax.tree.map(np.zeros_like, model.init(jax.random.PRNGKey(0)))
    base = ({"pi": coach["pi"], "gru": gru}, mean, std)
    edge_rows = []
    valley_rows = []
    texture_rows = []
    texture_summary = []

    def texture_exam(name, weights, mask):
        if textured:
            cmd, course = routes(EXAM, n)
            course["texture_m"] = np.full(n, 0.008, np.float32)
            out, _ = rollout(engine, n, frames, weights, mask, (cmd, course))
            rows = scores(name, out)
            if valley:
                # Same start, same height, no banks. Isolate each geometry.
                for mode, label in [(2, "angled"), (3, "curved"), (1, "mixed")]:
                    course["edge_mode"] = np.full(n, mode, np.int32)
                    shaped, _ = rollout(engine, n, frames, weights, mask, (cmd, course))
                    panel = scores(name, shaped)
                    edge_rows.extend(dict(row, geometry=label) for row in panel)
                    print(
                        f"{name} | {label} | {sum(r['walkaway'] for r in panel if r['case'] == 'up80')} supported 80 mm walk-aways",
                        flush=True,
                    )
                course["edge_mode"] = np.ones(n, np.int32)
                course["bank"] = np.ones(n, np.float32)
                banked, _ = rollout(engine, n, frames, weights, mask, (cmd, course))
                bank_rows = scores(name, banked)
                valley_rows.extend(bank_rows)
                print(
                    f"{name} | banked trail | {sum(r['finish'] for r in bank_rows)}/{n} finished",
                    flush=True,
                )
            texture_rows.extend(rows)
            stats = describe(rows, texture_rows[:n])
            texture_summary.append(stats)
            print(
                f"{name} | 8 mm relief | {stats['finished']}/{n} finished | {stats['survived']} survived",
                flush=True,
            )

    texture_exam("Coach-735", base, model.memory_mask() * 0)
    baseline = examine(
        engine, root, "Coach-735", base, n, frames, model.memory_mask() * 0
    )
    approaches = approach_exam(
        engine, root, "Coach-735", base, n, frames, model.memory_mask() * 0
    )
    sweep = limit_exam(
        engine, root, "Coach-735", base, n, frames, model.memory_mask() * 0
    )
    records = baseline["rows"].copy()
    summaries = [describe(records, records)]
    if saved:
        original, _ = candidate.read_actor(saved, candidate.STEPS)
        label = "free-736"
        texture_exam(label, original, model.memory_mask())
        rows = examine(engine, root, label, original, n, frames, model.memory_mask())[
            "rows"
        ]
        records.extend(rows)
        summaries.append(describe(rows, baseline["rows"]))
        approaches.extend(
            approach_exam(engine, root, label, original, n, frames, model.memory_mask())
        )
        sweep.extend(
            limit_exam(engine, root, label, original, n, frames, model.memory_mask())
        )
        tick()
    log = []
    digest = hashlib.sha256(BASE.read_bytes()).hexdigest()
    for name, (p, _, history) in states.items():
        log.extend(history)
        texture_exam(name, policy(p), model.memory_mask())
        remember = model.memory_mask()
        approaches.extend(
            approach_exam(engine, root, name, policy(p), n, frames, remember)
        )
        sweep.extend(limit_exam(engine, root, name, policy(p), n, frames, remember))
        variants = [
            (name, policy(p), remember),
            (name + "-erased", policy(p), model.memory_mask(True)),
        ]
        if mid:
            earlier, _, _ = restore(root / (name + "-mid.npz"), p, ())
            variants.append((name + "-mid", policy(earlier), remember))
        for label, weights, keep in variants:
            rows = examine(engine, root, label, weights, n, frames, keep)["rows"]
            records.extend(rows)
            result = describe(rows, baseline["rows"])
            summaries.append(result)
            print(
                f"{label} vs Coach | gained {result['gained']} lost {result['lost']}"
                f" | 80 mm {result['up80_walkaway']}/{result['up80_trials']}",
                flush=True,
            )
            tick()
    budget = schedule["rounds"] * len(names) * block
    if sum(r["steps"] for r in log) != budget or not budget:
        raise RuntimeError("Incomplete training ledger")
    report = dict(
        schedule,
        smoke=smoke,
        device=str(jax.devices()[0]),
        jax=jax.__version__,
        coach_sha256=digest,
        steps=budget,
        updates=len(log) * updates,
        exam_seed=EXAM,
        summaries=summaries,
        texture_vs_coach=texture_summary,
    )
    folder = root / "SEND-THIS"
    folder.mkdir(exist_ok=True)
    differences = contrasts(records, names)
    if textured:
        for row in differences:
            row["relief_mm"] = 0
        differences.extend(
            dict(row, relief_mm=8) for row in contrasts(texture_rows, names)
        )
    if valley:
        write_csv(root / "valley.csv", valley_rows)
        write_csv(root / "edges.csv", edge_rows)
        for row in differences:
            row["geometry"] = "straight"
            row["banks"] = 0
        for label in ("angled", "curved", "mixed"):
            panel = [r for r in edge_rows if r["geometry"] == label]
            differences.extend(
                dict(row, relief_mm=8, banks=0, geometry=label)
                for row in contrasts(panel, names)
            )
        differences.extend(
            dict(row, relief_mm=8, banks=1, geometry="mixed")
            for row in contrasts(valley_rows, names)
        )
    write_csv(root / "contrasts.csv", differences)
    if textured:
        write_csv(root / "texture.csv", texture_rows)
    write_csv(root / "training.csv", log)
    write_csv(root / "exam.csv", records)
    write_csv(root / "heights.csv", sweep)
    write_replays(root, approaches)
    write_csv(
        root / "runups.csv",
        [{k: v for k, v in row.items() if k != "trace"} for row in approaches],
    )
    write_csv(root / "comparison.csv", summaries)
    write_csv(root / "situations.csv", situations(records, baseline["rows"]))
    (root / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    archive = folder / SUMMARY
    tmp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for file in (
            "contrasts.csv",
            "training.csv",
            "exam.csv",
            "heights.csv",
            "runups.csv",
            "walks.html",
            "comparison.csv",
            "situations.csv",
            *(("valley.csv", "edges.csv") if valley else ()),
            *(("texture.csv",) if textured else ()),
            "results.json",
        ):
            z.write(root / file, file)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise RuntimeError("ZIP verification failed")
    tmp.replace(archive)
    print(
        f"Verified {len(log)} rounds | {budget:,} steps ({report['updates']:,} PPO updates)"
        f" | {(len(log) - initial) * block:,} new this invocation"
    )
    print(f"Recorded walks | {root / 'walks.html'}")
    print(f"Results verified | {archive} ({archive.stat().st_size:,} bytes)")


def completed(root, revision):
    archive = root / "SEND-THIS" / SUMMARY
    if not archive.exists():
        return False
    with zipfile.ZipFile(archive) as z:
        report = json.loads(z.read("results.json"))
        expected = BLOCK * report["rounds"] * len(report["names"])
        files = {
            "contrasts.csv",
            "training.csv",
            "exam.csv",
            "heights.csv",
            "runups.csv",
            "walks.html",
            "comparison.csv",
            "situations.csv",
        }
        if "texture-1701" in report["names"]:
            files.add("texture.csv")
        if "valley-1701" in report["names"]:
            files.update(("valley.csv", "edges.csv"))
        if (
            report["revision"] != revision
            or report["steps"] != expected
            or report["smoke"]
            or not files.issubset(z.namelist())
            or z.testzip()
        ):
            raise RuntimeError(f"Conflicting results in {archive}")
    print(f"Already complete | {expected:,} steps verified | zero new training")
    print(f"Recorded walks | {root / 'walks.html'}")
    print(f"Results verified | {archive} ({archive.stat().st_size:,} bytes)")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(
            "plan",
            "smoke",
            "run",
            "recovery",
            "texture",
            "texture-smoke",
            "valley",
            "valley-smoke",
        ),
    )
    mode = parser.parse_args().mode
    os.chdir(ROOT)
    if mode == "plan":
        print("8 h target including compilation, PPO and exams. Plan only.")
        for rate in (10000, 20000, 21000, 25000):
            size = BLOCK
            names = roster()
            rounds = remaining_rounds(
                SECONDS - 300, size / rate, names, [0] * len(names)
            )
            print(
                f"{rate:,} steps/s | {len(names)} learners × {rounds * size:,} steps = {rounds * size * len(names):,}"
            )
        return
    smoke = mode in ("smoke", "texture-smoke", "valley-smoke")
    if not smoke and subprocess.check_output(["git", "status", "--porcelain"]):
        parser.error("GPU studies require a clean checkout")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    root = Path.home() / "emu-data/studies" / f"gen3-{revision[:12]}"
    if mode in ("recovery", "texture", "valley"):
        root = root.with_name(root.name + "-" + mode)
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
        study(
            root,
            revision,
            smoke,
            recovery=mode == "recovery",
            textured=mode.startswith(("texture", "valley")),
            valley=mode.startswith("valley"),
        )


if __name__ == "__main__":
    main()
