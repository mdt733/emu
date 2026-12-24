"""Shared worker, evidence seals and reports for the Gen2 school."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from emu.gen2 import panel
from emu.school import FINAL as STEPS
from emu import crossing_exam as exam

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "showcase/gen2/champion.emupolicy"
SEEDS = (97211, 97212, 97213, 97214)
PULSE_SEED = 97221  # Frozen qualification only


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def write_rows(path, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buf.getvalue())


def probe(actor_path, folder, cpu=False, challenge=False):
    from emu.ppo import configure_jax, require_backend

    configure_jax("cpu" if cpu else "cuda")
    require_backend(cpu)
    import numpy as np
    from emu.policy_export import load_exported_actor_for_exam
    from scripts.probes import evaluator, outcome, trace_safe
    from scripts.probes import approach_metrics

    cells = (exam.trials() if challenge else panel()) * 2
    n = len(cells)
    params, norm, actor = load_exported_actor_for_exam(actor_path)
    evaluate = evaluator(
        params,
        norm,
        actor,
        np.array([c.physical_mm / 1000 for c in cells]),
        np.array([[c.speed, 0.0, 0.0] for c in cells], np.float32),
        grades=np.array([c.grade for c in cells], np.float32),
        kicks=np.array([c.kick for c in cells], np.float32),
        gen2_probe=cells,
    )
    rows = []
    seeds = exam.SEEDS if challenge else SEEDS
    for seed in seeds:
        print(f"Paired exam {seed} · {n} worlds", flush=True)
        result = evaluate(
            np.zeros((n, 9, 6)),
            np.repeat([0, 1], n // 2),
            [c.lift_mm / 1000 for c in cells],
            seed,
            trace=True,
        )
        tr = result.pop("mechanical_trace")
        for i, c in enumerate(cells):
            live = tr["live_before"][:, i].astype(bool)
            torque = np.abs(tr["torque_nm"][live, i])
            limit = tr["torque_limit_nm"][live, i]
            vx = tr["pre_qvel"][live, i, 0]
            if not np.isfinite(vx).all() or not np.isfinite(torque).all():
                raise ValueError("Nonfinite physical trace")
            row = dict(
                seed=seed,
                rep=i // 64,
                **c._asdict(),
                **outcome(result, i),
                **approach_metrics(tr, i),
                trace_safe=int(trace_safe(tr, i)),
                frames=len(vx),
                min_vx=float(vx.min()),
                saturation=float(np.mean(torque >= 0.99 * limit)),
                min_gravity=float(tr["gravity_z"][live, i].min()),
                tail_speed=float(result["final2s_horizontal_speed_mps"][i]),
            )
            row["safe_cross"] = int(row["trace_safe"] and row["traversed_5frame"])
            row["early_failure"] = int(
                not row["survived"]
                and row["frames"] <= 61
                and row["best_forward_progress_m"] < 0.02
            )
            row["fell_short"] = int(
                not row["survived"]
                and row["best_forward_progress_m"] < c.approach_mm / 1000
            )
            if challenge:
                row["work_j"] = float(result["positive_servo_shaft_work_j"][i])
                row.update(exam.score(tr, i, row["trace_safe"] and row["survived"]))
            rows.append(row)
        if challenge:
            # Preserve a successful, disputed and failed first life at each
            # height when available, with their exact source row identifiers.
            selected = {}
            for i, r in enumerate(rows[-n:]):
                kind = (
                    "pass"
                    if r["dynamic_pass"]
                    else "drift"
                    if r["physical_pass"]
                    else "short"
                    if r["before_edge"]
                    else "other"
                )
                selected.setdefault((r["physical_mm"], kind), i)
            ids = list(selected.values())
            np.savez_compressed(
                folder / f"review-{seed}.npz",
                world=ids,
                **{
                    k: tr[k][:, ids]
                    for k in (
                        "live_before",
                        "post_qpos",
                        "target_contact",
                        "heading_rad",
                        "gravity_z",
                        "support_proxy",
                        "bad_contact",
                        "root_xyz",
                        "torque_nm",
                        "foot_xyz",
                        "actor_action",
                    )
                },
            )
        elif seed == SEEDS[0]:
            # First pair per cell, including time before the first supported top contact.
            np.savez_compressed(
                folder / "first100.npz",
                **{
                    key: tr[key][:100, :64]
                    for key in (
                        "live_before",
                        "pre_qpos",
                        "pre_qvel",
                        "target_contact",
                        "tof_range_m",
                        "tof_valid",
                        "actor_action",
                        "torque_nm",
                        "gravity_z",
                    )
                },
            )
    write_rows(folder / ("challenge.csv" if challenge else "worlds.csv"), rows)


def call(root, name, module, *args):
    print(f"\n>>> {name}", flush=True)
    target = int(args[args.index("--steps") + 1]) if "--steps" in args else STEPS
    first = None
    start = time.monotonic()
    with (root / (name + ".log")).open("a") as log:
        with subprocess.Popen(
            [sys.executable, "-u", "-m", module, *map(str, args)],
            env=dict(os.environ, EMU_PHYSICAL_PROFILE="h40-spring-only"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith("STUDIO TRAIN "):
                    print(line, end="", flush=True)
                    step = int(line.split()[-1])
                    if first is None:
                        first, t0 = step, time.monotonic()
                    if step > first:
                        eta = (time.monotonic() - t0) * (target - step) / (step - first)
                        line = (
                            f"Gen2 {name} {step:,}/{target:,}  ETA {eta / 60:.1f} min\n"
                        )
                print(line, end="", flush=True)
        if proc.returncode:
            raise RuntimeError(f"{name} exited {proc.returncode}. See {log.name}")
    print(f"{name} finished in {time.monotonic() - start:.1f}s", flush=True)


def run_exam(root, label, actor):
    folder = root / label
    folder.mkdir(exist_ok=True)
    worker = "scripts.qualify"
    for stage, files, module, args in [
        (
            "panel",
            ["worlds.csv", "first100.npz"],
            worker,
            ["--probe", actor, "--root", folder],
        ),
        (
            "challenge",
            ["challenge.csv", *[f"review-{s}.npz" for s in exam.SEEDS]],
            worker,
            ["--probe", actor, "--root", folder, "--challenge"],
        ),
        ("trails", ["trails.csv"], worker, [actor, folder]),
        (
            "pulse",
            ["pulse.zip"],
            "scripts.examine_h40_specialties",
            ["--policy", actor, "--output", folder / "pulse.zip", "--seed", PULSE_SEED],
        ),
    ]:
        seal = folder / (stage + ".json")
        if not seal.exists():
            for f in files:
                if (folder / f).exists():
                    (folder / f).rename(folder / f"{f}.interrupted-{time.time_ns()}")
            call(root, label + "-" + stage, module, *args)
            atomic(
                seal,
                json.dumps(
                    {f: digest(folder / f) for f in files} | {"actor": digest(actor)}
                ),
            )
        if json.loads(seal.read_text()) != {f: digest(folder / f) for f in files} | {
            "actor": digest(actor)
        }:
            raise ValueError(f"Changed {label} {stage} evidence")


def report(root, labels):
    lines = [
        "# EMU Gen2",
        "",
        "Each cell has eight paired births. Treat small differences as exploratory.",
        "Only matching physical and visual heights are autonomous capability tests.",
        "The 470 mm start gives room to accelerate. Check measured speed in worlds.csv.",
        "Safe crossing requires a full trace and five aligned frames 600 mm past the edge.",
        "Early failure means less than 20 mm progress and a fall within 61 frames.",
        "",
    ]
    summaries = []
    comparison = {}
    for label in labels:
        folder = root / label
        with zipfile.ZipFile(folder / "pulse.zip") as z:
            pulse = json.loads(z.read("summary.json"))["headlines"]
        comparison[label] = {
            p["specialty"]: (p["passed"], p["attempted"]) for p in pulse
        }
        lines += [
            f"## {label}",
            "",
            " · ".join(
                f"{p['specialty']} {p['passed']}/{p['attempted']}" for p in pulse
            ),
            "",
        ]
        with (folder / "worlds.csv").open() as f:
            rows = list(csv.DictReader(f))
        lines += [
            "| Actual / seen (mm) | Start (mm) | Command | Early falls | Lead | Both | Safe crossing |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in panel():
            group = [
                r for r in rows if all(float(r[k]) == v for k, v in c._asdict().items())
            ]
            if {(int(r["seed"]), int(r["rep"])) for r in group} != {
                (s, j) for s in SEEDS for j in range(2)
            } or len(group) != 8:
                raise ValueError("Incomplete paired panel")
            counts = {
                k: sum(int(r[k]) for r in group)
                for k in (
                    "early_failure",
                    "fell_short",
                    "lead_foot_top",
                    "both_feet_top_five",
                    "safe_cross",
                    "survived",
                    "lab_near_traversal",
                )
            }
            summaries.append(
                dict(actor=label, **c._asdict(), trials=len(group), **counts)
            )
            if c.lift_mm == 12 and not c.kick and not c.grade:
                cross = (
                    counts["safe_cross"]
                    if c.physical_mm == c.visual_mm and c.physical_mm
                    else "—"
                )
                lines.append(
                    f"| {c.physical_mm} / {c.visual_mm} | {c.approach_mm} | {c.speed} | "
                    f"{counts['early_failure']} | {counts['lead_foot_top']} | {counts['both_feet_top_five']} | {cross} |"
                )
        lines += [
            "",
            "The clearance sweep, gradients and recovery kicks are included in summary.csv and worlds.csv.",
            "",
        ]
        for name, condition, metric in (
            (
                "Flat ground with false 100 mm return, 220 mm start",
                lambda r: (
                    r["physical_mm"] == 0
                    and r["visual_mm"] == 100
                    and r["approach_mm"] == 220
                ),
                "early_failure",
            ),
            (
                "Real 100 mm step, 220 mm start",
                lambda r: (
                    r["physical_mm"] == r["visual_mm"] == 100
                    and r["approach_mm"] == 220
                ),
                "early_failure",
            ),
            (
                "Real 40 mm step, 12 mm lift",
                lambda r: (
                    r["physical_mm"] == r["visual_mm"] == 40 and r["lift_mm"] == 12
                ),
                "safe_cross",
            ),
            (
                "Real 48–100 mm steps, increased lift",
                lambda r: (
                    r["physical_mm"] == r["visual_mm"] >= 48 and r["lift_mm"] > 12
                ),
                "safe_cross",
            ),
        ):
            selected = [r for r in summaries if r["actor"] == label and condition(r)]
            comparison[label][name + " (" + metric + ")"] = (
                sum(r[metric] for r in selected),
                sum(r["trials"] for r in selected),
            )
    if "student" in labels:
        table = [
            "## Matched comparison",
            "",
            "Lower early failure is better. Higher pass and crossing counts are better.",
            "",
            "| Measure | Champion | Student | Change (pp) |",
            "|---|---:|---:|---:|",
        ]
        for key, (a, n) in comparison["champion"].items():
            b, m = comparison["student"][key]
            if m != n or not n:
                raise ValueError("Unmatched denominator")
            table.append(f"| {key} | {a}/{n} | {b}/{n} | {(b - a) * 100 / n:+.1f} |")
        lines[2:2] = table + [""]
    decision, headline = exam.compare(root, labels, comparison)
    atomic(root / "decision.json", json.dumps(decision, indent=2))
    lines[2:2] = headline
    write_rows(root / "summary.csv", summaries)
    atomic(root / "report.md", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--challenge", action="store_true")
    args = parser.parse_args()
    probe(args.probe, args.root, challenge=args.challenge)
