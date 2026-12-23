"""Reproduce the archived long run-ups and cross viewer births with MJX physics."""

import json
import os
from pathlib import Path

import numpy as np

from scripts import candidate
from scripts import gen3 as school


def panel(groups):
    from emu.terrain_carpet_mjx import PROFILE_HALF

    cmds, c = school.runups(384)
    group = np.repeat(np.arange(groups), 12)
    variant = np.arange(len(group)) % 12
    i = group * 12 + np.where(variant == 1, 1, 11)
    cmd = cmds[i].copy()
    course = {k: v[i].copy() for k, v in c.items()}
    default = (variant >= 2) & (variant < 11)
    viewer = (variant >= 5) & (variant < 11)
    # Keep archive rows in original world slots 1 and 11. MJX uses slot
    # number in its proprioceptive noise. Slot 0 is an unused spacer.
    mm = np.array([0, 0, 0, 36, 80, 0, 36, 80, 0, 36, 80, 80])[variant]
    cmd[default, 0] = 0.36
    course["middle"] = course["final"] = cmd
    course["approach"][default] = 0.10
    course["profile"][:] = 0
    course["profile"][:, PROFILE_HALF + 2 :] = mm[:, None] / 1000
    course["viewer_start"] = viewer
    course["viewer_hz"] = (1.60 + 0.35 * (group + 0.5) / groups).astype("f")
    slow = (variant >= 8) & (variant < 11)
    course["viewer_hz"][slow] -= 0.75
    starts = np.where(
        slow, "slow", np.where(viewer, "viewer", np.where(default, "random", "archive"))
    )
    return (cmd, course), mm, starts


def run(folder, groups=32, frames=640, fixture=None):
    import jax

    from emu import gen3

    panel_data, mm, starts = panel(groups)
    cmd, course = panel_data
    n = len(cmd)
    engine = school.build(n)
    coach, _, mean, std = engine[1]
    gru = jax.tree.map(np.zeros_like, gen3.init(jax.random.PRNGKey(0)))
    models = [
        (
            "Coach-735",
            ({"pi": coach["pi"], "gru": gru}, mean, std),
            json.loads(school.BASE.read_text()),
        )
    ]
    saved = fixture or candidate.preserve()
    if saved:
        p, h = candidate.read_actor(saved, None if fixture else candidate.STEPS)
        models.append((h[-1]["name"], p, candidate.browser_bundle(saved)))
    for name, weights, bundle in models:
        print("MJX", name, n, "worlds", flush=True)
        result, _ = school.rollout(
            engine,
            n,
            frames,
            weights,
            gen3.memory_mask() * int(name != "Coach-735"),
            panel_data,
        )
        data = jax.device_get(result)
        a = data["audit"]
        cases = []
        for i in range(n):
            if i % 12 == 0:
                continue
            edge = 2.0
            pos = a["qpos"][i].copy()
            distance = edge - float(pos[0])
            pos[:2] = 0
            length = int(data["first_life_frames"][i])
            survived = bool(data["survived"][i])
            progress = float(data["trail_x"][i] - edge) if survived else None
            # Export a bounded sequence for independent recurrent inference.
            sample = min(length, frames, 16)
            case = {
                "group": int(course["group"][i]),
                "start": str(starts[i]),
                "mm": int(mm[i]),
                "distance": distance,
                "speed": float(cmd[i, 0]),
                "hz": float(a["hz"][i]),
                "phase": float(a["phase"][i]),
                "qpos": pos.tolist(),
                "qvel": a["qvel"][i].tolist(),
                "raw": a["raw"][:sample, i].tolist(),
                "motor": a["motor"][:sample, i].tolist(),
                "mjx": {
                    "peak": float(data["best_forward_progress_m"][i] - distance),
                    "alive": survived,
                    "walk": bool(data["walkaway_supported"][i]),
                    "past": progress,
                    "frames": length,
                    "lead": bool(data["lead_foot_top"][i]),
                    "turned": bool(data["trail_turn"][i]),
                },
            }
            cases.append(case)
        print("MJX walk", sum(x["mjx"]["walk"] for x in cases), flush=True)
        del a, data, result
        (folder / (name + ".json")).write_text(
            json.dumps(
                {"name": name, "actor": bundle, "cases": cases, "frames": frames},
                allow_nan=False,
            )
        )


def travelled(r):
    """Common endpoint independent of any contact bonus or score."""
    return bool(r["alive"] and r["past"] >= 0.75 and not r.get("turn", r.get("turned")))


def archive_check(rows, path):
    """Do identical long approaches still have the same first-life outcome?"""
    import csv

    if not path.exists():
        return ["Round 4 runups.csv unavailable. No historical comparison."]
    with path.open(newline="") as source:
        old = {
            (r["model"], int(r["group"])): r
            for r in csv.DictReader(source)
            if r["runup"] == "long" and int(r["height_mm"]) == 80
        }
    lines = ["Round 4 long 80 mm MJX repeatability"]
    for name in sorted({r["name"] for r in rows}):
        cases = [
            r
            for r in rows
            if r["name"] == name and r["start"] == "archive" and r["mm"] == 80
        ]
        pairs = [(r, old[name, r["group"]]) for r in cases if (name, r["group"]) in old]
        if len(pairs) != 32 or any(
            abs(float(o["distance_m"]) - r["distance"]) > 1e-5
            or abs(float(o["speed_mps"]) - r["speed"]) > 1e-5
            for r, o in pairs
        ):
            lines.append(f"{name} | historical panel missing or mismatched")
            continue
        wins = sum(int(o["walk"]) for r, o in pairs)
        new = sum(r["mjx"]["walk"] for r, o in pairs)
        changed = sum(int(o["walk"]) != r["mjx"]["walk"] for r, o in pairs)
        survival = sum(int(o["survived"]) != r["mjx"]["alive"] for r, o in pairs)
        lines.append(
            f"{name} | walk-aways {wins}/32 then {new}/32 | {changed} changed walk verdicts | {survival} changed survival verdicts"
        )
    return lines


def report(directory, dest, revision):
    import csv
    import io
    import zipfile

    rows = []
    for file in sorted(directory.glob("*.json.scores")):
        rows.extend(json.loads(file.read_text()))
    if not rows:
        raise ValueError("No measured trials")
    cols = ("mjx", "legacy", "depth", "viewer", "history")
    lines = [
        "Survived, no turnaround, finished at least 75 cm past the edge.",
        "MJX walk is the separate supported walk-away score.",
        "Old = previous browser. Depth = fallback fix alone. Fixed = all sensor fixes.",
        "History = fixed plus an initial observation history copied from MJX.",
        "Archive = long approaches. Random = exam starts at 1.10 m and 0.36 m/s.",
        "Viewer = moving start. Slow = same start with cadence lower by 0.75 Hz.",
        "Independent sensor noise and simulator-specific fall detectors apply.",
        "",
        "Robot       Start     mm   N   MJX   Old Depth Fixed History  MJX walk  Gained Lost",
    ]
    parity = max(r["viewer"]["parity"] for r in rows)
    if parity > 1e-4:
        lines.insert(
            0,
            f"WARNING | Actor parity failed on recorded inputs ({parity:.3g}). Inspect before interpreting scores.",
        )
    for name, start, mm in sorted({(r["name"], r["start"], r["mm"]) for r in rows}):
        panel_rows = [
            r for r in rows if (r["name"], r["start"], r["mm"]) == (name, start, mm)
        ]
        if len({r["group"] for r in panel_rows}) != len(panel_rows):
            raise ValueError("Duplicate group")
        totals = [sum(travelled(r[k]) for r in panel_rows) for k in cols]
        walks = sum(r["mjx"]["walk"] for r in panel_rows)
        gained = sum(
            travelled(r["viewer"]) and not travelled(r["legacy"]) for r in panel_rows
        )
        lost = sum(
            not travelled(r["viewer"]) and travelled(r["legacy"]) for r in panel_rows
        )
        lines.append(
            f"{name:11} {start:8} {mm:3} {len(panel_rows):3}"
            + "".join(f"{n:6}" for n in totals)
            + f"{walks:11}{gained:8}{lost:5}"
        )
    lines.extend(
        [
            "",
            "Survival and failed crossings, including stalls and retreats.",
            "Robot       Start     mm  MJX alive  Old alive  Fixed alive  Fixed over then fell",
        ]
    )
    for name, start, mm in sorted({(r["name"], r["start"], r["mm"]) for r in rows}):
        panel_rows = [
            r for r in rows if (r["name"], r["start"], r["mm"]) == (name, start, mm)
        ]
        alive = [
            sum(r[k]["alive"] for r in panel_rows) for k in ("mjx", "legacy", "viewer")
        ]
        dives = sum(
            not r["viewer"]["alive"] and r["viewer"]["peak"] >= 0 for r in panel_rows
        )
        lines.append(
            f"{name:11} {start:8} {mm:3}{alive[0]:11}{alive[1]:11}{alive[2]:13}{dives:22}"
        )
    lines.extend(
        [
            "",
            f"Maximum motor error on up to 16 recorded starting frames per trial = {parity:.3g}",
            "Gained and lost compare corrected vs previous browser on the same starts.",
            revision,
        ]
    )
    old = (
        Path.home()
        / "emu-data/studies"
        / f"gen3-{candidate.REVISION[:12]}"
        / "runups.csv"
    )
    lines.extend(["", *archive_check(rows, old)])
    summary = "\n".join(lines) + "\n"
    print(summary, flush=True)
    table = io.StringIO()
    records = []
    for r in rows:
        item = {k: v for k, v in r.items() if k not in cols}
        for k in cols:
            item.update({k + "_" + field: v for field, v in r[k].items()})
            item[k + "_travelled"] = travelled(r[k])
        records.append(item)
    writer = csv.DictWriter(table, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
    dest.mkdir(parents=True, exist_ok=True)
    bundle = dest / "EMU-transfer-audit.zip"
    temp = bundle.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("summary.txt", summary)
        archive.writestr("trials.csv", table.getvalue())
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Corrupt audit archive")
    temp.replace(bundle)
    print("Verified", bundle, flush=True)


def main():
    import fcntl
    import subprocess
    import tempfile

    os.environ.update(
        EMU_PHYSICAL_PROFILE="h40-spring-only", XLA_PYTHON_CLIENT_PREALLOCATE="false"
    )
    from emu.ppo import configure_jax, require_backend

    os.chdir(school.ROOT)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dest = Path.home() / f"emu-data/studies/transfer-{revision[:12]}/SEND-THIS"
    lock = Path.home() / ".local/share/emu-studio/gpu.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with lock.open("a") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(
                    "GPU in use. Finish training before starting the audit."
                ) from None
            configure_jax("cuda")
            require_backend(False)
            if not candidate.preserve():
                raise SystemExit(
                    "Free-736 missing. The audit needs the original Round 4 checkpoint."
                )
            print(
                "No training. Compiling MJX, then replaying the browser controls in Node.",
                flush=True,
            )
            run(folder)
        files = [folder / (name + ".json") for name in ("Coach-735", candidate.NAME)]
        subprocess.run(
            ["node", "audit.mjs", *files],
            cwd=school.ROOT / "emu/viewer_src",
            check=True,
        )
        for file in files:
            if len(json.loads(Path(str(file) + ".scores").read_text())) != 352:
                raise RuntimeError("Incomplete browser exam")
        import jax

        report(folder, dest, f"{revision} | JAX {jax.__version__} | {jax.devices()[0]}")


if __name__ == "__main__":
    main()
