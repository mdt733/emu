"""Frozen system comparison. No training, candidate search or automatic promotion."""

import csv
import json
import os
from pathlib import Path
import sys
import zipfile

from emu import trails
from scripts import gen2
from emu import school

ACTORS = ("champion", "student")


def checks(decision):
    a, b = (decision["trails"][name] for name in ACTORS)
    return dict(
        benchmark=all(decision["gates"].values()),
        finishes=b["finishes"] > a["finishes"],
        pushed=b["pushed"] > a["pushed"],
        triples=b["robust"] > a["robust"],
        survival=b["survival"] >= a["survival"],
    )


def review(root, pulse_seed, actors):
    scores = {}
    for label, (profile, digest) in actors.items():
        with zipfile.ZipFile(root / label / "pulse.zip") as z:
            m = json.loads(z.read("manifest.json"))
            if (m["physical_profile"], m["artifact_sha256"], m["seed"]) != (
                profile,
                digest,
                pulse_seed,
            ):
                raise ValueError("Wrong pulse evidence for " + label)
        with (root / label / "trails.csv").open() as f:
            scores[label] = trails.summarize(list(csv.DictReader(f)))
    gen2.report(root, list(ACTORS))
    d = json.loads((root / "decision.json").read_text())
    d["trails"] = scores
    d["general_checks"] = checks(d)
    general = all(d["general_checks"].values())
    d["review_for_main"] = general and d["target80"]
    gen2.atomic(root / "decision.json", json.dumps(d, indent=2))
    lines = [
        "# Coach-735 vs new graduate",
        "",
        f"General comparison passed = {general}. 80 mm passed = {d['target80']}.",
        "Ready for human review." if d["review_for_main"] else "Hold main.",
        "Missed general checks — "
        + (", ".join(k for k, v in d["general_checks"].items() if not v) or "none"),
        "",
        "Both systems use long springs. Scores do not change the published policy.",
        "",
        "| System | Alive /384 | Controlled /384 | Pushed /256 | All three /128 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, s in scores.items():
        lines.append(
            f"| {name} | {s['survival']} | {s['finishes']} | {s['pushed']} | {s['robust']} |"
        )
    lines.extend(["", "Controlled finishes out of 96 per route", ""])
    for name, s in scores.items():
        lines.append(
            f"- {name} " + ", ".join(f"{k} {v}" for k, v in s["routes"].items())
        )
    gen2.atomic(
        root / "report.md", "\n".join(lines) + "\n\n" + (root / "report.md").read_text()
    )
    print("\n".join(lines))


def share_summary(root):
    folder = root / "SEND-THIS"
    folder.mkdir(exist_ok=True)
    target = folder / "EMU-qualification-summary.zip"
    temp = target.with_suffix(".part")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as out:
        for file in ("qualification.json", "decision.json", "report.md", "summary.csv"):
            out.write(root / file, file)
        if (root / "school.json").exists():
            spec = json.loads((root / "school.json").read_text())
            out.write(root / "school.json", "school.json")
            for stage in school.STAGES:
                name = f"{stage}-{spec['seed']}"
                out.write(root / (name + ".json"), name + ".json")
                for filename in (
                    "metrics.csv",
                    "practice.csv",
                    "transfer.csv",
                    "exposure.csv",
                ):
                    path = root / "runs" / name / filename
                    if path.is_file():
                        out.write(path, str(path.relative_to(root)))
        for label in ACTORS:
            for file in ("challenge.csv", "trails.csv", "worlds.csv"):
                out.write(root / label / file, label + "/" + file)
            with zipfile.ZipFile(root / label / "pulse.zip") as pulse:
                for file in ("manifest.json", "summary.json", "worlds.csv"):
                    out.writestr(label + "/pulse/" + file, pulse.read(file))
    with zipfile.ZipFile(temp) as z:
        if (
            z.testzip()
            or z.read("decision.json") != (root / "decision.json").read_bytes()
        ):
            raise ValueError("Invalid upload summary")
    temp.replace(target)
    return target


def run(root, actor):
    root.mkdir(parents=True, exist_ok=True)
    paths = {"champion": gen2.BASE, "student": actor}
    actors = {k: ("h40-spring-only", gen2.digest(p)) for k, p in paths.items()}
    approval = json.loads((gen2.BASE.parent / "release_approval.json").read_text())
    if actors["champion"][1] != approval["policy_sha256"]:
        raise ValueError("Champion differs from release record")
    spec = dict(
        actors=actors,
        panel=gen2.SEEDS,
        challenge=gen2.exam.SEEDS,
        trail_seed=trails.SEED,
        routes=trails.ROUTES,
        pulse=gen2.PULSE_SEED,
    )
    manifest = root / "qualification.json"
    if manifest.exists() and manifest.read_text() != json.dumps(spec, indent=2):
        raise ValueError("Different qualification in output directory")
    gen2.atomic(manifest, json.dumps(spec, indent=2))
    stages = ("panel", "challenge", "trails", "pulse")
    cached = sum(
        (root / name / (stage + ".json")).is_file()
        for name in ACTORS
        for stage in stages
    )
    print(f"Found {cached}/8 saved exam stages. Verifying before reuse.")
    for label, path in paths.items():
        gen2.run_exam(root, label, path)
    review(root, spec["pulse"], actors)
    target = share_summary(root)
    d = json.loads((root / "decision.json").read_text())
    print(
        "\nEMU QUALIFICATION COMPLETE | 8/8 verified | "
        f"{8 - cached} new | {cached} reused"
    )
    print(
        "General checks",
        "PASS" if all(d["general_checks"].values()) else "FAIL",
        "| 80 mm",
        "PASS" if d["target80"] else "FAIL",
        "|",
        "REVIEW" if d["review_for_main"] else "HOLD MAIN",
    )
    print(f"UPLOAD ONLY  {target}  ({target.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    os.environ.update(
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        EMU_UNIFIED_CONTINUOUS="cold-growth-approved",
    )
    if sys.argv[1] == "--probe":
        gen2.main()
    else:
        trails.evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
