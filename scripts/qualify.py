"""Frozen system comparison. No training, candidate search or automatic promotion."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

from emu import trails
from scripts import gen2

SOURCE = "emu-gen2-a060594d8f36"
ACTORS = {
    "champion": ("h40", "178c201af661d3172d701a7d1d8a7711f9b2106e1f7058bc4902aa9c64a37c7a"),
    "student": ("h40-spring-only", "d2f6405c4c8b6e3b0cb41a5002f6322c5373312b458a6778ef2c16213648667a"),
}


def configure():
    # Process-local overrides for this separate CLI and its two probe workers.
    gen2.SEEDS = (97211, 97212, 97213, 97214)
    gen2.exam.SEEDS = (97231, 97237, 97241, 97243)
    trails.SEED = 97251
    trails.ROUTES = dict(crest=(16, 14, -23, 5), hollow=(-21, -13, 29, 6),
                         stagger=(33, -24, 18, 7), shelf=(-12, 41, -18, 8))


def freeze(source, target):
    name = "coach-735.emupolicy"
    if target.exists():
        data = target.read_bytes()
    elif (source/name).is_file():
        data = (source/name).read_bytes()
    else:
        with zipfile.ZipFile(source/"results-emu-gen2.zip") as archive:
            data = archive.read(name)
    if hashlib.sha256(data).hexdigest() != ACTORS["student"][1]:
        raise ValueError("Expected the original coach-735 from " + SOURCE)
    if not target.exists():
        temp = target.with_suffix(".part")
        temp.write_bytes(data)
        temp.replace(target)


def checks(decision):
    a, b = (decision["trails"][name] for name in ACTORS)
    return dict(benchmark=all(decision["gates"].values()),
                finishes=b["finishes"] > a["finishes"],
                pushed=b["pushed"] > a["pushed"],
                triples=b["robust"] > a["robust"],
                survival=b["survival"] >= a["survival"])


def review(root, pulse_seed):
    scores = {}
    for label, (profile, digest) in ACTORS.items():
        with zipfile.ZipFile(root/label/"pulse.zip") as z:
            m = json.loads(z.read("manifest.json"))
            if (m["physical_profile"], m["artifact_sha256"], m["seed"]) != (profile, digest, pulse_seed):
                raise ValueError("Wrong pulse evidence for " + label)
        with (root/label/"trails.csv").open() as f:
            scores[label] = trails.summarize(list(csv.DictReader(f)))
    gen2.report(root, list(ACTORS))
    d = json.loads((root/"decision.json").read_text())
    d["trails"] = scores
    d["general_checks"] = checks(d)
    general = all(d["general_checks"].values())
    d["review_for_main"] = general and d["target80"]
    gen2.atomic(root/"decision.json", json.dumps(d, indent=2))
    lines = ["# Main H40 vs coach-735 with longer springs", "",
             f"General comparison passed = {general}. 80 mm passed = {d['target80']}.",
             "Ready for human review." if d["review_for_main"] else "Hold main.",
             "Missed general checks — " + (", ".join(k for k,v in d["general_checks"].items() if not v) or "none"),
             "", "Student is the frozen coach-735. This test cannot promote a school.", "",
             "| System | Alive /384 | Controlled /384 | Pushed /256 | All three /128 |",
             "|---|---:|---:|---:|---:|"]
    for name, s in scores.items():
        lines.append(f"| {name} | {s['survival']} | {s['finishes']} | {s['pushed']} | {s['robust']} |")
    lines.extend(["", "Controlled finishes out of 96 per route", ""])
    for name, s in scores.items():
        lines.append(f"- {name} " + ", ".join(f"{k} {v}" for k,v in s["routes"].items()))
    gen2.atomic(root/"report.md", "\n".join(lines) + "\n\n" + (root/"report.md").read_text())
    print("\n".join(lines))


def share_summary(root):
    folder = root/"SEND-THIS"
    folder.mkdir(exist_ok=True)
    target = folder/"EMU-qualification-summary.zip"
    temp = target.with_suffix(".part")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as out:
        for file in ("qualification.json", "decision.json", "report.md", "summary.csv"):
            out.write(root/file, file)
        for label in ACTORS:
            for file in ("challenge.csv", "trails.csv", "worlds.csv"):
                out.write(root/label/file, label+"/"+file)
            with zipfile.ZipFile(root/label/"pulse.zip") as pulse:
                for file in ("manifest.json", "summary.json", "worlds.csv"):
                    out.writestr(label+"/pulse/"+file, pulse.read(file))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() or z.read("decision.json") != (root/"decision.json").read_bytes():
            raise ValueError("Invalid upload summary")
    temp.replace(target)
    return target


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    actor = root/"coach-735.emupolicy"
    if gen2.digest(gen2.BASE) != ACTORS["champion"][1]:
        raise ValueError("Wrong frozen main policy")
    freeze(root.parent/SOURCE, actor)
    spec = dict(actors=ACTORS, panel=gen2.SEEDS, challenge=gen2.exam.SEEDS,
                trail_seed=trails.SEED, routes=trails.ROUTES, pulse=gen2.PULSE_SEED)
    manifest = root/"qualification.json"
    if manifest.exists() and manifest.read_text() != json.dumps(spec, indent=2):
        raise ValueError("Different qualification in output directory")
    gen2.atomic(manifest, json.dumps(spec, indent=2))
    stages = ("panel", "challenge", "trails", "pulse")
    cached = sum((root/name/(stage+".json")).is_file() for name in ACTORS for stage in stages)
    print(f"Found {cached}/8 saved exam stages. Verifying before reuse.")
    for label, path in (("champion", gen2.BASE), ("student", actor)):
        gen2.run_exam(root, label, path, qualification=True)
    review(root, spec["pulse"])
    gen2.pack(root)
    with zipfile.ZipFile(root/"results-emu-gen2.zip") as z:
        if z.testzip() or z.read("decision.json") != (root/"decision.json").read_bytes():
            raise ValueError("Invalid qualification archive")
    target = share_summary(root)
    d = json.loads((root/"decision.json").read_text())
    print("\nEMU QUALIFICATION COMPLETE | 8/8 verified | "
          f"{8-cached} new | {cached} reused")
    print("General checks", "PASS" if all(d["general_checks"].values()) else "FAIL",
          "| 80 mm", "PASS" if d["target80"] else "FAIL",
          "|", "REVIEW" if d["review_for_main"] else "HOLD MAIN")
    print(f"UPLOAD ONLY  {target}  ({target.stat().st_size/1024:.0f} KiB)")


if __name__ == "__main__":
    configure()
    os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", EMU_UNIFIED_CONTINUOUS="cold-growth-approved")
    if sys.argv[1] == "--run":
        run(Path(sys.argv[2]))
    elif sys.argv[1] == "--probe":
        gen2.main()
    else:
        trails.evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
