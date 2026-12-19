"""Train one Gen2 policy from random weights, then compare it with Coach-735."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from emu import school
from scripts import gen2, qualify


def arguments(root, seed, stage):
    run = root / "runs" / f"{stage}-{seed}"
    args = [
        "train",
        *school.RECIPE,
        "--seed",
        str(seed),
        "--steps",
        str(school.STAGES[stage]),
        "--run-dir",
        str(run),
    ]
    prior = school.parent(stage, seed)
    if any((run / "checkpoints").glob("*.pkl")):
        args += ["--resume", "auto"]
    elif prior:
        args += ["--resume", str(run.parent / prior / "checkpoints/final.pkl")]
    return args


def train(root, seed, revision):
    from emu.policy_export import (
        build_bundle,
        write_bundle,
        load_exported_actor_for_exam,
    )
    from emu.transfer_school import verify_exposure, verify_lessons

    registration = root / "school.json"
    spec = json.dumps(school.plan(seed, revision), indent=2)
    if registration.exists() and registration.read_text() != spec:
        raise ValueError("Study belongs to another recipe or source")
    gen2.atomic(registration, spec)
    for index, (stage, target) in enumerate(school.STAGES.items(), 1):
        name = f"{stage}-{seed}"
        run = root / "runs" / name
        checkpoint = run / "checkpoints/final.pkl"
        receipt = root / f"{name}.json"
        actor = root / f"{name}.emupolicy"
        print(f"Stage {index}/3  {name}  target {target:,}", flush=True)
        if not receipt.exists():
            gen2.call(root, name, "emu.cli", *arguments(root, seed, stage))
            tmp = actor.with_suffix(".part")
            write_bundle(build_bundle(checkpoint), tmp)
            tmp.replace(actor)
        hashes = dict(checkpoint=school.sha(checkpoint), actor=school.sha(actor))
        if receipt.exists() and json.loads(receipt.read_text()) != hashes:
            raise ValueError(f"Changed checkpoint or export for {name}")
        source = load_exported_actor_for_exam(actor)[2]["source"]
        if (
            source["git_commit"],
            source["step"],
            source["run_name"],
            source["seed"],
        ) != (revision, target, name, seed):
            raise ValueError(f"Unexpected export for {name}")
        if stage == "coach":
            steps = range(school.REPLAY + school.BATCH, target + 1, school.BATCH)
            for filename, verify in [
                ("exposure.csv", verify_exposure),
                ("transfer.csv", verify_lessons),
            ]:
                with (run / filename).open() as stream:
                    verify(list(csv.DictReader(stream)), steps, True)
        gen2.atomic(receipt, json.dumps(hashes))
        print(f"Verified {actor}", flush=True)
    return actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "run"], nargs="?", default="plan")
    parser.add_argument("--seed", type=int, default=735)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error("Seed must be in [0, 2^31)")
    os.chdir(gen2.REPO)
    os.environ.update(
        EMU_PHYSICAL_PROFILE="h40-spring-only",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        EMU_UNIFIED_CONTINUOUS="cold-growth-approved",
    )
    for key in (
        "EMU_UNIFIED_ACCEPTANCE",
        "EMU_INITIAL_AUDIT",
        "EMU_MISSION_REFRESHER_SHA256",
    ):
        os.environ.pop(key, None)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    root = Path.home() / "emu-data/studies" / f"gen2-{revision[:12]}-s{args.seed}"
    print(f"EMU Gen2 | one learner | seed {args.seed} | {school.FINAL:,} world steps")
    print(f"Results in {root}", flush=True)
    school.examples()
    if args.mode == "plan":
        for stage in school.STAGES:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "emu.cli",
                    *arguments(root, args.seed, stage),
                    "--plan",
                ],
                check=True,
            )
        print("Plan only. No training or evaluation started.")
        return
    if subprocess.check_output(["git", "status", "--porcelain"]):
        parser.error(
            "Use a clean checkout. Training and resume are tied to its commit."
        )
    lock = Path.home() / ".local/share/emu-studio/gpu.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=True)
        actor = train(root, args.seed, revision)
        qualify.run(root, actor)
        if sys.platform == "linux" and os.environ.get("WSL_DISTRO_NAME"):
            import shutil

            if shutil.which("explorer.exe") and shutil.which("wslpath"):
                folder = subprocess.check_output(
                    ["wslpath", "-w", str(root / "SEND-THIS")], text=True
                ).strip()
                subprocess.run(["explorer.exe", folder], check=False)


if __name__ == "__main__":
    main()
