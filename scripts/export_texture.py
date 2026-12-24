"""Export the selected Valley graduate for review, without optimizer or critic."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from scripts.candidate import VALLEY

NAME = "texture-1701"
# SHA-256 of the selected rows of training.csv as sorted JSON string fields.
LEDGER = "fa2407594a640a6d2134f935af0c9af2012acb94ff8151dd2def80baffe27c8b"


def check_history(history):
    rows = [{k: str(v) for k, v in row.items()} for row in history]
    if hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != LEDGER:
        raise ValueError("Training history differs from the reviewed Texture-1701 run")


def export(path):
    import numpy as np
    from scripts.candidate import browser_bundle
    from scripts.verify_showcase_release import recurrent_digest, validate_browser_bundle

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as checkpoint:
        check_history(json.loads(str(checkpoint["history"])))
    bundle = browser_bundle(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Checkpoint changed during export")
    bundle.update(format="emu-policy", schema=3, source=dict(
        checkpoint=NAME + ".npz", checkpoint_schema="gen3-npz-v1",
        checkpoint_sha256=digest, training_ledger_sha256=LEDGER,
        git_commit=VALLEY, seed=1701, step=209715200, run_name=NAME,
        robot_model_sha256=hashlib.sha256(bundle["robot_xml"].encode()).hexdigest(),
        actor_sha256=recurrent_digest(bundle),
    ))
    validate_browser_bundle(bundle)
    return bundle


def main():
    os.environ.update(EMU_PHYSICAL_PROFILE="h40-spring-only", JAX_PLATFORMS="cpu")
    root = Path.home() / "emu-data/studies" / f"gen3-{VALLEY[:12]}-valley"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, default=root / (NAME + ".npz"))
    args = parser.parse_args()
    bundle = export(args.checkpoint)
    folder = args.checkpoint.parent / "SEND-THIS"
    folder.mkdir(exist_ok=True)
    out = folder / (NAME + ".emupolicy")
    content = json.dumps(bundle, allow_nan=False, separators=(",", ":")).encode()
    if out.exists() and out.read_bytes() != content:
        raise FileExistsError(f"Preserving existing export at {out}")
    out.write_bytes(content)
    print(f"Verified 200 rounds and 209,715,200 steps. Share {out}")


if __name__ == "__main__":
    main()
