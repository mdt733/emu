"""Preserve the Round 4 finalist and read only its inference arrays."""

import hashlib
import itertools
import json
import os
import tempfile
from pathlib import Path

import numpy as np

REVISION = "102a3d2a77b00439ac9831ab5c94cce559fcf06a"
NAME = "free-736"
STEPS = 178257920


def read_actor(path, expected=None):
    # gen3.save writes the JAX pytree leaves in sorted key order. Recreate
    # the weights tree only. Optimizer arrays stay on disk, never unpickled.
    import jax

    from emu import gen3
    from emu.ppo import PPO_HIDDEN_SIZES

    def mlp(output):
        dims = (360, *PPO_HIDDEN_SIZES, output)
        return [
            {"w": np.empty((a, b)), "b": np.empty(b)}
            for a, b in itertools.pairwise(dims)
        ]

    template = (
        {
            "gru": gen3.init(jax.random.PRNGKey(0)),
            "log_std": np.empty(6),
            "pi": mlp(6),
            "vf": mlp(1),
        },
        (np.empty(360), np.empty(360), np.empty(())),
    )
    leaves, tree = jax.tree.flatten(template)
    with np.load(path, allow_pickle=False) as src:
        history = json.loads(str(src["history"]))
        arrays = [src[f"arr_{i}"] for i in range(len(leaves))]
    if not history or any(
        a.shape != b.shape or a.dtype != np.float32 or not np.isfinite(a).all()
        for a, b in zip(arrays, leaves)
    ):
        raise ValueError(f"Invalid Gen3 weights in {path}")
    if expected and (
        any(v["name"] != NAME or v["round"] != i + 1 for i, v in enumerate(history))
        or sum(v["steps"] for v in history) != expected
    ):
        raise ValueError("Expected the complete Round 4 Free-736 training ledger")
    params, (mean, var, count) = tree.unflatten(arrays)
    if np.min(var) <= 0 or count <= 0:
        raise ValueError("Invalid normalization statistics")
    return ({"pi": params["pi"], "gru": params["gru"]}, mean, np.sqrt(var)), history


def preserve(home=None):
    base = (home or Path.home()) / "emu-data"
    study = base / "studies" / f"gen3-{REVISION[:12]}"
    dest = base / "candidates" / f"{NAME}-{REVISION[:12]}"
    original = study / f"{NAME}.npz"
    saved = dest / original.name
    if not saved.exists():
        if not original.exists():
            return None
        info = json.loads((study / "results.json").read_text())
        if info["revision"] != REVISION or info["smoke"] or NAME not in info["names"]:
            raise ValueError("Unexpected Round 4 study")
        read_actor(original, STEPS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staging = Path(tmp) / "bundle"
            staging.mkdir()
            blob = original.read_bytes()
            (staging / original.name).write_bytes(blob)
            (staging / "results.json").write_bytes(
                (study / "results.json").read_bytes()
            )
            (staging / "sha256").write_text(hashlib.sha256(blob).hexdigest())
            os.rename(staging, dest)
    if hashlib.sha256(saved.read_bytes()).hexdigest() != (dest / "sha256").read_text():
        raise ValueError(f"Candidate checksum mismatch at {saved}")
    print(f"Preserved Round 4 checkpoint | {saved}", flush=True)
    return saved


def browser_bundle(path, *, original=False):
    from emu.contracts import ROBOT_XML
    from emu.policy_export import _f32_blob
    from emu.ppo import build_obs_norm_mask
    from scripts.gen3 import BASE

    (p, mean, std), history = read_actor(path, STEPS if original else None)
    # Reuse the common H40 control and sensor contract only.
    base = json.loads(BASE.read_text())
    bundle = {k: base[k] for k in ("control", "policy", "observation")}
    bundle["robot_xml"] = ROBOT_XML.read_text()

    def pack(layer):
        return {k: _f32_blob(v) for k, v in layer.items()}

    bundle["policy"].update(layers=[pack(layer) for layer in p["pi"]])
    bundle["policy"].pop("log_std", None)
    bundle["observation"].update(
        mean=_f32_blob(mean),
        std=_f32_blob(std),
        normalize_mask=_f32_blob(build_obs_norm_mask()),
    )
    bundle["gen3"] = {
        "gru": pack(p["gru"]),
        "name": history[-1]["name"],
        "steps": sum(h["steps"] for h in history),
    }
    last = history[-1]
    if {"height_mm", "drop_mm", "texture_mm", "slope_deg"} <= last.keys():
        bundle["gen3"]["targets"] = {
            k: last[k] for k in ("height_mm", "drop_mm", "texture_mm", "slope_deg")
        }
    return bundle


def main():
    import functools
    import http.server
    import shutil
    import subprocess
    import webbrowser

    os.environ.update(EMU_PHYSICAL_PROFILE="h40-spring-only", JAX_PLATFORMS="cpu")
    from scripts.gen3 import BASE, ROOT

    src = ROOT / "emu/viewer_src"
    dist = src / "dist-gen3"
    saved = preserve()
    actors = []
    if saved:
        actors.append(browser_bundle(saved, original=True))
    else:
        print(
            f"Free-736 unavailable. Expected ~/emu-data/studies/gen3-{REVISION[:12]}/free-736.npz. Showing available models only."
        )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    previous = "c97363d5e1efb64d826e701bb1ca765f53572ee0"
    for sha, suffix in [
        (previous, ""),
        ("e77cece2c51c36f449c64058927de0d1ef7f3af9", "-texture"),
        ("41a6a887e0cb79bf7d2baa894e069af528e3ac98", "-valley"),
        ("8e4284aa109105b76ef8795171c54703437b66cb", "-valley"),
        (revision, "-valley"),
        (revision, "-texture"),
        (revision, "-recovery"),
        (revision, ""),
    ]:
        study = Path.home() / "emu-data/studies" / f"gen3-{sha[:12]}{suffix}"
        if (study / "results.json").exists():
            info = json.loads((study / "results.json").read_text())
            if info["revision"] == sha and not info["smoke"]:
                for name in info["names"]:
                    path = study / (name + ".npz")
                    if path.exists():
                        actor = browser_bundle(path)
                        actor["gen3"]["name"] += suffix + " · " + sha[:7]
                        actors.append(actor)
    actors.append(json.loads(BASE.read_text()))
    payload = json.dumps(actors, allow_nan=False, separators=(",", ":")).encode()

    class Viewer(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/actors.json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                super().do_GET()

    if not (dist / "lab.html").exists():
        raise SystemExit("Build the terrain lab first with npm run build:lab")
    with http.server.ThreadingHTTPServer(
        ("127.0.0.1", 8766), functools.partial(Viewer, directory=str(dist))
    ) as server:
        url = "http://127.0.0.1:8766/lab.html"
        print(f"Terrain Lab ready | {url} | Ctrl+C to stop", flush=True)
        if shutil.which("cmd.exe"):
            subprocess.Popen(["cmd.exe", "/c", "start", "", url])
        else:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
