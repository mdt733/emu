"""The release path must reject the wrong learner and damaged memory."""
import hashlib
import json
import subprocess

import jax
import numpy as np
import pytest

from emu.gen3 import init
from scripts import export_texture, gen3
from scripts.verify_showcase_release import validate_browser_bundle


def test_export_contract(tmp_path, monkeypatch):
    def layers(width):
        return [
            {"w": np.zeros((a, b), "f"), "b": np.zeros(b, "f")}
            for a, b in [(360, 256), (256, 256), (256, width)]
        ]

    params = dict(pi=layers(6), vf=layers(1), log_std=np.zeros(6, "f"),
                  gru=init(jax.random.PRNGKey(0)))
    norm = np.zeros(360, "f"), np.ones(360, "f"), np.float32(100)
    path = tmp_path / "fixture.npz"
    rows = [dict(name="texture-1701", steps=gen3.BLOCK, round=i + 1) for i in range(200)]
    gen3.save(path, (params, norm), (), rows)
    with pytest.raises(ValueError, match="history"):
        export_texture.export(path)

    # Substitute a test-only ledger so the fixture can exercise the full encoder.
    fields = [{k: str(v) for k, v in row.items()} for row in rows]
    monkeypatch.setattr(export_texture, "LEDGER",
                        hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest())
    bundle = export_texture.export(path)
    assert "vf" not in bundle["policy"] and "log_std" not in bundle["policy"]
    assert bundle["source"]["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    js = """
    import {parsePolicy} from './emu/viewer_src/src/policy.js';
    import {createRunner} from './emu/viewer_src/src/long.js';
    import fs from 'node:fs';
    const actor=createRunner(parsePolicy(fs.readFileSync(0,'utf8')));
    if(actor.h.length!==32 || actor.infer(new Float32Array(360)).length!==6) process.exit(1);
    """
    subprocess.run(["node", "--input-type=module", "-e", js], input=json.dumps(bundle),
                   cwd=gen3.ROOT, text=True, check=True)
    bundle["gen3"]["gru"]["bias"]["data_b64"] = "AAAA"
    with pytest.raises(ValueError, match="bias"):
        validate_browser_bundle(bundle)
