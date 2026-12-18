import csv
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from emu.gen2 import lesson, panel, shadow_positions
from scripts import gen2
from scripts.studio import manifest
from scripts.studio_progress import progress


def test_full_paired_design():
    cells = panel()
    assert len(set(cells)) == len(cells) == 64
    for height in (32, 40, 100):
        for distance in (220, 470):
            for speed in (.25, .45):
                assert {(c.physical_mm, c.visual_mm) for c in cells if
                        c.approach_mm == distance and c.speed == speed and not c.grade
                        and c.lift_mm == 12 and {c.physical_mm, c.visual_mm} <= {0, height}
                        } == {(0, 0), (0, height), (height, 0), (height, height)}


def test_school_distribution():
    draws = np.random.default_rng(735).random((10000, 5))
    yes = np.ones(len(draws), bool)
    active, h, d, speed, lift = lesson(np, draws, yes, ~yes)
    assert .73 < active.mean() < .77
    assert set(np.rint(h*1000)) >= {8, 28, 32, 40, 64, 80}
    assert d.min() >= .18 and d.max() <= .49
    assert set(np.rint(lift*1000)) == {12, 36, 60}
    assert np.abs(np.corrcoef(h, speed)[0, 1]) < .04
    assert not lesson(np, draws, ~yes, ~yes)[0].any()
    selected, h, d, speed, _ = lesson(np, draws, ~yes, yes)
    assert .18 < selected.mean() < .22
    assert not speed[selected].any() and h.max() <= .08 and d[selected].max() <= .26


def test_shadow_is_separate_and_follows_slot_recycling():
    xp = pytest.importorskip("jax.numpy")
    pos = xp.zeros((2, 5, 3)).at[:, :, 0].set(xp.array([.5, 1.5, 2.5, -.5, 1.5]))
    virtual = shadow_positions(xp, pos, [0, 1, 2, 3], xp.array([.1, -.1]))
    np.testing.assert_allclose(virtual[:, :, 2], [[0,.1,.1,0,0], [0,-.1,-.1,0,0]])
    assert not pos[:, :, 2].any()


def test_real_cli_and_studio(tmp_path):
    m = manifest(Path("launch.json").read_text())
    assert m["module"] == "scripts.gen2" and m["profile"] == "h40"
    assert m["target_step"] == gen2.STEPS == 916*4096*32
    out = subprocess.check_output([sys.executable, "-m", "scripts.gen2", "--plan",
                                   "--root", str(tmp_path)], text=True)
    assert '"gen2": true' in out and '"physical_profile": "h40"' in out
    assert not list(tmp_path.iterdir())
    assert "--resume" not in gen2.train_args(tmp_path)
    ckpt = tmp_path / "runs/gen2-s735/checkpoints"
    ckpt.mkdir(parents=True)
    (ckpt / "recovery.pkl").touch()
    assert gen2.train_args(tmp_path)[-2:] == ["--resume", "auto"]
    focus = dict(manifest=m, root=str(tmp_path))
    students = [dict(name=m["students"][0])]
    (tmp_path/m["result"]).touch()
    assert progress(focus, students, "", True)["phase"] == "Champion exams"
    (tmp_path/"champion").mkdir()
    (tmp_path/"champion/pulse.json").touch()
    assert progress(focus, students, "", True)["phase"] == "Student training"


def test_evidence_and_resume(tmp_path, monkeypatch):
    calls = []
    def fake_call(root, name, module, *args):
        calls.append(name)
        folder = root/name.split("-")[0]
        if "pulse" in name:
            with zipfile.ZipFile(folder/"pulse.zip","w") as z:
                z.writestr("summary.json", json.dumps({"headlines":[]}))
        else:
            (folder/"first100.npz").touch()
            gen2.write_rows(folder/"worlds.csv", [
                dict(**c._asdict(), seed=seed, rep=rep, early_failure=0, lead_foot_top=0,
                     both_feet_top_five=0, safe_cross=0, survived=1, lab_near_traversal=0)
                for seed in gen2.SEEDS for rep in range(2) for c in panel()])
    monkeypatch.setattr(gen2,"call",fake_call)
    for _ in range(2):
        gen2.run_exam(tmp_path,"champion",gen2.BASE)
    assert len(calls)==2
    gen2.run_exam(tmp_path,"student",gen2.BASE)
    gen2.report(tmp_path, ["champion","student"])
    assert "Matched comparison" in (tmp_path/"report.md").read_text()
    with (tmp_path/"summary.csv").open() as f:
        assert len(list(csv.DictReader(f)))==128
    (tmp_path/"checkpoints").mkdir()
    (tmp_path/"checkpoints/final.pkl").touch()
    gen2.pack(tmp_path)
    with zipfile.ZipFile(tmp_path/"results-emu-gen2.zip") as z:
        assert "champion/worlds.csv" in z.namelist()
        assert not any(n.endswith(".pkl") for n in z.namelist())
    (tmp_path/"champion/worlds.csv").write_text("bad data")
    with pytest.raises(ValueError,match="Changed"):
        gen2.run_exam(tmp_path,"champion",gen2.BASE)
