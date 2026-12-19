"""Contracts at the boundaries between the public recipe, trainer and viewer."""

import json
from pathlib import Path

import numpy as np
import pytest

from emu import cli, school, run
from emu.policy_export import load_exported_actor_for_exam
from emu.viewer_server import sensor_lab_robot_xml
from scripts import gen2, qualify
from scripts.school import arguments
from scripts.verify_showcase_release import verify_approved_release


def test_release_matches_evaluated_actor_and_physics():
    path = gen2.BASE
    manifest = verify_approved_release(path, path.with_name("release_approval.json"))
    benchmark = json.loads(path.with_name("benchmark.json").read_text())
    params, norm, actor = load_exported_actor_for_exam(path)
    assert manifest["step"] == school.FINAL == 193462272
    assert actor["artifact_sha256"] == benchmark["exam"]["actors"]["student"][1]
    assert json.loads(path.read_bytes())["robot_xml"] == sensor_lab_robot_xml()
    result = benchmark["result"]
    assert all(qualify.checks(result).values())
    assert not result["target80"] and not result["review_for_main"]


def test_real_cli_and_stage_transitions(tmp_path, monkeypatch):
    seed = 735
    (tmp_path / "school.json").write_text(json.dumps(school.plan(seed, "abc")))
    configs = []

    def parse(args):
        configs.append((run.one_run_config(args), args.resume))
        return 0

    monkeypatch.setattr(run, "train_one", parse)
    previous = None
    step = 0
    for stage, target in school.STAGES.items():
        cli.main(arguments(tmp_path, seed, stage))
        config, resume = configs[-1]
        school.validate(config, "abc", resume)
        assert school.registered(config)
        assert config.steps == target
        assert resume == (
            str(tmp_path / "runs" / previous / "checkpoints/final.pkl")
            if previous
            else ""
        )
        options, replay = school.options(config, step, {"run_name": previous})
        assert options["arm"] == stage
        if stage == "base":
            assert replay is None
        else:
            assert replay[0].shape == (7944, 360)
            np.testing.assert_allclose(replay[2], 0.30)
        previous = f"{stage}-{seed}"
        step = target
        checkpoint = Path(config.run_dir) / "checkpoints/final.pkl"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"stage receipt")
        (tmp_path / (previous + ".json")).write_text(
            json.dumps({"checkpoint": school.sha(checkpoint)})
        )
        assert arguments(tmp_path, seed, stage)[-2:] == ["--resume", "auto"]
        school.validate(config, "abc", "auto")
        with pytest.raises(ValueError):
            school.validate(config, "other", "auto")
    (tmp_path / "runs/demo-735/checkpoints/final.pkl").write_bytes(b"wrong parent")
    with pytest.raises(ValueError, match="parent"):
        school.validate(config, "abc", "auto")
