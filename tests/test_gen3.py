"""Gen3 boundaries independent of an expensive GPU run."""

import jax
import jax.numpy as jnp
import numpy as np

from emu import gen3 as model
from emu.terrain_carpet_mjx import PROFILE_HALF
from scripts import gen3 as study


def actor_params():
    return {
        "gru": model.init(jax.random.PRNGKey(0), 8),
        "pi": [
            {"w": jnp.zeros((360, 8)), "b": jnp.zeros(8)},
            {"w": jnp.eye(8, 6), "b": jnp.zeros(6)},
        ],
    }


def test_sequence_has_per_world_memory_and_no_reset_leakage():
    p = actor_params()
    x = jax.random.normal(jax.random.PRNGKey(1), (7, 2, 360))
    h = jnp.zeros((2, model.WIDTH))
    done = jnp.zeros((7, 2)).at[3, 0].set(1.0)
    end, y = model.sequence(p, x, h, done, 1.0)
    _, reset = model.sequence(p, x, h, done, -1.0)
    np.testing.assert_allclose(y[4, 0], reset[4, 0], atol=1e-6)
    assert not np.allclose(y[4, 1], reset[4, 1])
    first, _ = model.sequence(p, x[:4], h, done[:4], 1.0)
    last, tail = model.sequence(p, x[4:], first, done[4:], 1.0)
    np.testing.assert_allclose(y[4:], tail, atol=1e-6)
    np.testing.assert_allclose(end, last, atol=1e-6)
    gradient = jax.grad(lambda u: model.sequence(p, u, h, done, 1.0)[1][5].sum())(x)
    assert np.linalg.norm(gradient[1, 1]) > 0
    assert np.linalg.norm(gradient[1, 0]) == 0


def test_fresh_training_has_no_actor_dependency_and_restores(tmp_path):
    import optax

    def fresh(seed):
        key = jax.random.PRNGKey(seed)
        p = actor_params()
        p["gru"] = model.init(key, 8)
        return p, optax.adam(0.001).init(p), key

    a, b, log = study.learner("free-735", tmp_path, fresh)
    c, _, _ = study.learner("reference-735", tmp_path, fresh)
    assert not log
    np.testing.assert_array_equal(a[0]["gru"]["inputs"], c[0]["gru"]["inputs"])
    assert a[0]["gru"]["bias"][0] == 4.5 and c[0]["gru"]["bias"][0] == 4.5
    assert model.memory_mask().sum() == 32
    assert model.memory_mask(True).sum() == -32
    np.testing.assert_array_equal(a[1][0], 0)
    np.testing.assert_array_equal(a[1][1], 1)
    study.save(tmp_path / "free-735.npz", a, b, [{"round": 1}])
    p, opt, log = study.learner("free-735", tmp_path, fresh)
    assert log == [{"round": 1}]
    for x, y in zip(jax.tree.leaves((a, b)), jax.tree.leaves((p, opt))):
        np.testing.assert_array_equal(x, y)


def test_training_curriculum_and_exam_isolation():
    for arm in ("free",):
        assert model.lessons(0, arm)["academy_episode_probability"] == 0
        late = model.lessons(1, arm, 80, 55)
        assert late["academy_episode_probability"] == 0.30
        assert late["academy_height_up_m"] == 0.08
        assert late["treatment"] == arm
    _, mix = study.routes(study.EXAM, 384)
    assert np.allclose(
        np.diff(mix["profile"][11::12, PROFILE_HALF + 2 : PROFILE_HALF + 4], axis=1),
        0.08,
    )
    np.testing.assert_array_equal(mix["middle"][9::12, 2], -mix["final"][9::12, 2])
    assert np.all(mix["start"][9::12] >= 330)


def test_scheduler_protects_depth_and_exams():
    names = study.roster()
    assert names == ["texture-1701", "valley-1701"]
    for cost in (120, 34, 10):
        target = study.remaining_rounds(28000, cost, names, [0] * len(names))
        assert target * study.BLOCK <= 210_000_000
        assert (target * len(names) + 21) * cost < 28000
        assert study.remaining_rounds(300, cost, names, [2] * len(names)) < 3


def test_evidence_carries_between_updates_but_not_between_lives():
    def feed(flags, top, x, done):
        one = jnp.ones((1, 1))
        m = {
            "lesson_top": jnp.array([[top]], bool),
            "lesson_progress": one * x,
            "academy_active": one,
            "lesson_height": one * 0.04,
            "episode_done": one * done,
            "support": one,
            "gravity_z": one,
            "bad_contact": one * 0,
            "episode_fell": one * 0,
        }
        return model.evidence(flags, m, 0.04)

    f, a = feed(jnp.zeros((1, 6), bool), [1, 0], 0.0, 0)
    assert a["lead"] == a["attempts"] == 1
    f, b = feed(f, [0, 1], 0.1, 0)
    assert b["both"] == 1 and b["attempts"] == 0
    f, c = feed(f, [0, 1], 0.4, 1)
    assert c["walk"] == 1
    _, d = feed(f, [0, 1], 0.4, 0)
    assert d["walk"] == 0 and d["attempts"] == 1


def test_wide_detour_is_valid_but_turn_or_fall_fails():
    fields = (
        "transition_stop_speed_mps positive_servo_shaft_work_j mean_stance_slip_proxy "
        "speed_mae_mps yaw_mae_rad_s best_forward_progress_m first_life_frames "
        "bad_contact_fraction walkaway_supported"
    )
    data = {k: np.zeros(3) for k in fields.split()}
    data.update(
        survived=[True, True, False],
        trail_turn=[False, True, False],
        mean_support=np.ones(3),
        final2s_horizontal_speed_mps=np.ones(3),
        transition_initial_vx_mps=np.full(3, 0.3),
        transition_final_vx_mps=np.full(3, 0.3),
        trail_x=[4.0, 4.0, 4.0],
        trail_y=[1.2, 0.01, 0],
    )
    rows = study.scores("pilot", data)
    assert [r["finish"] for r in rows] == [1, 0, 0]
    assert rows[0]["offset_m"] == 1.2 and rows[2]["offset_m"] is None
    data["trail_turn"][1] = False
    data["trail_x"][1] = 2.7
    assert study.scores("pilot", data)[1]["finish"] == 1
    data["trail_x"][1] = 4.0
    data["transition_stop_speed_mps"][1] = 0.25
    assert study.scores("pilot", data)[1]["finish"] == 0
    data["transition_stop_speed_mps"][1] = 0.0
    data["transition_final_vx_mps"][1] = 0.0
    assert study.scores("pilot", data)[1]["finish"] == 0


def test_paired_counts_are_split_by_situation():
    rows = [
        {
            "model": "Coach",
            "world": i,
            "case": case,
            "finish": int(i == 1),
            "survived": 1,
            "walkaway": 0,
            "offset_m": 0.0,
            "peak_m": 1.0,
            "speed_mae": 0.0,
            "yaw_mae": 0.0,
            "stop_speed": 0.0,
            "work_j": 1.0,
            "slip": 0.0,
        }
        for i, case in enumerate(study.CASES)
    ]
    candidate = [dict(r, model="candidate", finish=int(r["world"] == 0)) for r in rows]
    result = study.situations(rows + candidate, rows)
    assert len(result) == 24
    assert result[1]["gained"] == 1 and result[3]["lost"] == 1
    paired = study.contrasts(
        [dict(r, model="texture-1701") for r in rows]
        + [dict(r, model="valley-1701") for r in candidate],
        study.roster(),
    )
    assert len(paired) == 13
    assert paired[0]["net"] == 0 and paired[1]["net"] == 1 and paired[2]["net"] == -1


def test_passage_profile_is_bounded_and_revisitable():
    from emu.passage import profile

    seeds = jnp.arange(256)
    x, grade = profile(jnp, seeds, 0.08, 10, 0.055)
    np.testing.assert_array_equal(x, profile(jnp, seeds, 0.08, 10, 0.055)[0])
    assert (grade >= 0).all() and (grade <= 10).all()
    assert (x[:, : PROFILE_HALF + 1] == 0).all()
    delta = np.diff(x[:, PROFILE_HALF : PROFILE_HALF + 9], axis=1)
    np.testing.assert_array_equal(
        np.unique(np.rint(delta[:, 0] * 1000)), [-55, -33, 48, 80]
    )
    assert delta.min() >= -0.05501 and delta.max() <= 0.08001
    assert (
        (delta[:, 1:] == 0).any()
        and (delta[:, 1:] < 0).any()
        and (delta[:, 1:] > 0).any()
    )


def test_no_relief_for_ordinary_or_invalid_worlds_and_no_backtrack_farming():
    from emu.passage import TREATMENTS, payment

    active = np.array([1, 1, 0, 1], bool)
    bad = np.array([0, 0, 0, 1], bool)
    dx = np.array([0.01, -0.01, 0.01, 0.01])

    def pay(arm):
        return payment(
            np,
            active,
            bad,
            np.full(4, -100.0),
            dx,
            TREATMENTS[arm],
            np.full(4, 3.0),
            np.array([1, -1, 1, 1]),
            0.4,
        )

    np.testing.assert_array_equal(pay("free")[0], [0, 0, -100, -100])
    np.testing.assert_array_equal(pay("bearing")[0], [-25, -25, -100, -100])
    np.testing.assert_array_equal(pay("standard")[1], np.zeros(4))
    bonus = pay("bearing")[1]
    assert bonus[0] > 0 and bonus[1] + 3 < 0 and bonus.sum() < 0
    assert bonus[2] == bonus[3] == 0


def test_course_signal_uses_latest_raw_imu_and_preserves_coach():
    obs = jnp.zeros((2, 360)).at[:, -90 + 2].set(-1.0).at[:, -90 + 5].set(0.5)
    cmd = obs.at[:, -90 + 42].set(jnp.array([0.25, 0.5]))
    angle = model.integrate(jnp.zeros(2), cmd, obs, 0)
    np.testing.assert_allclose(angle, [-0.005, 0], atol=1e-6)
    reset = model.integrate(angle, cmd, obs, jnp.array([1, 0]))
    np.testing.assert_allclose(reset, [0, 0], atol=1e-6)
    modified = model.compass(obs, angle)
    np.testing.assert_array_equal(model.compass(obs, angle, False), obs)
    np.testing.assert_allclose(modified[:, 323], np.sin(angle), atol=1e-6)
    np.testing.assert_allclose(modified[:, 324], np.cos(angle), atol=1e-6)
    np.testing.assert_array_equal(modified[:, :323], obs[:, :323])
    np.testing.assert_array_equal(modified[:, 325:], obs[:, 325:])


def test_teacher_requires_actual_continuation_and_separates_drops():
    from emu.passage import advance, profile

    assert advance(32, 31, 31, 80) == 32
    assert advance(32, 100, 70, 80) == 36
    assert advance(32, 100, 0, 80) == 28
    assert advance(52, 100, 60, 55) == 55
    assert advance(8, 100, 0, 80) == 8
    x, _ = profile(jnp, jnp.arange(4096), 0.032, 5, 0.020)
    rise = np.rint(x[:, PROFILE_HALF + 1] * 1000)
    assert set(np.unique(rise)) == {-55, -28, -20, -12, 19, 32, 40, 80}
    assert 0.03 < np.mean((rise == 80) | (rise == -55)) < 0.07
    one = jnp.ones((1, 2))
    m = {
        "academy_active": one,
        "lesson_top": jnp.ones((1, 2, 2), bool),
        "lesson_progress": jnp.array([[0.4, 0.2]]),
        "lesson_height": jnp.array([[0.032, -0.020]]),
        "episode_done": one,
        "support": one,
        "gravity_z": one,
        "bad_contact": 1 - one,
        "episode_fell": 1 - one,
    }
    f, counts = model.evidence(jnp.zeros((2, 6), bool), m, 0.032, 0.02)
    assert counts["attempts"] == counts["drop_attempts"] == 1
    assert counts["walk"] == 1 and counts["drop_walk"] == 0
    assert not f.any()
    m["lesson_shoulder_start"] = jnp.array([[True, False]])
    _, bank = model.evidence(f, m, 0.032, 0.02)
    assert bank["attempts"] == bank["walk"] == 0
    assert bank["drop_attempts"] == 1


def test_runups_match_birth_and_move_only_the_ledge():
    cmd, course = study.runups(384)
    for row in (cmd, course["approach"], course["group"]):
        np.testing.assert_array_equal(row, np.repeat(row[::12], 12, axis=0))
    assert (course["grade"] == 0).all() and (course["push"] == 0).all()
    heights = course["profile"][:, PROFILE_HALF : PROFILE_HALF + 4]
    expected = np.tile(np.repeat([0, 28, 32, 36, 48, 80], 2), 32)
    np.testing.assert_array_equal(np.rint(heights[:, 2] * 1000), expected)
    np.testing.assert_array_equal(heights[1::2, 1], 0)
    np.testing.assert_array_equal(heights[::2, 1], heights[::2, 2])
    np.testing.assert_array_equal(course["walk_edge"], np.tile([1, 2], 192))


def test_extended_ceiling_and_paired_height_sweep():
    from emu.passage import advance, profile

    assert advance(80, 100, 62, 190) == 84
    assert advance(80, 100, 62, 80) == 80
    assert advance(188, 100, 65, 190) == 190
    assert advance(119, 100, 65, 120) == 120
    x, _ = profile(jnp, jnp.arange(1024), 0.19, 10, 0.12)
    rise = np.diff(x[:, PROFILE_HALF : PROFILE_HALF + 12])
    assert np.isclose(rise.max(), 0.19) and np.isclose(rise.min(), -0.12)
    cmd, c = study.limits(384)
    for v in cmd, c["approach"], c["group"]:
        np.testing.assert_array_equal(v, np.repeat(v[::12], 12, axis=0))
    np.testing.assert_array_equal(
        np.rint(c["profile"][:, PROFILE_HALF + 1] * 1000), np.tile(study.LIMITS_MM, 32)
    )


def test_free_candidate_loader_preserves_gru_and_norm(tmp_path):
    from scripts.candidate import read_actor

    def net(out):
        return [
            {"w": np.zeros((a, b), np.float32), "b": np.zeros(b, np.float32)}
            for a, b in ((360, 256), (256, 256), (256, out))
        ]

    p = {
        "pi": net(6),
        "vf": net(1),
        "log_std": np.ones(6, np.float32),
        "gru": model.init(jax.random.PRNGKey(0)),
    }
    p["pi"][1]["w"][0, 2] = 0.75
    norm = (np.zeros(360, np.float32), np.full(360, 4, np.float32), np.float32(1234))
    path = tmp_path / "checkpoint.npz"
    study.save(path, (p, norm), (), [{"name": "free-736", "steps": 1024, "round": 1}])
    (actor, _mean, std), _ = read_actor(path, 1024)
    assert actor["pi"][1]["w"][0, 2] == 0.75 and std[0] == 2
    np.testing.assert_array_equal(actor["gru"]["inputs"], p["gru"]["inputs"])
    with np.testing.assert_raises(ValueError):
        read_actor(path, 2048)


def test_long_viewer_matches_training_inference(tmp_path):
    import json
    import shutil
    import subprocess

    import pytest

    from emu.ppo import build_obs_norm_mask, normalize_obs
    from scripts import candidate

    if not shutil.which("node"):
        pytest.skip("Viewer parity requires Node")
    rng = np.random.default_rng(736)

    def mlp(size):
        return [
            {"w": rng.normal(0, 0.04, (a, b)).astype("f"), "b": np.zeros(b, "f")}
            for a, b in [(360, 256), (256, 256), (256, size)]
        ]

    params = {
        "pi": mlp(6),
        "vf": mlp(1),
        "log_std": np.zeros(6, "f"),
        "gru": model.init(jax.random.PRNGKey(736)),
    }
    mean = rng.normal(size=360).astype("f")
    var = rng.uniform(0.1, 2, 360).astype("f")
    weights = (params, (mean, var, np.float32(10)))
    folder = tmp_path / "emu-data" / "studies" / ("gen3-" + candidate.REVISION[:12])
    folder.mkdir(parents=True)
    (folder / "results.json").write_text(
        json.dumps(
            {"revision": candidate.REVISION, "smoke": False, "names": [candidate.NAME]}
        )
    )
    study.save(
        folder / "free-736.npz",
        weights,
        (),
        [{"name": candidate.NAME, "steps": candidate.STEPS, "round": 1}],
    )
    path = candidate.preserve(tmp_path)
    assert candidate.preserve(tmp_path) == path
    raw = rng.normal(size=(12, 360)).astype("f")
    raw[:, -88] = -1
    expected = []
    angle = jnp.float32(0)
    h = jnp.zeros(32)
    for i, row in enumerate(raw):
        if i:
            angle = model.integrate(angle, jnp.asarray(raw[i - 1]), jnp.asarray(row), 0)
        z = normalize_obs(
            model.compass(jnp.asarray(row), angle),
            mean,
            np.sqrt(var),
            jnp.asarray(build_obs_norm_mask()),
        )
        out, h = model.actor(params, z, h, model.memory_mask())
        expected.append(np.clip(out, -1, 1))
    js = """
    import {createRunner} from './emu/viewer_src/src/long.js';
    import fs from 'node:fs';
    const [actor,raw]=JSON.parse(fs.readFileSync(0,'utf8'));
    const policy=createRunner(actor);
    function play(){
      policy.reset();
      return raw.map((obs,i)=>{
        if(i)policy.observe(raw[i-1],obs.slice(-90));
        return [...policy.infer(obs)];
      })
    }
    console.log(JSON.stringify([play(),play()]));
    """
    output = subprocess.check_output(
        ["node", "--input-type=module", "-e", js],
        cwd=study.ROOT,
        text=True,
        input=json.dumps([candidate.browser_bundle(path, original=True), raw.tolist()]),
    )
    np.testing.assert_allclose(json.loads(output), [expected, expected], atol=1e-5)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        candidate.preserve(tmp_path)


def test_completed_study_requires_both_arms_and_all_panels(tmp_path):
    import json
    import zipfile
    import pytest

    folder = tmp_path / "SEND-THIS"
    folder.mkdir()
    report = dict(revision="a", names=study.roster(), rounds=2, steps=4 * study.BLOCK, smoke=False)

    def save(files, **changes):
        with zipfile.ZipFile(folder / study.SUMMARY, "w") as z:
            for name in files:
                z.writestr(name, json.dumps({**report, **changes}) if name == "results.json" else "data")

    save(study.EVIDENCE)
    assert study.completed(tmp_path, "a")
    for missing in ("texture.csv", "valley.csv", "edges.csv"):
        save(set(study.EVIDENCE) - {missing})
        with pytest.raises(RuntimeError, match="Conflicting"):
            study.completed(tmp_path, "a")
    save(study.EVIDENCE, names=["free-1701", "texture-1701"])
    with pytest.raises(RuntimeError, match="Conflicting"):
        study.completed(tmp_path, "a")


def test_lab_discovers_pinned_pair_once_and_skips_smoke(tmp_path, monkeypatch):
    import json
    from scripts import candidate

    sha = candidate.VALLEY
    folder = tmp_path / f"gen3-{sha[:12]}-valley"
    folder.mkdir()
    for name in study.ROSTER:
        (folder / f"{name}.npz").touch()
    monkeypatch.setattr(candidate, "browser_bundle", lambda path: {"gen3": {"name": path.stem}})
    report = folder / "results.json"
    for smoke in (True, False):
        report.write_text(json.dumps(dict(revision=sha, names=study.ROSTER, smoke=smoke)))
        for current in (sha, "b" * 40):
            actors = list(candidate.valley_actors(tmp_path, current))
            assert [a["gen3"]["name"] for a in actors] == (
                [] if smoke else [name + " · " + sha[:7] for name in study.ROSTER]
            )
