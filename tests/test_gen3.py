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

    a, b, log = study.learner("progress-736", tmp_path, fresh)
    c, _, _ = study.learner("standard-736", tmp_path, fresh)
    assert not log
    np.testing.assert_array_equal(a[0]["gru"]["inputs"], c[0]["gru"]["inputs"])
    assert a[0]["gru"]["bias"][0] == 4.5 and c[0]["gru"]["bias"][0] == 4.5
    assert model.memory_mask().sum() == 32
    assert model.memory_mask(True).sum() == -32
    np.testing.assert_array_equal(a[1][0], 0)
    np.testing.assert_array_equal(a[1][1], 1)
    study.save(tmp_path / "progress-736.npz", a, b, [{"round": 1}])
    p, opt, log = study.learner("progress-736", tmp_path, fresh)
    assert log == [{"round": 1}]
    for x, y in zip(jax.tree.leaves((a, b)), jax.tree.leaves((p, opt))):
        np.testing.assert_array_equal(x, y)


def test_training_curriculum_and_exam_isolation():
    for arm in study.ARMS:
        assert model.lessons(0, arm)["academy_episode_probability"] == 0
        late = model.lessons(1, arm)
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
    assert names == ["standard-736", "relief-736", "progress-736"]
    for cost in (120, 34, 10):
        target = study.remaining_rounds(28000, cost, names, [0] * 3)
        assert target * study.BLOCK <= 210_000_000
        assert (target * 3 + 14) * cost < 28000
        assert study.remaining_rounds(300, cost, names, [2] * 3) < 3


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
        [dict(r, model="standard-736") for r in rows]
        + [dict(r, model="progress-736") for r in candidate],
        ["progress-736", "standard-736"],
    )
    assert len(paired) == 13
    assert paired[0]["net"] == 0 and paired[1]["net"] == 1 and paired[2]["net"] == -1


def test_passage_profile_is_bounded_and_revisitable():
    from emu.passage import profile

    seeds = jnp.arange(256)
    x, grade = profile(jnp, seeds, 0.08, 10)
    np.testing.assert_array_equal(x, profile(jnp, seeds, 0.08, 10)[0])
    assert (grade >= 0).all() and (grade <= 10).all()
    assert (x[:, : PROFILE_HALF + 1] == 0).all()
    delta = np.diff(x[:, PROFILE_HALF : PROFILE_HALF + 9], axis=1)
    np.testing.assert_array_equal(np.unique(np.rint(delta[:, 0] * 1000)), [-55, 44, 80])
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
        return payment(np, active, bad, np.full(4, -100.0), dx, TREATMENTS[arm])

    np.testing.assert_array_equal(pay("standard")[0], [-100] * 4)
    np.testing.assert_array_equal(pay("relief")[0], [-25, -25, -100, -100])
    np.testing.assert_array_equal(pay("progress")[0], [-100] * 4)
    np.testing.assert_allclose(pay("progress")[1], [0.45, -0.45, 0, 0])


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
