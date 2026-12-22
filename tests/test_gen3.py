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

    a, b, log = study.learner("long-735", tmp_path, fresh)
    c, _, _ = study.learner("slow-735", tmp_path, fresh)
    assert not log
    np.testing.assert_array_equal(a[0]["gru"]["inputs"], c[0]["gru"]["inputs"])
    assert a[0]["gru"]["bias"][0] == 4.5 and c[0]["gru"]["bias"][0] == 3.0
    assert model.memory_mask("dual").sum() == 64
    assert model.memory_mask("slow").sum() == 32
    np.testing.assert_array_equal(a[1][0], 0)
    np.testing.assert_array_equal(a[1][1], 1)
    study.save(tmp_path / "long-735.npz", a, b, [{"round": 1}])
    p, opt, log = study.learner("long-735", tmp_path, fresh)
    assert log == [{"round": 1}]
    for x, y in zip(jax.tree.leaves((a, b)), jax.tree.leaves((p, opt))):
        np.testing.assert_array_equal(x, y)


def test_training_curriculum_and_exam_isolation():
    start = model.start_teacher()
    assert model.lessons(0, start)["academy_episode_probability"] == 0
    m = {"falls": 0.001, "gravity": 0.96, "academy": 0.0}
    ready = model.advance(start, m)
    assert ready["ready"]
    assert model.lessons(1, ready)["academy_episode_probability"] == 0.15
    m.update(
        academy=0.15, attempts=100, lead=90, both=70, walk=45, ordinary_falls=0.001
    )
    assert model.advance(ready, m)["height"] == 12
    m.update(walk=0)
    assert model.advance(ready, m)["height"] == 4
    assert model.advance(ready, m)["share"] > 0.15
    m.update(ordinary_falls=0.01)
    assert model.advance(ready, m)["share"] < 0.15
    _, mix = study.routes(study.EXAM, 384)
    assert np.allclose(
        np.diff(mix["profile"][11::12, PROFILE_HALF + 2 : PROFILE_HALF + 4], axis=1),
        0.08,
    )
    np.testing.assert_array_equal(mix["middle"][9::12, 2], -mix["final"][9::12, 2])
    assert np.all(mix["start"][9::12] >= 330)


def test_scheduler_protects_depth_and_exams():
    names = study.roster()
    assert len(names) == 6 and len(set(names)) == 6
    for cost in (120, 34, 10):
        target = study.remaining_rounds(28000, cost, names, [0] * 6, False)
        assert target * study.BLOCK <= 140_000_000
        assert (target * 6 + 19) * cost < 28000
        assert study.remaining_rounds(300, cost, names, [2] * 6, True) < 3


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
        [dict(r, model="slow-735") for r in rows]
        + [dict(r, model="long-735") for r in candidate],
        ["long-735", "slow-735"],
    )
    assert len(paired) == 13
    assert paired[0]["net"] == 0 and paired[1]["net"] == 1 and paired[2]["net"] == -1
