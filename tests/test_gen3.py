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
    h = jnp.zeros((2, 32))
    done = jnp.zeros((7, 2)).at[3, 0].set(1.0)
    end, y = model.sequence(p, x, h, done, 1.0)
    _, reset = model.sequence(p, x, h, done, 0.0)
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

    a, b, log = study.learner("memory-735", tmp_path, fresh)
    c, _, _ = study.learner("reset-735", tmp_path, fresh)
    assert not log
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(c)):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(a[1][0], 0)
    np.testing.assert_array_equal(a[1][1], 1)
    study.save(tmp_path / "memory-735.npz", a, b, [{"round": 1}])
    p, opt, log = study.learner("memory-735", tmp_path, fresh)
    assert log == [{"round": 1}]
    for x, y in zip(jax.tree.leaves((a, b)), jax.tree.leaves((p, opt))):
        np.testing.assert_array_equal(x, y)


def test_training_curriculum_and_exam_isolation():
    for arm in study.ARMS:
        flat = model.lessons(arm, 0, 1)
        mature = model.lessons(arm, 1, 1)
        assert flat["terrain_exposure"] == flat["specialist_mix"] == 0
        assert mature["academy_height_up_m"] == 0.08
        assert (
            abs(sum(v for k, v in mature.items() if k.startswith("focus_weight_")) - 1)
            < 1e-6
        )
    assert (
        model.lessons("memory", 0.3, 1)["terrain_exposure"]
        > model.lessons("late", 0.3, 1)["terrain_exposure"]
    )
    assert model.lessons("combined", 1, 0.3)["terrain_height_m"] < 0.02
    _, mix = study.routes(study.EXAM, 384)
    assert np.allclose(
        np.diff(mix["profile"][11::12, PROFILE_HALF + 2 : PROFILE_HALF + 4], axis=1),
        0.08,
    )
    np.testing.assert_array_equal(mix["middle"][9::12, 2], -mix["final"][9::12, 2])
    assert np.all(mix["start"][9::12] >= 330)


def test_scheduler_protects_depth_and_exams():
    slow = study.roster(28000, 120, study.BLOCK)
    fast = study.roster(28000, 22, study.BLOCK)
    assert 3 <= len(slow) < len(fast) <= 16
    for names, cost in [(slow, 120), (fast, 22)]:
        target = study.remaining_rounds(28000, cost, names, [0] * len(names), False)
        assert target * study.BLOCK >= study.MIN_STEPS
        assert (target + 2) * len(names) * cost < 28000
        assert study.remaining_rounds(300, cost, names, [2] * len(names), True) < 3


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
        [dict(r, model="reset-735") for r in rows]
        + [dict(r, model="memory-735") for r in candidate],
        ["memory-735", "reset-735"],
    )
    assert len(paired) == 13
    assert paired[0]["net"] == 0 and paired[1]["net"] == 1 and paired[2]["net"] == -1
