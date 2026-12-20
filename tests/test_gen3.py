"""Gen3 boundaries independent of an expensive GPU run."""

import jax
import jax.numpy as jnp
import numpy as np

from emu import gen3 as model
from emu.terrain_carpet_mjx import PROFILE_HALF
from scripts import gen3 as study


def test_zero_head_and_memory_control():
    key = jax.random.PRNGKey(735)
    p = model.init(key)
    h = jnp.ones((2, model.WIDTH))
    x = jnp.ones((2, 360))
    base = jnp.linspace(-1.0, 1.0, 12).reshape(2, 6)
    action, stored, _ = model.act((p, 1.0, 0.0, key), 1, x, base, h)
    np.testing.assert_array_equal(action, base)
    zero, _ = model.cell(p, h * 0, x[:, -90:], 1.0)
    reset, _ = model.cell(p, h, x[:, -90:], 0.0)
    np.testing.assert_array_equal(zero, reset)
    assert not np.allclose(stored, reset)
    noisy, _, _ = model.act((p, 1.0, 1.0, key), 1, x, base, h)
    assert np.max(np.abs(noisy - base)) <= model.LIMIT
    assert np.abs(noisy).max() <= 1.0


def test_dead_tail_cannot_affect_live_advantages():
    b = {
        "value": jnp.array([[1.0], [2.0], [3.0], [4.0]]),
        "reward": jnp.array([[0.2], [-1.0], [0.5], [0.6]]),
        "live": jnp.array([[True], [True], [False], [False]]),
    }
    a = model.targets(b)
    changed = model.targets(
        dict(b, value=b["value"].at[2:].set(200), reward=b["reward"].at[2:].set(-200))
    )
    assert float(a["target"][1, 0]) == -1.0
    np.testing.assert_array_equal(a["advantage"], changed["advantage"])
    np.testing.assert_array_equal(a["advantage"][2:], 0.0)


def test_update_and_optimizer_checkpoint(tmp_path):
    key = jax.random.PRNGKey(42)
    p = model.init(key)
    x = jax.random.normal(key, (64, 4, 90))
    samples = {
        "x": x,
        "h": jnp.zeros((64, 4, model.WIDTH)),
        "raw": x[:, :, :6] * model.SIGMA,
        "mean": jnp.zeros((64, 4, 6)),
        "reward": x[:, :, 0],
        "live": jnp.ones((64, 4), bool),
        "value": jnp.zeros((64, 4)),
    }
    opt = model.optimizer.init(p)
    trained, state, loss = model.update(p, opt, samples, 1.0, key)
    assert np.isfinite(loss) and np.linalg.norm(trained["head"][:, :6]) > 0
    path = tmp_path / "pilot.npz"
    study.save(path, trained, state, [{"round": 1}])
    restored, resumed, ledger = study.restore(path, p, opt)
    assert ledger == [{"round": 1}]
    for a, b in zip(
        jax.tree.leaves((trained, state)), jax.tree.leaves((restored, resumed))
    ):
        np.testing.assert_array_equal(a, b)


def test_matched_course_ablation_and_unseen_obstacle():
    cmd, mix = study.routes(study.EXAM, 384)
    same, short = study.routes(study.EXAM, 384, single=True)
    np.testing.assert_array_equal(cmd, same)
    for k in mix.keys() - {"profile"}:
        np.testing.assert_array_equal(mix[k], short[k])
    i = PROFILE_HALF
    np.testing.assert_array_equal(
        mix["profile"][:, : i + 2], short["profile"][:, : i + 2]
    )
    assert np.all(np.diff(short["profile"][:, i + 1 :], axis=1) == 0)
    assert np.allclose(np.diff(mix["profile"][11::12, i + 2 : i + 4], axis=1), 0.08)
    assert not np.array_equal(mix["profile"], study.routes(7350000, 384)[1]["profile"])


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


def test_no_progress_bonus_beyond_command_or_during_stop():
    metrics = {
        "vx": jnp.array([0.0, 0.3]),
        "yaw_rate": 0.0,
        "bad_contact": 0.0,
        "physical_heading_rad_after_step": 0.0,
    }
    rewards = model.reward(metrics, jnp.zeros((2, 3)), jnp.array([0.0, 0.006]), True)
    assert rewards[0] > rewards[1]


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
