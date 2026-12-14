"""Synthetic accounting and gradient gates; no candidate data are evaluated."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import sys


spec = importlib.util.spec_from_file_location("allocflow_ledger", Path(__file__).parents[1] / "scripts/allocflow_ledger.py")
ledger = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ledger)


def test_registered_runner_resume_and_future_state_contract(monkeypatch):
    scripts = str(Path(__file__).parents[1] / "scripts")
    monkeypatch.syspath_prepend(scripts)
    import run_allocflow_transfer as runner
    result = runner.selfcheck()
    assert result["optimizer_resume_exact"]
    assert result["policy_gradient_resume_exact"]
    assert result["future_settlement_does_not_change_friday_input"]


def test_conditional_scope_only_uses_explicit_completed_parent_business_outcomes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import run_allocflow_transfer as runner
    parent = dict(stage="complete", selected=dict(L=None, S=None), history=dict(status="not_entered"))
    assert runner.failed_sides(parent) == ["L", "S"]
    parent.update(selected=dict(L="L_FLOW_RL_ens", S="S_FLOW_RL_ens"),
                  history=dict(status="complete", accepted=dict(L=True, S=False)))
    assert runner.failed_sides(parent) == ["S"]
    parent["history"]["accepted"]["S"] = True
    assert runner.failed_sides(parent) == []
    parent["history"]["status"] = "unknown"
    with pytest.raises(AssertionError):
        runner.failed_sides(parent)


def test_parent_success_runs_whole_successor_as_noop_without_models(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import run_allocflow_transfer as runner
    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(runner, "condition_gate", lambda: runner.write(tmp_path / "condition.json", dict(failed_sides=[])))
    def forbidden(*args, **kwargs):
        raise AssertionError("a successful parent must not create a model or read a panel")
    monkeypatch.setattr(runner.policy, "PolicyHead", forbidden)
    monkeypatch.setattr(runner, "load_panel", forbidden)
    actions = ["preflight", "reuse", "panels"]
    actions += [f"train_{side}_{kind}_{seed}" for side in runner.SIDES for kind in runner.KINDS for seed in runner.SEEDS]
    actions += ["training_gate", "fixed_validation"]
    actions += [f"cash_{kind}_{seed}" for kind in ("GAUSS", "FLOW") for seed in runner.SEEDS]
    actions += ["cash_validation", "select", "native_history", "history", "report"]
    for action in actions:
        runner.main(action)
    assert runner.read(tmp_path / "complete.json")["status"] == "not_triggered"
    assert not list(tmp_path.glob("*.pt")) and not list(tmp_path.glob("*.npz"))


@pytest.mark.parametrize("count", [2, 17])
def test_short_roster_uses_full_union_and_keeps_rejected_intentions(tmp_path, monkeypatch, count):
    import hashlib
    import json
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import allocflow_data as data
    dates = pd.DatetimeIndex(["2018-01-05"])
    folder = tmp_path / "outputs/announcement_drift_v1/a001"
    folder.mkdir(parents=True)
    path = folder / "validation_events.parquet"
    symbols = np.array([f"S{i:02}" for i in range(count + 1)])
    pd.DataFrame(dict(date=[dates[0]] * len(symbols), symbol=symbols, arm=["S"] * len(symbols),
                      desired=[.8 / count] * count + [0.],
                      filled=[.8 / count] * (count - 1) + [0., 0.])).to_parquet(path, index=False)
    (folder / "complete.json").write_text(json.dumps({"files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}}))
    inputs = {}
    result = data._original_short_roster(tmp_path, "validation", dates, symbols, inputs)
    np.testing.assert_array_equal(result[0, :count], np.arange(count))
    assert (result[0, count:] == -1).all() and len(inputs) == 2


@pytest.mark.parametrize("side", [1, -1])
def test_rejected_retained_removed_missing_and_parent_drift(side):
    # A retained; B removed; C rejected; D filled with missing return marked flat.
    previous = np.array([.31, .21, 0., 0.])
    desired = np.array([.25, 0., .2, .15])
    returns = np.array([.1, -.8, .9, np.nan])
    held = np.array([.25, 0., 0., .15])
    turn = .06 + .21 + .15
    trading = turn * .003
    borrow = .4 * .12 * 10 / 365 if side < 0 else 0.
    net = side * .025 - trading - borrow
    expected = dict(net=net, gross_ret=side * .025, turnover=turn,
                    trading_cost=trading, borrow_cost=borrow, held=held,
                    next_previous=np.array([.275, 0., 0., .15]) / (1 + net))
    for function in (ledger.settle_numpy, ledger.settle_torch):
        actual = function(previous, desired, returns, [True, True, False, True], side, 30, .12, 10)
        for key, value in expected.items():
            np.testing.assert_allclose(actual[key], value, rtol=0, atol=1e-15)


@pytest.mark.parametrize("side", [1, -1])
def test_settlement_gradient_finite_difference_with_removed_old_position(side):
    previous = np.array([.15, .25, .12, 0.])
    desired = torch.tensor([.22, .19, 0., .11], dtype=torch.float64, requires_grad=True)
    returns = np.array([.08, -.04, .5, .2])
    fill = [True, True, True, False]

    def evaluate(x, function):
        result = function(previous, x, returns, fill, side, 30, .12, 7)
        return result["net"] + .1 * result["next_previous"].sum()

    evaluate(desired, ledger.settle_torch).backward()
    # Avoid zero-weight |x| kink; removed target remains fixed at zero.
    for index in (0, 1, 3):
        x = desired.detach().numpy().copy()
        x[index] += 1e-6
        high = evaluate(x, ledger.settle_numpy)
        x[index] -= 2e-6
        low = evaluate(x, ledger.settle_numpy)
        assert desired.grad[index].item() == pytest.approx((high - low) / 2e-6, abs=1e-10)
    assert torch.isfinite(desired.grad).all()


def test_decision_mark_uses_friday_not_next_monday_settlement():
    weights = np.array([.3, .2])
    friday = np.array([.1, -.05])
    for function in (ledger.decision_mark_numpy, ledger.decision_mark_torch):
        observed = function(weights, friday, .0015, -1, .12, 4)
        nav = 1 - (.03 - .01) - .0015 - .5 * .12 * 4 / 365
        np.testing.assert_allclose(observed["netnav"], nav, atol=1e-15)
        np.testing.assert_allclose(observed["marked_weights"], weights * (1 + friday) / nav, atol=1e-15)
        # Adversarial future label/exit changes can alter settlement, not this API.
        future_a = ledger.settle_numpy([0., 0.], weights, [-.8, -.8], [1, 1], -1, 30, .12, 7)
        future_b = ledger.settle_numpy([0., 0.], weights, [.8, .8], [1, 1], -1, 30, .12, 20)
        assert future_a["net"] != future_b["net"]
        again = function(weights, friday, .0015, -1, .12, 4)
        for key in observed:
            np.testing.assert_array_equal(observed[key], again[key])
        assert float(observed["cash"]) < 1
        assert float(observed["cash_balance"]) > 1


def test_batched_multistep_gradients_and_numpy_bridge():
    desired = torch.tensor([[[.2, .3], [.3, .2]], [[.3, .1], [.1, .4]]], dtype=torch.float64, requires_grad=True)
    previous = torch.zeros_like(desired)
    for _ in range(3):
        actual = ledger.settle_torch(previous, desired, [.02, -.01], [True, True], -1, 30, .12, 7)
        expected = ledger.settle_numpy(previous.detach().numpy(), desired.detach().numpy(), [.02, -.01], [True, True], -1, 30, .12, 7)
        for key in expected:
            np.testing.assert_allclose(actual[key].detach(), expected[key], atol=1e-15, rtol=0)
        previous = actual["next_previous"]
    actual["net"].sum().backward()
    assert desired.grad.shape == desired.shape and torch.isfinite(desired.grad).all()
    assert actual["net"].shape == (2, 2)


def test_reward_tail_penalty_bankruptcy_and_teacher_gate():
    # Delta itself is in percentage-point log growth, including unclipped +60%.
    rets = np.array([[.6, -.1, -.03, .02, 0., .01], [0., 0., -1., 0., 0., 0.]])
    teacher = np.zeros(6)
    delta = 100 * np.log1p(rets[0])
    expected = delta.mean() - .4 * (-delta[[1, 2]]).mean()
    for function in (ledger.sixweek_reward_numpy, ledger.sixweek_reward_torch):
        result = function(rets, teacher)
        np.testing.assert_allclose(result, [expected, -100.], atol=1e-14)
        with pytest.raises(ValueError, match="teacher"):
            function(rets, [-1., 0., 0., 0., 0., 0.])
        with pytest.raises(ValueError, match="six"):
            function(np.zeros(5), np.zeros(5))
    x = torch.tensor(rets, dtype=torch.float64, requires_grad=True)
    ledger.sixweek_reward_torch(x, teacher).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert (x.grad[1] == 0).all()


def test_missing_held_marks_fail_but_cash_and_empty_lists_work():
    for function in (ledger.decision_mark_numpy, ledger.decision_mark_torch):
        with pytest.raises(ValueError, match="missing"):
            function([.3], [np.nan], 0., 1, 0., 4)
        result = function([0., 0.], [np.nan, np.nan], 0., 1, 0., 4)
        np.testing.assert_allclose(result["netnav"], 1.)
        np.testing.assert_allclose(result["cash"], 1.)
        empty = function([], [], 0., -1, .12, 4)
        np.testing.assert_allclose(empty["netnav"], 1.)


@pytest.mark.parametrize("side", [1, -1])
def test_independent_parent_replay_bridge_on_synthetic_intervals(monkeypatch, side):
    root = Path(__file__).parents[1]
    monkeypatch.setenv("QUANT_PROJECT_ROOT", str(root))
    parent_spec = importlib.util.spec_from_file_location(
        "allocflow_parent_bridge", root / "outputs/rank_risk_v1/a005/source/rank_risk_parent.py")
    parent = importlib.util.module_from_spec(parent_spec)
    parent_spec.loader.exec_module(parent)
    dates = pd.date_range("2017-01-06", periods=3, freq="7D")
    targets = np.array([[.3, .2, .1], [.25, 0., .2], [0., .3, .2]])
    returns = np.array([[.1, -.1, np.nan], [.05, .1, -.02], [-.1, .02, .03]])
    fill = np.array([[True, False, True], [True, True, True], [True, True, False]])
    frame = pd.DataFrame([
        dict(date=d, symbol=symbol, exit_week=d + pd.Timedelta(days=10),
             long_entry=fill[i, j], short_entry=fill[i, j], long_r=returns[i, j],
             short_r=returns[i, j], long_close=(j == 0), short_close=(j == 0), borrow_days=7.)
        for i, d in enumerate(dates) for j, symbol in enumerate("ABC")])
    plans = {d: {(side, symbol): float(targets[i, j]) for j, symbol in enumerate("ABC")
                 if targets[i, j] > 0} for i, d in enumerate(dates)}
    expected, _ = parent.replay(frame, dates, (20, 10, 0., 0.), 30, .12,
                                target_picker=lambda g, *_: plans[g.date.iloc[0]])
    previous = np.zeros(3)
    for i in range(3):
        actual = ledger.settle_numpy(previous, targets[i], returns[i], fill[i], side, 30, .12, 7)
        for key in ("net", "gross_ret", "turnover", "trading_cost", "borrow_cost"):
            np.testing.assert_allclose(actual[key], expected.iloc[i][key], atol=1e-15, rtol=0)
        previous = actual["next_previous"]


def test_mark_gradient_and_batched_reward_without_future_data():
    weights = torch.tensor([[.2, .3], [.1, .4]], dtype=torch.float64, requires_grad=True)
    actual = ledger.decision_mark_torch(weights, [.1, -.02], [.001, .002], -1, .12, 4)
    expected = ledger.decision_mark_numpy(weights.detach().numpy(), [.1, -.02], [.001, .002], -1, .12, 4)
    for key in expected:
        np.testing.assert_allclose(actual[key].detach(), expected[key], atol=1e-15, rtol=0)
    actual["marked_weights"].square().sum().backward()
    assert torch.isfinite(weights.grad).all()
