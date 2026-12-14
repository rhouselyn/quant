"""Synthetic fixed-book arithmetic, quote timing and frozen-import contracts."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch


SPEC = importlib.util.spec_from_file_location("fixed_reward_test", Path(__file__).parents[1] / "scripts/allocflow_fixed_reward.py")
fixed = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixed)


def fixture():
    dates = pd.bdate_range("2016-01-11", periods=24)
    entry = pd.Timestamp("2016-01-11 09:30", tz="Asia/Shanghai").tz_convert("UTC").value
    decision = pd.Timestamp("2016-01-08 15:00", tz="Asia/Shanghai").tz_convert("UTC").value
    panel = dict(dates=np.array(["2016-01-08"], dtype="datetime64[ns]"), symbols=np.array(["A", "B"]),
                 entry_ns=np.array([entry]), decision_ns=np.array([decision]), window_starts_L=np.array([0]),
                 window_starts_S=np.array([0]), roster_L=np.array([[0, 1]]), roster_S=np.array([[0, 1]]),
                 fill_L=np.array([[True, False]]), fill_S=np.array([[True, False]]))
    frame = pd.DataFrame([dict(date=day, symbol=symbol, open=100., close=100. * 1.01**(i+1), volume=10.)
                          for i, day in enumerate(dates) for symbol in ["A", "B"]])
    return panel, frame, dates


def test_equation4_hand_example_simple_returns_fixed_weights_sign_and_gradient():
    returns = torch.tensor([[.01, -.005], [-.02, .006]] * 12, dtype=torch.double)
    weights = torch.tensor([[.2, -.4], [-.2, .4]], dtype=torch.double, requires_grad=True)
    actual = fixed.fixed_sharpe(weights, returns)
    normalized = .85 * weights.detach().numpy() / (np.abs(weights.detach().numpy()).sum(1, keepdims=True) + 1e-8)
    pnl = normalized @ returns.numpy().T
    expected = np.sqrt(252) * pnl.mean(1) / (pnl.std(1, ddof=0) + 1e-8)
    np.testing.assert_allclose(actual.detach(), expected, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(actual[0], -actual[1], atol=1e-13, rtol=0)
    actual[0].backward()
    assert torch.isfinite(weights.grad).all() and weights.grad.abs().sum() > 0
    torch.testing.assert_close(fixed.fixed_sharpe(torch.zeros(2), returns), torch.tensor(0., dtype=torch.double))
    with pytest.raises(ValueError, match="finite"):
        fixed.fixed_sharpe(weights, torch.full((24, 2), torch.nan))


def test_entry_open_first_then_stale_holdings_unfilled_cash_without_preentry_return():
    panel, frame, dates = fixture()
    frame.loc[(frame.symbol == "A") & (frame.date == dates[0]), "close"] = 110.
    frame.loc[(frame.symbol == "A") & (frame.date == dates[1]), ["close", "volume"]] = [np.nan, 0.]
    frame.loc[(frame.symbol == "A") & (frame.date == dates[2]), "close"] = 121.
    extra = pd.DataFrame([dict(date=dates[0]-pd.Timedelta(days=3), symbol="A", open=999., close=999., volume=10.)])
    paths = fixed.return_paths(panel, "L", pd.concat([extra, frame]), dates)
    np.testing.assert_allclose(paths["returns"][0, :3, 0], [.1, 0., .1], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(paths["returns"][0, :, 1], 0.)
    assert paths["eligible"].tolist() == [True]
    assert paths["entered"].tolist() == [[True, False]] and paths["stale"][0, 1, 0]
    assert paths["coverage"]["records"][0]["unfilled_entries"] == 1
    assert paths["bar_ns"][0, 0] > panel["entry_ns"][0]
    assert pd.Timestamp(paths["bar_ns"][0, -1], tz="UTC") < fixed.CUTOFF


def test_incomplete_calendar_and_missing_filled_open_are_reported_without_dropping_roster():
    panel, frame, dates = fixture()
    paths = fixed.return_paths(panel, "S", frame, dates[:-1])
    assert paths["starts"].tolist() == [0] and paths["eligible"].tolist() == [False]
    assert paths["coverage"]["records"][0]["reason"] == "insufficient_train_calendar"
    frame.loc[(frame.symbol == "A") & (frame.date == dates[0]), "open"] = np.nan
    paths = fixed.return_paths(panel, "S", frame, dates)
    assert paths["coverage"]["records"][0]["reason"] == "invalid_filled_entry_open"
    assert paths["coverage"]["registered"] == 1 and paths["returns"].shape == (1, 24, 2)
    np.testing.assert_array_equal(panel["roster_S"], [[0, 1]])


def test_training_cutoff_rejects_entry_and_excludes_late_horizon():
    panel, frame, dates = fixture()
    panel["entry_ns"][0] = pd.Timestamp("2018-01-02 09:30", tz="Asia/Shanghai").value
    with pytest.raises(ValueError, match="cutoff"):
        fixed.return_paths(panel, "L", frame, dates)
    panel["entry_ns"][0] = pd.Timestamp("2017-12-20 09:30", tz="Asia/Shanghai").value
    panel["decision_ns"][0] = pd.Timestamp("2017-12-15 15:00", tz="Asia/Shanghai").value
    future = pd.bdate_range("2017-12-20", periods=24)
    paths = fixed.return_paths(panel, "L", frame, future)
    assert not paths["eligible"][0]
    assert paths["coverage"]["records"][0]["reason"] == "insufficient_train_calendar"


def test_runtime_uses_scoped_frozen_imports_and_checks_source_hash(tmp_path, monkeypatch):
    if os.name == "nt":
        tmp_path = Path("\\\\?\\" + str(tmp_path))
    out = tmp_path / "outputs/allocflow_transfer_small_v1/a004"
    source = out / "source/scripts"
    source.mkdir(parents=True)
    texts = {"allocflow_policy.py": "BOX = 'a004-old'\n", "allocflow_ledger.py": "VALUE = 7\n",
             "allocflow_data.py": "import allocflow_ledger\ndef value(): return allocflow_ledger.VALUE\n",
             "run_allocflow_transfer.py": "import os\nfrom pathlib import Path\nLIB=Path(os.environ['QUANT_PROJECT_ROOT'])/'library'\nimport allocflow_policy as policy\nimport allocflow_ledger as ledger\ndef check():\n import allocflow_data\n return policy.BOX, allocflow_data.value()\n"}
    for name, text in texts.items():
        (source / name).write_text(text, encoding="utf8")
    hashes = {str(source / name): hashlib.sha256((source / name).read_bytes()).hexdigest() for name in texts}
    (out / "manifest.json").write_text(json.dumps(dict(files=hashes)), encoding="utf8")
    live = types.ModuleType("allocflow_policy"); live.BOX = "a005-wide"
    monkeypatch.setitem(sys.modules, "allocflow_policy", live)
    monkeypatch.setenv("QUANT_PROJECT_ROOT", "unrelated-caller-root")
    runtime = fixed.load_runtime(tmp_path)
    runtime.fixed_paths = {"S": "synthetic"}
    assert runtime.check() == ("a004-old", 7)
    assert sys.modules["allocflow_policy"] is live and runtime.fixed_paths["S"] == "synthetic"
    assert runtime.OUT == out and runtime.ROOT == tmp_path
    assert runtime.LIB == tmp_path / "library"
    assert os.environ["QUANT_PROJECT_ROOT"] == "unrelated-caller-root"
    (source / "allocflow_policy.py").write_text("BOX='changed'", encoding="utf8")
    with pytest.raises(ValueError, match="SHA"):
        fixed.load_runtime(tmp_path)
