from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from io_native_data import DAYS, MONEYNESS, chain_grid, surface_samples, variant_legs
from run_io_native import OptionModel


def test_grid_keeps_unbracketed_tenor_missing():
    today = pd.Timestamp("2024-01-05")
    points = pd.DataFrame([(today, today + pd.Timedelta(days=d), "close", np.exp(k), .2)
                           for d in (20, 70) for k in (-.06, 0., .06)],
                          columns=["trade_date", "expiry", "source", "strike_ratio", "iv"])
    result = chain_grid(points, [today]).reshape(len(DAYS), len(MONEYNESS))
    np.testing.assert_allclose(result[:3], .2)
    assert np.isnan(result[3]).all()


def test_model_uses_only_history_through_signal_date():
    dates = pd.bdate_range("2024-01-01", periods=26)
    weeks = pd.DataFrame({"date": [dates[19]], "exit": [dates[25]]})
    grid = np.arange(len(dates))[:, None].astype(float)
    before, label = surface_samples(weeks, dates, grid)
    grid[20:] = 1000
    after, changed = surface_samples(weeks, dates, grid)
    np.testing.assert_equal(before, after)
    assert label[0, 0] != changed[0, 0]


def test_shared_payoff_head_preserves_candidate_order():
    torch.manual_seed(42)
    model = OptionModel(40, 30, 16).eval()
    windows = torch.randn(2, 20, 40)
    contexts = torch.randn(2, 30)
    candidates = torch.randn(2, 4, 16)
    permutation = [3, 2, 0, 1]
    q, iv, pnl = model(windows, contexts, candidates)
    qr, ivr, pnlr = model(windows, contexts, candidates[:, permutation])
    torch.testing.assert_close(q, qr)
    torch.testing.assert_close(iv, ivr)
    torch.testing.assert_close(pnl[:, permutation], pnlr)
    assert (q.diff() >= 0).all()


def test_expanded_put_uses_target_tenor_and_moneyness():
    date = pd.Timestamp("2024-01-05")
    options = pd.DataFrame([(f"IO-{d}-{k}", date + pd.Timedelta(days=d), k, 4000., "P", 20., 5., 5., -.3)
                            for d in (30, 56) for k in (3900., 4000.)],
                           columns=["symbol", "expiry", "strike", "forward", "call_put",
                                    "volume_contracts", "open", "settlement", "delta"])
    selected = variant_legs(options, date, "protect", 55, -.025)
    assert [x[0] for x in selected] == ["IO-56-3900.0"]
