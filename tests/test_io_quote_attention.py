from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from io_quote_attention_model import FEATURE_NAMES, QuoteAttention, quote_panel


def test_quote_panel_keeps_contract_identity_and_masks_leading_days():
    dates = pd.to_datetime(["2025-01-02", "2025-01-03"])
    expiry = pd.Timestamp("2025-01-17")
    keys = ["trade_date", "symbol", "expiry", "strike", "call_put",
            "open", "high", "low", "close", "settlement", "prev_settlement",
            "volume_contracts", "open_interest", "delta"]
    chain = pd.DataFrame([
        (day, cp, expiry, 4000., cp, np.nan, 10., 5., 7., 8., 9., 0., 100., .5)
        for day in dates for cp in ("C", "P")
    ], columns=keys)
    spot = pd.Series(4000., index=dates)
    quotes, available, windows = quote_panel(chain, spot, pd.DataFrame({"date": [dates[0]]}))
    assert quotes.shape == (2, 2, len(FEATURE_NAMES))
    assert available.all() and np.isnan(quotes[:, :, FEATURE_NAMES.index("open")]).all()
    np.testing.assert_equal(quotes[0, :, FEATURE_NAMES.index("call_put")], [1., -1.])
    np.testing.assert_equal(windows[0], np.arange(-19, 1))


def test_masked_contract_and_future_day_cannot_change_prediction():
    torch.manual_seed(42)
    model = QuoteAttention(12, 8, 6).eval()
    quotes = torch.randn(21, 6, 12)
    windows = torch.arange(20).reshape(1, -1)
    available = torch.ones(21, 6, dtype=torch.bool)
    available[:, -1] = False
    context = torch.randn(1, 8)
    candidates = torch.randn(1, 4, 6)
    with torch.no_grad():
        baseline = model(quotes, available, windows, context, candidates)
        quotes[:, -1] = 100.
        quotes[-1] = -100.
        perturbed = model(quotes, available, windows, context, candidates)
        permutation = torch.tensor([4, 0, 1, 5, 3, 2])
        reordered = model(quotes[:, permutation], available[:, permutation], windows, context, candidates)
    assert (baseline[0].diff() >= 0).all()
    for observed, masked, permuted in zip(baseline, perturbed, reordered):
        torch.testing.assert_close(observed, masked)
        torch.testing.assert_close(observed, permuted)
