import numpy as np
import pandas as pd
import pytest
import torch
from quant_mvp.data_trials import quality_channels, training_date_weights
from quant_mvp.model import extreme_score_loss, rank_ic_loss
from quant_mvp.hierarchy import industry_exposure_loss, masked_infonce


def test_quality_prefix_and_missing_semantics():
    raw = np.ones((5, 2, 3))
    observed = np.array([[False, True], [True, True], [False, True], [False, True], [True, True]])
    raw[2, 0, 0] = np.nan
    result = quality_channels(raw, observed)
    np.testing.assert_array_equal(result[:3], quality_channels(raw[:3], observed[:3]))
    np.testing.assert_allclose(result[:, 0, 2], [1, 0, .025, .05, 0])
    assert result[2, 0, 1] == pytest.approx(1/3)
    assert result[2, 0, 0] == 0


def test_date_weights_use_training_calendar_only():
    dates = pd.date_range('2010-01-01', periods=12, freq='YS')
    weights = training_date_weights(dates, np.arange(8), '2018-01-01T00:00:00+08:00', 5.)
    assert weights[:8].mean() == pytest.approx(1)
    assert np.all(np.diff(weights[:8]) > 0)
    assert not weights[8:].any()
    with pytest.raises(ValueError):
        training_date_weights(dates, np.arange(10), '2018-01-01', 5.)


def test_four_objectives_weight_dates_without_batch_renormalization():
    torch.manual_seed(7)
    scores = torch.randn(2, 8, requires_grad=True)
    target = torch.randn(2, 8)
    labels = torch.tensor([[1., -1., 1., -1., 0, 0, 0, 0]]).repeat(2, 1)
    valid = torch.ones_like(scores, dtype=torch.bool)
    groups = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]).repeat(2, 1)
    q, k = torch.randn(2, 8, 4), torch.randn(2, 8, 4)
    funcs = [lambda sl, w: extreme_score_loss(scores[sl], labels[sl], date_weight=w),
             lambda sl, w: rank_ic_loss(scores[sl], target[sl], date_weight=w),
             lambda sl, w: industry_exposure_loss(scores[sl], groups[sl], valid[sl], date_weight=w),
             lambda sl, w: masked_infonce(q[sl], k[sl], valid[sl], date_weight=w)]
    weight = torch.tensor([.4, 1.6])
    for f in funcs:
        torch.testing.assert_close(f(slice(None), None), f(slice(None), torch.ones(2)))
        expected = sum(f(slice(i, i+1), None) * weight[i] for i in range(2)) / 2
        torch.testing.assert_close(f(slice(None), weight), expected)
        torch.testing.assert_close(f(slice(None), weight*2), expected*2)
