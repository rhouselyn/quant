import numpy as np
import pandas as pd
import torch

from quant_mvp.pretrained_direction import daily_window, stock_summaries, pool_legs, DirectionBCE


def test_window_ignores_future_and_tracks_suspension():
    days = pd.bdate_range('2020-01-01', periods=280)
    frame = pd.DataFrame({k: np.arange(280) + 100. for k in ('open', 'high', 'low', 'close')}, index=days)
    frame['volume'], frame['amount'] = 10., 1000.
    frame.loc[days[255], ['volume', 'amount']] = 0
    a, mask, dates = daily_window(frame, days, days[255])
    frame.loc[days[256]:] = 99999
    b, other, _ = daily_window(frame, days, days[255])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(mask, other)
    assert not mask[-1] and a[-1, 3] == a[-2, 3] and a[-1, 4] == 0
    scale, simple = stock_summaries(a[None], mask[None])
    assert scale[0, -1] == 1 / 256 and simple.shape == (1, 32)
    assert dates.max() == days[255]


def test_basket_permutation_and_bce_gradient():
    rng = np.random.default_rng(7)
    z, scales, market = rng.normal(size=(3, 50, 16)), rng.normal(size=(3, 50, 6)), rng.normal(size=(3, 6))
    order = np.r_[rng.permutation(40), 40 + rng.permutation(10)]
    np.testing.assert_allclose(pool_legs(z, scales, market), pool_legs(z[:, order], scales[:, order], market), atol=1e-6)
    x = torch.tensor([-.7, .3, 1.1], requires_grad=True)
    y, w = torch.tensor([0., 1., 1.]), torch.tensor([.95, .05, 1.])
    loss = (torch.nn.functional.binary_cross_entropy_with_logits(x, y, reduction='none') * w).sum() / 2
    loss.backward()
    torch.testing.assert_close(x.grad, (x.detach().sigmoid() - y) * w / 2)
    assert DirectionBCE()(torch.zeros(3, 158)).shape == (3, 1)
