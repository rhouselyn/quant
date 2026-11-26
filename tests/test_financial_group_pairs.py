import math

import pytest
import torch

from quant_mvp.financial_return import within_group_pair_loss, validate_config


def test_pairs_use_only_unequal_labels_within_available_group():
    mu = torch.tensor([[0., .2, 100., -100.], [0., 0., 0., 0.]], requires_grad=True)
    y = torch.tensor([[0., 1., -10., 5.], [1., 1., 1., 1.]])
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    out = {'mu_log': mu, 'available': mask, 'effective_group': torch.tensor([[0, 0, 1, 0], [0, 0, 0, 0]])}
    loss = within_group_pair_loss(out, y, mask, 1.)
    assert loss.item() == pytest.approx(math.log1p(math.exp(-.2)))
    loss.backward()
    assert mu.grad[0, 0] > 0 and mu.grad[0, 1] < 0
    assert mu.grad[0, 2] == 0 and mu.grad[0, 3] == 0
    assert mu.grad[1].abs().sum() == 0
    assert within_group_pair_loss(out, y, torch.zeros_like(mask), 1.) is None


def test_pair_option_rejects_incompatible_configuration():
    cfg = dict(model_type='financial_return_v1', loss='faithful_mean_nll', within_group_pair_weight=.1)
    validate_config(cfg)
    with pytest.raises(ValueError, match='faithful decomposed'):
        validate_config(dict(cfg, loss='date_mean_nll'))
    with pytest.raises(ValueError, match='invalid within_group'):
        validate_config(dict(cfg, within_group_pair_weight=float('nan')))


def test_gap_weights_deemphasize_near_ties():
    mu = torch.tensor([[0., -.3, 1.]], requires_grad=True)
    y = torch.tensor([[0., .01, 1.]])
    mask = torch.ones_like(y, dtype=torch.bool)
    out = {'mu_log': mu, 'available': mask, 'effective_group': torch.zeros_like(y)}
    gaps = torch.tensor([.01, 1., .99])
    weights = gaps / (gaps + 1.)
    expected = (weights * torch.nn.functional.softplus(torch.tensor([.3, -1., -1.3]))).sum() / weights.sum()
    actual = within_group_pair_loss(out, y, mask, 1., gap_weighted=True)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(mu.grad).all()
