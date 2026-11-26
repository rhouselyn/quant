import pytest
import torch

from quant_mvp.hierarchy import HierarchicalRanker


def model(mode=None, context='cross', dim=16, dated=False):
    cfg = dict(n_features=3, d_model=dim, embedding_dim=dim, n_layers=1,
               dropout=0., temporal_encoder='attn', attention_heads=4, temporal_heads=4,
               global_layers=1, lookback=8, market_features=6, relation_gate_init=0.,
               freeze_relation_gates=True)
    if mode:
        cfg.update(conditional_score=mode, conditional_context=context, conditional_rank=8)
    if dated:
        cfg.update(industry_ids_path='fixture', unknown_industry_id=2)
    torch.manual_seed(42)
    return HierarchicalRanker(cfg, torch.tensor([0, 0, 1, 2])).eval()


@pytest.mark.parametrize('mode', ['bilinear', 'adaln'])
@pytest.mark.parametrize('context', ['cross', 'self'])
def test_initial_identity_parameters_and_gradient_wakeup(mode, context):
    base, arm = model(), model(mode, context)
    for name, value in base.state_dict().items():
        torch.testing.assert_close(value, arm.state_dict()[name], rtol=0, atol=0)
    h = torch.randn(2, 4, 16)
    available = torch.tensor([[True, True, True, False], [True, True, True, True]])
    market = torch.randn(2, 6)
    baseline = base.relate(h, market, available)[1]
    actual = arm.relate(h, market, available)[1]
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    expected_count = 8 * (16 + 32) + (8 if mode == 'bilinear' else 0)
    assert sum(p.numel() for p in arm.parameters()) - sum(p.numel() for p in base.parameters()) == expected_count
    loss = (actual[available] * torch.arange(1., available.sum() + 1)).sum()
    loss.backward()
    first = arm.condition_gain if mode == 'bilinear' else arm.condition_scale.weight
    assert first.grad.abs().sum() > 0
    assert arm.condition_projection.weight.grad.abs().sum() == 0
    with torch.no_grad():
        first.add_(-.01 * first.grad)
    arm.zero_grad()
    arm.relate(h, market, available)[1][available].square().sum().backward()
    assert arm.condition_projection.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('mode', ['bilinear', 'adaln'])
@pytest.mark.parametrize('context', ['cross', 'self'])
def test_context_mask_permutation_and_self_control(mode, context):
    arm = model(mode, context)
    with torch.no_grad():
        if mode == 'bilinear':
            arm.condition_gain.fill_(.2)
        else:
            arm.condition_scale.weight.normal_(std=.2)
    h = torch.randn(1, 4, 16)
    valid = torch.tensor([[True, True, True, False]])
    ids = arm.industry_ids
    def score(values, mask=valid, groups=ids):
        return arm._score_context(values, values, mask, groups)[1]
    original = score(h)
    changed = h.clone()
    changed[:, 3] = float('nan')
    # Invalid tokens cannot enter either summary.
    torch.testing.assert_close(score(changed)[:, :3], original[:, :3])
    changed = h.clone()
    changed[:, 1] += torch.randn(16) * 4
    if context == 'self':
        torch.testing.assert_close(score(changed)[:, 0], original[:, 0], atol=0, rtol=0)
    else:
        assert not torch.allclose(score(changed)[:, 0], original[:, 0])
    permutation = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(score(h[:, permutation], valid[:, permutation], ids[permutation]),
                               original[:, permutation], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('mode', ['bilinear', 'adaln'])
def test_dated_industry_and_singleton_context(mode):
    arm = model(mode, dated=True)
    h = torch.randn(2, 4, 16)
    valid = torch.tensor([[True, False, False, False], [True, True, True, True]])
    ids = torch.tensor([[0, 0, 1, 2], [2, 0, 1, 2]])
    means = arm._cross_summary_means(h, valid, ids)
    assert torch.equal(means[0, 0], torch.zeros(32))
    assert torch.equal(means[1, [0, 3], :16], torch.zeros(2, 16))
    windows = torch.randn(2, 4, 8, 3)
    outputs = arm(windows, None, torch.randn(2, 6), valid, ids)
    assert torch.isfinite(outputs[2]).all()


def test_rejects_unsupported_conditional_mode():
    with pytest.raises(ValueError, match='conditional scoring'):
        model('bad')
