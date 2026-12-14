import numpy as np
import pytest
import torch
from torch import nn

from quant_mvp.cross_section import DynamicTanh, CrossSectionRefiner, entmax15
from quant_mvp.financial_return import build_model, date_mean_nll
from test_financial_return import config, prep


@pytest.mark.parametrize('mapping', ['self', 'softmax', 'entmax15', 'entmax15_signmag'])
def test_set_invariants_and_gradients(mapping):
    torch.manual_seed(3)
    m = CrossSectionRefiner(8, mapping, dropout=0).eval()
    z = torch.randn(3, 12, 8, requires_grad=True)
    mask = torch.ones(3, 12, dtype=torch.bool)
    mask[0] = False
    mask[1, 8:] = False
    y = m(z, mask)
    assert torch.isfinite(y).all() and y[0].eq(0).all()
    order = torch.randperm(12)
    torch.testing.assert_close(m(z[:, order], mask[:, order]), y[:, order])
    padded = torch.cat([z, torch.randn(3, 5, 8)], 1)
    masks = torch.cat([mask, torch.zeros(3, 5, dtype=torch.bool)], 1)
    torch.testing.assert_close(m(padded, masks)[:, :12], y)
    m.chunk = 1
    torch.testing.assert_close(m(z, mask), y)
    y.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    changed = z.detach().clone()
    changed[:, 3, 0] += 5
    other = m(changed, mask)
    if mapping == 'self':
        torch.testing.assert_close(y[:, 2], other[:, 2])
    else:
        assert not torch.equal(y[2, 2], other[2, 2])


def test_entmax_implicit_gradient_and_sparse_support():
    x = torch.tensor([[3., 1., -5.], [.3, .2, .1]], dtype=torch.double, requires_grad=True)
    p = entmax15(x)
    torch.testing.assert_close(p.sum(-1), torch.ones(2, dtype=x.dtype))
    assert p[0, -1] == 0
    assert torch.autograd.gradcheck(entmax15, (x,), eps=1e-5, atol=1e-5)


def test_signmag_head_has_explicit_direction_and_positive_magnitude():
    torch.manual_seed(3)
    model = CrossSectionRefiner(8, 'entmax15_signmag', dropout=0).eval()
    z = torch.randn(1, 4, 8)
    mask = torch.ones(1, 4, dtype=torch.bool)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(torch.tensor([1., 0.]))
        positive = model(z, mask)
        model.head.bias[0] = -1
        negative = model(z, mask)
    assert positive.gt(0).all()
    torch.testing.assert_close(negative, -positive)


def test_v2_bridge_loss_gradients_update_and_dyt():
    torch.set_num_threads(1)
    cfg = config(distribution_family='normal_log', loss='faithful_mean_nll')
    stats, ids = prep(cfg), np.arange(12)//6
    torch.manual_seed(42)
    a = build_model(cfg, ids, stats)
    torch.manual_seed(42)
    b = build_model(dict(cfg, model_type='financial_return_v2_cs'), ids, stats)
    for k, v in a.state_dict().items():
        torch.testing.assert_close(v, b.state_dict()[k], rtol=0, atol=0)
    x, market, mask = torch.randn(2,12,4,4), torch.randn(2,6), torch.ones(2,12,dtype=torch.bool)
    y = torch.randn(2,12)*.03
    for model in (a,b):
        out = model(x,None,market,mask)
        loss = date_mean_nll(out,y,mask,'normal_log',mean_s_ref=model.s_ref)
        loss.backward()
        torch.optim.AdamW(model.parameters()).step()
    for k,v in a.state_dict().items():
        torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
    dyt = build_model(dict(cfg,model_type='financial_return_v2_cs',stock_norm_variant='dyt_ln'),ids,stats)
    assert sum(isinstance(m,DynamicTanh) for m in dyt.modules()) == 5
    assert not any(isinstance(m,nn.LayerNorm) for m in dyt.modules())
    assert torch.isfinite(dyt(x,None,market,mask)['mu_log']).all()

    combo = build_model(dict(cfg, model_type='financial_return_v2_cs', stock_norm_variant='dyt_ln',
                             financial_cs_mapping='entmax15_signmag'), ids, stats)
    assert sum(isinstance(m, DynamicTanh) for m in combo.modules()) == 5
    assert combo.cs_refiner.head.out_features == 2
    combo_loss = date_mean_nll(combo(x, None, market, mask), y, mask, 'normal_log',
                               mean_s_ref=combo.s_ref)
    combo_loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in combo.parameters() if p.grad is not None)


def test_cross_section_industry_gain_decomposes_without_changing_within_signal():
    cfg = config(distribution_family='normal_log', loss='faithful_mean_nll')
    stats, ids = prep(cfg), np.arange(12)//6
    common = dict(cfg, model_type='financial_return_v2_cs', financial_cs_mapping='entmax15')
    models = []
    for gain in (None, 0., 1.):
        torch.manual_seed(9)
        item = dict(common)
        if gain is not None:
            item['financial_cs_industry_gain'] = gain
        models.append(build_model(item, ids, stats).eval())
    assert models[0].state_dict().keys() == models[2].state_dict().keys()
    for key, value in models[0].state_dict().items():
        torch.testing.assert_close(value, models[2].state_dict()[key], rtol=0, atol=0)
    x, market = torch.randn(2, 12, 4, 4), torch.randn(2, 6)
    mask = torch.ones(2, 12, dtype=torch.bool)
    outputs = [model(x, None, market, mask) for model in models]
    for key in outputs[0]:
        torch.testing.assert_close(outputs[0][key], outputs[1][key], rtol=0, atol=0,
                                   equal_nan=True)
    zero, full = outputs[0], outputs[2]
    torch.testing.assert_close(zero['alpha_log'], full['alpha_log'])
    torch.testing.assert_close(full['industry_log']-zero['industry_log'], full['cs_industry_log'])
    torch.testing.assert_close(full['mu_log']-zero['mu_log'], full['cs_industry_log'])
    for output in outputs:
        torch.testing.assert_close(output['market_log']+output['industry_log']+output['alpha_log'],
                                   output['mu_log'])
        for group in (slice(0, 6), slice(6, 12)):
            torch.testing.assert_close(output['cs_within_log'][:, group].mean(1), torch.zeros(2), atol=1e-8, rtol=0)
        torch.testing.assert_close(output['cs_industry_log'].mean(1), torch.zeros(2), atol=1e-8, rtol=0)

    with pytest.raises(ValueError, match='financial_cs_industry_gain'):
        build_model(dict(cfg, model_type='financial_return_v2_cs', financial_cs_industry_gain=.5), ids, stats)


def test_learnable_industry_pool_starts_as_mean_and_is_permutation_equivariant():
    cfg = config(distribution_family='normal_log', loss='faithful_mean_nll')
    stats, ids = prep(cfg), np.arange(12)//6
    common = dict(cfg, model_type='financial_return_v2_cs', financial_cs_mapping='entmax15')
    torch.manual_seed(11)
    mean = build_model(common, ids, stats).eval()
    torch.manual_seed(11)
    learned = build_model(dict(common, financial_industry_pooling='bounded_attention'), ids, stats).eval()
    assert learned.industry_pool_score.bias is None
    assert learned.industry_pool_score.weight.shape == (1, cfg['embedding_dim'])
    assert learned.industry_pool_score.weight.count_nonzero() == 0
    for key, value in mean.state_dict().items():
        torch.testing.assert_close(value, learned.state_dict()[key], rtol=0, atol=0)

    x, market = torch.randn(2, 12, 4, 4), torch.randn(2, 6)
    mask = torch.ones(2, 12, dtype=torch.bool)
    base, initial = mean(x, None, market, mask), learned(x, None, market, mask)
    for key in base:
        torch.testing.assert_close(base[key], initial[key], rtol=0, atol=0, equal_nan=True)
    for output in (base, initial):
        for group in (slice(0, 6), slice(6, 12)):
            torch.testing.assert_close(output['industry_pool_weight'][:, group].sum(1),
                                       torch.ones(2), rtol=0, atol=1e-7)

    with torch.no_grad():
        learned.industry_pool_score.weight.copy_(torch.arange(8).reshape(1, 8) / 4)
    changed = learned(x, None, market, mask)
    assert changed['industry_pool_weight'].std() > 0

    order = torch.randperm(12)
    permuted = build_model(dict(common, financial_industry_pooling='bounded_attention'), ids[order], stats).eval()
    permuted.load_state_dict({k: (v[order] if k == 'industry_ids' else v)
                              for k, v in learned.state_dict().items()})
    reordered = permuted(x[:, order], None, market, mask[:, order])
    for key in changed:
        torch.testing.assert_close(reordered[key], changed[key][:, order], equal_nan=True)

    learned.train()
    with torch.no_grad():
        learned.industry_head[-1].weight.fill_(.2)
    loss = learned(x, None, market, mask)['mu_log'].square().mean()
    loss.backward()
    assert learned.industry_pool_score.weight.grad.abs().sum() > 0

    with pytest.raises(ValueError, match='industry pooling'):
        build_model(dict(cfg, financial_industry_pooling='bounded_attention'), ids, stats)
