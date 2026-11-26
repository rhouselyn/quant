import copy

import numpy as np
import pytest
import torch

from quant_mvp.financial_return import build_model, date_mean_nll, NORMAL, MIXTURE
from test_financial_return import config, prep, cpu_threads


@pytest.mark.parametrize('family', [NORMAL, MIXTURE])
def test_mean_gradient_is_date_equal_mse_and_scale_gradient_is_nll(family):
    y = torch.tensor([[.5, -.1, float('nan')], [.03, float('nan'), float('nan')]])
    valid = torch.isfinite(y)
    mu = torch.zeros_like(y, requires_grad=True)
    scale = torch.full_like(y, .02, requires_grad=True)
    out = dict(mu_log=mu, scale_log=scale, available=torch.ones_like(valid))
    loss = date_mean_nll(out, y, valid, family, mean_s_ref=.04)
    gm, gs = torch.autograd.grad(loss, (mu, scale))
    reference = -.5 * y.nan_to_num() / .04**2 / valid.sum(1)[:, None]
    torch.testing.assert_close(gm, reference)
    nll = date_mean_nll(out, y, valid, family)
    torch.testing.assert_close(gs, torch.autograd.grad(nll, scale)[0])
    assert date_mean_nll(out, y, valid & False, family, mean_s_ref=.04) is None


@pytest.mark.parametrize('family', [NORMAL, MIXTURE])
def test_risk_cannot_change_mean_optimizer_trajectory(family):
    cfg = config(loss='faithful_mean_nll', distribution_family=family)
    model = build_model(cfg, np.arange(12)//6, prep(cfg))
    with torch.no_grad():
        model.alpha_head.weight.normal_()
        model.scale_head.weight.normal_()  # Exercise the shared-trunk path.
        model.scale_head.bias.fill_(-6.)  # Force very large risk gradients/clipping.
    reference = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    mean_params = [p for n, p in reference.named_parameters() if not n.startswith('scale_head.')]
    ref_opt = torch.optim.AdamW(mean_params, lr=.001, weight_decay=.01)
    x, market = torch.randn(2,12,4,4), torch.randn(2,6)
    available = torch.ones(2,12,dtype=torch.bool)
    valid = available.clone(); valid[1,5:] = False
    y = torch.randn(2,12)*.1
    y[0,0] = .6
    for _ in range(3):
        opt.zero_grad(set_to_none=True); ref_opt.zero_grad(set_to_none=True)
        output = model(x, None, market, available)
        risk = date_mean_nll(dict(output, mu_log=output['mu_log'].detach()), y, valid, family)
        shared = [p for n,p in model.named_parameters() if not n.startswith('scale_head.')]
        assert all(g is None for g in torch.autograd.grad(risk, shared, allow_unused=True, retain_graph=True))
        loss = date_mean_nll(output, y, valid, family, mean_s_ref=model.s_ref)
        loss.backward()
        ro = reference(x, None, market, available)
        mse = torch.stack([.5*((ro['mu_log'][i,valid[i]]-y[i,valid[i]])/reference.s_ref).square().mean()
                           for i in range(2)]).mean()
        mse.backward()
        model.clip_grad_norm_(1.)
        torch.nn.utils.clip_grad_norm_(mean_params, 1.)
        opt.step(); ref_opt.step()
        for (name, p), (_, q) in zip(model.named_parameters(), reference.named_parameters()):
            if not name.startswith('scale_head.'):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
                for key in ('exp_avg','exp_avg_sq'):
                    torch.testing.assert_close(opt.state[p][key], ref_opt.state[q][key], rtol=0, atol=0)
    assert not torch.equal(model.scale_head.weight, reference.scale_head.weight)


def test_faithful_controls_are_budget_and_seed_matched():
    from evaluate_dataset_three_year import compare_portfolios
    portfolios = {a:(None,dict(arm=a,seed=42,budget=8,ensemble=False))
                  for a in ('B0','P2','P3','P4','P5')}
    pairs = compare_portfolios(portfolios)
    assert {('P4','P2'),('P5','P3'),('P5','P4'),('P4','B0'),('P5','B0')} <= set(pairs)
    with pytest.raises(ValueError, match='unsupported financial loss'):
        cfg = config(loss='typo')
        build_model(cfg, np.arange(12)//6, prep(cfg))
