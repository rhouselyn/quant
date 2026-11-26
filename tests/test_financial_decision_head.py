import numpy as np
import pandas as pd
import pytest
import torch

from quant_mvp.financial_return import build_model, date_mean_nll, financial_statistics, NORMAL
from quant_mvp.financial_scoring import fuse_probability_epochs, validate_predictions
from quant_mvp import hierarchy_engine as engine
from test_financial_return import config, prep, cpu_threads, test_synthetic_training_and_probability_restore as restore
from test_training_resume import tiny_training


def test_zero_head_initialization_and_gradient_paths():
    cfg = config(loss='faithful_mean_nll', distribution_family=NORMAL)
    ids = np.arange(12)//6
    torch.manual_seed(123); plain = build_model(cfg, ids, prep(cfg)); state = torch.random.get_rng_state()
    torch.manual_seed(123); head = build_model(dict(cfg, decision_residual_head=True), ids, prep(cfg))
    assert torch.equal(state, torch.random.get_rng_state())
    for name, value in plain.state_dict().items():
        torch.testing.assert_close(value, head.state_dict()[name], rtol=0, atol=0)
    x, market = torch.randn(2,12,4,4), torch.randn(2,6)
    valid = torch.ones(2,12,dtype=torch.bool); valid[1,-1] = False
    output = head(x,None,market,valid)
    torch.testing.assert_close(output['mu_log'][valid], output['decision_score'][valid], rtol=0, atol=0)
    assert torch.isnan(output['decision_score'][~valid]).all()
    targets = torch.randn(2,12)*.03
    loss = torch.nn.functional.softplus(-output['decision_score'][valid]/head.s_ref).mean()
    grads = torch.autograd.grad(loss, list(head.parameters()), allow_unused=True)
    gradient = dict(zip((n for n,_ in head.named_parameters()),grads))
    assert gradient['decision_head.weight'].abs().sum() > 0
    assert gradient['alpha_head.weight'] is None and gradient['scale_head.weight'] is None
    with torch.no_grad(): head.decision_head.weight.normal_()
    output = head(x,None,market,valid)
    loss = torch.nn.functional.softplus(-output['decision_score'][valid]/head.s_ref).mean()
    gradient = torch.autograd.grad(loss, head.encoder.parameters(), allow_unused=True)
    assert any(g is not None and g.abs().sum() > 0 for g in gradient)
    risk = date_mean_nll(output, targets, valid, NORMAL, mean_s_ref=head.s_ref)
    assert torch.autograd.grad(risk,head.decision_head.weight,allow_unused=True)[0] is None


def test_separate_score_and_probability_fusion():
    frame=pd.DataFrame(dict(date=['2020-01-03']*4,symbol=['a','b']*2,epoch=[1,1,2,2],
        score=[1.,2.,3.,4.],mu_log=[.01,.02,.03,.04],scale_log=[.1]*4,available=[True]*4,
        effective_group=[0]*4,distribution_family=[NORMAL]*4,distribution_version=['shared_location_v1']*4,
        score_semantics=['residual_decision_log_scale']*4,market_log=[.01,.02,.03,.04],
        industry_log=[0.]*4,alpha_log=[0.]*4))
    validate_predictions(frame, {'decision_residual_head':True,'distribution_family':NORMAL})
    fused=fuse_probability_epochs(frame,[1,2]).sort_values('symbol')
    np.testing.assert_allclose(fused.score,[2.,3.]); np.testing.assert_allclose(fused.mu_log,[.02,.03])
    with pytest.raises(ValueError): validate_predictions(frame, {'distribution_family':NORMAL})
    with pytest.raises(ValueError): validate_predictions(frame.drop(columns='score_semantics'))


def test_decision_training_resume(tiny_training,tmp_path,monkeypatch):
    cfg,data=tiny_training
    cfg.update(decision_residual_head=True,decision_tail_weight=.1,within_group_pair_weight=.1)
    restore((cfg,data),tmp_path,monkeypatch,'decomposed_state',NORMAL,'faithful_group_pairs')


def test_zero_weight_training_matches_p6(tiny_training,tmp_path):
    cfg,data=tiny_training
    cfg=dict(cfg,model_type='financial_return_v1',mean_variant='decomposed_state',distribution_family=NORMAL,
             loss='faithful_mean_nll',within_group_pair_weight=.1,score_weight=0.,rankic_weight=0.,
             temporal_weight=0.,epochs=2,common_training_horizon=5)
    cfg.pop('augmentation'); cfg.pop('augmentation_groups')
    data[9]['financial_return']=financial_statistics(cfg,data[1],data[2],data[4],data[6])
    plain,zero=tmp_path/'plain',tmp_path/'zero'
    engine.train(cfg,plain,defer_test=True,device='cpu')
    engine.train(dict(cfg,decision_residual_head=True,decision_tail_weight=0.),zero,defer_test=True,device='cpu')
    a=torch.load(plain/'training_state.pt',weights_only=True)
    b=torch.load(zero/'training_state.pt',weights_only=True)
    for key,value in a['model'].items(): torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0)
    assert torch.count_nonzero(b['model']['decision_head.weight']) == 0
    for key in ('score','mu_log','scale_log'):
        np.testing.assert_array_equal(pd.read_parquet(plain/'validation_predictions.parquet')[key],
                                      pd.read_parquet(zero/'validation_predictions.parquet')[key])
