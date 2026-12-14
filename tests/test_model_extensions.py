import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from quant_mvp.financial_return import industry_projection_loss
from quant_mvp.model import AttentionEncoder
from quant_mvp import hierarchy_engine as engine
from test_training_resume import tiny_training
from test_training_resume import test_epoch_resume_matches_continuous_training as run_ranker_restore
from test_financial_return import test_synthetic_training_and_probability_restore as run_financial_restore
from quant_mvp.financial_return import NORMAL


def test_projection_orthogonality_masks_and_gradients():
    mu = torch.tensor([[1., 3., -1., -3., 100.]], requires_grad=True)
    valid = torch.tensor([[True, True, True, True, False]])
    output = dict(mu_log=mu, available=torch.ones_like(valid), effective_group=torch.tensor([[0, 0, 1, 1, 0]]))
    target = torch.zeros_like(mu)
    loss = industry_projection_loss(output, target, valid, 1.)
    torch.testing.assert_close(loss, torch.tensor(2.))
    loss.backward()
    torch.testing.assert_close(mu.grad, torch.tensor([[.5, .5, -.5, -.5, 0.]]))
    shifted = dict(output, mu_log=mu.detach()+7)
    torch.testing.assert_close(industry_projection_loss(shifted,target,valid,1.),loss.detach())
    one_group = dict(output,effective_group=torch.zeros_like(output['effective_group']))
    assert industry_projection_loss(one_group,target,valid,1.).item()==0
    assert industry_projection_loss(output,target,torch.zeros_like(valid),1.) is None


def test_group_training_resume(tiny_training,tmp_path,monkeypatch):
    cfg,data=tiny_training
    cfg['industry_projection_weight']=1.
    run_financial_restore((cfg,data),tmp_path,monkeypatch,'decomposed_state',NORMAL,'faithful_mean_nll')


def test_differential_training_resume(tiny_training,tmp_path,monkeypatch):
    tiny_training[0]['differential_attention']=True
    run_ranker_restore(tiny_training,tmp_path,monkeypatch,'joint','cpu')


def test_differential_causality_initialization_and_gradients():
    args=dict(input_dim=4,d_model=8,embedding_dim=8,n_heads=2,n_layers=2,dropout=0.)
    torch.manual_seed(42); baseline=AttentionEncoder(**args)
    torch.manual_seed(42); model=AttentionEncoder(**args,differential_attention=True)
    for k,v in baseline.state_dict().items():torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
    x=torch.randn(3,9,4); changed=x.clone();changed[:,5:]+=100
    first=model(x,return_sequence=True,normalize=False)
    second=model(changed,return_sequence=True,normalize=False)
    torch.testing.assert_close(first[:,:5],second[:,:5])
    assert model(x[:,:5]).shape==(3,8)
    first.square().sum().backward()
    for block in model.blocks:
        for p in (block.diff_q_proj.weight,block.diff_lambda.weight):
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    restored=AttentionEncoder(**args,differential_attention=True)
    restored.load_state_dict(model.state_dict(),strict=True)
    torch.testing.assert_close(restored(x),model(x))
    with pytest.raises(ValueError):AttentionEncoder(**args,differential_attention=True,fox_forget=True)


def test_differential_training_and_standard_scoring(tiny_training,tmp_path,monkeypatch):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    import score_dataset_standard as scorer
    cfg,data=tiny_training; data=list(data)
    data[6]=pd.date_range('2017-09-15',periods=24,freq='W-FRI')
    cfg.update(differential_attention=True,epochs=2)
    monkeypatch.setattr(engine,'arrays',lambda unused:tuple(data))
    run=tmp_path/'run';engine.train(cfg,run,defer_test=True,device='cpu')
    state=torch.load(run/'training_state.pt',weights_only=True)
    assert state['completed_epochs']==2 and any('diff_q_proj' in k for k in state['teacher'])
    monkeypatch.setattr(scorer,'arrays',lambda unused:tuple(data))
    monkeypatch.setattr(scorer,'verified_snapshot',lambda unused:dict(end_exclusive='2021-01-08T00:00:00+08:00',snapshot_id='synthetic'))
    audit=tmp_path/'audit.json';audit.write_text(json.dumps({'pass':True}))
    out=tmp_path/'scores.parquet'
    scorer.main(['validation','--run',str(run),'--snapshot',str(tmp_path),'--out',str(out),'--reuse-audit',str(audit),'--device','cpu'])
    frame=pd.read_parquet(out)
    assert set(frame.epoch)=={1,2} and np.isfinite(frame.score).all()


def test_attention_sink_is_causal_shape_preserving_and_restorable():
    args=dict(input_dim=4,d_model=8,embedding_dim=8,n_heads=2,n_layers=2,dropout=0.)
    torch.manual_seed(42); baseline=AttentionEncoder(**args)
    torch.manual_seed(42); model=AttentionEncoder(**args,attention_sink_token=True)
    assert set(model.state_dict()) == set(baseline.state_dict()) | {'sink_token'}
    for key,value in baseline.state_dict().items():
        torch.testing.assert_close(value,model.state_dict()[key],rtol=0,atol=0)
    x=torch.randn(3,9,4); changed=x.clone();changed[:,5:]+=100
    first=model(x,return_sequence=True,normalize=False)
    second=model(changed,return_sequence=True,normalize=False)
    assert first.shape==(3,9,8) and model(x).shape==(3,8)
    torch.testing.assert_close(first[:,:5],second[:,:5])
    first.square().sum().backward()
    assert torch.isfinite(model.sink_token.grad).all() and model.sink_token.grad.abs().sum()>0
    restored=AttentionEncoder(**args,attention_sink_token=True)
    restored.load_state_dict(model.state_dict(),strict=True)
    torch.testing.assert_close(restored(x),model(x))
    with pytest.raises(ValueError,match='boolean'):
        AttentionEncoder(**args,attention_sink_token=1)


def test_attention_sink_training_resume(tiny_training,tmp_path,monkeypatch):
    tiny_training[0]['attention_sink_token']=True
    run_ranker_restore(tiny_training,tmp_path,monkeypatch,'joint','cpu')
