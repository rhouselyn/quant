import pytest
import torch
import pandas as pd
import numpy as np
import json
import sys
from pathlib import Path

from quant_mvp.model import AttentionEncoder
from quant_mvp import hierarchy_engine as engine
from test_training_resume import tiny_training


@pytest.mark.parametrize('forget', [True, 'constant'])
def test_fox_is_causal_and_supports_teacher_and_gradients(forget):
    torch.manual_seed(7)
    model = AttentionEncoder(4, d_model=8, embedding_dim=8, n_layers=2, n_heads=2,
                             dropout=0., fox_forget=forget)
    x = torch.randn(3, 9, 4)
    first = model(x, normalize=False, return_sequence=True)
    changed = x.clone(); changed[:, 5:] += 100
    second = model(changed, normalize=False, return_sequence=True)
    torch.testing.assert_close(first[:, :5], second[:, :5], atol=1e-6, rtol=1e-6)
    assert model(x[:, :5]).shape == (3, 8)
    first.square().mean().backward()
    for b in model.blocks:
        p = b.forget_bias if forget == 'constant' else b.forget_proj.weight
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    with pytest.raises(ValueError, match='single-anchor'):
        model.blocks[0].forward_anchor(torch.randn(3, 1, 8), torch.randn(3, 9, 8))


def test_fox_rejects_noncausal_and_compression():
    with pytest.raises(ValueError, match='causal'):
        AttentionEncoder(4, d_model=8, n_heads=2, causal=False, fox_forget=True)


@pytest.mark.parametrize('forget, key', [(True, 'forget_proj'), ('constant', 'forget_bias')])
def test_fox_training_and_standard_scoring(tiny_training, tmp_path, monkeypatch, forget, key):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import score_dataset_standard as scorer
    cfg, data = tiny_training
    data = list(data)
    data[6] = pd.date_range('2017-09-15', periods=24, freq='W-FRI')
    cfg.update(fox_forget=forget, epochs=2)
    monkeypatch.setattr(engine, 'arrays', lambda unused: tuple(data))
    run = tmp_path/'run'
    engine.train(cfg, run, defer_test=True, device='cpu')
    state = torch.load(run/'training_state.pt', weights_only=True)
    assert state['completed_epochs'] == 2 and state['teacher'] is not None
    assert any(key in k for k in state['teacher'])
    monkeypatch.setattr(scorer, 'arrays', lambda unused: tuple(data))
    monkeypatch.setattr(scorer, 'verified_snapshot', lambda unused: {'end_exclusive':'2021-01-08T00:00:00+08:00', 'snapshot_id':'synthetic'})
    audit = tmp_path/'audit.json'; audit.write_text(json.dumps({'pass':True}))
    out = tmp_path/'score.parquet'
    scorer.main(['validation','--run',str(run),'--snapshot',str(tmp_path),
                 '--out',str(out),'--reuse-audit',str(audit),'--device','cpu'])
    scores = pd.read_parquet(out)
    assert set(scores.epoch) == {1,2} and np.isfinite(scores.score).all()
    assert 'realized_return' not in scores
