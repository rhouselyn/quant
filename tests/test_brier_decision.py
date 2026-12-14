from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import brier_decision as reader
import brier_readout as model


def example(arm):
    data,models = {},{}
    for s in reader.MEMBERS:
        torch.manual_seed(s)
        net = model.Layer(arm)
        spec = dict(arm=arm,seed=s,chosen=10,center=torch.randn(129).tolist(),
                    scale=(.2+torch.rand(129)).tolist(),
                    params={k:v.tolist() for k,v in net.state_dict().items()})
        x = torch.randn(50,129)
        x[:40,-1],x[40:,-1] = 1.,-1.
        data[f'x{s}'] = x.numpy()
        models[s] = spec
    data.update(symbols=[str(i) for i in range(50)],b0=[f'L{i}' for i in range(20)],p6=[f'S{i}' for i in range(10)])
    return models,data


@pytest.mark.parametrize('arm',reader.ARMS)
def test_decision_reconciles_with_training_network_and_excludes_old_direction(arm):
    models,data = example(arm)
    rec = reader.explain(models,data)
    for s,row in zip(reader.MEMBERS,rec['heads']):
        ref = model.explain(models[s],torch.tensor(data[f'x{s}'])[None])[0]
        np.testing.assert_allclose([row[k] for k in ('long','short','bias','score')],ref,rtol=0,atol=6e-7)
    expected = rec['reference']+sum(t['contribution'] for t in rec['tokens'])
    assert abs(expected-rec['score'])<3e-9
    assert rec['choose_long']==(rec['score']>0)
    assert len(rec['orders'])==(20 if rec['choose_long'] else 10)
    assert abs(sum(t['weight'] for t in rec['orders'])-1.)<1e-12
    for val in (False,True):
        assert reader.explain(models,dict(**data,old_long=val))==rec


@pytest.mark.parametrize('arm',reader.ARMS)
def test_gradients_match_a_local_finite_difference(arm):
    models,data = example(arm)
    p = {k:np.array(v) for k,v in models[42]['params'].items()}
    rnd = np.random.default_rng(42)
    a,b = rnd.normal(size=(2,2,32))
    _,grad = reader.function(a,p,arm)
    h = 1e-5
    observed = (reader.function(a+b*h,p,arm)[0]-reader.function(a-b*h,p,arm)[0])/(2*h)
    np.testing.assert_allclose(observed,(grad*b).sum(1),rtol=0,atol=2e-9)


def test_bad_clocks_and_names_rejected():
    models,data = example('RATIO')
    data['b0'][1] = data['b0'][0]
    with pytest.raises(ValueError):
        reader.explain(models,data)
    del data['b0']
    with pytest.raises(ValueError):
        reader.explain(models,data)
    del data['p6']
    data['x43'][39,-1] = -1.
    with pytest.raises(ValueError):
        reader.explain(models,data)
    data['x43'][39,-1] = 1.
    data['x44'][12,28] = np.nan
    with pytest.raises(ValueError):
        reader.explain(models,data)


def test_neutral_tokens_contribute_zero_and_order_is_invariant():
    models,data = example('RESID')
    old = reader.explain(models,data)
    keys = np.r_[np.arange(40)[::-1],np.arange(40,50)[::-1]]
    for s in reader.MEMBERS:
        data[f'x{s}'] = data[f'x{s}'][keys]
    data['symbols'] = np.array(data['symbols'])[keys]
    new = reader.explain(models,data)
    assert abs(old['score']-new['score'])<1e-12
    before = {v['symbol']:v['contribution'] for v in old['tokens']}
    assert max(abs(v['contribution']-before[v['symbol']]) for v in new['tokens'])<1.e-12
    for s in reader.MEMBERS:
        data[f'x{s}'][:,:128] = models[s]['center'][:128]
    neutral = reader.explain(models,data)
    assert max(abs(r['contribution']) for r in neutral['tokens'])==0.
    assert abs(neutral['score']-neutral['reference'])<1.e-12
