import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import brier_readout as m
import run_brier_switch as s


@pytest.mark.parametrize('mode',m.ARMS)
def test_single_execution_reconstruction(mode):
    torch.manual_seed(12)
    model = m.Layer(mode)
    x = torch.randn(15,50,129)
    a = dict(arm=mode,center=[0.]*129,scale=[1.]*129,
             params={k:v.tolist() for k,v in model.state_dict().items()})
    values = m.explain(json.loads(json.dumps(a)),x)
    np.testing.assert_allclose(values[:,3],values[:,:3].sum(1),atol=1.e-6,rtol=0.)
    with torch.no_grad():
        np.testing.assert_allclose(values[:,3],model(x).numpy(),atol=1.e-6,rtol=0.)
    y = x.clone()
    y[:,40:] += .7
    v = m.explain(a,y)
    np.testing.assert_allclose(v[:,0],values[:,0],atol=1.e-6,rtol=0.)
    assert np.max(np.abs(v[:,1]-values[:,1]))>1.e-6


def test_brier_resume_and_rejection(tmp_path):
    assert m.resume(tmp_path)
    x,y = torch.rand(4,50,129),torch.full((4,),.3)
    with pytest.raises(ValueError):
        m.validate(x,y,y,x,y)
    with pytest.raises(ValueError):
        m.Layer('UNKNOWN')


def case(adjust=0.,risk=0.,only=False):
    metrics,paths = [],[]
    for fee in (10,30):
        for period in ('all','early','2020'):
            for k in ('BASE','RATIO','MATCH_RATIO'):
                value = adjust if k=='RATIO' and (period=='early' or not only) else 0.
                metrics.append(dict(arm=k,fee=fee,period=period,cagr=.4+(value/100.),bp=70.+value-5.*(k=='MATCH_RATIO'),
                                    dd=.2-value/100.,sharpe=1.5+.03*value,delta=value))
                paths.append(dict(arm=k,fee=fee,period=period,stress=False,dd=.2-risk/100.*(k=='RATIO')))
    return dict(metrics=metrics,paths=paths)


def test_tolerance_is_not_improvement():
    assert s.decision('validation','RATIO',case(-1.,-1.))['compatible']
    assert not s.decision('validation','RATIO',case(-1.,-1.))['improved']
    assert s.decision('validation','RATIO',case(1.,2.))['improved']
    assert not s.decision('validation','RATIO',case(1.,-1.0001))['compatible']
    assert not s.decision('test','RATIO',case(-1.01,2.,True))['compatible']
    assert s.decision('validation','RATIO',case(-1.01,2.,True))['compatible']
