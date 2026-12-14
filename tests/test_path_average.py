from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import path_average as avg


def test_all_steps_once_and_no_parameter_mutation():
    x = [dict(a=torch.tensor([v/10.]),b=torch.tensor([1.])) for v in range(100)]
    v,error = avg.average(x)
    assert v['b']==[1.] and error<1.e-12
    assert abs(v['a'][0]-np.mean([r['a'].item() for r in x]))<1.e-12
    assert x[0]['a'].item()==0. and x[0]['a'].dtype==torch.float32
    for bad in (x[:-1],x+x[:1],x[:-1]+[{}],x[:-1]+[dict(a=torch.tensor([float('nan')]),b=torch.tensor([1.]))]):
        with pytest.raises(ValueError):
            avg.average(bad)


def test_direction_and_guards_have_separate_gates():
    base = dict(cagr=.3,bp=60.,sharpe=1.5,dd=.2,mark=.25)
    y = dict(cagr=.31,bp=61.,sharpe=1.6,dd=.19,mark=.23)
    assert not avg.judge(base,base,base,[])['compatible']
    assert avg.judge(y,base,base,[1.,2.])['full']
    assert not avg.judge(y,base,base,[1.,0.])['full']
    assert avg.judge(y,base,base,[])['risk']
    assert not avg.judge(dict(y,mark=.231),base,base,[])['risk']
    assert avg.judge(dict(base,cagr=.29,bp=59.),base,None,[])['compatible']
    assert not avg.judge(dict(base,mark=.2601),base,None,[])['compatible']
