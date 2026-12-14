from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stock_origin as selection


def test_intersection_is_not_the_direction_mask():
    v = np.ones((80,5),bool)
    v[60:65,1] = False
    v[40:49,2] = False
    v[:17,3] = False
    v[-1,4] = False
    z = selection.mask(v)
    assert not z[:-1].any()
    assert z[-1].tolist()==[True,False,False,False,False]


def test_snapshot_same_day_is_unavailable_and_venues_are_separate():
    days = pd.date_range('2020-01-03',periods=3,freq='7D')
    q = dict(SH={days[0]:{'000002'},days[1]:{'000001'}},SZ={days[0]:{'000001'}})
    ok,stamp = selection.shortlists(q,days,['000001.SZ','000001.SS','000002.SH'])
    assert ok.tolist()==[[False,False,False],[True,False,True],[True,True,False]]
    assert stamp['SH']==[None,days[0],days[1]]


def test_linear_rerank_gate_and_tie_break():
    head = dict(center=torch.zeros(33),scale=torch.ones(33),
                state={'0.weight':torch.zeros((1,33)),'0.bias':torch.zeros(1)})
    scores = np.tile(np.arange(200),(5,3,1)).astype(float)
    names = [f'{i:06d}.SZ' for i in range(200)]
    cap = np.ones(200,bool)
    cap[121] = False
    args = [names,np.arange(1.,201.),cap,np.zeros((200,30))]
    ix,_,pick = selection.rank(scores,'P6',*args,{k:head for k in selection.SEEDS})
    assert len(ix)==79 and pick.tolist()==[120,*range(122,131)]
    assert selection.rank(scores,'B0',*args)[2].tolist()==list(range(199,179,-1))
    scores[:] = 1.
    assert selection.rank(scores,'B0',*args)[2].tolist()==list(range(20))
    scores[0,2,3] = np.nan
    with pytest.raises(ValueError):
        selection.rank(scores,'B0',*args)
