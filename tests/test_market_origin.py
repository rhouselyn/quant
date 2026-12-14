from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import root_market as app
import run_market_origin as run


def snapshot(day):
    d = pd.Timestamp(day)
    active = day>=app.FIRST
    row = dict(date=day,through=day,session=day,start=str((d-pd.Timedelta(weeks=39)).date()),
               quarter=str((d-pd.offsets.QuarterEnd(1)).to_period('Q')),
               latest=str((d-pd.Timedelta(weeks=5)).date()) if active else None,
               rz=['000099'] if active else [])
    x = dict(meta=np.frombuffer(json.dumps(row).encode(),dtype=np.uint8),
             sessions=pd.bdate_range(end=d,periods=282).to_numpy(),
             close=np.ones((282,580)),stock=np.zeros((40,580,30)),market=np.zeros(6),
             mask=np.ones(580,bool),proxy_mask=np.ones(580,bool),index_dates=[],index_price=[])
    if active:
        x.update(eligible=np.ones(580,bool),amount=np.ones(580),features=np.zeros((580,30)),
                 turnover=np.ones((20,580)))
    return row,x


def test_observations_reject_old_baskets_and_future_data():
    day = app.FIRST
    row,x = snapshot(day)
    assert app.decode(x,day)==row
    y = dict(x,meta=np.frombuffer(json.dumps(dict(row,baskets={})).encode(),dtype=np.uint8))
    with pytest.raises(ValueError):
        app.decode(y,day)
    with pytest.raises(ValueError):
        app.decode(dict(x,old_score=0.),day)
    x['sessions'][-1] += np.timedelta64(1,'D')
    with pytest.raises(ValueError):
        app.decode(x,day)
    _,x = snapshot(day)
    x['proxy_mask'][1] = False
    with pytest.raises(ValueError):
        app.decode(x,day)
    _,x = snapshot(day)
    x['sessions'][[50,51]] = x['sessions'][[51,50]]
    with pytest.raises(ValueError):
        app.decode(x,day)


@pytest.mark.parametrize('bad',['2018-01-01','2026-12-04','2026-12-11','2024-2-2','2026-01-08','../file',None])
def test_decision_clock_is_closed(bad):
    with pytest.raises(ValueError):
        app.label(bad)


def test_empty_week_does_not_trade_and_simple_rules_omit_second_expert():
    models = SimpleNamespace(weights={})
    data = dict(case=dict(version='pair/1',market=dict(date=app.START,active=False),
                          features=None,through=None),prices=None,amounts=None)
    for arm in app.RULES:
        q = app.decide(data,models,arm,1.)
        assert not q['active'] and q['gross']==0. and q['cash']==1. and not q['targets']
    data['case']['market'].update(active=True,t2=['X'])
    for arm in app.LITE:
        assert 't2' not in app.observation(data,arm)['market']
    assert app.observation(data,'SPLIT')['market']['t2']==['X']


def test_rank_input_order_and_missing_coverage():
    names = np.array([f'{i:06d}.SZ' for i in range(580)])
    raw = np.ones((5,3,580))
    x = dict(mask=np.ones(580,bool))
    chosen,r = app.selected('B0',raw,names,x,{})
    assert chosen==names[:20].tolist() and r[0]['seed_ranks']==[1]*5
    with pytest.raises(ValueError):
        app.selected('B0',raw,names[::-1],x,{})
    raw[2,1,7] = np.nan
    with pytest.raises(ValueError):
        app.selected('B0',raw,names,x,{})


def test_difference_outer_join_never_hides_missing_stock():
    a = pd.DataFrame({'id':[1,2],'w':[.4,.6]})
    b = pd.DataFrame({'id':[2,3],'w':[.5,.5]})
    diff = run.align(a,b,['id'],'w')
    assert diff.unmatched.sum()==2 and diff.abs_error.sum()==pytest.approx(1.)
    with pytest.raises(pd.errors.MergeError):
        run.align(a,pd.concat([b,b]),['id'],'w')


def test_weight_signature_and_no_pickle(tmp_path):
    p = tmp_path/'raw.npz'
    np.savez(p,v=np.zeros(3))
    h = app.engine.digest(p)
    q = app.fields(app.checked(p,h),['v'])
    np.testing.assert_array_equal(q['v'],np.zeros(3))
    np.savez(p,v=np.ones(3))
    with pytest.raises(ValueError):
        app.checked(p,h)
    with pytest.raises(ValueError):
        app.fields(p,['other'])
