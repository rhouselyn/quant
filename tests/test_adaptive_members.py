from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import adaptive_members as m


def example():
    when = pd.date_range('2020-01-03 18:00',periods=18,freq='W-FRI',tz='Asia/Shanghai')
    dates = when.normalize().tz_localize(None)
    f = pd.DataFrame(dict(date=dates,decision_at=when,exit_at=when+pd.Timedelta(days=9,hours=15,minutes=30),
                          label_available_at=when+pd.Timedelta(days=10)))
    return f,pd.Series(True,index=dates)


def test_settled_clock_excludes_previous_week():
    f,a = example()
    c = m.clock(f,a)
    assert [x.tolist() for x in m.windows(c,'W1')][:4]==[[],[],[0],[1]]
    assert m.windows(c,'W5')[5].size==0
    assert m.windows(c,'W5')[6].tolist()==[0,1,2,3,4]
    assert m.windows(c,'W4')[6].tolist()==[1,2,3,4]
    assert m.windows(c,'M1')[6].size==0
    # March 6 observes payments made on Feb 3, 10, 17, 24 (not February signals).
    assert m.windows(c,'M1')[9].tolist()==[3,4,5,6]
    f.loc[0,'label_available_at'] = f.loc[2,'decision_at']
    assert not m.windows(m.clock(f,a),'W1')[2].size


def test_maturity_ignores_suspended_observations():
    f,a = example()
    a.iloc[2] = False
    assert m.windows(m.clock(f,a),'W1')[4].tolist()==[1]
    f.loc[0,'label_available_at'] = f.loc[1,'decision_at']
    assert m.clock(f,a).ready.iloc[0].hour==18
    f.loc[1,'decision_at'] = f.loc[1,'exit_at']
    with pytest.raises(AssertionError):
        m.clock(f,a)


def test_votes_equal_and_winner():
    for k in m.RULES:
        np.testing.assert_allclose(m.normalize(m.votes(np.zeros((5,3)),k)),1./3.)
    np.testing.assert_allclose(m.normalize(m.votes([1,1,-1],'WIN')),[.5,.5,0.])
    np.testing.assert_allclose(m.normalize(m.votes([1,1,-1],'RANK')),[2.5/6,2.5/6,1./6])
    with pytest.raises(ValueError):
        m.votes([1,float('nan')],'RANK')


@pytest.mark.parametrize('layer',['E','S','H'])
def test_no_lookahead_and_equal_control(layer):
    z = np.random.default_rng(83).normal(size=(5,3,70))
    l = m.rank_descending(z.mean(1))
    s = m.rank_descending(z[:,0,:42])
    r = np.zeros((12,25))
    r[4:] = np.nan
    for rule in m.RULES:
        net = m.evidence(r,np.arange(4))
        w = (net[:15].reshape(5,3),net[15:20],net[20:])
        a,b,_ = m.hierarchy(z,l,s,w,rule,layer)
        np.testing.assert_array_equal(a,np.argsort(l.sum(0),kind='stable')[:20])
        np.testing.assert_array_equal(b,np.argsort(s.sum(0),kind='stable')[:10])
        with pytest.raises(ValueError):
            m.evidence(r,np.arange(5))


def test_tied_ranks_by_name():
    x = np.array([[2,2,3],[1,1,1]])
    assert m.rank_descending(x).tolist()==[[1,2,0],[0,1,2]]
