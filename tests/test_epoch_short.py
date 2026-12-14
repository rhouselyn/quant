from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_epoch_short as job

vote = job.vote
clock = vote.clock


def test_shrinkage_zero_history_ties_and_bounds():
    z = np.arange(20,dtype=float)[None,:]/1000.
    for joint in (False,True):
        e,s = vote.ballot(z,[],joint)
        np.testing.assert_allclose(clock.normalize(e),1./3.)
        np.testing.assert_allclose(clock.normalize(s),.2)
        e,s = vote.ballot(z,[0],joint)
        np.testing.assert_allclose(clock.normalize(e),np.tile([.25,1/3,5/12],(5,1)))
        np.testing.assert_allclose(clock.normalize(s),np.arange(4,9)/30 if joint else np.full(5,.2))
        assert s.dtype.kind in 'iu'
    assert list(vote.tickets([0.,1.,0.]))==[7,10,7]


@pytest.mark.parametrize('window',clock.WINDOWS)
def test_ready_clock_excludes_equal_time_and_unclosed_results(window):
    days = pd.date_range('2018-01-05',periods=24,freq='W-FRI',tz='Asia/Shanghai')
    times = pd.DataFrame(dict(decision=days,ready=days+pd.Timedelta(days=14),active=True))
    net = np.random.default_rng(42).normal(scale=.01,size=(len(days),20))
    result = vote.schedule(net,times,window,True)
    for i,(known,ew,sw) in enumerate(result):
        assert (known<i-2).all()
        if i>0:
            alt = net[:i+1].copy()
            alt[max(i-2,0):] = np.nan
            _,e,s = vote.schedule(alt,times.iloc[:i+1],window,True)[i]
            np.testing.assert_array_equal(e,ew)
            np.testing.assert_array_equal(s,sw)
    if window=='W1':
        assert result[-1][0].tolist()==[20]
    if window=='M1':
        assert len(result[-1][0])>=4 and set(times.ready.iloc[result[-1][0]].dt.month)=={5}


def test_uniform_and_individual_rank_selection():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5,3,580))
    x[:,:,:10] = np.nan
    amount = np.arange(580,dtype=float)
    ok = np.ones(580,bool)
    ok[500:] = False
    features = rng.normal(size=(580,30))
    heads = {s:dict(center=torch.zeros(33),scale=torch.ones(33),
            state={'0.weight':torch.zeros(1,33),'0.bias':torch.zeros(1)}) for s in job.SEEDS}
    pool = vote.Pool(x,amount,ok,features,heads)
    idx,r,old = job.policy.rank(x,'P6',np.arange(580),amount,ok,features,heads)
    np.testing.assert_array_equal(idx,pool.ids)
    np.testing.assert_array_equal(r,pool.static)
    np.testing.assert_array_equal(pool.original,old)
    e,s = vote.ballot(np.zeros((4,20)),[1,2],True)
    np.testing.assert_array_equal(pool.pick(pool.fit(e),s),old)
    f = pool.shadows()
    assert f.shape==(20,10)
    assert set(f.ravel())<=set(idx)
    np.testing.assert_array_equal(f[1],idx[np.argsort(x[0,1,idx])[:10]])
    np.testing.assert_array_equal(f[17],idx[np.argsort(r[2])[:10]])
    with pytest.raises(ValueError):
        pool.pick(r,np.zeros(5))
    with pytest.raises(ValueError):
        pool.fit(np.full((5,3),np.nan))


def test_requires_static_increment_before_unlocking_history():
    batch = job.Trial(job.PARENTS,job.design,job.REFS)
    q = {k:{'gates':dict(full=True,risk=True,compatible=True,increment=False)} for k in job.PARENTS}
    assert batch.choose(q)==[]
    q['PEH_W5']['gates']['increment'] = True
    assert batch.choose(q)==['PEH_W5']
