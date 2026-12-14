"""Limit exposure using a strictly lagged shadow book and an explicit stress budget."""
import numpy as np
import pandas as pd


def state(marks,cutoffs):
    """Disallow events exactly at or after the decision. Never select by the originating week."""
    assert marks.time.is_monotonic_increasing and marks.time.is_unique
    assert cutoffs.is_monotonic_increasing and cutoffs.is_unique
    assert marks.time.dt.tz is not None and cutoffs.dt.tz is not None
    before = pd.DatetimeIndex(marks.time).searchsorted(cutoffs,side='left')
    out = pd.DataFrame(dict(cutoff=cutoffs,observations=before))
    timestamps = pd.Series(marks.time.array).reindex(before-1)
    timestamps.index = out.index
    out['observed_at'] = timestamps
    assert (timestamps.isna()|(timestamps<cutoffs)).all()
    for field,prefix in [('nav',''),('nav_missing20','adverse_')]:
        nav = np.r_[1.,marks[field].to_numpy()]
        assert (nav>0).all() and np.isfinite(nav).all()
        peak = np.maximum.accumulate(nav)
        out[prefix+'capital'] = nav[before]
        out[prefix+'peak'] = peak[before]
        out[prefix+'drawdown'] = 1.-nav[before]/peak[before]
    return out


def exposure(drawdown,hedge):
    """Remaining loss allowance expressed in units of a 10% symmetrical shock."""
    d,h = np.asarray(drawdown,float),np.asarray(hedge,float)
    assert ((d>=0)&(d<1.)&(h>=0)&(h<=.25+1e-12)).all()
    limit = np.clip((.20-d)/(.10*(1.-d)),0.,1.)
    n = 1.-2*h
    q = np.minimum(n,limit)
    scale = q/n
    a,b = (1.+q)/2.,(1.-q)/2.
    l,s = (1.-h)*scale,h*scale
    assert np.all(d+.10*(1.-d)*q<=np.maximum(.2,d)+1e-12)
    np.testing.assert_allclose(a-b,l-s,atol=1e-12,rtol=0)
    assert np.all(l+s<=1.+1e-12)
    return dict(net=q,cap=limit,trigger=n>q+1e-12,GUARD_main=a,GUARD_other=b,
                RESERVE_main=l,RESERVE_other=s)


def audit(marks,cutoffs,observed):
    """Recompute each prefix directly, and test a large change to its suffix."""
    for key,t in cutoffs.items():
        sub = marks.loc[marks.time<t]
        row = observed.loc[key]
        assert len(sub)==row.observations
        for field,prefix in [('nav',''),('nav_missing20','adverse_')]:
            path = [1.,*sub[field]]
            expected = 1.-path[-1]/max(path)
            assert abs(row[prefix+'drawdown']-expected)<1e-14
    k = len(cutoffs)//2
    perturbed = marks.copy()
    perturbed.loc[perturbed.time>=cutoffs.iloc[k],['nav','nav_missing20']] *= 20.
    alt = state(perturbed,cutoffs)
    pd.testing.assert_frame_equal(alt.iloc[:k+1],observed.iloc[:k+1],check_exact=True)
    changed = state(marks[marks.time<cutoffs.iloc[k]],cutoffs.iloc[:k+1])
    pd.testing.assert_frame_equal(changed,observed.iloc[:k+1],check_exact=True)
    return len(cutoffs)
