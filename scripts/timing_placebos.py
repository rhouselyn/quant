"""Conditional binary direction paths, exact holding turnover and lag diagnostics."""
import math
import numpy as np


def fixed_runs(z,count,rng):
    """Uniform positive compositions, conditional on start/end, occupancy and transitions."""
    a = np.asarray(z,dtype=bool)
    assert len(a)>0
    runs = [int(a[0]==k)+int(np.sum((a[1:]==k)&(a[:-1]!=k))) for k in (False,True)]
    n = [int((a==k).sum()) for k in (False,True)]
    lengths,space = np.zeros((count,sum(runs)),int),1
    for side in (0,1):
        total,r = n[side],runs[side]
        if r==0:
            assert not total
            continue
        space *= math.comb(total-1,r-1)
        if r==1:
            sizes = np.full((count,1),total)
        else:
            ids = rng.random((count,total-1))
            cuts = np.sort(np.argpartition(ids,kth=r-2,axis=1)[:,:r-1]+1,axis=1)
            sizes = np.diff(cuts,prepend=0,append=total,axis=1)
        lengths[:,int(bool(side)!=a[0])::2] = sizes
    values = np.arange(sum(runs))%2==int(not a[0])
    result = np.repeat(np.broadcast_to(values,lengths.shape).ravel(),lengths.ravel()).reshape(count,len(a))
    assert (result[:,0]==a[0]).all() and (result[:,-1]==a[-1]).all()
    assert (result.sum(1)==a.sum()).all()
    assert ((result[:,1:]!=result[:,:-1]).sum(1)==(a[1:]!=a[:-1]).sum()).all()
    return result,space


def paths(direction,years,eligible,count=10000,seed=20261214):
    rng = np.random.default_rng(seed)
    out = np.zeros((count,len(direction)),bool)
    rows = []
    for year in np.unique(years[eligible]):
        mask = (years==year)&eligible
        z = direction[mask]
        randomized,size = fixed_runs(z,count,rng)
        out[:,mask] = randomized
        rows.append(dict(year=int(year),possible=str(size),trading=len(z),long=int(z.sum()),
                         switches=int((z[1:]!=z[:-1]).sum()),variable=int((randomized!=z).any(0).sum())))
    return out,rows


def net_paths(holdings,asset,days,signals,fee,borrow):
    """Exact signed-sleeve repricing. Column 0 of holdings is long, column 1 is short."""
    n,t = signals.shape
    assert holdings.shape==asset.shape and len(holdings)==len(days)==t
    assert np.isfinite(asset).all() and np.min(asset)>=-1. and np.min(holdings)>=0.
    assert holdings.shape[1]==2
    weight = holdings.sum(2)
    profit = (holdings*asset).sum(2)*np.array([1.,-1.])
    profit[:,1] -= weight[:,1]*borrow*days/365.
    carry = holdings*(1.+asset)
    size = carry.sum(2)
    out = np.empty((n,t))
    prev = np.ones(n)
    before = np.zeros(n,int)
    for j in range(t):
        side = 1-signals[:,j].astype(int)
        turnover = weight[j,side].copy()
        if j:
            # Opposite sides keep separate books even for the same stock.
            turnover += size[j-1,before]/prev
            for leg in (0,1):
                same = (side==leg)&(before==leg)
                if not same.any():
                    continue
                a,b = holdings[j,leg],carry[j-1,leg]
                both = (a>0)&(b>0)
                if both.any():
                    overlap = np.minimum(a[both],b[both]/prev[same,None]).sum(1)
                    turnover[same] -= 2.*overlap
        assert turnover.min()>-1.e-12
        out[:,j] = profit[j,side]-fee*turnover/1.e4
        prev = 1.+out[:,j]
        assert prev.min()>0.
        before = side
    return out


def shift_test(direction,gap,radius=26):
    n = len(direction)
    assert n==len(gap) and n>2*radius+1
    mid = gap[radius:n-radius]
    values = []
    for offset in range(-radius,radius+1):
        x = direction[radius+offset:n-radius+offset]
        corr = np.corrcoef(x,mid)[0,1] if np.std(x)>0. else 0.
        assert np.isfinite(corr)
        values.append(float(corr))
    observed = values[radius]
    tied = int((np.array(values)>=observed-1.e-14).sum())
    return dict(observed=observed,radius=radius,weeks=len(mid),at_least=tied,
                diagnostic=min(1.,tied/(radius+1)),values=values)
