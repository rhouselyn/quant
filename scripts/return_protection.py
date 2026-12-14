"""Price a temporary hedge against the cost of leaving and returning to a long portfolio."""
import numpy as np

from analogue_allocation import GRID, orders


def value(legs,prior,outcomes,w,years,cash=False,allowance=True,sensitive=True):
    """All options are valued relative to fully long from the same previous target."""
    y = np.asarray(outcomes,float)
    w = np.asarray(w,float)
    assert y.shape==(len(w),2) and abs(w.sum()-1.)<1.e-12 and w.min()>=0
    keys,targets,turn = orders(legs,prior,1.-GRID)
    if cash:
        targets[:,[k[0]==-1 for k in keys]] = 0.
        turn = np.abs(targets-np.array([prior.get(k,0.) for k in keys])).sum(1)
    recovery = .003*GRID*(1 if cash else 2)*int(allowance)
    gain = y[:,0]+GRID[:,None]*((0. if cash else y[:,1])-y[:,0])-.003*turn[:,None]-recovery[:,None]
    assert np.isfinite(gain).all() and gain.min()>-1.
    excess = np.log1p(gain)-np.log1p(gain[:1])
    mean = (excess*w).sum(axis=1)
    years = np.asarray(years)
    blocks = np.unique(years)
    drop = []
    for year in blocks:
        keep = years!=year
        mass = w[keep].sum()
        assert mass>1.e-12
        drop.append((excess[:,keep]*w[keep]).sum(axis=1)/mass)
    deviation = np.std(np.stack(drop),axis=0,ddof=0)*np.sqrt(len(blocks)-1.)
    score = mean-int(sensitive)*deviation
    assert score[0]==0. and np.isfinite(score).all()
    j = int(np.flatnonzero(score>=score.max()-1.e-15)[0])
    holdings = {k:float(v) for k,v in zip(keys,targets[j]) if v>0}
    frac = GRID[j]
    assert abs(sum(holdings.values())-(1.-cash*frac))<1.e-10
    assert abs(sum(v for k,v in holdings.items() if k[0]==1)-(1.-frac))<1.e-10
    stats = dict(protection=frac,estimated_turn=turn[j],budget=recovery[j],
                 net_gain=mean[j],uncertainty=deviation[j],value=score[j],
                 full_gain=mean[-1],full_uncertainty=deviation[-1],full_value=score[-1])
    return holdings,stats
