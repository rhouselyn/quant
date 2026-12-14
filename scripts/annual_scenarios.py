"""Allocate on the worst leave-year-out excess log growth, with balanced or pooled analogues."""
import numpy as np
from analogue_allocation import GRID, kernel, orders


def panel(distance,years):
    """Return annual scenario weights on a common time axis and original pooled mass."""
    d,years = np.asarray(distance,float),np.asarray(years)
    periods = np.unique(years)
    if periods.size!=7 or len(d)!=len(years):
        raise ValueError('seven training years required')
    w = np.zeros((len(periods),len(d)))
    for row,year in enumerate(periods):
        mask = years==year
        w[row,mask] = kernel(d[mask],minimum=52./7.)
    global_w = kernel(d)
    weights = np.where(periods[:,None]==years[None,:],global_w[None,:],0.)
    np.testing.assert_allclose(w.sum(1),1.,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(weights.sum(0),global_w,rtol=0,atol=1.e-12)
    assert 1./(w.mean(0)**2).sum()>=52.-1.e-6
    return periods,w,weights


def evaluate(excess,annual,pooled):
    """For each allocation, two vectors of conditional values after dropping a year."""
    year = excess@annual.T
    share = pooled.sum(1)
    mass = 1.-share
    assert mass.min()>1.e-12
    # Include no weight from the deleted rows. The full-pool similarities are frozen.
    remove = (year.sum(1,keepdims=True)-year)/6.
    parts = excess@pooled.T
    remove_pooled = (parts.sum(1,keepdims=True)-parts)/mass
    np.testing.assert_allclose(remove.min(1),(year.sum(1)-year.max(1))/6.,rtol=0,atol=1.e-12)
    low = remove.min(1)
    pooled_low = remove_pooled.min(1)
    scores = dict(PANEL=low,AVERAGE=year.mean(1),POOL=pooled_low,CONSENSUS=np.minimum(low,pooled_low))
    return scores,year,remove,remove_pooled


def decide(legs,prior,outcomes,memory,policy):
    periods,annual,pooled = memory
    keys,holdings,turn = orders(legs,prior,1.-GRID)
    y = np.asarray(outcomes,float)
    assert y.shape==(annual.shape[1],2) and np.isfinite(y).all()
    gain = y[:,0]+GRID[:,None]*(y[:,1]-y[:,0])-.003*turn[:,None]
    if not np.isfinite(gain).all() or gain.min()<=-1.:
        raise ValueError('non-positive gross wealth')
    excess = np.log1p(gain)-np.log1p(gain[:1])
    scores,year,removed,pooled_removed = evaluate(excess,annual,pooled)
    score = scores[policy]
    assert score[0]==0. and np.isfinite(score).all()
    j = np.flatnonzero(score>=score.max()-1.e-15)[0]
    new = {k:float(v) for k,v in zip(keys,holdings[j]) if v>0}
    assert abs(sum(new.values())-1.)<1.e-10
    assert abs(sum(v for k,v in new.items() if k[0]==-1)-GRID[j])<1.e-10
    stats = dict(protection=GRID[j],estimated_turn=turn[j],objective=score[j],short_value=score[-1],
                 panel_worst=removed[j].min(),pool_worst=pooled_removed[j].min(),
                 panel_drop=int(periods[removed[j].argmin()]),pool_drop=int(periods[pooled_removed[j].argmin()]),
                 max_pool_mass=pooled.sum(1).max())
    for i,k in enumerate(periods):
        stats['year_'+str(k)] = year[j,i]
        stats['pooled_mass_'+str(k)] = pooled[i].sum()
    return new,stats
