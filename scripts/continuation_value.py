"""A finite, two-decision allocation on historical scenarios. No current outcome input."""
import numpy as np
from analogue_allocation import GRID,orders,kernel,distances


def annual_weights(training,query):
    years = np.asarray(training.index.year)
    cal = np.unique(years)
    dist = distances(training,query,[9,4,4])
    w = np.zeros((len(query),len(training)))
    for year in cal:
        mask = years==year
        w[:,mask] = np.stack([kernel(d[mask],52./len(cal)) for d in dist])/len(cal)
        np.testing.assert_allclose(w[:,mask].sum(1),1./len(cal),rtol=0,atol=1.e-12)
    np.testing.assert_allclose(w.sum(1),1.,rtol=0,atol=1.e-12)
    return w


def charge(l,s,grid=GRID):
    if not (0.<=l<=1. and 0.<=s<=1.):
        raise ValueError('invalid retained fraction')
    h,q = grid[:,None],grid[None,:]
    return 2.-2.*(l*np.minimum(1.-h,1.-q)+s*np.minimum(h,q))


def continuation(l,s,y,w,grid=GRID):
    """Evaluate for every initial share h, every future choice q and each fitted scenario."""
    y,w = np.asarray(y,float),np.asarray(w,float)
    if y.shape!=(len(w),2) or w.min()<0. or abs(w.sum()-1.)>1.e-12:
        raise ValueError('inconsistent conditional distribution')
    t = charge(l,s,grid)
    outcomes = y[:,0]+grid[:,None]*(y[:,1]-y[:,0])
    z = outcomes[None,:,:]-.003*t[:,:,None]
    if z.min()<=-1. or not np.isfinite(z).all():
        raise ValueError('invalid compounded wealth')
    # Reduce over scenarios only after accounting for the h- and q-specific trading bill.
    np.log1p(z,out=z)
    values = np.einsum('ijk,k->ij',z,w,optimize=False)
    optimum = values.max(1)
    two = values[:,[0,-1]].max(1)
    to_long = values[:,0]
    return dict(PLAN=optimum-optimum[0],SWITCH=two-two[0],RETURN=to_long-to_long[0])


def build(x,y,full):
    """The complete source calendar also contains unusable dates; never bridge one."""
    assert x.index.is_unique and x.index.is_monotonic_increasing and len(x)==len(y)
    positions = full.index.get_indexer(x.index)
    assert (positions>=0).all() and full.index.is_monotonic_increasing
    years = np.asarray(x.index.year)
    usable = np.zeros(len(x),bool)
    usable[:-1] = ((np.diff(positions)==1)&(years[:-1]==years[1:])&
                   (np.diff(x.index.values)<=np.timedelta64(10,'D')))
    value = {k:np.zeros((len(x),len(GRID))) for k in ('PLAN','SWITCH','RETURN')}
    for yr in np.unique(years):
        index = np.flatnonzero((years==yr)&usable)
        others = years!=yr
        if len(index)==0:
            continue
        assert np.all(years[index+1]==yr) and np.unique(years[others]).size==6
        weights = annual_weights(x[others],x.iloc[index+1])
        labels = y[others]
        assert not np.intersect1d(x.index[others],x.index[index+1]).size
        for ii,w in zip(index,weights):
            row = full.loc[x.index[ii+1]]
            results = continuation(row.l,row.s,labels,w)
            for k,a in results.items():
                value[k][ii] = a
    for a in value.values():
        assert (a[:,0]==0.).all() and (a[~usable]==0.).all() and np.isfinite(a).all()
    return value,usable


def choose(legs,previous,y,w,years,values,mode):
    subset = np.array([0,100]) if mode=='SWITCH' else np.arange(101)
    grid = GRID[subset]
    keys,targets,turn = orders(legs,previous,1.-grid)
    gain = y[:,0]+grid[:,None]*(y[:,1]-y[:,0])-.003*turn[:,None]
    assert np.isfinite(gain).all() and gain.min()>-1.
    now = np.log1p(gain)-np.log1p(gain[0])
    extra = np.zeros_like(now) if mode=='NOW' else values[mode][:,subset].T
    score = (now+extra)@w
    j = int(np.flatnonzero(score>=score.max()-1.e-15)[0])
    holdings = {k:v for k,v in zip(keys,targets[j]) if v>0}
    assert abs(sum(holdings.values())-1.)<1.e-11
    assert abs(sum(v for k,v in holdings.items() if k[0]==-1)-grid[j])<1.e-11
    f = dict(short=grid[j],turn=turn[j],cost=.003*turn[j],versus_long=.003*(turn[j]-turn[0]),
             objective=score[j],now=now[j]@w,future=extra[j]@w,
             myopic=grid[int(np.flatnonzero(now@w>=(now@w).max()-1.e-15)[0])])
    for yr in np.unique(years):
        m = years==yr
        f[f'now_{yr}'] = now[j,m]@w[m]
        f[f'next_{yr}'] = extra[j,m]@w[m]
    assert abs(f['objective']-f['now']-f['future'])<1.e-12
    return holdings,f
