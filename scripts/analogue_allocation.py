"""Finite-scenario allocation. All inputs are known before portfolio execution."""
import numpy as np

GRID = np.arange(101,dtype=np.float64)/100.


def kernel(distance,minimum=52):
    """Exponential similarity weights at a specified effective sample size."""
    d = np.asarray(distance,dtype=float)
    assert d.ndim==1 and len(d)>=minimum>=2 and np.isfinite(d).all() and d.min()>=0
    same = d==d.min()
    if same.sum()>=minimum:
        return same/same.sum()
    if minimum==len(d):
        return np.full(len(d),1./len(d))
    gaps = d-d.min()
    # Normalize by the first nonzero spacing. At 50 such gaps mass is below 2e-22 per point.
    gaps /= gaps[~same].min()
    left,right = 0.,50.
    for _ in range(80):
        x = (left+right)*.5
        w = np.exp(-gaps*x)
        w /= w.sum()
        if 1/np.square(w).sum()>minimum:
            left = x
        else:
            right = x
    assert abs(1/np.square(w).sum()-minimum)<1e-7
    return w


def distances(train,query,blocks):
    """Uniform blocks and standardized features, with training statistics only."""
    a,b = np.asarray(train,float),np.asarray(query,float)
    assert a.ndim==b.ndim==2 and a.shape[1]==b.shape[1]==sum(blocks)
    assert (np.isfinite(a).any(axis=0)).all()
    center = np.nanmean(a,axis=0)
    scale = np.nanstd(a,axis=0)
    good = scale>1e-12
    def project(f):
        out = (np.where(np.isfinite(f),f,center)-center)/np.where(good,scale,1.)
        out[:,~good] = 0.
        return np.clip(out,-5.,5.)
    z = project(a)
    x = project(b)
    assert np.isfinite(z).all() and np.isfinite(x).all()
    D = np.zeros((len(b),len(a)))
    for start,n in zip(np.cumsum([0,*blocks[:-1]]),blocks):
        u = z[:,start:start+n]
        for i,row in enumerate(x[:,start:start+n]):
            D[i] += np.square(u-row).mean(axis=1)/len(blocks)
    return D


def orders(legs,prior,pct):
    assert set(k[0] for k in legs)=={-1,1} and all(w>=0 for w in legs.values())
    keys = sorted(legs.keys()|prior.keys())
    old = np.array([prior.get(k,0.) for k in keys])
    long = np.array([legs.get(k,0.) if k[0]==1 else 0. for k in keys])
    short = np.array([legs.get(k,0.) if k[0]==-1 else 0. for k in keys])
    assert abs(long.sum()-1.)<1e-10 and abs(short.sum()-1.)<1e-10
    exposure = pct[:,None]*long+(1-pct[:,None])*short
    return keys,exposure,np.abs(exposure-old).sum(1)


def decide(legs,prior,y,w,switch=False,fee=.003):
    pct = GRID[[0,-1]] if switch else GRID
    keys,targets,turn = orders(legs,prior,pct)
    y,w = np.asarray(y,float),np.asarray(w,float)
    assert y.shape==(len(w),2) and w.min()>=0 and abs(w.sum()-1.)<1e-10
    gain = y[:,1]+pct[:,None]*(y[:,0]-y[:,1])-fee*turn[:,None]
    assert np.isfinite(gain).all() and gain.min()>-1.
    score = np.sum(w*np.log1p(gain),axis=1)
    # Tie handling is stable even if two sums differ only at floating point tolerance.
    candidates = np.flatnonzero(score>=score.max()-1e-15)
    j = min(candidates,key=lambda i:(round(turn[i],12),round(abs(pct[i]-.5),12),pct[i]))
    new = {k:v for k,v in zip(keys,targets[j]) if v>0}
    assert abs(sum(new.values())-1.)<1e-10
    diagnostics = dict(share=pct[j],turn=turn[j],growth=score[j],
                       short_value=score[0],long_value=score[-1])
    return new,diagnostics


def describe(dates,y,w):
    assert len(dates)==len(w)==len(y)
    edge = y[:,0]-y[:,1]
    top = np.argsort(-w,kind='stable')[:5]
    terms = [dict(date=str(dates[i].date()),weight=float(w[i]),gap=float(edge[i]),
                  contribution=float(w[i]*edge[i])) for i in top]
    mean = float(np.sum(edge*w))
    return dict(edge=mean,ess=float(1./np.square(w).sum()),mass=float(w[top].sum()),
                rest=mean-sum(t['contribution'] for t in terms)),terms
