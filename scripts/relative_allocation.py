"""Grid minimax regret in annual-borrow-adjusted one-week logit-free valuations."""
import numpy as np


def select(fast,slow,variance,anchor,grid,turn,mode='regret'):
    p,t = np.asarray(grid,float),np.asarray(turn,float)
    assert p.ndim==1 and len(p)==len(t) and np.isfinite([fast,slow,variance]).all()
    assert np.all(np.diff(p)>0.) and p.min()>=0. and p.max()<=1. and variance>=0.
    assert np.isfinite(t).all() and min(t)>=0. and mode in ('regret','mean')
    base, = np.flatnonzero(p==anchor)
    move = p-anchor
    cost = .003*(t-t[base])
    penalty = 2.*variance*move**2
    values = np.array([fast,slow])[:,None]*move-cost-penalty
    loss = values.max(axis=1,keepdims=True)-values
    regret = loss.max(axis=0)
    criterion = regret if mode=='regret' else -values.mean(axis=0)
    ties = np.flatnonzero(criterion<=criterion.min()+1.e-15)
    j = min(ties,key=lambda i:(round(abs(p[i]-anchor),12),p[i]))
    assert values[:,base].max()==0. and loss.min()>=0.
    assert criterion[j]<=criterion[base]+1.e-14
    return j,dict(share=p[j],fast=fast,slow=slow,variance=variance,anchor=anchor,
                  fast_opt=p[values[0].argmax()],slow_opt=p[values[1].argmax()],
                  fast_net=values[0,j],slow_net=values[1,j],turn=t[j],fee=cost[j],
                  penalty=penalty[j],fast_loss=loss[0,j],slow_loss=loss[1,j],
                  regret=regret[j],initial=regret[base])


def walk(books,signals,side=None,mode='regret'):
    """Independent positions have no side array, even as a tie breaker."""
    if side is not None:
        assert len(side)==len(books)
    prior = {}
    decisions = []
    assert len(books)==len(signals)
    for i,(legs,state) in enumerate(zip(books,signals)):
        if not legs:
            prior = {}
            decisions.append(dict(share=0.,regret=0.,initial=0.))
            continue
        if side is None:
            anchor,grid = .5,np.arange(101)/100.
        elif side[i]:
            anchor,grid = 1.,np.arange(75,101)/100.
        else:
            anchor,grid = 0.,np.arange(26)/100.
        keys = sorted(legs.keys()|prior.keys())
        long = np.array([legs.get(k,0.) if k[0]==1 else 0. for k in keys])
        short = np.array([legs.get(k,0.) if k[0]==-1 else 0. for k in keys])
        assert abs(long.sum()-1.)<1.e-10 and abs(short.sum()-1.)<1.e-10
        current = long*grid[:,None]+short*(1.-grid[:,None])
        last = np.array([prior.get(k,0.) for k in keys])
        turn = np.abs(current-last).sum(axis=1)
        j,details = select(*state,anchor,grid,turn,mode=mode)
        decisions.append(details)
        prior = {k:v for k,v in zip(keys,current[j]) if v>0}
    return decisions
