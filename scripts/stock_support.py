"""Reweight original stocks by changes in ensemble support without changing the roster."""
import numpy as np
import adaptive_members as mix


def ballots(evidence,policy):
    e = np.asarray(evidence,float)
    if e.shape!=(25,) or policy not in ('FOLLOW','REVERSE') or not np.isfinite(e).all():
        raise ValueError('expected 25 member log returns and a valid preference')
    if policy=='REVERSE':
        e = -e
    def ranks(x):
        return mix.normalize(mix.votes(x,'RANK'))
    within = ranks(e[:15].reshape(5,3))
    outer = ranks(e[15:20])
    return (outer[:,None]*within).ravel(),ranks(e[20:])


def membership(slate,stock_ids,side):
    if side==1:
        ranks = mix.rank_descending(slate.z).reshape(15,len(slate.long))
        names = slate.long
        size = 20
    elif side==-1:
        ranks,names,size = slate.sr,slate.short,10
    else:
        raise ValueError('unknown side')
    mapping = {name:j for j,name in enumerate(names)}
    positions = [mapping[name] for name in stock_ids]
    assert len(positions)==len(set(positions))==size
    return ranks[:,positions]<size


def tilt(base,support,weights):
    w = np.asarray(base,float)
    s = np.asarray(support,float)
    p = np.asarray(weights,float)
    if s.shape!=(len(p),len(w)) or not np.isin(s,[0.,1.]).all():
        raise ValueError('invalid support matrix')
    if not (np.all(w>0.) and np.all(p>0.) and abs(w.sum()-1.)<1.e-11 and abs(p.sum()-1.)<1.e-11):
        raise ValueError('expected full exposure and strictly positive voting fractions')
    change = p@s-s.mean(0)
    change[np.abs(change)<1.e-14] = 0.
    proposed = w*(1.+change)
    assert (proposed>0.).all()
    return (proposed/proposed.sum() if np.any(change) else w.copy()),change
