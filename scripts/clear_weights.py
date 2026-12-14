"""Observable factors and a strictly bounded projection for the REAL long sleeve."""
import numpy as np

FIELDS = ('daily','gap','intraday','range','volume','liquidity')
BLOCKS = (('d04',-4,None),('d16',-16,-4),('d32',-32,-16))
TERMS = tuple(f'{label}_{stat}_{k}' for label,_,_ in BLOCKS for stat in ('mean','abs') for k in FIELDS)


def describe(x):
    x = np.asarray(x)
    if (x.shape!=(20,32,7) or not np.isfinite(x).all() or not np.isin(x[...,6],[0.,1.]).all()
            or x.dtype.kind!='f' or np.max(np.abs(x[:,:,:6]))>6.):
        raise ValueError('need 20 stocks by 32 daily observations with six channels and a valid flag')
    active = x[:,:,6].astype(bool)
    known = active[:,-1]&(active.sum(1)>=24)
    columns = []
    for _,begin,end in BLOCKS:
        ok = active[:,begin:end,None]
        block = np.where(ok,x[:,begin:end,:6],0.).astype(float)
        n = np.maximum(1,ok.sum(1))
        columns.extend([block.sum(1)/n,np.abs(block).sum(1)/n])
    stats = np.concatenate(columns,axis=1)
    stats[~known] = 0.
    if known.any():
        stats[known] -= stats.sum(0)/known.sum()
    return stats,known


def project(v,p):
    v,p = np.asarray(v,float),np.asarray(p,float)
    if (v.shape!=(20,) or p.shape!=v.shape or not np.isfinite([v,p]).all() or np.min([v,p])<0.
            or abs(v.sum()-1.)>1.e-12 or p.sum()>1.+1.e-12):
        raise ValueError('invalid sleeve budget')
    def apply(shift):
        margin = v-p-shift
        return np.clip(p+np.sign(margin)*np.maximum(0.,np.abs(margin)-.02),.025,.075)
    lo,hi = -.2,.2
    for _ in range(55):
        mid = .5*(lo+hi)
        if apply(mid).sum()>1.:
            lo = mid
        else:
            hi = mid
    price = .5*(lo+hi)
    weights = apply(price)
    if abs(weights.sum()-1.)>1.e-12:
        raise ArithmeticError('projection does not clear')
    return weights,price


def step(names,x,rule,past):
    if len(names)!=20 or len(set(names))!=20 or list(names)!=sorted(names):
        raise ValueError('need twenty distinct names in symbol order')
    if set(rule['coefficients'])!=set(TERMS) or not np.isfinite(rule['unit']) or rule['unit']<=0.:
        raise ValueError('invalid linear rule')
    matrix,ok = describe(x)
    terms = matrix*np.array([rule['coefficients'][k] for k in TERMS])
    score = terms.sum(1)
    if not np.isfinite(score).all():
        raise ValueError('invalid attribution')
    v = np.full(20,.05)
    if ok.any():
        q = 1.+.5*np.tanh(score[ok]/rule['unit'])
        v[ok] = .05*(q*ok.sum()/q.sum())
    last = np.array([past.get(n,0.) for n in names])
    weights,price = project(v,last)
    total = terms.reshape(20,6,6).sum(1)
    return dict(symbol=list(names),valid=ok,score=score,proposal=v,prior=last,weight=weights,
                shift=price,**dict(zip(FIELDS,total.T,strict=True)))
