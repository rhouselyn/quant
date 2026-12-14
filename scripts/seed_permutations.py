"""Cross three independent encoder identities with three fixed direction initializations."""
from itertools import permutations

import numpy as np
import pandas as pd

from paired_head_audit import LIMITS,within

SEEDS = (42,43,44)
PAIRS = tuple(permutations(range(3)))
KEYS = tuple('-'.join(str(i+42) for i in row) for row in PAIRS)


def split(matrices):
    z = np.asarray(matrices,float)
    if z.ndim!=3 or z.shape[1:]!=(3,3) or not np.isfinite(z).all() or not len(z):
        raise ValueError('one complete 3 by 3 matrix per active week')
    row = z.mean(2)
    col = z.mean(1)
    mu = z.mean((1,2))
    residual = z-row[:,:,None]-col[:,None,:]+mu[:,None,None]
    np.testing.assert_allclose(residual.sum(1),0.,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(residual.sum(2),0.,atol=1.e-12,rtol=0.)
    terms = dict(encoder=((row-mu[:,None])**2).mean(1),
                 initial=((col-mu[:,None])**2).mean(1),interaction=(residual**2).mean((1,2)))
    np.testing.assert_allclose(sum(terms.values()),z.var((1,2)),rtol=0.,atol=1.e-12)
    detail = dict(score=mu,long_target=(mu>0).astype(float),**terms)
    for i,c in enumerate(SEEDS):
        detail[f'row_{c}'] = row[:,i]
        detail[f'col_{c}'] = col[:,i]
        for j,s in enumerate(SEEDS):
            detail[f'z_{c}_{s}'] = z[:,i,j]
            detail[f'offset_{c}_{s}'] = residual[:,i,j]
    matched = np.column_stack([z[:,range(3),p].mean(1) for p in PAIRS])
    np.testing.assert_allclose(mu,matched.mean(1),atol=1.e-12,rtol=0.)
    for i,name in enumerate(KEYS):
        detail[name] = matched[:,i]
    return pd.DataFrame(detail)


def components(frame):
    sums = frame[['encoder','initial','interaction']].sum()
    z = frame[list(KEYS)].to_numpy()
    return dict(n=len(z),squared=sums.to_dict(),
                share=(sums/sums.sum()).to_dict() if sums.sum()>0 else None,
                unstable=int(np.sum((z.max(1)>0)!=(z.min(1)>0))),
                against_original=int(np.sum((z[:,0]>0)!=(frame.score.to_numpy()>0))))


def verdict(group):
    agreed = set(KEYS[1:])
    windows = {}
    assert set(group.weeks)=={153,255,295}
    for n,t in group.groupby('weeks'):
        assert len(t)==12 and set(t.fee)=={10,30}
        assert set(t.pair)==set(KEYS) and not t.duplicated(['fee','pair']).any()
        assert (t.apply(within,axis=1)==t.within).all()
        others = t[t.pair!=KEYS[0]]
        valid = sorted(k for k,g in others.groupby('pair') if g.within.all())
        agreed.intersection_update(valid)
        windows[str(n)] = dict(valid=valid,comparisons={str(f):{k:dict(worst=float(g[k].min()),
                      median=float(g[k].median())) for k in LIMITS} for f,g in others.groupby('fee')})
    return dict(windows=windows,all_windows=sorted(agreed),stable=len(agreed)>=4)
