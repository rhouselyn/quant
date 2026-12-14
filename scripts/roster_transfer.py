"""Retrospective, matched accounting identities for the legacy 40/10 training task."""
import numpy as np
import pandas as pd


def ids(panel,tokens):
    """Recover each token by its raw vector. Never use rank, prices or outcomes to break a tie."""
    if tokens.ndim!=2 or tokens.shape[1]!=panel.shape[1]+1 or len(tokens)!=50:
        raise ValueError('expected 40 long and 10 short tokens')
    np.testing.assert_array_equal(tokens[:,-1],np.repeat([1.,-1.],[40,10]))
    lookup = {}
    for i,row in enumerate(np.ascontiguousarray(panel,dtype=np.float32)):
        key = row.tobytes()
        lookup[key] = i if key not in lookup else None
    loc = [lookup.get(row.tobytes()) for row in np.ascontiguousarray(tokens[:,:-1],dtype=np.float32)]
    if None in loc or len(set(loc))!=50:
        raise ValueError('absent, duplicated or ambiguous stock token')
    return np.asarray(loc,int)


def proxy(y,valid):
    assert len(y)==len(valid)==50
    use = valid & np.isfinite(y)
    price = np.expm1(np.where(use,y,0.))
    return np.float32(price[:40].mean()+price[40:].mean()+.08/52),int((~use).sum())


def reprice(names,frame,rate,days):
    """Reprice the old roster at current fills, with fixed denominator and no substitutions."""
    assert len(names)==len(set(names))==50
    q = frame.loc[names]
    a,b = q.iloc[:40],q.iloc[40:]
    l = a.long_entry.to_numpy(bool)
    s = b.short_entry.to_numpy(bool)&b.short_ok.to_numpy(bool)
    x = np.where(l & np.isfinite(a.long_r),a.long_r,0.)
    y = np.where(s & np.isfinite(b.short_r),b.short_r,0.)
    return dict(old_exec=float(x.mean()+y.mean()+s.mean()*rate*days/365.),
                no_short=int((~b.short_ok).sum()),long_fill=int(l.sum()),short_fill=int(s.sum()),
                missing_held=int((l&~np.isfinite(a.long_r)).sum()+(s&~np.isfinite(b.short_r)).sum()))


def accuracy(z,gap,prior):
    z,gap = np.asarray(z,float),np.asarray(gap,float)
    assert z.shape==gap.shape and z.ndim==1 and len(z) and np.isfinite(z).all() and np.isfinite(gap).all()
    chosen,known = z>0,gap>0
    right = chosen==known
    p = np.exp(-np.logaddexp(0.,-z))
    def probs(q):
        return float(np.mean(np.square(q-known)))
    def cross(q):
        return float(-np.mean(np.where(known,np.log(q),np.log1p(-q))))
    balanced = None
    if known.any() and not known.all():
        balanced = float(.5*(right[known].mean()+right[~known].mean()))
    return dict(n=len(z),short=int((~chosen).sum()),wins_long=int(known.sum()),
                hit=float(right.mean()),balanced=balanced,
                correct_short=float(right[~chosen].mean()) if not chosen.all() else None,
                weighted=float(np.average(right,weights=np.abs(gap))) if np.any(gap) else None,
                brier=probs(p),brier_prior=probs(prior),brier_half=probs(.5),
                loss=float(np.logaddexp(0.,np.where(known,-z,z)).mean()),
                loss_prior=cross(prior),loss_half=cross(.5))


def components(z,p,market,long,short,lw,sw,borrow,saved_fees):
    a = z-p
    common = a*(lw+sw)*market
    long_residual = a*(long-lw*market)
    short_residual = a*(-short-sw*market)
    residual = long_residual+short_residual
    cost = a*borrow
    net = common+residual+cost+saved_fees
    return dict(common=common,long_residual=long_residual,short_residual=short_residual,
                residual=residual,borrow=cost,turnover=saved_fees,net=net)


def blocks(n,width,count=5000):
    rng = np.random.default_rng(20261214)
    starts = rng.integers(0,n,(count,(n+width-1)//width))
    return ((starts[:,:,None]+np.arange(width))%n).reshape(count,-1)[:,:n]


def detail(frame):
    d = frame.copy()
    d['market_minus_residual'] = d.common-d.residual
    d['median_minus_residual'] = d.median_common-d.median_residual
    names = ['common','long_residual','short_residual','residual','borrow','turnover','net',
             'median_common','median_residual','market_minus_residual','median_minus_residual']
    days = d.index
    matrix = d[names].to_numpy()*1e4
    assert np.isfinite(matrix).all()
    result = {}
    intervals = {}
    for width in (4,8,13):
        indx = blocks(len(d),width)
        intervals[width] = np.column_stack([np.quantile(q[indx].mean(1),[.025,.975]) for q in matrix.T])
    keep = np.argsort(d.net.to_numpy(),kind='stable')[:-10]
    for i,name in enumerate(names):
        col = matrix[:,i]
        result[name] = dict(bp=float(col.mean()),trim=float(col[keep].mean()),
            deleted={str(y):float(col[days.year!=y].mean()) for y in np.unique(days.year)},
            ci={str(w):v[:,i].tolist() for w,v in intervals.items()})
    return result


def diagnose(data,prior):
    a = data.loc[data.active].copy()
    a['labeled'] = a.labeled.astype(bool)
    result = {}
    for name,t in [('all',a),('complete',a.loc[a.missing==0]),('imputed',a.loc[a.missing!=0]),
                   ('labeled',a.loc[a.labeled]),('other',a.loc[~a.labeled])]:
        if not len(t):
            continue
        result[name] = dict(n=len(t),proxy_agree=float(np.mean((t.proxy>0)==(t.real>0))),
                            repriced_agree=float(np.mean((t.old_exec>0)==(t.real>0))),
                            original_agree=float(np.mean((t.old_exec>0)==(t.proxy>0))),
                            long_shared=float(t.same_long.mean()),short_shared=float(t.same_short.mean()),
                            missing_labels=int(t.missing.sum()),disallowed=int(t.no_short.sum()),
                            market_size=float(t.outside.mean()))
        for field in ('proxy','old_exec','real'):
            result[name][field] = {m:accuracy(t[m],t[field],prior) for m in ('average','z42','z43','z44')}
    return result
