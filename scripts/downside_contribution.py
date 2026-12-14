"""A bounded, deterministic weighting rule based only on a sleeve's recent daily losses."""
import numpy as np
import pandas as pd


def limit(proposal):
    a = np.asarray(proposal,float)
    if a.ndim!=1 or not len(a) or not (np.isfinite(a)&(a>0.)).all():
        raise ValueError('expected positive, finite weights')
    n = len(a)
    lo,hi = .5/n,1.5/n
    left,right = 0.,hi/a.min()
    for _ in range(60):
        scale = (left+right)*.5
        if np.clip(a*scale,lo,hi).sum()<1.:
            left = scale
        else:
            right = scale
    w = np.clip(a*right,lo,hi)
    if abs(w.sum()-1.)>1.e-12:
        raise ArithmeticError('normalization')
    return w


def size(returns,side):
    x = np.asarray(returns,float)*side
    if x.ndim!=2 or side not in (-1,1) or not x.size or not np.isfinite(x).all():
        raise ValueError('invalid signed returns')
    n = x.shape[1]
    w = np.full(n,1./n)
    loss = np.maximum(-(x@w),0.)
    total = loss@loss
    if total<=0.:
        return w,np.zeros(n)
    c = (-x.T@loss)/total
    if abs(c@w-1.)>1.e-10:
        raise ArithmeticError('contributions must add to total downside loss')
    return limit(w/(1.+np.maximum(c,0.))),c


def samples(prices,date,names):
    """Use completed closes only. The upstream carry limit is applied per stock."""
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates or not prices.columns.is_unique:
        raise ValueError('calendar or tickers')
    last = prices.index.searchsorted(date,side='right')
    if last<61 or len(set(names))!=len(names):
        raise ValueError('need 61 daily closes and unique stocks')
    window = prices.iloc[last-61:last]
    p = window.to_numpy(float)
    if np.any(np.isfinite(p)&(p<=0.)):
        raise ValueError('invalid close')
    r = p[1:]/p[:-1]-1.
    idx = prices.columns.get_indexer(names)
    if (idx<0).any() or ((~np.isfinite(r)).all(axis=1)).any():
        raise ValueError('missing stocks or daily cross section')
    x = r[:,idx]
    missing = ~np.isfinite(x)
    x = np.where(missing,np.nanmedian(r,axis=1)[:,None],x)
    return x,missing,window.index[0],window.index[-1]


def checks():
    r = np.array([[.02,-.06,-.02],[.01,-.04,.00],[.03,.02,.02]])
    w,c = size(r,1)
    assert w[0]>w[2]>w[1] and c[0]<0 and c[1]>1
    np.testing.assert_allclose(size(-r,-1),(w,c),atol=1.e-12,rtol=0)
    np.testing.assert_allclose(size(abs(r),1)[0],1/3,atol=1.e-12,rtol=0)
    n = 10
    a = limit([100.,*([1.]*(n-2)),.001])
    np.testing.assert_allclose([a[0],a[-1],a.sum()],[.15,.05,1.],rtol=0.,atol=1.e-12)
    panel = pd.DataFrame(np.arange(75*4,dtype=float).reshape(75,4)+1.,
                         index=pd.date_range('2001-01-01',periods=75),columns=list('abcd'))
    panel.iloc[30,0] = np.nan
    day = panel.index[68]
    x,m,_,end = samples(panel,day,['a','c'])
    assert end==day and m.sum()==2
    np.testing.assert_array_equal(x,samples(panel.loc[:day],day,['a','c'])[0])
    return True
