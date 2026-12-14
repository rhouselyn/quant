"""Two independent targets from upstream basket means. No dependency on directional models."""
import numpy as np


def supervised(gap):
    y = np.asarray(gap,float)
    if y.ndim!=1 or not np.isfinite(y).all():
        raise ValueError('expected one mature return spread per week')
    g = y-.08/52+.12*7/365
    return np.column_stack([g,np.where(g>0.,1.,-1.)])


def units(x,center,scale):
    x = np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]%6 or not np.isfinite(x).all():
        raise ValueError('expected six finite blocks')
    z = np.divide(x-center,scale,out=np.zeros_like(x),where=np.asarray(scale)>0.)
    z = z.reshape(len(x),6,-1)
    norm = np.linalg.norm(z,axis=2,keepdims=True)
    return np.divide(z,norm,out=np.zeros_like(z),where=norm>0.)


def similarity(train,query):
    """One kernel per seed and leg. Return [query,group,train]."""
    c = np.einsum('qgp,tgp->qgt',query,train,optimize=False)
    if not np.isfinite(c).all() or np.abs(c).max()>1.+1.e-12:
        raise ValueError('invalid cosine')
    return (c+c*c)/12.


def fit(x,y):
    x = np.asarray(x,float)
    if len(x)<2 or y.shape!=(len(x),2) or not np.isfinite(y).all():
        raise ValueError('training inputs do not align')
    # Identical columns must remain zero even when their mean rounds by one bit.
    center,scale = x.mean(0),x.std(0)
    scale[np.ptp(x,axis=0)==0.] = 0.
    z = units(x,center,scale)
    k = similarity(z,z).sum(1)
    a = np.ones((len(x)+1,len(x)+1))
    a[:-1,:-1] = k+np.eye(len(x))
    a[-1,-1] = 0.
    target = np.vstack([y,np.zeros(2)])
    coeff = np.linalg.solve(a,target)
    np.testing.assert_allclose(a@coeff,target,rtol=0,atol=2.e-11)
    return dict(center=center.tolist(),scale=scale.tolist(),alpha=coeff[:-1].tolist(),
                intercept=coeff[-1].tolist(),penalty=1.,residual=float(np.abs(a@coeff-target).max()))


def estimate(train,query,rule):
    if rule['penalty']!=1.:
        raise ValueError('invalid frozen penalty')
    args = rule['center'],rule['scale']
    k = similarity(units(train,*args),units(query,*args))
    alpha = np.asarray(rule['alpha'],float)
    bias = np.asarray(rule['intercept'],float)
    parts = np.einsum('qgt,ta->qga',k,alpha,optimize=False)
    forecast = parts.sum(axis=1)+bias
    np.testing.assert_allclose(forecast,k.sum(1)@alpha+bias,rtol=0,atol=2.e-12)
    return forecast,parts


def targets(pred):
    p = np.asarray(pred,float)
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all():
        raise ValueError('non-finite estimate')
    a,b = (p>0.).astype(float).T
    return {'EDGE':a,'HIT':b,'DUAL':(a+b)/2.}


def historical(x,y,dates):
    result = []
    for yr in range(2009,2018):
        keep = (dates.year<yr-1)|((dates.year==yr-1)&(dates.month<=11))
        query = dates.year==yr
        assert dates[keep].max()<dates[query].min()
        model = fit(x[keep],y[keep])
        v,_ = estimate(x[keep],x[query],model)
        base = y[keep].mean(0)
        errors = np.square(v-y[query]).sum(0)
        constant = np.square(y[query]-base).sum(0)
        result.append(dict(year=yr,n=int(query.sum()),trained=int(keep.sum()),
                           last=str(dates[keep].max().date()),error=errors.tolist(),constant=constant.tolist(),
                           shorts=(v<=0.).sum(0).tolist(),actual=int((y[query,0]<=0.).sum())))
    return result
