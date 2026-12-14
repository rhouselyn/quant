"""Small linear program for an observable allocation policy with sample drawdown penalties.

The fitting objective uses arithmetic returns, equally weighted proxy names and undrifted
target changes. Compounded, drifted portfolio results are always computed separately.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog


def prepare(data):
    values = np.asarray(data,dtype=float)
    assert np.isfinite(values).all() and data.columns.is_unique
    low,center,high = np.percentile(values,[25,50,75],axis=0)
    keep = high-low>1e-8
    return dict(fields=list(data.columns),center=center.tolist(),scale=np.where(keep,high-low,1.).tolist(),
                active=keep.tolist())


def design(data,spec):
    assert list(data.columns)==spec['fields']
    a = (data.to_numpy()-spec['center'])/spec['scale']
    assert np.isfinite(a).all()
    a = np.clip(a,-3.,3.)*np.asarray(spec['active'])
    terms = np.column_stack([np.ones(len(data)),np.maximum(0,a),np.minimum(0,a)])
    names = ['constant']+[name+'_'+col for name in ['above','below'] for col in spec['fields']]
    return pd.DataFrame(terms,index=data.index,columns=names)


def expected_shortfall(x,tail=.1):
    # Fractional mass at the empirical cutoff makes the result identical to the LP epigraph.
    assert 0<tail<=1 and len(x)>0
    ordered = np.sort(x)[::-1]
    count = len(x)*tail
    return float((ordered*np.clip(count-np.arange(len(x)),0,1)).sum()/count)


def drawdown(x):
    wealth = np.r_[0.,np.cumsum(x)]
    return (np.maximum.accumulate(wealth)-wealth)[1:]


def turnover(s,long_overlap,short_overlap):
    """Exact L1 cost of two constant-size equal-weight sets from the previous target."""
    s = np.asarray(s,float)
    l,r = np.asarray(long_overlap,float),np.asarray(short_overlap,float)
    last = np.roll(s,1)
    t = (1-l)*(s+last)+(1-r)*(2-s-last)+(l+r)*np.abs(s-last)
    t[0] = 1.
    return t


def evaluate(s,book,fee=.003):
    long,short,l,r = np.asarray(book,float).T
    turn = turnover(s,l,r)
    delta = (1.-s)*short+s*long-fee*turn
    dd = drawdown(delta)
    return dict(mean=float(delta.mean()),turn=float(turn.mean()),cdar=expected_shortfall(dd),
                annual_minus_cdar=float(52*delta.mean()-expected_shortfall(dd)),
                long=float(np.mean(s)))


def solve(data,book,penalty,risk=1.,fee=.003):
    """Maximize 52 * mean(net) - risk * CDaR90 - 52 * penalty * sum(abs(nonconstant coefficients))."""
    assert len(book)==len(data) and len(data)>1 and risk>=0 and fee>=0 and penalty>0
    assert list(book)==['long','short','l','s'] and book.index.equals(data.index)
    assert np.isfinite(book.to_numpy()).all()
    assert book[['l','s']].to_numpy().min()>=0 and book[['l','s']].to_numpy().max()<=1
    spec = prepare(data)
    terms = design(data,spec)
    z = terms.to_numpy()
    n,p = z.shape
    long,short,l,r = np.asarray(book,float).T
    I = sparse.eye(n,format='csr')
    lag = sparse.diags(np.ones(n-1),-1,shape=(n,n),format='csr')
    first = np.r_[0.,np.ones(n-1)]
    # Net is c + R @ allocation + S @ abs(allocation - lagged allocation).
    c = short-fee*np.r_[1.,2*(1-r[1:])]
    R = sparse.diags(long-short)-fee*sparse.diags((r-l)*first)@(I+lag)
    S = -fee*sparse.diags((l+r)*first)
    # Variables: beta, |beta[1:]|, allocation, |delta|, drawdown, excess, threshold.
    widths = [p,p-1,n,n,n,n,1]
    def block(count,**kw):
        return sparse.hstack([kw.get(k,sparse.csr_matrix((count,j))) for k,j in
            zip(('b','ab','s','ds','dd','ex','u'),widths)],format='csr')
    eq = block(n,b=-sparse.csr_matrix(z),s=I)
    nonconstant = sparse.eye(p,format='csr')[1:]
    weight = sparse.eye(p-1,format='csr')
    one = sparse.csr_matrix(np.ones((n,1)))
    A = sparse.vstack([
        block(p-1,b=nonconstant,ab=-weight),
        block(p-1,b=-nonconstant,ab=-weight),
        block(n,s=I-lag,ds=-I),
        block(n,s=lag-I,ds=-I),
        block(n,s=-R,ds=-S,dd=lag-I),
        block(n,dd=I,ex=-I,u=-one)],format='csr')
    rhs = np.r_[np.zeros(2*(p-1)+2*n),c,np.zeros(n)]
    objective = np.concatenate([np.zeros(p),np.full(p-1,52*penalty),
                                -52/n*np.asarray(R.sum(0)).ravel(),-52/n*np.asarray(S.sum(0)).ravel(),
                                np.zeros(n),np.full(n,risk/(.1*n)),[risk]])
    bounds = [(None,None)]*p+[(0,None)]*(p-1)+[(0.,1.)]*(2*n)+[(0,None)]*(2*n+1)
    res = linprog(objective,A_ub=A,b_ub=rhs,A_eq=eq,b_eq=np.zeros(n),bounds=bounds,
                  method='highs-ds',options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
    assert res.success, res.message
    beta = res.x[:p]
    s = z@beta
    assert s.min()>-1e-7 and s.max()<1+1e-7 and np.max(A@res.x-rhs)<1e-7
    values = evaluate(s,book,fee=fee)
    exact = 52*(values['mean']-penalty*np.abs(beta[1:]).sum())-risk*values['cdar']
    assert abs(exact-(52*c.mean()-res.fun))<1e-7
    spec.update(coefficients={k:float(v) for k,v in zip(terms.columns,beta)},penalty=penalty,risk=risk,fee=fee,
                fit=values,objective=float(exact),iterations=int(res.nit),active_terms=int((abs(beta[1:])>1e-8).sum()))
    return spec


def predict(data,spec):
    z = design(data,spec)
    b = pd.Series(spec['coefficients'])
    assert list(z)==list(b.index)
    parts = z.mul(b,axis=1)
    s = parts.sum(1)
    parts['clip_adjustment'] = s.clip(0.,1.)-s
    share = s.clip(0.,1.)
    np.testing.assert_allclose(parts.sum(1),share,rtol=0,atol=1e-12)
    return share,parts

