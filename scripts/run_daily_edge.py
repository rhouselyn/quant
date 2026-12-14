"""A daily price model and a weekly long/short choice in return units. No old head inputs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_trial
from hybrid_persistent import O, OUT, ROOT, read, save, sha

EXPERT = O/'side_experts_v1/a001'
INDEX = O/'market_bar_inputs_v1/sources/399317.json'
SNAP = O/'dataset_v2/standard_v1/snapshots'
PHASES = dict(validation=SNAP/'validation/weekly.parquet',test=SNAP/'history/weekly.parquet')
CANDIDATES = ('HOLD','LONG')
ARMS = (*CANDIDATES,'DIRECT','MARKET','NO_FEE','FIXED')
PROTOCOL = ROOT/'docs/research_20261213_daily_edge_protocol.md'
NEEDS = ['market_bar_a001_build','side_experts_a001_history']
END = pd.Timestamp('2018-01-01')
LAMBDA = [.01,.1,1.,10.]


def inputs():
    return (book.locked(O/'market_bar_v1/a001/manifest.json',INDEX)
           +book.locked(EXPERT/'complete.json',EXPERT/'fit.json')
           +book.locked(EXPERT/'manifest.json',*PHASES.values()))


def raw():
    j = read(INDEX)['data']
    df = pd.DataFrame(j['data'],columns=j['item'])
    assert str(j['indexCode'])=='399317'
    z = df.set_index(pd.to_datetime(df.timestamp)).sort_index()[['open','close','high','low','amount']].apply(pd.to_numeric)
    assert (z>0).all().all() and z.index.is_unique and len(z)==5262
    return z


def daily(z):
    o,c = np.log(z.open),np.log(z.close)
    v = c.diff().rolling(20).std().clip(lower=.01/np.sqrt(5))
    x = {}
    for n in [1,5,20,60,120]:
        x['ret'+str(n)] = c.diff(n)/(v*np.sqrt(n))
    for n in [1,5]:
        x['on'+str(n)] = (o-c.shift()).rolling(n).sum()/(v*np.sqrt(n))
        x['in'+str(n)] = (c-o).rolling(n).sum()/(v*np.sqrt(n))
    for n in [5,60]:
        x['vol'+str(n)] = np.log(c.diff().rolling(n).std().clip(lower=1e-9)/v)
    for k,s in [('range',np.log(z.high/z.low)),('amount',z.amount)]:
        x[k] = np.log(s.rolling(5).mean()/s.rolling(60).mean())
    for n in [20,60]:
        lo = z.low.rolling(n).min()
        x['pos'+str(n)] = (z.close-lo)/(z.high.rolling(n).max()-lo)
    f = pd.DataFrame(x)
    assert f.shape[1]==15 and np.isfinite(f.iloc[120:]).all().all()
    return f,v*np.sqrt(5)


def train_set():
    p = raw().loc[lambda x:x.index<END]
    x,s = daily(p)
    y = ((p.open.shift(-6)/p.open.shift(-1)-1)/s).clip(-4,4)
    exit_date = p.index.to_series().shift(-6)
    good = x.notna().all(axis=1)&y.notna()&(exit_date<END)
    assert (exit_date[good]>p.index[good]).all()
    return x[good],y[good],exit_date[good]


def design(x,med,iqr):
    z = ((x.to_numpy()-med)/iqr).clip(-4,4)
    return np.column_stack([np.ones(len(z)),z,z.clip(min=0)])


def solve(x,y,lam):
    q1,med,q3 = np.percentile(x,[25,50,75],axis=0)
    iqr = q3-q1
    assert iqr.min()>0
    a = design(x,med,iqr)
    n,k = a.shape
    reg = np.diag(np.r_[0.,np.full(k-1,n*lam)])
    bread = np.linalg.inv(a.T@a+reg)
    beta = bread@(a.T@np.asarray(y))
    e = np.asarray(y)-a@beta
    np.testing.assert_allclose(a.T@e,reg@beta,atol=1e-8)
    g = a*e[:,None]
    meat = g.T@g
    for i in range(1,21):
        u = g[i:].T@g[:-i]
        meat += (1-i/21)*(u+u.T)
    cov = bread@meat@bread.T
    assert np.linalg.eigvalsh(cov).min()>-1e-10
    return dict(columns=list(x),lam=lam,med=med.tolist(),iqr=iqr.tolist(),beta=beta.tolist(),cov=cov.tolist())


def predict(x,fit):
    assert list(x)==fit['columns']
    a = design(x,fit['med'],fit['iqr'])
    se = np.sqrt(((a@fit['cov'])*a).sum(axis=1).clip(min=0))
    part = a*np.asarray(fit['beta'])
    pieces = pd.DataFrame(part[:,1:16]+part[:,16:],columns=x.columns,index=x.index)
    pieces['intercept'] = part[:,0]
    p = a@fit['beta']
    np.testing.assert_allclose(p,pieces.sum(axis=1),atol=1e-12,rtol=0)
    return p,se,pieces

def preflight():
    z = raw()
    cutoff = z.index[1100]
    alt = z.copy()
    alt.loc[alt.index>cutoff] *= 1.5
    x,s = daily(z)
    other,scale = daily(alt)
    pd.testing.assert_frame_equal(x.loc[:cutoff],other.loc[:cutoff],check_exact=True)
    pd.testing.assert_series_equal(s.loc[:cutoff],scale.loc[:cutoff],check_exact=True)
    train,y,exit_date = train_set()
    m = train.iloc[:500]
    f = solve(m,y.iloc[:500],.1)
    assert f==solve(m,y.iloc[:500],.1)
    a = design(m,f['med'],f['iqr'])
    ridge = np.diag(np.r_[0.,np.full(30,np.sqrt(.1*len(m)))])
    b = np.linalg.lstsq(np.vstack([a,ridge]),np.r_[y.iloc[:500],np.zeros(31)],rcond=None)[0]
    np.testing.assert_allclose(b,f['beta'],atol=1e-12,rtol=0)
    g = (y.iloc[:500].to_numpy()-a@b)[:,None]*a
    stacked = np.stack([np.convolve(col,np.ones(21),mode='full') for col in g.T],axis=1)
    bread = np.linalg.inv(a.T@a+ridge@ridge)
    np.testing.assert_allclose(bread@(stacked.T@stacked/21)@bread.T,f['cov'],atol=1e-12,rtol=0)
    assert exit_date.max()<END and len(train)>2500
    save(OUT/'ready.json',dict(prefix=True,covariance=True,ridge=True,days=len(train)))
    print('preflight',len(train),'daily anchors',flush=True)


def fit():
    x,y,ex = train_set()
    years = []
    for year in range(2009,2018):
        pre = ex.dt.year<year
        hold = (x.index.year==year)&ex.dt.year.eq(year)
        assert ex[pre].max()<x[hold].index.min() and hold.sum()>210
        errors = []
        for lam in LAMBDA:
            f = solve(x[pre],y[pre],lam)
            pred,_,_ = predict(x[hold],f)
            errors.append(float(np.mean((pred-y[hold].to_numpy())**2)))
        years.append(dict(year=year,n_train=int(pre.sum()),n_eval=int(hold.sum()),
                          last_exit=str(ex[pre].max().date()),first_signal=str(x[hold].index.min().date()),
                          mse=errors,zero_mse=float((y[hold]**2).mean())))
    losses = np.array([j['mse'] for j in years])
    mean = losses.mean(0)
    k = mean.argmin()
    se = losses[:,k].std(ddof=1)/np.sqrt(len(losses))
    selected = max(l for l,m in zip(LAMBDA,mean) if m<=mean[k]+se)
    f = solve(x,y,selected)
    f.update(lambdas=LAMBDA,folds=years,mean=mean.tolist(),se=float(se),n=len(x),
             first=str(x.index.min().date()),last=str(x.index.max().date()),exit=str(ex.max().date()))
    save(OUT/'fit.json',f)
    print('train',len(x),'lambda',selected,'errors',mean,flush=True)


def alpha(phase,r):
    head = read(EXPERT/'fit.json')
    assert pd.Timestamp(head['last_available'])<END.tz_localize('Asia/Shanghai')
    p = head['heads']['PROB']['prior']
    coefs = np.array([1-p,p])@np.asarray(head['slopes'])
    cols = head['features']
    f = pd.read_parquet(PHASES[phase],columns=book.KEY+cols+['observed'])
    obs = f[f.observed&f.date.isin(r.date.unique())].set_index(book.KEY)[cols].sort_index()
    a = (2*obs.replace([np.inf,-np.inf],np.nan).groupby(level=0).rank(pct=True)-1).fillna(0)
    premium = pd.Series(a.to_numpy()@coefs,index=a.index)
    scores = r.join(premium.rename('pred'),on=book.KEY,validate='many_to_one')
    scores['w'] = scores.pred.fillna(0)*scores['tail']
    t = scores.groupby(['date','side']).w.sum().unstack(fill_value=0)
    return t.rename(columns={1:'long_alpha',-1:'short_alpha'})


def path(r,x,k,prev=None):
    prev = {} if prev is None else prev.copy()
    data = []
    for day,g in r.groupby('date',sort=True):
        y = x.loc[day]
        if not y.active:
            prev = {}
            data.append([day,0.,0.,0.,0.,0.])
            continue
        def weights(side):
            return {(side,s):w for s,w in g.loc[g.side.eq(side),['symbol','tail']].itertuples(index=False,name=None)}
        def move(new):
            return sum(abs(new.get(j,0)-prev.get(j,0)) for j in sorted(new.keys()|prev.keys()))
        long,short = weights(1),weights(-1)
        diff = 2*y.market+(0. if k=='MARKET' else y.long_alpha+y.short_alpha)
        interest = 7*.0835/365 if k!='NO_FEE' else 0.
        fee = .001*(move(long)-move(short)) if k!='NO_FEE' else 0.
        v = diff+interest-fee
        band = 0. if k=='DIRECT' else 2*y.se
        if k=='DIRECT' or abs(v)>band:
            take = v>0
        else:
            take = k=='LONG' or not prev or next(iter(prev))[0]==1
        prev = long if take else short
        data.append([day,fee,v,band,float(take),float(abs(v)<=band)])
    return pd.DataFrame(data,columns=['date','fee_diff','edge','band','long','unclear']).set_index('date'),prev


def make(phase,arms):
    r,active = book.roster(phase)
    days = active.index
    fit = read(OUT/'fit.json')
    assert pd.Timestamp(fit['exit'])<END
    z = raw().loc[lambda t:t.index<=days.max()]
    v,s = daily(z)
    idx = v.index.get_indexer(days,method='ffill',tolerance=pd.Timedelta(days=14))
    assert idx.min()>=0 and (v.index[idx]<=days).all()
    now = v.iloc[idx].set_axis(days)
    pred,se,pieces = predict(now,fit)
    vol = s.iloc[idx].to_numpy()
    x = pd.DataFrame(dict(asof=v.index[idx],market=pred*vol,se=se*vol,vol=vol,active=active),index=days)
    x = x.join(alpha(phase,r)).join(pieces.mul(vol,axis=0).add_prefix('market_'))
    x['borrow'] = 7*.0835/365
    x['before_turn'] = x.market*2+x.long_alpha+x.short_alpha+x.borrow
    assert x.notna().all().all()
    decisions = []
    mid = days[len(days)//2]
    for k in arms:
        if k=='FIXED':
            take = .5
        else:
            p,end = path(r,x,k)
            left,stop = path(r[r.date<mid],x[x.index<mid],k)
            right,again = path(r[r.date>=mid],x[x.index>=mid],k,stop)
            pd.testing.assert_frame_equal(p,pd.concat([left,right]),check_exact=True)
            assert again==end
            if k not in ('MARKET','NO_FEE'):
                np.testing.assert_allclose(p.edge[active],(x.before_turn-p.fee_diff)[active],atol=1e-12,rtol=0)
            x = x.join(p.add_prefix(k+'_'))
            take = p.long
        decisions.append(book.decision(k,active,take,'tail'))
    return pd.concat(decisions,ignore_index=True),x.reset_index()


if __name__=='__main__':
    hybrid_trial.run(sys.modules[__name__])
