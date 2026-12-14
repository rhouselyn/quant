"""Weekly cross-sectional state in current levels and quarterly innovations.

Uses old stock vectors on two of three paths, never the old binary direction head.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_trial
import run_daily_edge as stock
from hybrid_persistent import O, OUT, ROOT, cached, read, save, sha

TRAIN = O/'dataset_v2/snapshots/BQ_F0_r2'
LEGACY = O/'directional_2018'
IDENTITY = O/'bce_old_roster_vectors_v1/inputs.json'
SEEDS = ('s42','s43','s44')
MODELS = ('visible',*SEEDS)
REG = (.001,.01,.1,1.)
CANDIDATES = ('VISIBLE','BLEND','ENCODED')
ARMS = (*CANDIDATES,'NOCOST','NOSTOCK','FIXED')
PROTOCOL = ROOT/'docs/research_20261213_market_state_protocol.md'
NEEDS = ['daily_edge_a001_report','side_experts_a001_history','legacy_extension_a001_verify']
DEPS = [Path(stock.__file__), ROOT/'docs/research_20261213_market_state_recovery.md',
        ROOT/'docs/evidence/20261213_market_state_recovery/a001.json']
LIMIT = pd.Timestamp('2018-01-01',tz='Asia/Shanghai')
BORROW = 7*.12/365


def cache_path(seed):
    return LEGACY/('features.npz' if seed=='s42' else 'features_'+seed+'.npz')


def inputs():
    p = book.locked(stock.EXPERT/'manifest.json',TRAIN/'weekly.parquet',TRAIN/'labels.parquet',
                    *stock.PHASES.values())
    p += book.locked(stock.EXPERT/'complete.json',stock.EXPERT/'fit.json')
    ids = read(IDENTITY)
    for s in SEEDS:
        v = cache_path(s)
        assert sha(v)==ids[str(v)]
        p.append(v)
    return p+[IDENTITY]


def state(x):
    # x contains only exchange observations with enough visible names.
    assert x.index.is_unique and x.index.is_monotonic_increasing
    delta = x-x.shift().rolling(13,min_periods=13).mean()
    out = x.join(delta.add_prefix('d_')).iloc[13:]
    assert np.isfinite(out).all().all()
    return out


def visible(path,end):
    names = read(stock.EXPERT/'fit.json')['features']
    f = pd.read_parquet(path,columns=book.KEY+names+['observed'],filters=[('date','<=',end)])
    f = f[f.observed].sort_values(book.KEY)
    f[names] = f[names].replace([np.inf,-np.inf],np.nan)
    good = f.groupby('date').size().ge(30)
    f = f[f.date.isin(good[good].index)]
    z = f.groupby('date')[names].median()
    z['advance'] = f.ret1.gt(0).astype(float).where(f.ret1.notna()).groupby(f.date).mean()
    counts = f.groupby('date').ret1.count()
    expected = f.ret1.gt(0).groupby(f.date).sum()/counts.where(counts>0)
    np.testing.assert_allclose(z['advance'],expected,rtol=0,atol=0,equal_nan=True)
    z['spread'] = f.groupby('date').ret1.quantile(.75)-f.groupby('date').ret1.quantile(.25)
    # Ignore the initial incomplete lookback. Interior gaps are explicit failures.
    z = z.loc[z.dropna().index.min():]
    return state(z)


def encoded(seed,end):
    with np.load(cache_path(seed),allow_pickle=False) as z:
        all_dates = pd.DatetimeIndex(z['dates'])
        assert all_dates.is_unique and all_dates.is_monotonic_increasing
        n = all_dates.searchsorted(end,side='right')
        available = z['available'][:n]
        values = z['z'][:n]
        assert available.shape==values.shape[:2] and values.shape[2]==128
        assert len(z['symbols'])==len(set(z['symbols']))==580
        idx = np.flatnonzero(available.sum(1)>=30)
        out = np.stack([values[i,available[i]].mean(axis=0,dtype=np.float64) for i in idx])
    return state(pd.DataFrame(out,index=all_dates[idx].rename('date'),columns=[str(i) for i in range(128)]))


def features(name,phase):
    phi = dict(train=TRAIN/'weekly.parquet',**stock.PHASES)
    end = pd.Timestamp({'train':'2017-12-31','validation':'2020-12-31','test':'2026-10-09'}[phase])
    def build():
        x = visible(phi[phase],end) if name=='visible' else encoded(name,end)
        print('state',phase,name,len(x),flush=True)
        return x.reset_index()
    return cached(OUT/f'x_{phase}_{name}.parquet',build).set_index('date')


def market():
    y = pd.read_parquet(TRAIN/'labels.parquet')
    f = pd.read_parquet(TRAIN/'weekly.parquet',columns=book.KEY+['observed'])
    y = y.merge(f,on=book.KEY,validate='one_to_one')
    y = y[y.observed&(y.date>=pd.Timestamp('2002-01-01'))&(y.date<LIMIT.tz_localize(None))]
    valid = (y.valid&np.isfinite(y.ret)&(y.decision_at<y.entry_at)&(y.entry_at<y.exit_at)
             &(y.exit_at<=y.label_available_at)&(y.label_available_at<LIMIT))
    r = y[valid].copy()
    r['simple'] = np.expm1(r.ret)
    observed = y.groupby('date').size()
    g = r.groupby('date').agg(value=('simple','mean'),available=('label_available_at','max'),n=('symbol','size'))
    g['coverage'] = g.n/observed
    return g[(g.coverage>=.8)&(g.n>=30)]


def design(x,m):
    z = ((x.to_numpy()-m['center'])/m['scale']).clip(-4,4)/np.sqrt(x.shape[1])
    z[:,np.asarray(m['constant'])] = 0.
    return z


def solve(x,y,lam):
    low,med,high = np.percentile(x,[25,50,75],axis=0)
    scale = high-low
    constant = scale<1e-9
    m = dict(columns=list(x),center=med.tolist(),scale=np.where(constant,1.,scale).tolist(),
             constant=constant.tolist(),lam=lam)
    z = design(x,m)
    xbar = z.mean(0)
    zv = z-xbar
    target = np.asarray(y).clip(-.15,.15)
    beta = np.linalg.solve(zv.T@zv+lam*len(z)*np.eye(z.shape[1]),zv.T@(target-target.mean()))
    m.update(intercept=float(target.mean()-xbar@beta),beta=beta.tolist())
    return m


def predict(x,m):
    assert list(x)==m['columns']
    z = design(x,m)
    parts = pd.DataFrame(z*np.asarray(m['beta']),columns=x.columns,index=x.index)
    parts['intercept'] = m['intercept']
    pred = z@m['beta']+m['intercept']
    np.testing.assert_allclose(pred,parts.sum(axis=1),rtol=0,atol=1e-12)
    return pred,parts


def annual(p,y):
    sign = 1
    returns,side = [],[]
    for m,b in zip(p,y):
        v = 2*m+BORROW
        change = v*sign<-.006
        if change:
            sign *= -1
        returns.append(sign*b-(BORROW if sign==-1 else 0)-.006*change)
        side.append(sign)
    assert np.min(returns)>-1
    gain = np.log1p(returns)-np.log1p(y)
    return dict(growth_vs_long=float(gain.mean()),short=int(np.sum(np.asarray(side)<0)),n=len(p),
                mse=float(np.mean((p-y)**2)),zero_mse=float(np.mean(y*y)))

def preflight():
    x = pd.DataFrame(np.arange(200.).reshape(40,5),columns=list('abcde'))
    y = np.linspace(-.1,.2,40)
    f = state(x)
    altered = x.copy()
    altered.iloc[30:] = altered.iloc[30:][::-1].to_numpy()*10
    pd.testing.assert_frame_equal(f.loc[:29],state(altered).loc[:29],check_exact=True)
    m = solve(x,y,.1)
    p,_ = predict(x,m)
    v = np.column_stack([np.ones(len(x)),design(x,m)])
    a = np.r_[v,np.diag(np.r_[0.,np.full(5,2.)])]
    b = np.linalg.lstsq(a,np.r_[y.clip(-.15,.15),np.zeros(6)],rcond=None)[0]
    np.testing.assert_allclose(v@b,p,atol=1e-12,rtol=0)
    assert annual([-.01,-.001,.01],np.zeros(3))['short']==2
    assert annual([0.,-.002,0.],np.zeros(3))['short']==0
    z = features('visible','train')
    src = visible(TRAIN/'weekly.parquet',pd.Timestamp('2013-12-31'))
    pd.testing.assert_frame_equal(z.loc[:'2013-12-31'],src,atol=1e-12,rtol=0,check_exact=False)
    count = {k:len(features(k,'train')) for k in MODELS}
    g = market()
    assert g.available.max()<LIMIT and len(g)>600
    save(OUT/'ready.json',dict(state_before_cut=True,estimated_on_prefix=True,linear_solution=True,lengths=count,
                               dates=len(g),arms=list(ARMS)))
    print('training market',len(g),count,flush=True)


def fit():
    table = {k:features(k,'train') for k in MODELS}
    y = market()
    for x in table.values():
        y = y.loc[y.index.intersection(x.index)]
    assert len(y)>600 and y.index.is_monotonic_increasing
    trials = []
    for year in range(2010,2018):
        prior = y[y.available.dt.year<year]
        held = y[(y.index.year==year)&y.available.dt.year.eq(year)]
        assert prior.available.max().date()<held.index.min().date()
        assert len(prior)>200 and len(held)>25
        forecasts = {}
        for k,x in table.items():
            train,dev = x.loc[prior.index],x.loc[held.index]
            forecasts[k] = np.stack([predict(dev,solve(train,prior.value,lam))[0] for lam in REG])
        for family,pred in [('visible',forecasts['visible']),('encoded',np.mean([forecasts[k] for k in SEEDS],axis=0))]:
            for lam,p in zip(REG,pred):
                trials.append(dict(family=family,lam=lam,year=year,prefix=len(prior),last_label=str(prior.available.max()),
                                   first_decision=str(held.index.min().date()),**annual(p,held.value.to_numpy())))
        print('prefix',year,len(prior),len(held),flush=True)
    frame = pd.DataFrame(trials)
    chosen = {}
    for family in ['visible','encoded']:
        agg = frame[frame.family.eq(family)].groupby('lam').growth_vs_long.median()
        chosen[family] = float(max(agg.index,key=lambda l:(agg.at[l],l)))
    models = {k:solve(x.loc[y.index],y.value,chosen['visible' if k=='visible' else 'encoded']) for k,x in table.items()}
    save(OUT/'training.parquet',y.reset_index())
    save(OUT/'fit.json',dict(folds=trials,chosen=chosen,models=models,weeks=len(y),first=str(y.index.min().date()),
                            last=str(y.index.max().date()),latest=str(y.available.max())))
    print('final training weeks',len(y),'penalties',chosen,flush=True)


def path(r,x,k,prev=None):
    prev = {} if prev is None else prev.copy()
    rows = []
    for day,g in r.groupby('date'):
        y = x.loc[day]
        if not y.active:
            prev = {}
            rows.append((day,0.,0.,0.))
            continue
        def target(side):
            return {(side,name):w for name,w in g[g.side.eq(side)][['symbol','tail']].itertuples(index=False,name=None)}
        def change(desired):
            return sum(abs(prev.get(i,0.)-desired.get(i,0.)) for i in sorted(prev.keys()|desired.keys()))
        long,short = target(1),target(-1)
        cash = .003*(change(long)-change(short)) if k!='NOCOST' else 0.
        premium = 0. if k=='NOSTOCK' else y.long_alpha+y.short_alpha
        v = y[k.lower() if k in CANDIDATES else 'blend']*2+premium+(0 if k=='NOCOST' else BORROW)-cash
        assert np.isfinite(v)
        prev = long if v>0 else short
        rows.append((day,cash,v,float(v>0)))
    return pd.DataFrame(rows,columns=['date','hurdle','net_edge','long']).set_index('date'),prev


def make(phase,arms):
    r,active = book.roster(phase)
    fit = read(OUT/'fit.json')
    assert pd.Timestamp(fit['latest'])<LIMIT
    index = active.index
    x = stock.alpha(phase,r).reindex(index).assign(active=active,borrow=BORROW)
    for k in MODELS:
        if (arms==['VISIBLE'] and k!='visible') or (arms==['ENCODED'] and k=='visible'):
            continue
        data = features(k,phase).loc[index]
        pred,parts = predict(data,fit['models'][k])
        x[k] = pred
        save(OUT/f'{phase}_parts_{k}.parquet',parts.reset_index())
    if 's42' in x:
        x['encoded'] = x[list(SEEDS)].mean(axis=1)
        if 'visible' in x:
            x['blend'] = .5*(x.visible+x.encoded)
    assert x.notna().all().all()
    mid = index[len(index)//2]
    a = []
    for k in arms:
        if k=='FIXED':
            long = .5
        else:
            p,end = path(r,x,k)
            front,stop = path(r[r.date<mid],x[x.index<mid],k)
            back,again = path(r[r.date>=mid],x[x.index>=mid],k,stop)
            assert end==again
            pd.testing.assert_frame_equal(p,pd.concat([front,back]),check_exact=True)
            x = x.join(p.add_prefix(k+'_'))
            long = p.long
        a.append(book.decision(k,active,long,'tail'))
    return pd.concat(a,ignore_index=True),x.reset_index()


if __name__=='__main__':
    hybrid_trial.run(sys.modules[__name__])
