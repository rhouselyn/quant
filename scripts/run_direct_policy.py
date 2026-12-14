"""Train a sparse long-share function directly on a cost and drawdown objective."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import drawdown_policy as lp
import hybrid_portfolio as book
import hybrid_trial
from hybrid_persistent import O, OUT, ROOT, P6, read, save, sha

PROTOCOL = ROOT/'docs/research_20261213_direct_policy_protocol.md'
TRAIN = O/'rolling_short_v1/a001'
STOCK = P6/'P6_MUON_SQRELU/seed42/oof_source.parquet'
CONTEXT = O/'market_bar_v1/a001/context.parquet'
SNAPS = O/'dataset_v2/standard_v1/snapshots'
WEEKLY = dict(train=O/'dataset_v2/snapshots/BQ_F0_r2/weekly.parquet',
              validation=SNAPS/'validation/weekly.parquet',test=SNAPS/'history/weekly.parquet')
BARS = ['bar_'+n for n in ['ret1','ret5','ret20','ret60','vol5','vol60','close_pos','amount_z20']]
COLUMNS = ['ret1','ret20','range5','amount_z20']
LAM = (.0005,.001,.002,.004)
CANDIDATES = ('CDAR','SIGN')
ARMS = (*CANDIDATES,'EQUAL','NO_DD','NO_TRADE','STATIC','HALF')
PACKAGES = ('scipy',)
NEEDS = ['rolling_short_a001_report','market_bar_a001_build','side_experts_a001_history']
DEPS = [Path(lp.__file__)]
BORROW = .12*7/365


def inputs():
    accepted = ROOT/'docs/evidence/20261213_rolling_short/summary.json'
    assert sha(accepted)==sha(TRAIN/'summary.json')
    status = read(accepted)
    assert status['usable'] and len(status['folds'])==35 and status['overall']['fit']>=300
    paths = book.locked(TRAIN/'summary.json',TRAIN/'orders.parquet',TRAIN/'availability.parquet',TRAIN/'lock.json')
    paths += book.locked(TRAIN/'manifest.json',STOCK)
    paths += book.locked(O/'side_experts_v1/a001/manifest.json',*WEEKLY.values(),CONTEXT)
    return paths+[accepted]


def features(phase,r,days):
    assert set(r)=={'date','symbol','side'} and not r.duplicated(book.KEY+['side']).any()
    f = pd.read_parquet(WEEKLY[phase],columns=book.KEY+['observed']+COLUMNS,
                        filters=[('date','in',days.tolist())])
    f = f[f.observed&f.date.isin(days)].sort_values(book.KEY).set_index(book.KEY)
    assert f.index.is_unique
    raw = f[COLUMNS].replace([np.inf,-np.inf],np.nan)
    market = pd.read_parquet(CONTEXT,columns=BARS).sort_index()
    market['bar_date'] = market.index
    state = market.reindex(days,method='ffill',tolerance=pd.Timedelta(days=14))
    assert (state.pop('bar_date')<=days).all()
    state['vol_gap'] = state.pop('bar_vol5')-state.pop('bar_vol60')
    clean = raw.ret1.dropna()
    state['breadth'] = clean.gt(0).groupby(level=0).mean()
    by = clean.groupby(level=0)
    state['dispersion'] = by.quantile(.75)-by.quantile(.25)
    percent = (2*raw.groupby(level=0).rank(pct=True)-1.).fillna(0.)
    basket = r[r.date.isin(days)].merge(percent,on=book.KEY,validate='many_to_one',how='left').fillna(0.)
    for side,prefix,count in [(1,'L',20),(-1,'S',10)]:
        g = basket[basket.side.eq(side)].groupby('date')
        assert g.size().reindex(days).eq(count).all()
        state = state.join(g[COLUMNS].mean().add_prefix(prefix+'_'))
    assert len(state.columns)==17 and np.isfinite(state.to_numpy()).all() and state.index.equals(days)
    return state


def proxy():
    p = pd.read_parquet(TRAIN/'orders.parquet')
    st = pd.read_parquet(TRAIN/'availability.parquet').set_index('date')
    l = p.loc[p.is_long,book.KEY].assign(side=1)
    s = p.loc[p.chosen,book.KEY].assign(side=-1)
    r = pd.concat([l,s],ignore_index=True).sort_values(book.KEY+['side'])
    z = pd.read_parquet(STOCK,columns=book.KEY+['encoder_score','label_available_at','long_r','short_r'])
    z = z[np.isfinite(z.encoder_score)&z.date.isin(st.index)]
    assert st.index.is_monotonic_increasing and st.index.is_unique
    pd.testing.assert_series_equal(z.groupby('date').label_available_at.max(),st.maturity,check_names=False)
    return r,st,z


def segment(r,st,z,start,end):
    cutoff = pd.Timestamp(f'{end}-01-01',tz='Asia/Shanghai')
    pool = st.index[(st.index.year>=start)&(st.index.year<end)]
    mature = st.loc[pool,'maturity'].lt(cutoff)
    days = pool[pool<=pool[mature.to_numpy()].max()]
    assert len(days)>30 and mature.reindex(days).all()
    labels = z[z.date.isin(days)&(z.label_available_at<cutoff)]
    assert labels.label_available_at.max()<cutoff
    visible = r[r.date.isin(days)]
    data = visible.merge(labels,on=book.KEY,how='left',validate='many_to_one')
    g = pd.DataFrame(index=days)
    ok = labels.groupby('date').long_r.count().reindex(days,fill_value=0).ge(100)
    for side,c,name,nmin,size in [(1,'long_r','long',16,20),(-1,'short_r','short',8,10)]:
        part = data[data.side.eq(side)]
        w = part.groupby('date')[c]
        assert w.size().eq(size).all() and len(w)==len(days)
        ok &= w.count().reindex(days).ge(nmin)
        g[name] = side*w.mean()
        last = set()
        overlap = []
        for _,block in part.groupby('date',sort=True):
            names = set(block.symbol)
            overlap.append(len(names&last)/size)
            last = names
        g[name[0]] = overlap
    g.loc[~ok,['long','short']] = 0.
    g['short'] -= BORROW
    assert ok.equals(st.loc[days,'fit'])
    return g[['long','short','l','s']],dict(start=str(days[0].date()),end=str(days[-1].date()),
             days=len(days),valid=int(ok.sum()),latest=labels.label_available_at.max().isoformat())


def train_data():
    r,st,z = proxy()
    return (r,st,z),features('train',r,st.index)


def fit():
    inputs_train,x = train_data()
    cv = {lam:[] for lam in LAM}
    for year in range(2014,2018):
        g,clock = segment(*inputs_train,2011,year)
        y,validation = segment(*inputs_train,year,year+1)
        assert g.index.max()<y.index.min() and pd.Timestamp(clock['latest'])<y.index[0].tz_localize('Asia/Shanghai')
        constant = lp.evaluate(np.full(len(y),.5),y)
        for lam in LAM:
            spec = lp.solve(x.loc[g.index],g,lam)
            share,_ = lp.predict(x.loc[y.index],spec)
            value = lp.evaluate(share.to_numpy(),y)
            cv[lam].append(dict(year=year,annual_delta=value['annual_minus_cdar']-constant['annual_minus_cdar'],
                                fitted=spec['active_terms'],train=clock,evaluation=validation,result=value,half=constant))
        print('evaluated year',year,flush=True)
    scores = {k:float(np.median([r['annual_delta'] for r in v])) for k,v in cv.items()}
    lam = max(LAM,key=lambda k:(scores[k],k))
    g,clock = segment(*inputs_train,2011,2018)
    assert clock['valid']==read(TRAIN/'summary.json')['overall']['fit']
    x = x.loc[g.index]
    models = {k:lp.solve(x,g,lam,**opts) for k,opts in
              [('CDAR',{}),('NO_DD',dict(risk=0.)),('NO_TRADE',dict(fee=0.))]}
    save(OUT/'fit.json',dict(selected=lam,scores=scores,models=models,cv=cv,clock=clock))
    print('selected penalty',lam,'active',models['CDAR']['active_terms'],flush=True)


def make(phase,arms):
    data = read(OUT/'fit.json')
    r,active = book.roster(phase)
    days = active.index[active]
    x = features(phase,r[book.KEY+['side']],days)
    s,parts = lp.predict(x,data['models']['CDAR'])
    extra = pd.DataFrame(dict(share=s),index=days).join(parts)
    rules = dict(CDAR=s,EQUAL=s,SIGN=s.gt(.5).astype(float),
                 STATIC=pd.Series(data['models']['CDAR']['fit']['long'],index=days),
                 HALF=pd.Series(.5,index=days))
    for k in ('NO_DD','NO_TRADE'):
        if k in arms:
            rules[k],_ = lp.predict(x,data['models'][k])
            extra[k] = rules[k]
    a = [book.decision(k,active,rules[k].reindex(active.index,fill_value=0.),'equal' if k=='EQUAL' else 'tail')
         for k in arms]
    return pd.concat(a,ignore_index=True),extra.reindex(active.index).rename_axis('date').reset_index()


def preflight():
    inputs()
    x = pd.DataFrame(dict(position=np.tile([-1.,1.],20)))
    sample = pd.DataFrame(dict(long=x.position*.01,short=-x.position*.01,l=1.,s=1.))
    rule = lp.solve(x,sample,.0001)
    w,parts = lp.predict(x,rule)
    np.testing.assert_allclose(w,(x.position+1)/2,atol=1e-10,rtol=0)
    assert abs(rule['fit']['turn']-(1.+39*2)/40)<1e-9
    assert abs(lp.expected_shortfall(np.arange(15))-(14+13*.5)/1.5)<1e-12
    inputs_train,features_all = train_data()
    r,st,z = inputs_train
    baseline,meta = segment(r,st,z,2011,2014)
    z.loc[~z.label_available_at.lt(pd.Timestamp('2014-01-01',tz='Asia/Shanghai')),['long_r','short_r']] = .25
    after,stamp = segment(r,st,z,2011,2014)
    assert meta==stamp
    pd.testing.assert_frame_equal(baseline,after,check_exact=True)
    cut = baseline.index.max()
    first = features('train',r[r.date<=cut],baseline.index)
    pd.testing.assert_frame_equal(first,features_all.loc[baseline.index],atol=1e-12,rtol=0)
    save(OUT/'ready.json',dict(prefix=meta,shape=list(features_all.shape),synthetic=True))


if __name__=='__main__':
    hybrid_trial.run(sys.modules[__name__])

