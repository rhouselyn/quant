"""Frozen pilot. Actual validation baskets, proxy training shorts, no historical test."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from hybrid_persistent import BASE, O, OUT, P6, SEEDS, cached, publish, read, save, sha

OOF = O/'hybrid_oof_v1/a001'
BENCH = O/'hybrid_benchmark_v1/a001'
FRAME = P6/'orders/validation/P6_MUON_SQRELU_linear/L20.parquet'
SIGNAL = O/'rank_risk_v1/a005/validation_calendar.csv'
PARENT = BENCH/'source/rank_risk_parent.py'
KEY = ['date','symbol']
FIELDS = ['ret1','ret5','ret20','vol20']
MKT = ['median1','median5','vol','breadth','dispersion']
TERMS = {'market':MKT, 'long':['l_'+k for k in FIELDS], 'short':['s_'+k for k in FIELDS]}
BORROW = 7*.0835/365*10000
CUTOFF = pd.Timestamp('2018-01-01',tz='Asia/Shanghai')
ARMS = ['full','no_market','no_baskets','no_switch','half','frequency','long_only','BCE']
COSTS = [(10,.0835),(30,.12)]


def p6(seed):
    return P6/f'P6_MUON_SQRELU/seed{seed}/oof_source.parquet'


def inputs():
    files = [OOF/'manifest.json', OOF/'jobs.json', OOF/'preflight.json', BENCH/'manifest.json', BENCH/'validation.json']
    for root, paths in [(OOF,[BASE, *map(p6,SEEDS)]),(BENCH,[FRAME, SIGNAL, PARENT])]:
        hashes = read(root/'manifest.json')['files']
        for p in paths:
            assert sha(p) == hashes[str(p)], p
            files.append(p)
    for f in ('validation_weeks.parquet','validation_orders.parquet'):
        assert sha(BENCH/f) == read(BENCH/'validation.json')['files'][f]
        files.append(BENCH/f)
    return files


def verify_recovery():
    # Deferred products pinned to the exact producer attempt and its signed queue receipt.
    root = O/'research_worker_v1/queue'
    job = read(OOF/'jobs.json')[-1]
    assert job['id']=='hybrid_oof_a001_restore' and Path(job['hash_manifest']) == OOF/'manifest.json'
    assert job == read(root/'inbox'/(job['id']+'.json'))
    state = read(root/'state'/(job['id']+'.json'))
    result = read(root/'commands'/(job['id']+'.0.result.json'))
    assert state['state']=='done' and state['exit_codes']==[0] and result['exit_code']==0
    assert state['job_digest']==result['job_digest']
    stats = read(OOF/'restore.json')
    assert len(stats)==10
    files = {'restore.json':sha(OOF/'restore.json')}
    assert {(s['seed'],s['year']) for s in stats} == {(s,y) for s in SEEDS for y in (2010,2014)}
    for s in stats:
        path = OOF/("b0_{seed}_{year}.parquet".format(**s))
        assert sha(path) == s['sha256']
        assert str(path) in job['outputs'] and read(path.with_suffix('.sha256')) == s['sha256']
        files[path.name] = s['sha256']
    lock = OUT/'upstream.json'
    if lock.exists():
        assert read(lock)==files
    else:
        save(lock,files)


def proxy():
    raw = pd.read_parquet(BASE, columns=KEY+FIELDS+['score','decision_at','label_available_at',
                                                      'long_r','short_r','amount','fold_cutoff'])
    f = raw[raw.score.notna()].set_index(KEY).sort_index()
    assert (f.decision_at >= f.fold_cutoff).all() and (f.decision_at < CUTOFF).all()
    assert (f.label_available_at.dropna() > f.loc[f.label_available_at.notna(),'decision_at']).all()
    f['b_rank'] = f['p_rank'] = 0.
    for seed in SEEDS:
        b = pd.concat([pd.read_parquet(OOF/f'b0_{seed}_{y}.parquet') for y in (2010,2014)])
        p = pd.read_parquet(p6(seed), columns=KEY+['encoder_score'])
        for col, score in [('b_rank', b.set_index(KEY).score),('p_rank',p.set_index(KEY).encoder_score.dropna())]:
            score = score.sort_index()
            assert score.index.equals(f.index) and np.isfinite(score).all()
            f[col] += score.groupby(level=0).rank(ascending=False,method='first')
    def rank(field, asc):
        return f[field].groupby(level=0).rank(ascending=asc,method='first')
    liquid = rank('amount',False) <= .4*f.groupby(level=0).score.transform('size')
    f['liquid'] = liquid
    f['is_long'] = rank('b_rank',True) <= 20
    f['is_short'] = f.p_rank.where(liquid).groupby(level=0).rank(ascending=False,method='first') <= 10
    return f.reset_index()


def validation():
    orders = pd.read_parquet(BENCH/'validation_orders.parquet')
    assert not orders.duplicated(KEY+['side']).any()
    raw = pd.read_parquet(FRAME)
    assert (raw.entry_at > raw.decision_at).all() and (raw.exit_at > raw.entry_at).all()
    f = raw[raw.encoder_score.notna()].copy()
    for sign,col in [(1,'is_long'),(-1,'is_short')]:
        assets = orders.loc[orders.side == sign,KEY]
        f[col] = pd.MultiIndex.from_frame(f[KEY]).isin(pd.MultiIndex.from_frame(assets))
        assert f[col].sum() == len(assets)
    shorts = f[f.is_short]
    assert shorts.short_ok.all() and shorts.eligibility_known.all()
    assert (shorts.short_snapshot <= shorts.decision_at.dt.tz_localize(None)).all()
    f['liquid'] = f.short_ok
    return raw, f


def features(f):
    # Whitelist only decision-time fields. Future prices and targets never enter X.
    result = []
    prev = [set(),set()]
    for d,g in f[KEY+FIELDS+['decision_at','is_long','is_short','liquid']].groupby('date'):
        x = g[FIELDS].astype(float).replace([np.inf,-np.inf],np.nan)
        m = x.mean()
        row = dict(date=d,decision=g.decision_at.iloc[0],universe=len(x),eligible=int(g.liquid.sum()),
                   median1=x.ret1.median(),median5=x.ret5.median(),vol=x.vol20.median(),
                   breadth=x.ret1.dropna().gt(0).mean(),dispersion=x.ret1.std(ddof=0))
        for i,(side,flag,n) in enumerate([('l','is_long',20),('s','is_short',10)]):
            names = set(g.loc[g[flag],'symbol'])
            assert len(names) == n or (i == 1 and not names)
            row[side+'_count'] = len(names)
            row[side+'_turn'] = len(prev[i]^names)/n
            prev[i] = names
            row.update((side+'_'+k,v) for k,v in (x[g[flag]].mean()-m).items())
        result.append(row)
    return pd.DataFrame(result).set_index('date')


def training(f):
    w = features(f)
    maturity = f.groupby('date').label_available_at.max()
    w['maturity'] = maturity
    mature = f.label_available_at.lt(CUTOFF)
    for name,field,mask in [('M','long_r',mature),('L','long_r',mature & f.is_long),
                            ('U','short_r',mature & f.is_short)]:
        r = f.loc[mask & np.isfinite(f[field])].groupby('date')[field]
        w[name] = r.mean()*10000
        w[name+'_valid'] = r.count().reindex(w.index,fill_value=0)
    w['fit'] = (maturity < CUTOFF) & (w.M_valid>=100) & (w.L_valid>=16) & (w.U_valid>=8)
    assert len(w) == 410 and w.fit.sum() >= 300 and w.s_count.eq(10).all()
    return w


def standardize(x, params):
    return np.nan_to_num((x-params['center'])/params['scale'], nan=0.)


def fit(w):
    g = w[w.fit]
    assert (g.maturity < CUTOFF).all()
    y = dict(market=2*g.M,long=g.L-g.M,short=g.U-g.M)
    np.testing.assert_allclose(sum(y.values()),g.L+g.U,atol=1e-10)
    model = dict(n=len(g),frequency=float((g.L+g.U+BORROW>0).mean()))
    for term,cols in TERMS.items():
        x = g[cols].to_numpy(float)
        a = dict(center=np.nanmean(x,0).tolist(),scale=np.nanstd(x,0).tolist(),
                 intercept=float(y[term].mean()),fields=cols)
        assert min(a['scale'])>0
        z = standardize(x,a)
        a['coef'] = np.linalg.solve(z.T@z + .1*len(z)*np.eye(len(cols)),
                                    z.T@(y[term].to_numpy()-a['intercept'])).tolist()
        model[term] = a
    return model


def predictions(w, model):
    v = w.copy()
    for k,fields in TERMS.items():
        a = model[k]
        contrib = standardize(w[fields].to_numpy(float),a)*a['coef']
        for j,field in enumerate(fields):
            v['bp_'+field] = contrib[:,j]
        v[k] = a['intercept']+contrib.sum(1)
    v['both'] = (w.l_count == 20) & (w.s_count == 10)
    v['borrow_bp'] = BORROW
    v['gross_bp'] = v.market + v.long + v.short
    assert np.isfinite(v.gross_bp).all()
    return v

def decisions(v, f, model, arm, old=None):
    groups = {d:g for d,g in f.loc[f.is_long|f.is_short,KEY+['is_long','is_short']].groupby('date')}
    prev, plans, rows = {}, {}, []
    for d,r in v.iterrows():
        g = groups[d]
        longs = {(1,s):.05 for s in g.loc[g.is_long,'symbol']}
        shorts = {(-1,s):.1 for s in g.loc[g.is_short,'symbol']}
        def distance(new):
            return sum(abs(new.get(k,0.)-prev.get(k,0.)) for k in sorted(new.keys()|prev.keys()))
        switch = 10*(distance(longs)-distance(shorts))
        estimate = (0 if arm=='no_market' else r.market) + (0 if arm=='no_baskets' else r.long+r.short)
        penalty = 0. if arm=='no_switch' else switch
        edge = estimate + BORROW - penalty
        if arm == 'BCE':
            assert pd.notna(old.loc[d]) == r.both
            share = float(old.loc[d] > 0)
        elif arm in ('half','frequency','long_only'):
            share = {'half':.5,'frequency':model['frequency'],'long_only':1.}[arm]
        else:
            share = float(edge>0)
        assert 0 <= share <= 1
        weights = {k:w*share for k,w in longs.items()} | {k:w*(1-share) for k,w in shorts.items()}
        prev = plans[d] = {k:w for k,w in weights.items() if w and r.both}
        active = r.both and arm in ARMS[:4]
        rows.append(dict(date=d,target_long=share if r.both else 0.,target_short=1-share if r.both else 0.,
                         switch_bp=penalty if active else np.nan,edge_bp=edge if active else np.nan))
    return plans, pd.DataFrame(rows)


def account(raw, plans, fee, borrow):
    import rank_risk_parent as parent
    schedule = raw[['date','entry_at','exit_at']].drop_duplicates().sort_values('date')
    assert list(schedule.date) == list(plans)
    w, _ = parent.replay(raw,schedule.date,(20,10,0.,0.),fee,borrow,
                        target_picker=lambda g,*_:plans[g.date.iloc[0]])
    return w.merge(schedule,on='date',validate='one_to_one')


def control_error(week, fee):
    ref = pd.read_parquet(BENCH/'validation_weeks.parquet')
    fields = ['net','gross_ret','turnover','trading_cost','borrow_cost','long_w','short_w']
    expected = ref[ref.fee.eq(fee)].set_index('date').loc[week.date,fields]
    err = float(np.abs(week[fields].to_numpy()-expected.to_numpy()).max())
    assert err <= 1e-12, err
    return err


def preflight():
    raw,f = validation()
    x = features(f)
    assert len(x)==153 and x.s_count.eq(10).sum()==140
    # Synthetic responses only. Smoke verifies the code path without validation fitting.
    rng = np.random.default_rng(42)
    synth = pd.DataFrame(rng.normal(size=(64,16)),columns=sum(TERMS.values(),[])+['L','M','U'])
    synth['fit'],synth['maturity'] = True,CUTOFF-pd.Timedelta(days=1)
    model = fit(synth)
    v = predictions(x,model)
    changed = f.assign(long_r=-9.,short_r=9.,long_entry=False,short_entry=False,label_available_at=pd.NaT)
    pd.testing.assert_frame_equal(v, predictions(features(changed),model),check_exact=True)
    old = pd.read_csv(SIGNAL,parse_dates=['date']).set_index('date').logit
    for arm in ARMS:
        subset = v.iloc[:17]
        a,da = decisions(subset,f,model,arm,old if arm=='BCE' else None)
        b,db = decisions(v,changed,model,arm,old if arm=='BCE' else None)
        assert a == {d:b[d] for d in a}
        pd.testing.assert_frame_equal(da, db.iloc[:len(da)],check_exact=True)
        for fee,borrow in COSTS:
            w = account(raw[raw.date.isin(a)],a,fee,borrow)
            assert np.isfinite(w.net).all()
            if arm=='BCE':
                control_error(w,fee)
        print('checked',arm,flush=True)
    save(OUT/'preflight.json',dict(arms=ARMS, both=int(v.both.sum()),cash=int((~v.both).sum())))


def estimate():
    verify_recovery()
    f = proxy()
    w = training(f)
    model = fit(w)
    save(OUT/'availability.parquet',w.reset_index())
    save(OUT/'proxy_orders.parquet',f.loc[f.is_long|f.is_short,KEY+['is_long','is_short','fold_cutoff']])
    save(OUT/'fit.json',model)
    print(model,flush=True)


def evaluate():
    raw,f = validation()
    model = read(OUT/'fit.json')
    v = predictions(features(f),model)
    assert v.both.sum() == 140 and len(v) == 153
    weeks = []
    for arm in ARMS:
        old = pd.read_csv(SIGNAL,parse_dates=['date']).set_index('date').logit if arm=='BCE' else None
        plans, detail = decisions(v,f,model,arm,old)
        for fee,borrow in COSTS:
            def compute():
                a = account(raw,plans,fee,borrow)
                return a.merge(detail,on='date',validate='one_to_one').assign(arm=arm,fee=fee)
            w = cached(OUT/f'{arm}_{fee}.parquet',compute)
            if arm=='BCE':
                print('max weekly error',fee,control_error(w,fee),flush=True)
            weeks.append(w)
        print('replayed',arm,flush=True)
    result = pd.concat(weeks,ignore_index=True)
    assert len(result)==len(ARMS)*2*153
    # Outcomes are calculated only after all policies have committed their plans.
    for side,n in [('long',20),('short',10)]:
        g = f[f['is_'+side] & f[side+'_entry']]
        v['real_'+side+'_bp'] = g.groupby('date')[side+'_r'].sum().reindex(v.index,fill_value=0)*10000/n
    v['gross_error_bp'] = (v.gross_bp - v.real_long_bp - v.real_short_bp).where(v.both)
    v['maturity'] = raw.groupby('date').label_available_at.max()
    v['old_available'] = old.notna()
    v['snapshot'] = f.loc[f.is_short].groupby('date').short_snapshot.max()
    save(OUT/'explanation.parquet',v.reset_index())
    save(OUT/'weekly.parquet',result)


def report():
    import rank_risk_parent as parent
    weeks = pd.read_parquet(OUT/'weekly.parquet')
    v = pd.read_parquet(OUT/'explanation.parquet')
    w = pd.read_parquet(OUT/'availability.parquet')
    summary, errors = [], {}
    rng = np.random.default_rng(42)
    idx = ((rng.integers(0,len(v),size=(5000,20,1))+np.arange(8))%len(v)).reshape(5000,-1)[:,:len(v)]
    for fee,_ in COSTS:
        base = weeks[(weeks.arm=='BCE') & (weeks.fee==fee)]
        errors[fee] = control_error(base,fee)
        for arm in ARMS:
            a = weeks[weeks.arm.eq(arm) & weeks.fee.eq(fee)]
            assert list(a.date) == list(base.date) == list(v.date)
            delta = (a.net.to_numpy()-base.net.to_numpy())*1e4
            ci = np.quantile(delta[idx].mean(1),[.025,.975])
            for year in [0,2018,2019,2020]:
                g = a[a.date.dt.year==year] if year else a
                row = dict(arm=arm, fee=fee,year=year,weeks=len(g),long_equivalent=float(g.target_long.sum()),
                           weekly_bps=float(g.net.mean()*10000),**parent.independently_calculated(g))
                if not year:
                    row.update(delta_bp=float(delta.mean()),ci=ci.tolist(),
                               trim_best10=float(np.sort(delta)[:-10].mean()))
                summary.append(row)
    active = v[v.both]
    pred = active.gross_bp
    truth = active.real_long_bp+active.real_short_bp
    coverage = []
    for mask in [w.date.dt.year<2014,w.date.dt.year>=2014]:
        z = w[mask]
        coverage.append(dict(start=str(z.date.min().date()),end=str(z.date.max().date()),
            weeks=len(z),fit=int(z.fit.sum()),mean=z[['universe','eligible','l_turn','s_turn',*sum(TERMS.values(),[])]].mean().to_dict()))
    files = {p.name:sha(p) for p in OUT.glob('*.parquet')}
    save(OUT/'summary.json',dict(results=summary,files=files,errors=errors,coverage=coverage,
        gross_correlation=float(pred.corr(truth)),gross_mae=float((pred-truth).abs().mean()),
        gross_hit=float(((pred>0)==(truth>0)).mean()),active=len(active)))
    print('report checked',len(summary),errors,flush=True)


if __name__ == '__main__':
    if sys.argv[1]=='publish':
        publish(Path(__file__), sys.argv[2], inputs,dict(preflight=['preflight.json'],
                estimate=['upstream.json','availability.parquet','proxy_orders.parquet','fit.json'],
                evaluate=['weekly.parquet','explanation.parquet'],report=['summary.json']),
                ['hybrid_benchmark_a001_validation','hybrid_oof_a001_preflight'],
                requirements={'estimate':['hybrid_oof_a001_restore']},deps=[PARENT])
    else:
        {'preflight':preflight,'estimate':estimate,'evaluate':evaluate,'report':report}[sys.argv[1]]()
