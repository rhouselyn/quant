"""As-of annual linear short heads. Only training samples, no BCE or full-sample rankings."""
import ast
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import hybrid_portfolio as book
import rolling_short_reference as original
from hybrid_persistent import O, OUT, ROOT, P6, SEEDS, read, save, sha, cached, publish

OLD = O/'hybrid_oof_v1/a001'
PROXY = book.PRIOR/'proxy_orders.parquet'
YEARS = tuple(range(2011,2018))
PROTOCOL = ROOT/'docs/research_20261213_rolling_short_protocol.md'
LOCK = P6/'rule_lock.json'
KEY = ['date','symbol']
META = ['decision_at','fold_cutoff','amount','short_ok','short_eligibility_source','score_long','score_short']
ORIGINAL = ('replay_tail_rerank.py','replay_rank_ensemble.py')
CLOCK = pd.Timestamp('2018-01-01',tz='Asia/Shanghai')


def source(seed):
    return P6/f'P6_MUON_SQRELU/seed{seed}/oof_source.parquet'


def check_code():
    def parts(path):
        result = {}
        root = ast.parse(path.read_text(encoding='utf-8-sig'))
        for item in root.body:
            if isinstance(item,ast.FunctionDef):
                result[item.name] = ast.dump(item)
            if isinstance(item,ast.Assign) and isinstance(item.targets[0],ast.Name) and item.targets[0].id=='SIDES':
                result['SIDES'] = ast.dump(item)
        return result
    combined = {}
    hashes = read(P6/'input_manifest.json')['files']
    for name in ORIGINAL:
        p = Path(__file__).resolve().with_name(name)
        assert sha(p)==hashes[str(ROOT/'scripts'/name)]
        combined.update(parts(p))
    helper = parts(Path(original.__file__))
    assert len(helper)==9 and all(v==combined[k] for k,v in helper.items())


def inputs():
    check_code()
    files = [P6/'input_manifest.json',LOCK]
    files += book.locked(OLD/'manifest.json',*(source(s) for s in SEEDS))
    files += book.locked(book.PRIOR/'summary.json',PROXY)
    for seed in SEEDS:
        signal = source(seed)
        meta = signal.parent/'input_manifest.json'
        assert read(meta)['oof']==sha(signal) and read(meta)['global_manifest']==sha(P6/'input_manifest.json')
        files.append(meta)
    rule = read(LOCK)
    assert (rule['epochs'],rule['dimension'],rule['rho'])==(12,33,.25)
    assert len(rule['features'])==30 and rule['seeds']==list(SEEDS)
    return files


def load(seed):
    features = read(LOCK)['features']
    f = pd.read_parquet(source(seed),columns=KEY+META+features+['label_available_at','long_r','short_r','encoder_score'])
    assert len(f)==410*580 and f.date.nunique()==410 and not f.duplicated(KEY).any()
    assert (f.fold_cutoff<=f.decision_at).all() and (f.decision_at<CLOCK).all()
    assert f.short_ok.all() and f.short_eligibility_source.eq('training_only_liquidity_proxy_no_borrow_evidence').all()
    valid = f.label_available_at.notna()
    assert (f.loc[valid,'label_available_at']>f.loc[valid,'decision_at']).all()
    assert (~f.short_r.notna()|valid).all()
    score = f.encoder_score.astype(float)
    z = score.groupby(f.date).transform(lambda s:(s-s.mean())/(s.std(ddof=0)+1e-12))
    for col in ['score_long','score_short']:
        np.testing.assert_allclose(f[col],z,atol=1e-11,rtol=0,equal_nan=True)
    return f.sort_values(KEY).reset_index(drop=True),features


def cutoff(year):
    return pd.Timestamp(f'{year}-01-01',tz='Asia/Shanghai')


def training(f,features,year):
    before = cutoff(year)
    use = (f.decision_at<before)&(f.date<before.tz_localize(None))
    train = f.loc[use,KEY+META+features+['label_available_at','short_r']].copy()
    ok = train.label_available_at.lt(before)&np.isfinite(train.short_r)
    latest = train.loc[ok,'label_available_at'].max()
    assert latest<before and (train.loc[ok,'decision_at']<train.loc[ok,'label_available_at']).all()
    train.loc[~ok,'short_r'] = np.nan
    train.loc[~ok,'label_available_at'] = pd.NaT
    rows = original.training_rows(train,features,'short')
    assert all(r['date']<before.tz_localize(None) for r in rows)
    return rows,latest.isoformat()


def train(f,features,seed,year):
    rows,latest = training(f,features,year)
    first,last = rows[0]['date'],rows[-1]['date']
    center,scale,data = original.scale_rows(rows)
    assert len(center)==33 and np.isfinite(center).all() and (scale>0).all()
    torch.manual_seed(seed)
    model = original.model_for('linear',33)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history = []
    for i in range(12):
        v = []
        for j in torch.randperm(len(data)).tolist():
            loss = original.loss_for(model,data[j])
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            v.append(float(loss.detach()))
        history.append(float(np.mean(v)))
    return dict(year=year,seed=seed,first=str(first.date()),last=str(last.date()),latest=latest,
                cutoff=cutoff(year).isoformat(),weeks=len(data),steps=len(data)*12,loss=history,
                center=center.tolist(),scale=scale.tolist(),state={k:v.tolist() for k,v in model.state_dict().items()})


def head(rule):
    model = original.model_for('linear',33)
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in rule['state'].items()})
    return model.eval(),np.array(rule['center']),np.array(rule['scale'])


def one_week(frame,features,fitted):
    # By construction this function cannot receive target columns.
    assert set(frame.columns)==set(KEY+META+features)
    values = frame[np.isfinite(frame.score_long)&np.isfinite(frame.score_short)]
    liq = values[np.isfinite(values.amount)&values.amount.gt(0)]
    choices = liq[liq.amount.rank(pct=True).gt(.6)&liq.short_ok].sort_values(['score_short','symbol'])
    pool = original.candidates(frame,'short')
    assert len(pool)>=10 and list(pool.symbol)==list(choices.symbol.iloc[:50])
    chosen = original.order(pool,'short',features,fitted)
    first = chosen.symbol.tolist()+choices.symbol.iloc[50:].tolist()
    pos = pd.Series(np.arange(len(first),dtype=np.int64),index=first)
    return pd.DataFrame(dict(date=frame.date.iloc[0],symbol=choices.symbol.to_numpy(),
                        direct=np.arange(len(choices),dtype=np.int64),refined=pos.reindex(choices.symbol).to_numpy()))


def infer(f,features,rule):
    year = rule['year']
    start,end = cutoff(year),cutoff(year+1)
    g = f.loc[f.decision_at.ge(start)&f.decision_at.lt(end),KEY+META+features]
    assert g.date.dt.year.eq(year).all() and g.decision_at.min()>=start>pd.Timestamp(rule['latest'])
    model = head(rule)
    ranks = [one_week(p,features,model) for _,p in g.groupby('date',sort=True)]
    out = pd.concat(ranks,ignore_index=True).sort_values(KEY).reset_index(drop=True)
    assert not out.duplicated(KEY).any()
    return out


def preflight():
    inputs()
    f,features = load(42)
    z = f.copy()
    after = ~f.label_available_at.lt(cutoff(2011))
    z.loc[after,'short_r'] = np.random.default_rng(42).normal(size=int(after.sum()))
    trained = train(f,features,42,2011)
    repeat = train(z,features,42,2011)
    assert trained==repeat
    a = infer(f,features,trained)
    b = infer(z.sample(frac=1,random_state=42),features,repeat)
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    day = f[f.date==a.date.min()][KEY+META+features]
    no_head = one_week(day,features,None)
    np.testing.assert_array_equal(no_head.direct,no_head.refined)
    assert len(no_head)>=50
    save(OUT/'ready.json',dict(clock=trained['latest'],sample_week_count=trained['weeks'],
          exact_future_invariance=True,exact_shuffle=True,exact_zero=True))
    save(OUT/'repro.json',trained)
    print('fold check',trained['weeks'],trained['latest'],flush=True)


def seed_fit(seed):
    f,features = load(seed)
    ranks = []
    seen = {}
    for y in YEARS:
        key = f's{seed}_{y}'
        model = OUT/(key+'.json')
        stamp = model.with_suffix('.modelhash')
        if stamp.exists():
            assert read(stamp)==sha(model)
            rule = read(model)
        else:
            rule = train(f,features,seed,y)
            save(model,rule)
            save(stamp,sha(model))
        if y==2011 and seed==42:
            assert read(OUT/'repro.json')==rule
        p = OUT/(key+'.parquet')
        ranks.append(cached(p,lambda:infer(f,features,rule)))
        assert rule['year']==y and rule['seed']==seed and rule['steps']==12*rule['weeks']
        seen[y] = dict(model=sha(model),ranks=sha(p))
        print('committed',seed,y,'fitted',rule['weeks'],'through',rule['latest'],flush=True)
    p = OUT/f'ranks_{seed}.parquet'
    save(p,pd.concat(ranks,ignore_index=True))
    save(OUT/f'seed_{seed}.json',dict(files={p.name:sha(p)},years=seen))


def feature_ranks():
    arms = {}
    for s in SEEDS:
        p = OUT/f'ranks_{s}.parquet'
        book.locked(OUT/f'seed_{s}.json',p)
        a = pd.read_parquet(p).set_index(KEY).sort_index()
        assert a.index.is_unique and a.notna().all().all()
        for _,row in a.groupby(level=0):
            np.testing.assert_array_equal(np.sort(row.values,axis=0),np.tile(np.arange(len(row))[:,None],(1,2)))
        arms[s] = a
    assert all(v.index.equals(arms[42].index) for v in arms.values())
    return pd.concat(arms,axis=1)


def rollout():
    ranks = feature_ranks()
    idx = ranks.index
    merged = pd.DataFrame(index=idx)
    for name in ['direct','refined']:
        fields = ranks.xs(name,axis=1,level=1)
        total = fields.sum(1)
        assert pd.api.types.is_integer_dtype(total)
        order = total.groupby(level=0).rank(method='first').astype(int)
        merged[name+'_sum'] = total
        merged[name] = order
        for day,g in fields.groupby(level=0):
            frames = [g[s].reset_index().sort_values(s)[['symbol']] for s in SEEDS]
            ref = original.rank_mean(frames)
            ref2 = original.rank_mean(frames[::-1],list(SEEDS)[::-1])
            pd.testing.assert_frame_equal(ref,ref2,check_exact=True)
            assert list(order.loc[day].sort_values().index)==ref.symbol.tolist()
    p = pd.read_parquet(PROXY)
    p = p[p.date.dt.year.isin(YEARS)].set_index(KEY)
    base = p[['is_long','is_short']].join(merged,how='outer')
    for k in ['is_long','is_short']:
        base[k] = base[k].eq(True)
    base['chosen'] = base.refined.le(10)
    base['direct_chosen'] = base.direct.le(10)
    counts = base[['is_long','is_short','chosen','direct_chosen']].groupby(level=0).sum()
    assert counts.is_long.eq(20).all() and counts.drop(columns='is_long').eq(10).all().all()
    assert counts.index.min().year==2011 and counts.index.max().year==2017
    paths = []
    for key,g in [('pool',merged.reset_index()),('orders',base[base[['is_long','is_short','chosen','direct_chosen']].any(axis=1)].reset_index())]:
        path = OUT/(key+'.parquet')
        save(path,g)
        paths.append(path)
    save(OUT/'lock.json',dict(files={p.name:sha(p) for p in paths},days=len(counts),seeds=list(SEEDS),
                  parents={str(s):sha(OUT/f'seed_{s}.json') for s in SEEDS}))


def report():
    lock = read(OUT/'lock.json')
    assert all(sha(OUT/k)==v for k,v in lock['files'].items())
    assert all(sha(OUT/f'seed_{s}.json')==v for s,v in lock['parents'].items())
    orders = pd.read_parquet(OUT/'orders.parquet')
    pool = pd.read_parquet(OUT/'pool.parquet')
    f,_ = load(42)
    f = f[np.isfinite(f.encoder_score)&f.date.isin(orders.date.unique())]
    flags = ['is_long','is_short','chosen','direct_chosen']
    z = f[KEY+['label_available_at','long_r','short_r']].merge(orders[KEY+flags],how='left',on=KEY,validate='one_to_one')
    assert len(orders)==z.chosen.notna().sum()
    stat = []
    prev = None
    sizes = pool.groupby('date').size()
    for date,g in z.groupby('date',sort=True):
        mask = g.label_available_at.lt(CLOCK)
        avail = g.label_available_at.max()
        known = mask & np.isfinite(g.long_r)
        m = int(known.sum())
        L = int((known&g.is_long.eq(True)).sum())
        S = int((mask&g.chosen.eq(True)&np.isfinite(g.short_r)).sum())
        def names(field):
            return set(g.loc[g[field].eq(True),'symbol'])
        picks = names('chosen')
        assert len(picks)==10 and len(names('is_long'))==20
        stat.append(dict(date=date,maturity=avail,market=m,L=L,S=S,pool=int(sizes.at[date]),
                         fit=bool(avail<CLOCK and m>=100 and L>=16 and S>=8),
                         match=len(picks&names('is_short')),direct_match=len(picks&names('direct_chosen')),
                         both=len(picks&names('is_long')),turn=None if prev is None else len(picks^prev)/10))
        prev = picks
    report = pd.DataFrame(stat)
    assert len(report)==lock['days']
    save(OUT/'availability.parquet',report)
    folds = []
    for s in SEEDS:
        marks = read(OUT/f'seed_{s}.json')['years']
        for year in YEARS:
            path = OUT/f's{s}_{year}.json'
            assert marks[str(year)]['model']==sha(path) and marks[str(year)]['ranks']==sha(path.with_suffix('.parquet'))
            rule = read(path)
            assert pd.Timestamp(rule['latest'])<cutoff(year)
            folds.append({k:rule[k] for k in ('seed','year','weeks','steps','last','latest','cutoff')})
    assert len(folds)==35 and min(r['weeks'] for r in folds)>=40
    def stats(v):
        return dict(days=len(v),fit=int(v.fit.sum()),**{k:float(v[k].mean()) for k in ['pool','L','S','match','direct_match','both','turn']})
    files = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.json','.parquet')
             and p.name not in ('summary.json','jobs.json','manifest.json')}
    data = dict(folds=folds,overall=stats(report),years={int(k):stats(g) for k,g in report.groupby(report.date.dt.year)},
                files=files,usable=bool(report.fit.sum()>=300))
    save(OUT/'summary.json',data)
    print('completed',data['overall'],'usable',data['usable'],flush=True)


if __name__=='__main__':
    action = sys.argv[1]
    if action=='publish':
        products = {'preflight':['ready.json','repro.json']}
        products.update({f's{s}':[f'seed_{s}.json',f'ranks_{s}.parquet'] for s in SEEDS})
        products.update(rollout=['lock.json','orders.parquet','pool.parquet'],report=['availability.parquet','summary.json'])
        publish(Path(__file__),sys.argv[2],inputs,products,
                ['hybrid_oof_a001_restore','hybrid_independent_a001_report'],
                deps=[Path(original.__file__),Path(book.__file__),*[ROOT/'scripts'/p for p in ORIGINAL]],
                protocol=PROTOCOL)
    else:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if action in {f's{s}' for s in SEEDS}:
            seed_fit(int(action[1:]))
        else:
            dict(preflight=preflight,rollout=rollout,report=report)[action]()

