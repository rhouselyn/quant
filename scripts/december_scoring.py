"""Original weekly models on a strictly extended, separately verified data snapshot."""
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
import torch

import hybrid_portfolio as book
from hybrid_persistent import O, OUT, ROOT, read, save, sha, SEEDS

SOURCE = O/'q1_december_v1/a001'
SNAP = SOURCE/'snapshot'
OLD = O/'legacy_extension_v1/a001'
P = O/'p6_reference_extension_v1/a001'
P2 = O/'p6_reference_extension_v1/a002'
L = O/'b0_weight_extension_v1/a002'
S = O/'tail_t2_extension_v1/a001'
S2 = O/'tail_t2_extension_v1/a002'
M = O/'market_bar_v1/a001'
H = O/'horizon_history_v1/a001'
E = O/'side_experts_v1/a001'
EXE = O/'m6_history_v1/source/f4ee7fd25745fbe5'
CAL = ROOT/'data/ashare_v2/calendar/sina_trade_dates.parquet'
DAYS = pd.date_range('2026-10-09','2026-12-11',freq='W-FRI')
OVERLAP = DAYS[:7]
KEY = ['date','symbol']
FIELDS = KEY+['side','equal','tail']
BASE_ARMS = ['BASE','TAIL','T2','TAIL_T2']
PROTOCOL = ROOT/'docs/research_20261213_december_book_protocol.md'
BUNDLE = OLD/'source/q1_383992e210b828909f4a.zip'


def inputs():
    assert read(SOURCE/'complete.json')['snapshot']==sha(SNAP/'manifest.json')
    files = [SOURCE/f for f in ('complete.json','ready.json','merged.json','index.json')]
    files += book.locked(SNAP/'manifest.json',*(SNAP/k for k in read(SNAP/'manifest.json')['files']))
    files += list(map(Path,read(SNAP/'manifest.json')['sources']))
    if read(SOURCE/'index.json')['available']:
        assert sha(SOURCE/'399317.json')==read(SOURCE/'index.json')['sha256']
        files += [SOURCE/'399317.json']
    assert sha(BUNDLE)==read(SOURCE/'ready.json')['package']
    checked = {}
    for d in (OLD,P,P2,L,S,M):
        files.append(d/'manifest.json')
        for p,h in read(d/'manifest.json')['files'].items():
            assert checked.setdefault(p,h)==h
    for p,h in checked.items():
        assert sha(Path(p))==h,p
        files.append(Path(p))
    for d in ['margin_eligibility','margin_eligibility_sse_short']:
        assert all(str(p) in checked for p in (ROOT/'data'/d).glob('*Q*.json')
                   if pd.Period(p.stem,freq='Q').end_time.normalize()<pd.Timestamp('2026-12-12'))
    assert read(OLD/'complete.json')['panel']==read(OLD/'built.json')
    files += book.locked(OLD/'built.json',OLD/'panel/weekly.parquet',OLD/'panel/market_features.csv')
    files += [OLD/'complete.json',P2/'execution.json',P2/'execution.parquet',P/'execution.json']
    files += book.locked(P2/'complete.json',P2/'signals.csv',P2/'orders.parquet')
    files += book.locked(L/'complete.json',L/'events.parquet',L/'b0_ranks.parquet')
    files += book.locked(S2/'summary.json',S2/'weekly.parquet',S2/'shorts.parquet')
    files += book.locked(H/'summary.json',H/'weekly.parquet',H/'allocation.parquet',H/'signals.parquet')
    files += book.locked(E/'complete.json',E/'fit.json')
    files += book.locked(M/'complete.json',M/'context.parquet')
    extra = O/'sleeve_factorial_v1/a001'
    files += book.locked(extra/'summary.json',extra/'test_weekly.parquet',extra/'test_allocation.parquet')
    for d in (S2,H,extra):
        arch = ROOT/'docs/evidence'/('20261213_'+d.parent.name.removesuffix('_v1'))/'summary.json'
        assert sha(arch)==sha(d/'summary.json')
        files.append(arch)
    for seed in SEEDS:
        for root,key,name,ext in [(P,'score',f's{seed}','parquet'),(L,'scores',f'seed{seed}','parquet'),
                                  (S,'sha256',f's{seed}_7','parquet')]+(
                                  [(OLD,'sha256',f's{seed}','npz')] if seed<=44 else []):
            path = root/(name+'.'+ext)
            assert sha(path)==read(root/(name+'.json'))[key]
            files.extend([path,root/(name+'.json')])
    for base in [S/'source/quant_mvp',EXE/'src/quant_mvp',EXE/'scripts']:
        files += sorted(base.rglob('*.py'))
    files += [S/'source/p6_transfer_book.py',S/'source/run_tail_t2_extension.py',P/'source/run_p6_reference_extension.py',
              P/'source/rank_risk_parent.py',L/'source/run_b0_weight_extension.py',M/'source/market_bar_inputs.py']
    for k in ['run_scenario_budget.py','run_horizon_mandate.py']:
        ref = H/'source'/k
        assert sha(ref)==sha(Path(__file__).with_name(k))
        files.append(ref)
    return list(dict.fromkeys(files))


def validate():
    assert len(DAYS)==10 and DAYS[7]==pd.Timestamp('2026-11-27')
    q = read(SOURCE/'complete.json')
    assert q['weekly_prefix']==1404*580 and len(q['anchors'])==3
    assert q['anchors'][0]['valid']>0 and all(a['valid']==0 for a in q['anchors'][1:])
    assert read(SNAP/'manifest.json')['n_weeks']==1406
    assert sha(P2/'execution.parquet')==read(P2/'execution.json')['frame']
    assert sha(P2/'execution.parquet')==read(P/'execution.json')['frame']
    assert read(L/'ready.json')['seeds']==list(SEEDS)
    assert sha(BUNDLE)==read(OLD/'ready.json')['bundle']
    for direct in ['test_weekly.parquet','test_allocation.parquet']:
        assert (O/'sleeve_factorial_v1/a001'/direct).is_file()
    arms = BASE_ARMS+(['QUORUM'] if q['index']['available'] else [])
    raw = pd.read_parquet(P2/'execution.parquet',filters=[('date','in',OVERLAP.tolist())])
    prior = pd.read_parquet(S2/'weekly.parquet')
    assert len(raw)==580*7
    assert set(prior.arm)==set(BASE_ARMS)
    pre = pd.read_parquet(H/'weekly.parquet')
    assert 'QUORUM' in set(pre.arm)
    r,active = book.roster('test')
    assert set(active.index).intersection(DAYS)=={DAYS[0]}
    for tag in arms:
        for f,_ in book.COSTS:
            source = pre if tag=='QUORUM' else prior
            rows = source[source.arm.eq(tag)&source.fee.eq(f)]
            assert rows.date.is_unique and len(rows)==(295 if tag=='QUORUM' else 301)
    save(OUT/'ready.json',dict(arms=arms,overlap=len(OVERLAP),snapshot=q['snapshot']))
    print('registered',arms,flush=True)

def legacy():
    sys.path.insert(0,str(OLD/'source'))
    import december_legacy as leg
    leg.build()
    folders = (OLD/'panel',OUT/'old/panel')
    def weekly(path):
        return pd.read_parquet(path/'weekly.parquet').drop(columns=['target'],errors='ignore').set_index(KEY).sort_index()
    a,b = (weekly(p) for p in folders)
    assert len(a)==1403*580 and len(b)==1406*580
    pd.testing.assert_frame_equal(a,b.loc[a.index,a.columns],rtol=1e-12,atol=1e-12,check_exact=False)
    first,second = [pd.read_csv(p/'market_features.csv').set_index('date') for p in folders]
    pd.testing.assert_frame_equal(first,second.loc[first.index,first.columns],rtol=1e-12,atol=1e-12,check_exact=False)
    print('legacy panel',len(a),flush=True)
    errors = {}
    for seed in leg.SEEDS:
        stamp = leg.OUT/f's{seed}.json'
        path = leg.OUT/f's{seed}.npz'
        if not stamp.exists():
            leg.encode(seed)
        assert sha(path)==read(stamp)['sha256']
        with np.load(OLD/f's{seed}.npz') as ref,np.load(path) as now:
            np.testing.assert_array_equal(ref['dates'],now['dates'][:7])
            np.testing.assert_array_equal(ref['symbols'],now['symbols'])
            np.testing.assert_array_equal(ref['available'],now['available'][:7])
            for k in ['score','z']:
                np.testing.assert_allclose(ref[k],now[k][:7],atol=2e-5,rtol=1e-4,equal_nan=True)
                errors[f'{seed}_{k}'] = float(np.nanmax(abs(ref[k]-now[k][:7])))
        print('old encoder',seed,flush=True)
    leg.verify()
    save(OUT/'old.json',dict(bridge=errors,files={p.name:sha(p) for p in leg.OUT.glob('*.npz')}))


def known():
    sys.path[:0] = [str(EXE/'scripts'),str(EXE/'src')]
    os.chdir(ROOT)
    import build_dataset_replay_inputs as raw
    weekly = pd.read_parquet(SNAP/'weekly.parquet',columns=KEY+['amount'],filters=[('date','in',DAYS.tolist())])
    elig = raw.eligibility(weekly[KEY],raw.read_short_snapshots(pd.Timestamp('2026-12-12')))
    assert len(elig)==580*10 and (elig.short_snapshot<elig.date).all()
    old = pd.read_parquet(P2/'execution.parquet',columns=KEY+['amount','short_ok']).set_index(KEY).sort_index()
    brief = weekly.merge(elig[KEY+['short_ok']],on=KEY,validate='one_to_one')
    current = brief.set_index(KEY).sort_index().loc[old.index,old.columns]
    pd.testing.assert_frame_equal(old,current,rtol=0,atol=1e-12,check_dtype=False)
    # The historical modules call the pre-trade inputs execution.parquet. No forward columns appear here.
    for d in [OUT/'short',OUT/'linear']:
        d.mkdir(exist_ok=True)
        save(d/'execution.parquet',brief)
        save(d/'execution.json',dict(frame=sha(d/'execution.parquet')))
    save(OUT/'eligibility.parquet',elig)
    save(OUT/'known.json',dict(frame=sha(OUT/'linear/execution.parquet'),eligibility=sha(OUT/'eligibility.parquet'),
                                bridge=len(old),eligible=elig.groupby('date').short_ok.sum().tolist()))
    print('pre-trade columns',list(brief),flush=True)


def signals():
    sys.path.insert(0,str(P/'source'))
    os.chdir(ROOT)
    import run_p6_reference_extension as old
    old.LEGACY,old.DAYS = OUT/'old',DAYS
    assert all(sha(old.LEGACY/f)==h for f,h in read(OUT/'old.json')['files'].items())
    signal = old.directions()
    ref = pd.read_csv(P2/'signals.csv',parse_dates=['date']).set_index('date')
    assert signal.index.equals(DAYS) and ref.index.equals(OVERLAP)
    np.testing.assert_allclose(signal.loc[OVERLAP,ref.columns],ref,rtol=1e-4,atol=2e-5)
    np.testing.assert_array_equal(signal.loc[OVERLAP].fixed_5.gt(0),ref.fixed_5.gt(0))
    e = float((signal.loc[OVERLAP,ref.columns]-ref).abs().max().max())
    save(OUT/'directions.parquet',signal.rename_axis('date').reset_index())
    save(OUT/'directions.json',dict(sha256=sha(OUT/'directions.parquet'),error=e))
    print('signals bridge',e,flush=True)


def scores(old,new,cols):
    a,b = [pd.read_parquet(p) for p in (old,new)]
    key = KEY+(['epoch'] if 'epoch' in a else [])
    for df in [a,b]:
        df['date'] = pd.to_datetime(df.date)
    a = a.set_index(key).sort_index()
    b = b[b.date.isin(OVERLAP)].set_index(key).sort_index()
    assert a.index.equals(b.index) and a.index.is_unique
    if 'available' in a:
        np.testing.assert_array_equal(a.available,b.available)
    np.testing.assert_allclose(a[cols],b[cols],rtol=1e-4,atol=2e-5,equal_nan=True)
    return float((a[cols]-b[cols]).abs().max().max())


def linear():
    sys.path.insert(0,str(P/'source'))
    import run_p6_reference_extension as p
    p.OUT,p.DAYS,p.SNAP = OUT/'linear',DAYS,SNAP
    assert sha(p.OUT/'execution.parquet')==read(OUT/'known.json')['frame']
    errors = {}
    for s in SEEDS:
        path = p.OUT/f's{s}.parquet'
        if not path.with_suffix('.json').exists():
            p.score(s)
        assert sha(path)==read(path.with_suffix('.json'))['score']
        errors[str(s)] = scores(P/path.name,path,['score','scale_log','mu_log'])
        print('P6 bridge',s,errors[str(s)],flush=True)
    rank = p.combine_orders()
    sub = lambda f:f.loc[f.side.eq('short')&f.date.isin(OVERLAP),['date','position','symbol']].sort_values(['date','position']).reset_index(drop=True)
    reference = pd.read_parquet(P2/'orders.parquet')
    pd.testing.assert_frame_equal(sub(rank),sub(reference),check_dtype=False)
    f = rank[rank.side.eq('short')]
    assert len(f)==len(DAYS)*10
    save(OUT/'p6.parquet',f)
    save(OUT/'p6.json',dict(errors=errors,sha256=sha(OUT/'p6.parquet')))
    print('P6 orders',len(f),flush=True)


def t2():
    sys.path.insert(0,str(S/'source'))
    import run_tail_t2_extension as short
    short.OUT,short.SNAP,short.DAYS,short.P6 = OUT/'short',SNAP,DAYS,OUT/'short'
    assert sha(short.OUT/'execution.parquet')==read(OUT/'known.json')['frame']
    short.scoring(4)
    short.scoring(10)
    errors = {}
    for s in SEEDS:
        errors[str(s)] = scores(S/f's{s}_7.parquet',short.OUT/f's{s}_10.parquet',['score','scale_log','mu_log'])
    x = short.order_book(DAYS)
    ref = pd.read_parquet(S2/'shorts.parquet')
    cols = ['date','position','symbol','total']
    pd.testing.assert_frame_equal(ref[cols],x[x.date.isin(OVERLAP)][cols],check_dtype=False)
    assert len(x)==len(DAYS)*10
    save(OUT/'t2.parquet',x)
    save(OUT/'t2.json',dict(errors=errors,sha256=sha(OUT/'t2.parquet')))
    print('T2 positions verified',len(ref),flush=True)

def long_side():
    sys.path.insert(0,str(L/'source'))
    os.chdir(ROOT)
    import run_b0_weight_extension as b
    b.OUT,b.DATA,b.EXTRA = OUT/'long',SOURCE,DAYS
    b.OUT.mkdir(exist_ok=True)
    errors,parts = {},[]
    for s in SEEDS:
        f = b.OUT/f'seed{s}.parquet'
        if not f.with_suffix('.json').exists():
            b.score(s)
        assert sha(f)==read(f.with_suffix('.json'))['scores']
        errors[str(s)] = scores(L/f.name,f,['score'])
        x = pd.read_parquet(f).dropna(subset=['score'])
        x = x.sort_values(['date','score','symbol'],ascending=[True,False,True])
        parts.append(x.assign(rank=x.groupby('date').cumcount()).set_index(KEY)['rank'])
        print('B0 bridge',s,errors[str(s)],flush=True)
    ranks = pd.concat(parts,axis=1)
    assert ranks.notna().all().all()
    sums = ranks.sum(axis=1).rename('sum_rank').reset_index().sort_values(['date','sum_rank','symbol'])
    sub = lambda z: z[z.date.isin(OVERLAP)].sort_values(['date','sum_rank','symbol']).groupby('date').head(20).reset_index(drop=True)
    pd.testing.assert_frame_equal(sub(sums),sub(pd.read_parquet(L/'b0_ranks.parquet')),check_dtype=False)
    old = b.transfer.roster('test')['L']
    for d,w in b.transfer.targets(sums.groupby('date').head(20),.05).items():
        if d in old:
            pd.testing.assert_series_equal(old[d],w)
        old[d] = w
    dates = pd.DatetimeIndex(sorted(old))
    assert len(dates)==304 and dates[-1]==DAYS[-1]
    b.transfer.daily.OUT = b.transfer.PRE
    pack = b.price.extended_panel(SOURCE/'hfq.parquet',dates[-1],b.transfer.daily.get_panel())
    assert pd.to_datetime(pack['dates'][-1])==DAYS[-1]
    tail = b.transfer.long_scores(pack,dates,old)
    # Recompute the only newly settled weight decision on daily observations ending that Friday.
    anchor = DAYS[7]
    n = pd.DatetimeIndex(pack['dates']).searchsorted(anchor,side='right')
    prefix = dict(x=pack['x'][:n],dates=pack['dates'][:n],names=pack['names'])
    assert pd.Timestamp(prefix['dates'][-1])==anchor
    plan = b.model.proposal('test',pd.DatetimeIndex([anchor]),{anchor:old[anchor]},prefix)
    prefix_tail = b.model.cost.project(old[anchor],plan[anchor],tail[DAYS[6]],.4)
    pd.testing.assert_series_equal(prefix_tail,tail[anchor],check_exact=True)
    errors['prefix_tail'] = float(abs(prefix_tail-tail[anchor]).max())
    allw = pd.concat([pd.concat(vals,names=KEY).rename(k) for vals,k in [(old,'equal'),(tail,'tail')]],axis=1)
    assert len(allw)==304*20 and allw.gt(0).all().all()
    np.testing.assert_allclose(allw.groupby(level=0).sum().to_numpy(),1.,atol=1e-12,rtol=0)
    prev = pd.read_parquet(L/'events.parquet',columns=KEY+['arm','desired'])
    prior = prev.pivot(index=KEY,columns='arm',values='desired').sort_index().rename(
        columns={'B0':'equal','TAIL40':'tail'}).rename_axis(None,axis='columns')
    current = allw.sort_index().loc[:OVERLAP[-1]]
    pd.testing.assert_frame_equal(current,prior[current.columns],check_dtype=False,atol=1e-12,rtol=0,check_exact=False)
    errors['weights'] = float((current-prior).abs().max().max())
    save(OUT/'b0.parquet',allw.reset_index().assign(side=1)[FIELDS])
    save(OUT/'b0.json',dict(errors=errors,sha256=sha(OUT/'b0.parquet')))
    print('B0 weights',len(prior),'bridge',errors['weights'],flush=True)


def extended_rosters():
    for k in ['b0','p6','t2','directions']:
        assert sha(OUT/(k+'.parquet'))==read(OUT/(k+'.json'))['sha256']
    old,active = book.roster('test')
    dates = active.index.append(DAYS[1:])
    assert len(dates)==304 and active.all()
    l = pd.read_parquet(OUT/'b0.parquet')
    a = old[old.side.eq(-1)][KEY]
    t2 = pd.read_parquet(O/'p6_transfer_v1/a001/book_results/T2/history-rosters.parquet')
    b = t2[t2.control.eq('HYBRID')&t2.leg.eq('SHORT')&t2.side.eq(-1)][KEY]
    def combine(prev,k):
        cur = pd.read_parquet(OUT/(k+'.parquet'))
        assert set(cur[cur.date.eq(DAYS[0])].symbol)==set(prev[prev.date.eq(DAYS[0])].symbol)
        shorts = pd.concat([prev,cur[cur.date.gt(DAYS[0])][KEY]],ignore_index=True).assign(side=-1,equal=.1,tail=.1)
        result = pd.concat([l,shorts],ignore_index=True).sort_values(KEY).reset_index(drop=True)
        assert len(result)==len(dates)*30 and not result.duplicated(KEY+['side']).any()
        assert list(result.date.unique())==list(dates)
        return result
    z = book.legacy(active.index,'test')
    new = pd.read_parquet(OUT/'directions.parquet').set_index('date').fixed_5
    assert (z.iloc[-1]>0)==(new.iloc[0]>0)
    signal = pd.concat([z,new.iloc[1:]])
    assert signal.notna().all() and signal.index.equals(dates)
    return combine(a,'p6'),combine(b,'t2'),signal


def quorum(r,z):
    import run_horizon_mandate as gate
    import run_scenario_budget as scenario
    sys.path.insert(0,str(M/'source'))
    import market_bar_inputs as bars
    assert sha(SOURCE/'399317.json')==read(SOURCE/'index.json')['sha256']
    bars.RAW = SOURCE
    daily = bars.read_index('399317')
    added = bars.weekly_candle(daily).add_prefix('bar_')
    head = bars.weekly_candle(daily.loc[:DAYS[7]]).add_prefix('bar_')
    pd.testing.assert_frame_equal(head,added.loc[:DAYS[7]],check_exact=False,atol=1e-12,rtol=1e-12,check_freq=False)
    before = pd.read_parquet(M/'context.parquet').filter(like='bar_')
    pd.testing.assert_frame_equal(added.loc[before.index,before.columns],before,check_dtype=False,
                                  check_freq=False,atol=1e-12,rtol=1e-12,check_exact=False)
    assert added.index.max()==DAYS[-1]
    temp = OUT/'market.parquet'
    tmp = temp.with_suffix('.tmp')
    added.to_parquet(tmp,index=True)
    tmp.replace(temp)
    scenario.CONTEXT = gate.CONTEXT = temp
    scenario.SNAPSHOT = SNAP/'weekly.parquet'
    active = pd.Series(True,index=z.index)
    s = scenario.forecast(r,z.index)
    x = gate.independent(r,active,s)
    a = gate.portfolio(x,active,z,arms=['QUORUM'])
    dates = z.loc[:DAYS[7]].index
    p = r[r.date.isin(dates)]
    before = scenario.forecast(p,dates)
    prior_x = gate.independent(p,active.loc[dates],before)
    prefix = gate.portfolio(prior_x,active.loc[dates],z.loc[dates],arms=['QUORUM'])
    pd.testing.assert_frame_equal(prefix,a.iloc[:len(dates)],check_exact=True)
    pd.testing.assert_frame_equal(before,s.loc[dates],check_exact=False,atol=1e-12,rtol=1e-12)
    prior = pd.read_parquet(H/'allocation.parquet').query("arm=='QUORUM'")
    pd.testing.assert_frame_equal(a.iloc[:295].reset_index(drop=True),prior.reset_index(drop=True),check_exact=True)
    prev = pd.read_parquet(H/'signals.parquet').set_index('date')
    now = x.join(s).assign(old_long=z.gt(0))
    pd.testing.assert_frame_equal(now.iloc[:295][prev.columns],prev,check_dtype=False,rtol=1e-10,atol=1e-12,
                                  check_exact=False,check_names=False,check_freq=False)
    return a,now.reset_index()


def plan():
    r,alt,z = extended_rosters()
    active = pd.Series(True,index=z.index)
    groups = [book.decision(k,active,z.gt(0),'tail' if k.startswith('TAIL') else 'equal') for k in BASE_ARMS]
    arms = read(OUT/'ready.json')['arms']
    if 'QUORUM' in arms:
        q,signals = quorum(r,z)
        groups.append(q)
    else:
        signals = pd.DataFrame(dict(date=z.index,old_long=z.gt(0).to_numpy()))
    signals['fixed_5'] = z.to_numpy()
    allocations = pd.concat(groups,ignore_index=True)
    prior = pd.read_parquet(O/'sleeve_factorial_v1/a001/test_allocation.parquet')
    orders = []
    for k in arms:
        sel = allocations[allocations.arm.eq(k)]
        prev = prior[prior.arm.eq(k)]
        pd.testing.assert_frame_equal(sel.iloc[:295].reset_index(drop=True),prev[sel.columns].reset_index(drop=True),
                                      check_exact=True)
        names = alt if k in ('T2','TAIL_T2') else r
        intent = book.orders(names,sel).assign(arm=k)
        assert np.isfinite(intent.target).all()
        np.testing.assert_allclose(intent.groupby('date').target.sum(),1.,atol=1e-12,rtol=0)
        pd.testing.assert_frame_equal(intent[intent.date<=DAYS[7]].reset_index(drop=True),
                         book.orders(names[names.date<=DAYS[7]],sel[sel.date<=DAYS[7]]).assign(arm=k),check_exact=True)
        orders.append(intent)
    targets = pd.concat(orders,ignore_index=True)
    for name,f in [('signals',signals),('allocation',allocations),('targets',targets),
                   ('sealed',targets[targets.date.isin(DAYS[7:])])]:
        save(OUT/(name+'.parquet'),f)
    lock = {name:sha(OUT/name) for name in ['signals.parquet','allocation.parquet','targets.parquet','sealed.parquet',
                                           'eligibility.parquet','directions.parquet','b0.parquet','t2.parquet','p6.parquet']}
    save(OUT/'lock.json',dict(files=lock,arms=arms,dates=len(z),new_dates=DAYS[7:].strftime('%Y-%m-%d').tolist()))
    print('locked target rows',len(targets),'before new replay',flush=True)

