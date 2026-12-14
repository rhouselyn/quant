"""Shared research accounting for locked, self-selected native portfolios."""
from pathlib import Path
import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_path_risk as review
from hybrid_persistent import ROOT,OUT,read,sha,save,cached
import native_jobs as tasks

BASELINE = tasks.stage_root('plain_guard')
PANEL = tasks.stage_root('native_panel')
PHASES = ('validation','test')
REFS = ('BASE','TAIL')
KEY = ['date','symbol','side']
marks,pairs = review.marks,review.pairs


def dependencies():
    refs,need1 = tasks.upstream('plain_guard',[f'{p}_{k}.parquet' for p in PHASES for k in ('weekly','intents')])
    raw,need2 = tasks.upstream('native_panel',['inputs.npz','calendar.parquet','validation.npz','test.npz'])
    files = refs+raw
    for period in PHASES:
        files += book.locked(book.BENCH/'manifest.json',book.frame_path(period),book.PARENT)
    for name in ('validation','history'):
        m = marks.SNAP/name/'manifest.json'
        for p in (marks.RAW,marks.HFQ,marks.CAL):
            assert read(m)['sources'][str(p)]==sha(p)
            files.append(p)
        files += [m]
    return files,[need1,need2]


def modules():
    return review.deps()+[Path(__file__)]


def reference(period,dates):
    ref = pd.read_parquet(BASELINE/f'{period}_intents.parquet')
    rows = ref.loc[ref.arm.isin(REFS)&ref.date.isin(dates),KEY+['target','arm']].copy()
    assert set(rows.arm)==set(REFS)
    return rows


def combine(frames,dates,expected):
    out = pd.concat(frames,ignore_index=True)
    assert not out.duplicated(['arm',*KEY]).any()
    if not np.isfinite(out.target).all() or not out.target.ge(0.).all() or not out.side.isin([1,-1]).all():
        raise ValueError('negative or invalid exposure')
    out = out[out.target.gt(0.)].sort_values(['arm',*KEY]).reset_index(drop=True)
    assert set(out.arm)==set(expected)
    sides = out.groupby(['arm','date','side']).target.sum().unstack('side',fill_value=0.).reindex(columns=[1,-1],fill_value=0.)
    allocation = sides.rename(columns={1:'long_target',-1:'short_target'}).reset_index()
    for arm,v in allocation.groupby('arm'):
        assert list(v.date)==list(dates)
        np.testing.assert_allclose(v.long_target+v.short_target,1.,rtol=0.,atol=1.e-12)
    return dict(allocation=allocation,intents=out)


def store(period,table):
    items = {}
    for k,v in table.items():
        path = OUT/f'{period}_{k}.parquet'
        save(path,v)
        items[path.name] = sha(path)
    save(OUT/f'{period}_sealed.json',dict(files=items))


def verify(period,table):
    files = read(OUT/f'{period}_sealed.json')['files']
    assert set(files)=={f'{period}_{k}.parquet' for k in table}
    for k,v in table.items():
        p = OUT/f'{period}_{k}.parquet'
        assert files[p.name]==sha(p)
        pd.testing.assert_frame_equal(pd.read_parquet(p),v,check_exact=True)


def market(period,dates):
    tape = book.Tape(pd.read_parquet(book.frame_path(period)),dates)
    with np.load(PANEL/f'{period}.npz',allow_pickle=False) as a:
        index = pd.DatetimeIndex(a['dates']).get_indexer(dates)
        assert index.min()>=0 and (np.diff(index)==1).all() and a['active'][index].all()
        for key in ('fill','days','asset','close'):
            np.testing.assert_array_equal(getattr(tape,key),a[key][index])
    return tape


def daily(period,arm,tape,prices,hold,fee,w,stress):
    def calculate():
        base = marks.account(tape,hold,w)
        bad = marks.account(tape,hold,stress)
        assert base.time.equals(bad.time)
        return base.assign(nav_missing20=bad.nav)
    path = cached(OUT/f'{period}_{arm}_{fee}.parquet',calculate)
    assert int(path.node.eq('close').sum())==len(prices[0])-1
    part = review.blocks(path,tape.dates)
    np.testing.assert_allclose(part[:,2]-1.,w.net,atol=1.e-12,rtol=0.)
    rows = []
    for alternate,series in ((False,w),(True,stress)):
        curve = path.assign(nav=path.nav_missing20) if alternate else path
        details = marks.summaries(series,curve)
        if not alternate:
            dd = review.rollup(part,np.arange(len(w))[None,:])[0]
            assert abs(dd-details[0]['dd'])<1.e-12
        rows.extend(dict(arm=arm,fee=fee,phase=period,stress=alternate,**v) for v in details)
    return rows,part


def settle(period,data,comparisons):
    a = data['allocation']
    dates = pd.DatetimeIndex(a.date.unique())
    assert dates.is_monotonic_increasing and len(dates) in (51,295)
    tape = market(period,dates)
    prefix = book.Tape(tape.raw,dates[:10])
    prices = marks.market(tape)
    refs = pd.read_parquet(BASELINE/f'{period}_weekly.parquet')
    ledgers,paths,parts,checks = [],[],{},{}
    for arm,g in data['intents'].groupby('arm',sort=True):
        sig = a[a.arm.eq(arm)]
        assert list(sig.date)==list(dates)
        intent = g.drop(columns='arm')
        target = tape.dense(intent)
        np.testing.assert_allclose(target.sum(2),sig[['long_target','short_target']],atol=1e-12,rtol=0.)
        tracks = marks.paths(tape,prices,target*tape.fill)
        checks[arm] = dict(asset_error=max(t[4] for t in tracks),missing_entry=sum(t[3] for t in tracks))
        for fee,rate in book.COSTS:
            w = tape.replay(target,fee,rate)
            bridge = prefix.bridge(intent[intent.date.isin(prefix.dates)],fee,rate)
            checks[arm][f'bridge{fee}'] = book.assert_same(w.iloc[:len(prefix.dates)],bridge)
            if arm in REFS and period=='test':
                ref = refs[refs.arm.eq(arm)&refs.fee.eq(fee)]
                checks[arm][f'ref{fee}'] = book.assert_same(w,ref)
            stress = tape.replay(target,fee,rate,penalty=.2)
            ledgers.append(w.assign(arm=arm,fee=fee,net_missing20=stress.net.to_numpy(),
                           long_target=sig.long_target.to_numpy(),short_target=sig.short_target.to_numpy()))
            v,part = daily(period,arm,tape,prices,tracks,fee,w,stress)
            parts[arm,fee] = part
            paths.extend(v)
        print('replayed',period,arm,flush=True)
    ledger = pd.concat(ledgers,ignore_index=True)
    save(OUT/f'{period}_weekly.parquet',ledger)
    metrics = [r for r in book.compare(ledger) if period=='test' or r['period']!='early']
    prior = {(r['arm'],r['fee']):r for r in metrics if r['period']=='all'}
    frame = ledger.pivot(index='date',columns=['arm','fee'],values='net').sort_index()
    assert set(parts)==set(prior)==set(frame.columns) and dates.equals(frame.index) and frame.notna().all().all()
    for key in frame:
        stats = pairs.statistics(frame[key].to_numpy()[None],tape.days[None])[0]
        np.testing.assert_allclose(stats,[prior[key][k] for k in pairs.BASIC],atol=1.e-12,rtol=0.)
    bands = []
    for length in pairs.STRIDES:
        def draws():
            return review.sample(parts,frame,tape.days,prior,length,comparisons)
        bands.append(cached(OUT/f'{period}_blocks_{length}.parquet',draws))
        print('paired',period,length,flush=True)
    intervals = pd.concat(bands,ignore_index=True).assign(phase=period)
    assert len(intervals)==len(comparisons)*len(pairs.STRIDES)*2
    save(OUT/f'{period}_intervals.parquet',intervals)
    if period=='test':
        save(OUT/'test_years.parquet',review.leave_out(frame,tape.days,comparisons).assign(phase=period))
    return dict(weeks=len(dates),metrics=metrics,paths=paths,checks=checks),tape


def products(period,arms):
    return [period+'.json',period+'_weekly.parquet',period+'_intervals.parquet']+(
            ['test_years.parquet'] if period=='test' else [])+[
            f'{period}_{k}_{fee}.parquet' for k in arms for fee,_ in book.COSTS]


def collect(arms,main):
    summary = dict(paths=[],checks={},primary=main)
    qualified = {k:dict(full=True,potential=True,significant=True) for k in arms if k not in REFS}
    for phase in PHASES:
        r = read(OUT/(phase+'.json'))
        rows = r['metrics']
        frame = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
        fresh = [v for v in book.compare(frame) if phase=='test' or v['period']!='early']
        assert fresh==rows and set(frame.arm)==set(arms)
        summary[phase+'_metrics'] = rows
        summary['paths'].extend(r['paths'])
        summary['checks'][phase] = r['checks']
        stats = {(v['arm'],v['fee'],v['period']):v for v in rows}
        marks_dd = {(v['arm'],v['fee'],v['period']):v['dd'] for v in r['paths'] if not v['stress']}
        for k,q in qualified.items():
            for fee,_ in book.COSTS:
                for p in (('all','early') if phase=='test' else ('all',)):
                    x,y = (k,fee,p),('BASE',fee,p)
                    a,b = stats[x],stats[y]
                    lower = a['dd']<b['dd'] and marks_dd[x]<marks_dd[y]
                    higher = a['cagr']>b['cagr'] and a['bp']>b['bp'] and a['sharpe']>b['sharpe']
                    q['full'] &= higher and lower
                    q['potential'] &= lower and a['sharpe']>=b['sharpe'] and a['cagr']>=b['cagr']-.03 and a['bp']>=b['bp']-5.
                    if p=='all':
                        q['significant'] &= a['ci'][0]>0 and a['trim']['10']>0.
    for k,q in qualified.items():
        q['significant'] &= q['full'] and k==main
    summary['verdict'] = qualified
    summary['intervals'] = pd.concat([pd.read_parquet(OUT/f'{p}_intervals.parquet') for p in PHASES],
                                     ignore_index=True).to_dict('records')
    summary['years'] = pd.read_parquet(OUT/'test_years.parquet').to_dict('records')
    return summary
