"""Frozen pre-registered decomposition. No models or trading parameters are estimated here."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import hybrid_portfolio as book
import legacy_direction as prior
import roster_transfer as audit
from hybrid_persistent import O,OUT,ROOT,read,save,sha,publish

PROTOCOL = ROOT/'docs/research_20261214_bce_transfer_protocol.md'
ARCH = ROOT/'docs/evidence/20261214_bce_timing'
SOURCE = O/'bce_timing_v1/a001'
LIST = prior.STOCK/'common_baskets.csv'
PHASES = ('validation','test')


def features(seed):
    return O/'directional_2018'/('features.npz' if seed==42 else f'features_s{seed}.npz')


def inputs():
    files = prior.inputs()+[LIST,ARCH/'archive.json',ARCH/'summary.json',ARCH/'receipts.json']
    assert sha(LIST)=='70f725f01ba2862f4ad4b6cbc3aa32580fcde42c0196b7a57ec9b60d419c0226'
    hashes = read(ARCH/'archive.json')
    assert sha(ARCH/'summary.json')==hashes['summary.json']==sha(SOURCE/'summary.json')
    assert sha(ARCH/'receipts.json')==hashes['receipts.json']
    files.extend(book.locked(prior.VALID/'manifest.json',*[features(s) for s in prior.MEMBERS]))
    files.extend(book.locked(SOURCE/'summary.json',*(SOURCE/f'{p}_{f}.parquet' for p in PHASES for f in ('weekly','signals'))))
    for phase in PHASES:
        files.extend(book.sources(phase))
    return files


def identities(days,seed):
    with np.load(features(seed),allow_pickle=False) as panel:
        when = pd.DatetimeIndex(panel['dates']).get_indexer(days)
        assert when.min()>=0
        names = panel['symbols']
        z = panel['z'][when]
        available = panel['available'][when]
    tokens = np.concatenate([prior.vectors(p,days[days.year<=2020] if p=='validation'
                            else days[days.year>2020],seed).numpy() for p in PHASES])
    loc = np.stack([audit.ids(u,x) for u,x in zip(z,tokens,strict=True)])
    assert np.take_along_axis(available,loc,axis=1).all()
    return names[loc]


def preflight():
    inputs()
    d = [pd.read_parquet(SOURCE/f'{p}_signals.parquet').date for p in PHASES]
    days = pd.DatetimeIndex(pd.concat(d))
    assert len(days)==435 and days.is_unique and days.is_monotonic_increasing
    names = identities(days,42)
    for seed in (43,44):
        np.testing.assert_array_equal(names,identities(days,seed))
    base = pd.DataFrame(dict(date=days,longs=['|'.join(s[:40]) for s in names],
                             shorts=['|'.join(s[40:]) for s in names])).set_index('date')
    baskets = pd.read_csv(LIST,parse_dates=['date'])
    ref = baskets[baskets.phase.isin(PHASES)&baskets.variant.eq(-1)].set_index('date')
    assert len(ref)==418
    pd.testing.assert_frame_equal(base.loc[ref.index],ref[['longs','shorts']])
    val = pd.DatetimeIndex(read(prior.STOCK/'dates.json')['validation'])
    base['labeled'] = base.index.isin(val)
    assert len(val)==base.labeled.sum()==123
    fixture = audit.components(1.,.3,.01,.02,-.01,1.,1.,.001,.0002)
    assert abs(fixture['net']-(.7*.031+.0002))<1e-14
    out = OUT/'baskets.parquet'
    save(out,base.reset_index())
    save(OUT/'ready.json',dict(baskets=sha(out),common=len(ref),weeks=len(days),
                               members=list(prior.MEMBERS),tokens=int(names.size)))
    print('verified exact 40/10 identity in all members',names.shape,flush=True)


def prices(phase):
    assert read(OUT/'ready.json')['baskets']==sha(OUT/'baskets.parquet')
    old = pd.read_parquet(OUT/'baskets.parquet').set_index('date')
    r,active = book.roster(phase)
    d = active.index[active]
    old = old.loc[d]
    signal = pd.read_parquet(SOURCE/f'{phase}_signals.parquet').set_index('date')
    assert signal.index.equals(d)
    np.testing.assert_array_equal(signal.average>0,signal.long)
    tape = book.Tape(pd.read_parquet(book.frame_path(phase)),active.index)
    grouped = {day:set(g.symbol) for day,g in r.groupby('date')}
    actual = {(day,side):set(g.symbol) for (day,side),g in r.groupby(['date','side'])}
    raw = {day:g.set_index('symbol') for day,g in tape.raw.groupby('date')}
    with np.load(features(42),allow_pickle=False) as f:
        clock = pd.DatetimeIndex(f['dates']).get_indexer(d)
        symbols = pd.Index(f['symbols'])
        pnl,valid = f['y'][clock],f['valid'][clock]
    rows = []
    for i,(day,obs) in enumerate(old.iterrows()):
        l,s = obs.longs.split('|'),obs.shorts.split('|')
        assert len(l)==40 and len(s)==10 and not set(l)&set(s)
        ix = symbols.get_indexer(l+s)
        assert ix.min()>=0
        proxy,missing = audit.proxy(pnl[i,ix],valid[i,ix])
        frame = raw[day]
        held = set(l+s)|grouped[day]
        mask = ~frame.index.isin(held)&frame.long_entry.astype(bool)&np.isfinite(frame.score_long)
        outside = frame.loc[mask,'long_r']
        assert len(outside)>0 and not held.intersection(outside.index)
        returns = np.where(np.isfinite(outside),outside,0.)
        q = dict(date=day,proxy=float(proxy),missing=missing,outside=len(outside),
                 outside_missing=int((~np.isfinite(outside)).sum()),market=float(returns.mean()),
                 median_market=float(np.median(returns)),same_long=len(set(l)&actual[day,1]),
                 same_short=len(set(s)&actual[day,-1]),labeled=bool(obs.labeled))
        for fee,rate in book.COSTS:
            item = audit.reprice(l+s,frame,rate,frame.borrow_days.iat[0])
            rows.append(dict(**q,**item,fee=fee))
    data = pd.DataFrame(rows)
    if phase=='validation':
        a = data.loc[data.labeled&data.fee.eq(10)]
        assert len(a)==123
        for seed in prior.MEMBERS:
            with np.load(prior.STOCK/f'old_s{seed}_data.npz',allow_pickle=False) as f:
                np.testing.assert_array_equal(a.proxy.to_numpy()>0.,f['vy']>0.)
                np.testing.assert_allclose(a.proxy,f['vy'],atol=1e-6,rtol=0.)
    return data,active,signal


def study(phase):
    data,active,signal = prices(phase)
    ref = pd.read_parquet(SOURCE/f'{phase}_weekly.parquet')
    frames = []
    for fee,_ in book.COSTS:
        part = data[data.fee==fee].drop(columns='fee').set_index('date').join(signal)
        x = part.reindex(active.index)
        def ledger(key):
            f = ref.loc[ref.fee.eq(fee)&ref.arm.eq(key)].set_index('date')
            assert f.index.equals(active.index)
            return f
        base,a,b,y = [ledger(k) for k in ('BASE','BASE__LONG','BASE__SHORT','BASE__YEAR')]
        d = signal.long.astype(float)
        p = d.groupby(d.index.year).transform('mean')
        z,p = (q.reindex(active.index,fill_value=0.) for q in (d,p))
        np.testing.assert_allclose(y.long_target,p,atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(base.long_target,z,atol=1.e-12,rtol=0.)
        x['active'] = active
        x['d'],x['p'] = z,p
        x['real'] = a.gross_ret-b.gross_ret+b.borrow_cost
        x['real_long'] = a.gross_ret
        x['real_short'] = b.gross_ret
        x['long_fill_w'] = a.long_w
        x['short_fill_w'] = b.short_w
        x['borrow_cost'] = b.borrow_cost
        x['trading_base'] = base.trading_cost
        x['trading_year'] = y.trading_cost
        x['direct'] = base.net-y.net
        for prefix in ('','median_'):
            v = audit.components(z,p,x[prefix+'market'].fillna(0.),
                  a.gross_ret,b.gross_ret,a.long_w,b.short_w,b.borrow_cost,y.trading_cost-base.trading_cost)
            for k,w in v.items():
                x[prefix+k] = w
            np.testing.assert_allclose(x.direct,v['net'],atol=1.e-11,rtol=0.)
        frames.append(x.assign(fee=fee).rename_axis('date').reset_index())
    out = OUT/f'{phase}_components.parquet'
    save(out,pd.concat(frames,ignore_index=True))
    print(phase,len(active),'weeks dual fees checked',flush=True)


def report():
    rows = []
    with np.load(prior.STOCK/'old_s42_data.npz',allow_pickle=False) as f:
        assert len(f['y'])==473
        prob = float(np.mean(f['y']>0))
    for p in PHASES:
        df = pd.read_parquet(OUT/f'{p}_components.parquet').set_index('date')
        for fee,_ in book.COSTS:
            for n in ([153] if p=='validation' else [295,255]):
                data = df[df.fee==fee].iloc[:n]
                assert len(data)==n and data.index.is_unique
                terms = audit.detail(data)
                hits = audit.diagnose(data,prob)
                market = all(terms[k]['ci']['8'][0]>0 and terms[k]['bp']>0 for k in ('net','common'))
                market &= terms['market_minus_residual']['bp']>0 and terms['median_minus_residual']['bp']>0
                transfer = hits['all']['proxy_agree']>.5 and hits['all']['real']['average']['balanced']>.5
                rows.append(dict(phase=p,fee=fee,weeks=n,account=terms,accuracy=hits,
                            max_error=float((data.direct-data.net).abs().max()),market=market,transfer=transfer))
    full = [r for r in rows if r['weeks']!=255]
    assert len(full)==4
    save(OUT/'summary.json',dict(rows=rows,prior=prob,market=all(r['market'] for r in full),
        transfer=all(r['transfer'] for r in full),files={p.name:sha(p) for p in OUT.glob('*.parquet')}))
    print('decomposition and transfer verified',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json','baskets.parquet'],validation=['validation_components.parquet'],
                     test=['test_components.parquet'],report=['summary.json'])
        publish(Path(__file__),sys.argv[2],inputs,steps,['bce_timing_a001_report','direction_head_a001_history'],
                deps=[Path(m.__file__) for m in (book,audit,prior)],protocol=PROTOCOL)
    elif stage in PHASES:
        study(stage)
    else:
        dict(preflight=preflight,report=report)[stage]()
