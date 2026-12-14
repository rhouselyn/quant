"""Build the raw-only panel, lock observation masks, then add delayed outcomes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import native_data as base
import hybrid_portfolio as book
from hybrid_persistent import ROOT, O, OUT, publish, read, save, sha

S = O/'dataset_v2/standard_v1/snapshots'
PROTOCOL = ROOT/'docs/research_20261214_native_panel_protocol.md'
PHASES = ('validation','test')
COLUMNS = [*book.KEY,*base.bars.FEATURES,'close','amount','observed']


def inputs():
    files = [ROOT/'tests/test_native_data.py',ROOT/'docs/combination_baseline.md']
    for phase in ('validation','history'):
        src = S/phase
        for p in ('weekly.parquet','labels.parquet','sessions.parquet','universe.csv'):
            assert sha(src/p)==read(src/'manifest.json')['files'][p]
            files.append(src/p)
        files.append(src/'manifest.json')
    for phase in PHASES:
        files += book.locked(book.BENCH/'manifest.json',book.frame_path(phase))
    for folder in base.VENUES.values():
        files += sorted((ROOT/'data'/folder).glob('*Q*.json'))
    return list(dict.fromkeys(files))


def snapshots():
    output = {v:{} for v in base.VENUES}
    for venue,folder in base.VENUES.items():
        for p in sorted((ROOT/'data'/folder).glob('*Q*.json')):
            if pd.Period(p.stem,freq='Q').end_time.normalize()>=base.END:
                continue
            q = read(p)
            stamp = q.get('meta',{}).get('szse_date') if venue=='SZ' else q.get('snap')
            if not stamp:
                continue
            d = pd.Timestamp(str(stamp))
            assert d not in output[venue] and d<base.END
            output[venue][d] = {str(v).zfill(6) for v in q['rq' if venue=='SZ' else 'codes']}
    return output


def store(path,**arrays):
    tmp = path.with_suffix('.partial')
    assert not any(np.asarray(v).dtype.kind=='O' for v in arrays.values())
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(path)
    with np.load(path,allow_pickle=False) as src:
        for k,v in arrays.items():
            np.testing.assert_array_equal(src[k],v)


def raw(phase,fields):
    z = pd.read_parquet(book.frame_path(phase),columns=fields,filters=[('date','<=',base.END)])
    assert list(z)==list(fields) and set(z)<=set(base.TAPE)
    return z.sort_values(book.KEY).reset_index(drop=True)


def features(stage):
    prior = stage=='validation'
    end = pd.Timestamp('2020-12-25') if prior else base.END
    p = S/stage/'weekly.parquet'
    return pd.read_parquet(p,columns=COLUMNS,filters=[('date','<=',end)]).set_index(book.KEY,verify_integrity=True).sort_index()


def preflight():
    files = inputs()
    first = {k:str(min(v).date()) for k,v in snapshots().items()}
    sizes = {}
    for p in PHASES:
        df = raw(p,book.KEY)
        sizes[p] = int(df.date.nunique())
        assert df.symbol.nunique()==580 and len(df)==sizes[p]*580 and not df.duplicated().any()
    assert sizes==dict(validation=153,test=295)
    assert not {'score','encoder_score','score_long','score_short','rank','old_long'}.intersection(base.TAPE)
    save(OUT/'ready.json',dict(sources=len(files),first=first,calendar=sizes,tape=base.TAPE,fields=COLUMNS))
    print('raw snapshots verified',sizes,first,flush=True)


def observe():
    days = base.GRID
    early = features('validation')
    table = features('history')
    names = pd.Index(table.index.get_level_values('symbol').unique()).sort_values()
    assert len(names)==580 and table.index.equals(pd.MultiIndex.from_product([days,names]))
    pd.testing.assert_frame_equal(early,table.iloc[:len(early)],check_exact=True)
    del early
    values = table[base.bars.FEATURES].to_numpy().reshape(len(days),580,30)
    opened = table.observed.to_numpy(dtype=bool).reshape(len(days),580)
    amount,close = (table[k].unstack('symbol') for k in ('amount','close'))
    print('weekly cross sections',len(days),len(names),flush=True)
    x,valid,ok = base.normalize(values,opened)
    ctx,center,scale = base.market(close,amount)
    sources = snapshots()
    short,asof = base.before(sources,days,names)
    liquid = base.liquid(ok,amount.to_numpy(),short)
    for cut in ('2018-04-06','2020-12-25','2023-12-29'):
        n = days.searchsorted(pd.Timestamp(cut),side='right')
        for a,b in zip(base.normalize(values[:n],opened[:n]),(x,valid,ok),strict=True):
            np.testing.assert_array_equal(a,b[:n])
        np.testing.assert_array_equal(base.market(close.iloc[:n],amount.iloc[:n])[0],ctx[:n])
        np.testing.assert_array_equal(base.before(sources,days[:n],names)[0],short[:n])
        np.testing.assert_array_equal(base.liquid(ok[:n],amount.iloc[:n].to_numpy(),short[:n]),liquid[:n])
    coverage,cal = [],[]
    for phase in PHASES:
        keys = book.KEY+['decision_at','amount','short_ok','short_snapshot']
        f = raw(phase,keys)
        index = pd.DatetimeIndex(f.date.unique())
        assert pd.MultiIndex.from_frame(f[book.KEY]).equals(pd.MultiIndex.from_product([index,names]))
        idx = days.get_indexer(index)
        assert idx.min()>0 and (idx[1:]>idx[:-1]).all()
        mat = lambda col:f[col].to_numpy().reshape(len(idx),580)
        np.testing.assert_array_equal(mat('short_ok'),short[idx])
        np.testing.assert_array_equal(mat('short_snapshot'),asof[idx])
        np.testing.assert_allclose(mat('amount'),amount.to_numpy()[idx],atol=1.e-10,rtol=1.e-10,equal_nan=True)
        active = (ok[idx].sum(1)>=20)&(liquid[idx].sum(1)>=10)
        np.testing.assert_array_equal(active,index>=pd.Timestamp('2018-04-06'))
        row = pd.DataFrame(dict(date=index,phase=phase,row=idx,active=active,
                    observed=valid[idx].sum(1),long_pool=ok[idx].sum(1),
                    eligibility=short[idx].sum(1),short_pool=liquid[idx].sum(1)))
        for venue in base.VENUES:
            cols = np.array([s.split('.')[-1].replace('SS','SH')==venue for s in names])
            row[venue+'_last'] = asof[idx][:,cols][:,0]
            row[venue+'_short'] = liquid[idx][:,cols].sum(1)
        cal.append(row)
        coverage.append(dict(phase=phase,active=int(active.sum()),long_min=int(row.long_pool.min()),
                      long_max=int(row.long_pool.max()),short_min=int(row.short_pool[active].min()),
                      short_max=int(row.short_pool.max()),mean_long=float(row.long_pool[active].mean()),
                      mean_short=float(row.short_pool[active].mean())))
    schedule = pd.concat(cal,ignore_index=True)
    assert len(schedule)==448 and int(schedule.active.sum())==435 and schedule.date.is_unique
    save(OUT/'calendar.parquet',schedule)
    store(OUT/'inputs.npz',dates=days.to_numpy(),names=names.to_numpy(str),x=x,valid=valid,eligible_long=ok,
          eligible_short=liquid,context=ctx,center=center,scale=scale,short_ok=short,amount=amount.to_numpy())
    save(OUT/'observed.json',dict(inputs=sha(OUT/'inputs.npz'),calendar=sha(OUT/'calendar.parquet'),
            days=len(days),stocks=len(names),coverage=coverage,overlap=True,prefix=3))
    print('locked decisions before returns',coverage,flush=True)


def locked():
    m = read(OUT/'observed.json')
    assert m['inputs']==sha(OUT/'inputs.npz') and m['calendar']==sha(OUT/'calendar.parquet')
    with np.load(OUT/'inputs.npz',allow_pickle=False) as z:
        names = z['names']
        mask = z['eligible_long']
        dates = pd.DatetimeIndex(z['dates'])
    assert dates.equals(base.GRID)
    return names,mask,pd.read_parquet(OUT/'calendar.parquet')


def pretrain(names,mask):
    q = pd.read_parquet(S/'validation/labels.parquet',filters=[('date','<',base.PRE)]).sort_values(book.KEY)
    t = base.GRID[base.GRID<base.PRE]
    assert pd.MultiIndex.from_frame(q[book.KEY]).equals(pd.MultiIndex.from_product([t,names]))
    mature = q.label_available_at<base.PRE.tz_localize(base.ZONE)
    tradable = (q.decision_at<q.entry_at)&(q.entry_at<q.exit_at)&(q.exit_at<=q.label_available_at)
    known = q.valid&mature&tradable&np.isfinite(q.ret)
    available = known.to_numpy().reshape(-1,580)&mask[:len(t)]
    returns = np.expm1(q.ret.where(known,0.).to_numpy()).reshape(-1,580)
    y = np.where(available,returns,0.)
    assert np.isfinite(y).all()
    idx = np.flatnonzero(available.sum(1)>=100)
    assert idx.min()>=79 and t[idx[-1]]<base.PRE
    last = q.label_available_at.loc[available.ravel()].max()
    assert last<base.PRE.tz_localize(base.ZONE)
    store(OUT/'pretrain.npz',rows=idx,target=y[idx].astype(np.float32),use=available[idx])
    return dict(weeks=len(idx),training_labels=int(available[idx].sum()),start=str(t[idx[0]].date()),
                last=str(t[idx[-1]].date()),latest=last.isoformat())


def outcomes():
    names,mask,cal = locked()
    training = pretrain(names,mask)
    clocks = []
    for p in PHASES:
        f = raw(p,base.TAPE)
        c = base.clock(f)
        expected = cal[cal.phase==p]
        assert pd.DatetimeIndex(expected.date).equals(c.index)
        assert pd.MultiIndex.from_frame(f[book.KEY]).equals(pd.MultiIndex.from_product([c.index,names]))
        np.testing.assert_array_equal(c.index,c.decision_at.dt.tz_localize(None).dt.normalize())
        np.testing.assert_array_equal(c.exit_at.iloc[:-1],c.entry_at.iloc[1:])
        clocks.append(c.assign(phase=p).rename_axis('date').reset_index())
        tape = book.Tape(f,c.index)
        assert np.array_equal(tape.names,names)
        store(OUT/f'{p}.npz',rows=expected.row.to_numpy(),dates=c.index.to_numpy(),active=expected.active.to_numpy(),
              decision=c.decision_at.array.asi8,ready=c.ready.array.asi8,days=tape.days,fill=tape.fill,
              close=tape.close,asset=tape.asset)
    q = pd.concat(clocks,ignore_index=True)
    assert len(q)==448 and q.ready.is_monotonic_increasing
    assert q.loc[q.phase=='validation','ready'].max()<q.loc[q.phase=='test','decision_at'].min()
    save(OUT/'clock.parquet',q)
    files = [p+'.npz' for p in ('pretrain',*PHASES)]+['observed.json','clock.parquet']
    save(OUT/'outcomes.json',dict(files={n:sha(OUT/n) for n in files},training=training))
    print('locked outcomes',training,flush=True)


def report():
    info = read(OUT/'outcomes.json')
    assert all(sha(OUT/k)==h for k,h in info['files'].items())
    names,mask,cal = locked()
    q = pd.read_parquet(OUT/'clock.parquet')
    assert len(names)==580 and cal.date.equals(q.date)
    for p in PHASES:
        g = q[q.phase==p]
        with np.load(OUT/f'{p}.npz',allow_pickle=False) as v:
            assert len(v['rows'])==len(g)
            np.testing.assert_array_equal(v['dates'],g.date)
            np.testing.assert_array_equal(v['decision'],g.decision_at.array.asi8)
            np.testing.assert_array_equal(v['ready'],g.ready.array.asi8)
            assert (v['ready']>v['decision']).all()
    obs = read(OUT/'observed.json')
    files = {p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in
                      ('jobs.json','manifest.json','summary.json') and p.suffix in ('.json','.npz','.parquet')}
    save(OUT/'summary.json',dict(accepted=True,fields=read(OUT/'ready.json')['tape'],
          observations=obs,training=info['training'],first=read(OUT/'ready.json')['first'],
          validation_ready=q.ready.iloc[152].isoformat(),first_test=q.decision_at.iloc[153].isoformat(),files=files))
    print('native panel complete',len(cal),int(cal.active.sum()),flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(preflight=['ready.json'],observe=['observed.json','inputs.npz','calendar.parquet'],
                    outcomes=['pretrain.npz','validation.npz','test.npz','clock.parquet','outcomes.json'],
                    report=['summary.json'])
        needs = ['hybrid_benchmark_a001_validation','hybrid_benchmark_a001_test']
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,
                  deps=[Path(m.__file__) for m in (base,base.bars,book)])
    else:
        dict(preflight=preflight,observe=observe,outcomes=outcomes,report=report)[cmd]()
