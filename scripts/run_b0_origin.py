"""Independent daily channel, TAIL forecast, and prior B0 state reconstruction."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import continuation_account as audit
import long_tail as tail
from hybrid_persistent import O,OUT,ROOT,publish,read,save,sha

book = audit.book
PROTOCOL = ROOT/'docs/research_20261214_b0_origin_protocol.md'
TRAIN = O/'pure_long_net_training_v1/a001'
CACHE = O/'pure_daily_backbone_v1/a001/panel.npz'
SOURCE = audit.run('q1_december')/'hfq.parquet'
DEC,KIT = audit.run('december_book'),audit.run('pair_kit')
PHASES = ('validation','continuous')
FIRST,END = pd.Timestamp('2018-01-01'),pd.Timestamp('2026-11-27')
HIST = pd.Timestamp('2026-10-09')


def inputs():
    files = audit.signed('day_root',['sessions.json'])+audit.signed('december_book',['b0.parquet'])
    files += audit.signed('pair_kit',[p+'_positions.parquet' for p in PHASES])
    files += audit.signed('sleeve_attribution')
    files += book.locked(DEC/'manifest.json',SOURCE,CACHE,book.PURE/'complete.json',TRAIN/'fit.json',
                          *(TRAIN/f'TAIL_{s}.pt' for s in (42,43)))
    for k in ('validation','test'):
        files += book.locked(book.BENCH/f'{k}.json',book.BENCH/f'{k}_orders.parquet')
        files += book.locked(book.PURE/'complete.json',book.PURE/f'{k}_events.parquet')
    for s in (42,43):
        assert sha(TRAIN/f'TAIL_{s}.pt')==read(TRAIN/'fit.json')[f'TAIL_{s}']['weights']
    return list(dict.fromkeys(files+[ROOT/'tests/test_long_tail.py',
                     ROOT/'docs/research_20261214_sleeve_attribution_results.md']))


def prices():
    keys = ['close','open','high','low','volume','amount']
    p = pd.read_parquet(SOURCE,columns=book.KEY+keys,filters=[('date','<=',END)])
    f = p[p.volume.gt(0.)]
    frames = [f.pivot(index='date',columns='symbol',values=k).sort_index() for k in keys]
    dates,names = frames[0].index,frames[0].columns
    assert len(names)==580 and dates.is_monotonic_increasing and dates.max()==END
    x = tail.channels(*frames)
    train = x[dates<FIRST]
    lo,center,hi = np.nanpercentile(train.reshape(-1,6),[25.,50.,75.],axis=0)
    scale = np.maximum(hi-lo,.05)
    assert np.isfinite([center,scale]).all()
    z = tail.transform(x,center,scale)
    with np.load(CACHE,allow_pickle=False) as old:
        n = len(old['dates'])
        np.testing.assert_array_equal(names,old['names'])
        np.testing.assert_array_equal(dates[:n],old['dates'])
        np.testing.assert_array_equal(z[:n],old['x'])
    proofs = []
    for end in ('2018-04-06','2020-12-25','2026-10-09','2026-11-20'):
        # Twenty prior daily observations suffice for all rolling features.
        stop = dates.searchsorted(pd.Timestamp(end),side='right')
        raw = tail.channels(*(f.iloc[stop-60:stop] for f in frames))
        np.testing.assert_array_equal(tail.transform(raw,center,scale)[-32:],z[stop-32:stop])
        proofs.append(end)
    first = dates.searchsorted(FIRST)-32
    p = OUT/'calendar.npz'
    temp = p.with_suffix('.partial')
    with temp.open('wb') as out:
        np.savez_compressed(out,dates=dates[first:].to_numpy(),names=np.asarray(names,str),x=z[first:],
                            center=center,scale=scale)
    temp.replace(p)
    return dict(checks=proofs,length=n,through=str(dates[n-1].date()),names=len(names),panel=sha(p),
                start=str(dates[first].date()),end=str(dates[-1].date()))


def memberships(phase):
    label = 'validation' if phase=='validation' else 'test'
    df = pd.read_parquet(book.BENCH/f'{label}_orders.parquet',columns=book.KEY,filters=[('side','=',1)])
    if phase=='continuous':
        new = pd.read_parquet(DEC/'b0.parquet',columns=book.KEY,filters=[('date','>',HIST),('date','<=',END)])
        df = pd.concat([df,new],ignore_index=True)
    assert not df.duplicated(book.KEY).any()
    assert df.groupby('date').size().eq(20).all()
    return {d:sorted(g.symbol) for d,g in df.groupby('date')}


def load():
    p = OUT/'calendar.npz'
    assert sha(p)==read(OUT/'ready.json')['panel']
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in ('names','x','dates')}


def preflight():
    paths = inputs()
    expected = list(read(audit.run('day_root')/'sessions.json'))
    assert [str(d.date()) for p in PHASES for d in memberships(p)]==expected
    checks = prices()
    checks.update(inputs=len(paths))
    save(OUT/'ready.json',checks)
    series = load()
    nets = tail.models(TRAIN)
    for p in PHASES:
        cases = memberships(p)
        d = next(iter(cases))
        a,b = [tail.at_date(series,d,cases[d],{},nets)[0] for _ in range(2)]
        assert a==b and len(a)==20
    print('verified',checks,flush=True)


def compute(phase,series,nets,check=False):
    previous = {}
    weeks = []
    sample = memberships(phase)
    for i,(d,stocks) in enumerate(sample.items()):
        prior = previous
        previous,q = tail.at_date(series,d,stocks,prior,nets)
        if check and i in (0,13,len(sample)//2,len(sample)-1):
            end = pd.DatetimeIndex(series['dates']).searchsorted(d,side='right')
            cut = dict(names=series['names'],dates=series['dates'][:end],x=series['x'][:end])
            assert tail.at_date(cut,d,stocks,prior,nets)[0]==previous
        clean,_ = tail.project(q['proposal'],np.zeros(20))
        assert q['session']<=d
        weeks.append(pd.DataFrame(dict(date=d,**q,reset=clean,prior_overlap=int((q['prior']>0.).sum()),
                  unchanged=np.isclose(q['prior'],q['weight'],rtol=0.,atol=1.e-12),
                  boundary=(q['weight']<=.025+1.e-12)|(q['weight']>=.075-1.e-12))))
    return pd.concat(weeks,ignore_index=True)


def seal():
    series,nets = load(),tail.models(TRAIN)
    files = {}
    for phase in PHASES:
        p = OUT/f'{phase}_long.parquet'
        q = compute(phase,series,nets,True)
        save(p,q)
        files[p.name] = sha(p)
        print('sealed',phase,len(q),flush=True)
    save(OUT/'lock.json',files)


def validate(phase,q,series,nets):
    keys = book.KEY
    name = 'validation' if phase=='validation' else 'test'
    prior = pd.read_parquet(book.PURE/f'{name}_events.parquet',columns=keys+['desired'],
                            filters=[('arm','=','L_TAIL40')])
    if phase=='continuous':
        extra = pd.read_parquet(DEC/'b0.parquet',columns=keys+['tail'],filters=[('date','>',HIST),('date','<=',END)])
        prior = pd.concat([prior,extra.rename(columns={'tail':'desired'})],ignore_index=True)
    ref = prior.set_index(keys,verify_integrity=True).sort_index()
    dates = pd.DatetimeIndex(q.date.unique())
    assert q.set_index(keys,verify_integrity=True).index.equals(ref.index)
    pd.testing.assert_frame_equal(q,compute(phase,series,nets),check_exact=True)
    resume = len(dates)//2
    middle = q[q.date==dates[resume-1]].set_index('symbol').weight.to_dict()
    raw = memberships(phase)
    for d in dates[resume:]:
        middle,_ = tail.at_date(series,d,raw[d],middle,nets)
        assert middle==q[q.date==d].set_index('symbol').weight.to_dict()
    position = pd.read_parquet(KIT/f'{phase}_positions.parquet',filters=[('arm','=','SPLIT'),('scenario','=','100')])
    pf = position.groupby(['date','side']).target.sum().unstack().reindex(dates).fillna(0.)
    assert set(pf.columns)=={-1,1} and len(position.date.unique())==(140 if phase=='validation' else 302)
    tags = np.where(pf[1]+pf[-1]<1.e-12,'cash',np.where(pf[1]<1.e-12,'short',
                    np.where(pf[-1]<1.e-12,'long','protected')))
    state = pd.Series(tags,index=dates).shift(1,fill_value='initial')
    z = q.copy()
    z['error'] = np.abs(z.weight-ref.desired.to_numpy())
    z['shift'] = np.abs(z.weight-z.reset)
    by = z.groupby('date').agg(weight_sum=('weight','sum'),usable=('usable','sum'),max_error=('error','max'),
                fixed=('unchanged','sum'),constrained=('boundary','sum'),retained=('prior_overlap','first'),
                move=('shift','sum'))
    by['move'] *= .5
    by['after'] = state
    by['phase'] = phase
    assert len(by)==len(dates)
    np.testing.assert_allclose(by.weight_sum,1.,atol=1.e-12,rtol=0.)
    return by.reset_index(),dict(rows=len(z),max_error=float(z.error.max()),different=int(z.error.gt(1.e-12).sum()),
        dates=len(dates),restart=len(dates)-resume,shifted=int(by.move.gt(1.e-12).sum()),
        usable=int(by.usable.sum()),same=int(by.fixed.sum()),bounded=int(by.constrained.sum()))


def report():
    assert all(sha(OUT/f)==h for f,h in read(OUT/'lock.json').items())
    series,nets = load(),tail.models(TRAIN)
    checks,tables = {},[]
    for p in PHASES:
        data = pd.read_parquet(OUT/f'{p}_long.parquet')
        a,checks[p] = validate(p,data,series,nets)
        tables.append(a)
    all_weeks = pd.concat(tables,ignore_index=True)
    assert len(all_weeks)==455 and all_weeks.date.is_unique
    save(OUT/'calendar.parquet',all_weeks)
    success = all(v['max_error']<=1.e-12 for v in checks.values())
    files = audit.fixed.stamp()
    files['calendar.npz'] = sha(OUT/'calendar.npz')
    save(OUT/'summary.json',dict(accepted=success,checks=checks,files=files))
    print('matched all weights',success,flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(preflight=['ready.json','calendar.npz'],seal=['validation_long.parquet',
                      'continuous_long.parquet','lock.json'],report=['calendar.parquet','summary.json'])
        needs = [read(audit.run(k)/'jobs.json')[-1]['id'] for k in
                  ('day_root','december_book','pair_kit','q1_december','sleeve_attribution')]
        needs.extend(read(p/'jobs.json')[-1]['id'] for p in (TRAIN,book.PURE))
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,
                deps=audit.fixed.deps()+[Path(audit.__file__),Path(tail.__file__)])
    else:
        dict(preflight=preflight,seal=seal,report=report)[cmd]()
