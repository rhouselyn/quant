"""Rebuild inputs and positions independently of the strategy comparison notebooks."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

import hybrid_decision as policy
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import run_sleeve_factorial as parent
from hybrid_persistent import O, OUT, ROOT, read, save, sha

SNAP = O/'dataset_v2/standard_v1/snapshots/validation/weekly.parquet'
Q1 = O/'q1_december_v1/a001'
WEIGHTS = O/'side_experts_v1/a001/fit.json'
MARKET = O/'market_bar_v1/a001/context.parquet'
REPORT = ROOT/'docs/evidence'
END = pd.Timestamp('2026-11-27')
ORIGINAL = pd.Timestamp('2026-10-09')
PHASES = ('validation','continuous')
REFERENCE = ('BASE','TAIL','TAIL_T2','BUDGET','HALVES','BOUND')


def source(tag):
    archive = REPORT/('20261213_'+tag)
    manifest = read(archive/'manifest.json')
    return O/(tag+'_v1')/manifest['attempt']


def dependencies():
    return [next(k for k in read(REPORT/('20261213_'+tag)/'receipts.json') if k.endswith('_report'))
            for tag in ('short_disagreement','joint_budget','december_book','net_hedge','candidate_paths')]


def documents(tag,names):
    base = source(tag)
    archived = REPORT/('20261213_'+tag)
    files = read(archived/'archive.json')
    fixed_docs = ['summary.json','receipts.json','manifest.json']
    for key in fixed_docs:
        assert sha(archived/key)==files[key]
    for key in ('manifest.json','summary.json'):
        assert sha(base/key)==files[key]
    return ([archived/k for k in fixed_docs+['archive.json']]+[base/'manifest.json']+
            book.locked(base/'summary.json',*(base/k for k in names)))


def inputs():
    batches = ['validation','test']
    def both(fields):
        return [f'{p}_{field}.parquet' for p in batches for field in fields]
    files = fixed.inputs()+parent.inputs()
    files += documents('net_hedge',both(('signals','allocation','weekly')))
    files += documents('short_disagreement',both(('intents','weekly')))
    files += documents('joint_budget',both(('intents','weekly','signals'))+['choice.json'])
    files += documents('december_book',['weekly.parquet','b0.parquet','market.parquet','allocation.parquet',
            'signals.parquet','targets.parquet','execution.parquet','lock.json','execution.json'])
    files += book.locked(source('december_book')/'manifest.json',Q1/'raw.parquet',Q1/'hfq.parquet',
                         Q1/'snapshot/weekly.parquet')
    files += book.locked(source('net_hedge')/'manifest.json',WEIGHTS,MARKET,SNAP)
    return files


def policies():
    x = source('joint_budget')
    selected = read(x/'choice.json')['selected']
    assert selected==read(x/'summary.json')['selected'] and set(selected)<={'JOINT','LINK'}
    return [*REFERENCE,*selected]


def read_context(phase):
    def shorts(f):
        return f[f.side.eq(-1)].groupby('date').symbol.agg(list).to_dict()
    if phase=='validation':
        (r,b),active = parent.rosters('validation')
        x = pd.read_parquet(source('net_hedge')/'validation_signals.parquet').set_index('date')
        assert x.active.equals(active) and x.index.equals(active.index)
        assert x.old_long.equals(book.legacy(active.index,phase).gt(0))
        long = r[r.side==1][book.KEY+['tail']]
        short,alt = shorts(r),shorts(b)
        bars,path = MARKET,SNAP
    else:
        dec = source('december_book')
        def past(name):
            return pd.read_parquet(dec/f'{name}.parquet',filters=[('date','<=',END)])
        x = past('signals').set_index('date')
        assert x.index[-1]==END and len(x)==302 and x.index[294]==ORIGINAL
        assert x.old_long.equals(x.fixed_5.gt(0))
        active = pd.Series(True,index=x.index)
        long = past('b0')[book.KEY+['tail']]
        t = past('targets')
        short,alt = shorts(t[t.arm.eq('BASE')]),shorts(t[t.arm.eq('T2')])
        bars,path = dec/'market.parquet',Q1/'snapshot/weekly.parquet'
    assert not long.duplicated(book.KEY).any() and active.index.is_unique
    assert long.groupby('date').size().reindex(x.index).eq(20).all()
    assert set(short)==set(alt)==set(x[active].index)
    return x,active,long,short,alt,bars,path


def price_model(bars,path,x,days):
    model = read(WEIGHTS)
    assert pd.Timestamp(model['last_available'])<pd.Timestamp('2018-01-01',tz='Asia/Shanghai')
    order = model['bars']
    fields = list(dict.fromkeys(order+['bar_ret20','bar_ret60']))
    history = pd.read_parquet(bars,columns=fields).sort_index()
    history['stamp'] = history.index
    rows = history.reindex(days,method='ffill',tolerance=pd.Timedelta(days=14))
    assert (rows.stamp<=days).all()
    trend = rows.bar_ret20/20.+rows.bar_ret60/60.
    np.testing.assert_allclose(trend,x.loc[days,'trend'],rtol=0,atol=1e-12)
    z = np.clip((rows[order].to_numpy()-model['scaling']['median'])/model['scaling']['scale'],-5,5)
    head = model['heads']['PROB']
    logit = np.column_stack([z,np.maximum(z,0.)])@head['coef']+head['bias']
    p = np.where(np.isfinite(logit),1./(1.+np.exp(-np.clip(logit,-60.,60.))),head['prior'])
    np.testing.assert_allclose(p,x.loc[days,'p_up'],atol=1e-12,rtol=0)
    factors = model['features']
    data = pd.read_parquet(path,columns=book.KEY+factors+['observed'],filters=[('date','in',days.tolist())])
    y = data.loc[data.observed].set_index(book.KEY,verify_integrity=True)[factors].sort_index()
    y = y.replace([np.inf,-np.inf],np.nan)
    rank = (2*y.groupby(level=0).rank(pct=True)-1.).fillna(0.)
    central = np.array([model['down'],model['up']])
    terms = rank.to_numpy()@np.asarray(model['slopes']).T+central
    values = pd.DataFrame(terms,index=rank.index,columns=['down','up'])
    return pd.Series(p,index=days),trend,values,central


def observations(phase,stop=None):
    x,active,long,short,alt,bars,path = read_context(phase)
    if stop is not None:
        x,active = x.loc[:stop],active.loc[:stop]
    days = active.index[active]
    p,trend,estimates,prior = price_model(bars,path,x,days)
    books = {d:g.set_index('symbol')['tail'].to_dict() for d,g in long.groupby('date')}
    seq = []
    unknown = 0
    for d,use in active.items():
        stamp = str(d.date())
        if not use:
            seq.append(policy.Observation(stamp,False,False,{},[],[],.5,0.,{}))
            continue
        symbols = sorted(set(books[d])|set(short[d])|set(alt[d]))
        vals = estimates.loc[d].reindex(symbols)
        unknown += int(vals.down.isna().sum())
        vals = vals.fillna(dict(zip(vals.columns,prior)))
        forecast = {s:(float(lo),float(hi)) for s,lo,hi in vals.itertuples(name=None)}
        seq.append(policy.Observation(stamp,True,bool(x.loc[d,'old_long']),books[d],
            short[d],alt[d],float(p[d]),float(trend[d]),forecast))
    return seq,unknown


def save_inputs(phase,seq):
    path = OUT/f'{phase}_observations.jsonl'
    tmp = path.with_suffix('.part')
    with tmp.open('w',encoding='utf8',newline='\n') as f:
        for obs in seq:
            f.write(json.dumps(asdict(obs),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    tmp.replace(path)
    return sha(path)


def read_inputs(phase):
    lines = (OUT/f'{phase}_observations.jsonl').read_text(encoding='utf8').splitlines()
    return [policy.Observation(**json.loads(s)) for s in lines]


def compact(seq,arms):
    rows,intents = [],[]
    for d in policy.replay(seq,arms):
        t = pd.Timestamp(d.date)
        holdings = [[side,name,weight] for (side,name),weight in sorted(d.orders.items())]
        rows.append(dict(date=t,arm=d.policy,**d.facts,
                    orders=json.dumps(holdings,separators=(',',':'),allow_nan=False)))
        intents.extend((t,d.policy,*item) for item in holdings)
    decisions = pd.DataFrame(rows)
    intent = pd.DataFrame(intents,columns=['date','arm','side','symbol','target'])
    assert not intent.duplicated(book.KEY+['arm','side']).any()
    return decisions,intent


def compare(actual,control):
    key = ['date','symbol','side']
    a = actual.set_index(key,verify_integrity=True).target
    b = control.set_index(key,verify_integrity=True).target
    x,y = a.align(b,join='outer',fill_value=0.)
    np.testing.assert_allclose(x,y,atol=1.e-10,rtol=0.)
    return float((x-y).abs().max())


def proof(phase,arms,intents,decisions):
    sub = 'validation' if phase=='validation' else 'test'
    old = pd.read_parquet(source('short_disagreement')/f'{sub}_intents.parquet')
    ref = pd.read_parquet(source('joint_budget')/f'{sub}_intents.parquet')
    stats = {}
    for k in arms:
        data = intents[intents.arm.eq(k)]
        x = data[data.date<=ORIGINAL]
        if k in old.columns:
            target = old[book.KEY+['side',k]].rename(columns={k:'target'})
        else:
            target = ref[ref.arm.eq(k)]
        assert not target.empty
        stats[k] = compare(x,target)
    if phase=='continuous':
        parent_data = pd.read_parquet(source('december_book')/'targets.parquet',filters=[('date','<=',END)])
        for k in ('BASE','TAIL','TAIL_T2'):
            stats[k+'_extended'] = compare(intents[intents.arm.eq(k)],parent_data[parent_data.arm.eq(k)])
    signals = pd.read_parquet(source('net_hedge')/f'{sub}_signals.parquet').set_index('date')
    a = decisions[decisions.arm.eq('BOUND')&decisions.active&(decisions.date<=ORIGINAL)].set_index('date')
    b = signals[signals.active]
    assert a.index.equals(b.index)
    for k in ('fast','slow','worst','hedge','turn','benefit','risk','fee','adverse_gain'):
        col = k if k in ('fast','slow','worst') else 'BOUND_'+k
        np.testing.assert_allclose(a[k],b[col],atol=1.e-10,rtol=0)
        stats['signal_'+k] = float((a[k]-b[col]).abs().max())
    return stats


def commit(phase):
    arms = policies()
    bank,dropped = observations(phase)
    end = bank[len(bank)//2].date
    first,_ = observations(phase,pd.Timestamp(end))
    assert len(first)==len(bank)//2+1
    for a,b in zip(first,bank):
        assert a.date==b.date and a.p6==b.p6 and a.t2==b.t2 and a.b0==b.b0
        if not a.active:
            continue
        assert abs(a.probability_up-b.probability_up)<1.e-12 and abs(a.trend-b.trend)<1.e-12
        assert a.forecasts.keys()==b.forecasts.keys()
        np.testing.assert_allclose(list(a.forecasts.values()),list(b.forecasts.values()),rtol=0,atol=1.e-12)
    obs = save_inputs(phase,bank)
    ds,w = compact(read_inputs(phase),arms)
    proofs = proof(phase,arms,w,ds)
    lock = {f'{phase}_observations.jsonl':obs}
    for k,data in [('decisions',ds),('intents',w)]:
        f = OUT/f'{phase}_{k}.parquet'
        save(f,data)
        lock[f.name] = sha(f)
    save(OUT/f'{phase}_lock.json',dict(arms=arms,fingerprints=lock,unknown=dropped,
                                        tests=proofs,days=len(bank)))
    print('policy checked',phase,arms,max(proofs.values()),flush=True)


def frozen(phase):
    stamp = read(OUT/f'{phase}_lock.json')
    assert all(sha(OUT/key)==value for key,value in stamp['fingerprints'].items())
    frames = compact(read_inputs(phase),stamp['arms'])
    for k,f in zip(('decisions','intents'),frames):
        pd.testing.assert_frame_equal(f,pd.read_parquet(OUT/f'{phase}_{k}.parquet'),check_exact=True)
    return frames
