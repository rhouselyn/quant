"""Common controls, sealed order workflow and daily/weekly accounting for new tests."""
from pathlib import Path
import numpy as np
import pandas as pd

import hybrid_path_risk as review
import hybrid_portfolio as book
from hybrid_persistent import O, OUT, ROOT, read, save, sha

NET = O/'net_hedge_v1/a002'
ADD = O/'additive_weights_v1/a001'
PRIOR = O/'candidate_paths_v1/a001'
CONTROLS = ('BASE','TAIL','REAL','BOUND')
PHASES = ('validation','test')
NEEDS = ['candidate_paths_a001_report','net_hedge_a002_report','additive_weights_a001_report',
         'daily_marks_a001_report','paired_risk_a001_report']


def parent(source,tag,fields):
    archive = ROOT/'docs/evidence'/('20261213_'+tag)
    hashes = read(archive/'archive.json')
    assert sha(archive/'summary.json')==sha(source/'summary.json')==hashes['summary.json']
    assert sha(archive/'receipts.json')==hashes['receipts.json']
    return [archive/'archive.json',archive/'summary.json',archive/'receipts.json']+book.locked(
        source/'summary.json',*(source/f'{p}_{f}.parquet' for p in PHASES for f in fields))


def inputs():
    files = review.source_files()
    files += parent(NET,'net_hedge',['weekly','allocation'])
    files += parent(ADD,'additive_weights',['weights','weekly','allocation'])
    files += parent(PRIOR,'candidate_paths',[])
    return files


def deps():
    return review.deps()+[Path(__file__)]


def baskets(phase):
    r,active = book.roster(phase)
    z = book.legacy(active.index,phase)
    assert z.notna().equals(active)
    weights = pd.read_parquet(ADD/f'{phase}_weights.parquet',columns=book.KEY+['REAL'])
    r = r.merge(weights,on=book.KEY,how='left',validate='many_to_one')
    r.loc[r.side.eq(-1),'REAL'] = r.loc[r.side.eq(-1),'equal']
    assert r.REAL.notna().all()
    a = pd.read_parquet(NET/f'{phase}_allocation.parquet')
    ref = a[a.arm=='BOUND'].set_index('date')
    assert ref.index.equals(active.index)
    inherited = (ref.long_target-z.gt(0).astype(float)).abs()
    assert inherited.le(.25+1e-12).all() and (inherited[~active]==0.).all()
    return r,active,z.gt(0),inherited


def controls(phase):
    old = pd.read_parquet(NET/f'{phase}_allocation.parquet')
    real = pd.read_parquet(ADD/f'{phase}_allocation.parquet')
    return [old[old.arm.isin(['BASE','TAIL','BOUND'])],real[real.arm=='REAL']]


def references(phase):
    return {k:ADD if k=='REAL' else NET for k in CONTROLS}


def seal(phase,arms,data):
    locked = {}
    for label,frame in data.items():
        p = OUT/f'{phase}_{label}.parquet'
        save(p,frame)
        locked[p.name] = sha(p)
    save(OUT/f'{phase}_lock.json',dict(arms=list(arms),files=locked))
    print('sealed',phase,*arms,flush=True)


def check_lock(phase,design):
    lock = read(OUT/f'{phase}_lock.json')
    assert all(sha(OUT/name)==stamp for name,stamp in lock['files'].items())
    keys = lock['arms']
    frames = design(phase,keys)
    assert set(lock['files'])=={f'{phase}_{k}.parquet' for k in frames}
    for k,v in frames.items():
        pd.testing.assert_frame_equal(v,pd.read_parquet(OUT/f'{phase}_{k}.parquet'),check_exact=True)
    return keys,frames


def replay(phase,data,refs,comparisons):
    a = data['allocation']
    dates = pd.DatetimeIndex(a.date.unique())
    assert dates.is_monotonic_increasing and len(dates)==(153 if phase=='validation' else 295)
    full = book.Tape(pd.read_parquet(book.frame_path(phase)),dates)
    start = dates[:(23 if phase=='validation' else 10)]
    prefix = book.Tape(full.raw,start)
    ledgers,errors,intents = [],{},{}
    old = {src:pd.read_parquet(src/f'{phase}_weekly.parquet') for src in set(refs.values())}
    for arm,g in data['intents'].groupby('arm',sort=False):
        signals = a[a.arm.eq(arm)]
        assert list(signals.date)==list(dates)
        intent = g.drop(columns='arm')
        intents[arm] = intent
        target = full.dense(intent)
        np.testing.assert_allclose(target.sum(2),signals[['long_target','short_target']],atol=1e-12,rtol=0)
        for fee,rate in book.COSTS:
            w = full.replay(target,fee,rate)
            if arm in refs:
                f = old[refs[arm]]
                same = f[f.arm.eq(arm)&f.fee.eq(fee)]
                errors[arm+str(fee)] = book.assert_same(w,same)
            else:
                check = prefix.bridge(intent[intent.date.isin(start)],fee,rate)
                errors[arm+str(fee)] = book.assert_same(w.iloc[:len(start)],check)
            stress = full.replay(target,fee,rate,penalty=.2)
            ledgers.append(w.assign(arm=arm,fee=fee,net_missing20=stress.net.to_numpy(),
                long_target=signals.long_target.to_numpy(),short_target=signals.short_target.to_numpy()))
        print('verified weekly',phase,arm,flush=True)
    ledger = pd.concat(ledgers,ignore_index=True)
    assert set(intents)==set(a.arm)
    save(OUT/f'{phase}_weekly.parquet',ledger)
    metrics = book.compare(ledger)
    daily = review.analyze(phase,ledger,metrics,intents,comparisons)
    daily['bridge'] = errors
    expected = {(r['arm'],r['period'],r['fee'],r['stress']):r for r in read(PRIOR/'summary.json')['paths']
                if r['phase']==phase and r['arm'] in refs}
    for r in daily['paths']:
        k = r['arm'],r['period'],r['fee'],r['stress']
        if k in expected:
            np.testing.assert_allclose(r['dd'],expected[k]['dd'],atol=1e-12,rtol=0)
    daily['metrics'] = metrics
    return daily


def stamp():
    return {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
            and p.name not in ('summary.json','jobs.json','manifest.json')}


def gather(phases):
    data = review.collect(phases)
    for phase in phases:
        p = read(OUT/f'{phase}.json')
        data[phase+'_metrics'] = p['metrics']
        data[phase+'_bridge'] = p['bridge']
        assert book.compare(pd.read_parquet(OUT/f'{phase}_weekly.parquet'))==p['metrics']
    data['files'] = stamp()
    return data
