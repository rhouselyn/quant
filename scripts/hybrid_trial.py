"""Precommit dated portfolios before settlement. No test-account plan before the validation gate."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
from hybrid_persistent import O, OUT, ROOT, publish, read, save, sha

PARENT = O/'sleeve_factorial_v1/a001'
PHASES = ('validation','test')


def inputs():
    archive = ROOT/'docs/evidence/20261213_sleeve_factorial/summary.json'
    assert sha(archive)==sha(PARENT/'summary.json')
    files = [archive]
    for phase in PHASES:
        files += book.sources(phase)+book.locked(PARENT/'summary.json',PARENT/f'{phase}_weekly.parquet')
    return files


def commit(phase,model,arms):
    a,x = model.make(phase,arms)
    r,active = book.roster(phase)
    assert set(a.arm)==set(arms) and list(x.date)==list(active.index)
    assert set(arms).isdisjoint(['BASE','TAIL'])
    z = book.legacy(active.index,phase)
    assert z.notna().equals(active)
    ref = [book.decision(k,active,z.gt(0),kind) for k,kind in [('BASE','equal'),('TAIL','tail')]]
    a = pd.concat([*ref,a],ignore_index=True)
    for k,g in a.groupby('arm'):
        assert list(g.date)==list(active.index)
        assert (g.loc[~active.to_numpy(),['long_target','short_target']]==0).all().all()
        assert (g.long_target+g.short_target<=1.+1e-12).all()
    lock = dict(arms=list(arms),files={'fit.json':sha(OUT/'fit.json')})
    for key,v in [('allocation',a),('signals',x)]:
        p = OUT/f'{phase}_{key}.parquet'
        save(p,v)
        lock['files'][p.name] = sha(p)
    save(OUT/f'{phase}_lock.json',lock)
    print(phase,'locked',list(arms),flush=True)


def fullwin(t,k,f,p,ref='BASE'):
    a,b = t[k,f,p],t[ref,f,p]
    return a['bp']>b['bp'] and a['cagr']>b['cagr'] and a['sharpe']>b['sharpe'] and a['dd']<b['dd']


def valid(t,k):
    return all(fullwin(t,k,f,'all') and min(t[k,f,y]['delta'] for y in ('early','2020'))>0 for f,_ in book.COSTS)


def replay(phase,model):
    lock = read(OUT/f'{phase}_lock.json')
    assert all(sha(OUT/k)==v for k,v in lock['files'].items())
    a = pd.read_parquet(OUT/f'{phase}_allocation.parquet')
    repeat,x = model.make(phase,lock['arms'])
    pd.testing.assert_frame_equal(x,pd.read_parquet(OUT/f'{phase}_signals.parquet'),check_exact=True)
    pd.testing.assert_frame_equal(repeat.reset_index(drop=True),a[a.arm.isin(lock['arms'])].reset_index(drop=True),
                                  check_exact=True)
    r,active = book.roster(phase)
    dates = active.index[:(23 if phase=='validation' else 8)]
    tape = book.Tape(pd.read_parquet(book.frame_path(phase)),dates)
    checks = {}
    for k,g in a[a.date.isin(dates)].groupby('arm'):
        d = book.orders(r[r.date.isin(dates)],g)
        for f,rate in book.COSTS:
            checks[k+str(f)] = book.assert_same(tape.replay(tape.dense(d),f,rate),tape.bridge(d,f,rate))
    w,err = book.settlement(a,phase)
    prev = pd.read_parquet(PARENT/f'{phase}_weekly.parquet')
    for k in ['BASE','TAIL']:
        for f,_ in book.COSTS:
            mask = lambda g: g[g.arm.eq(k)&g.fee.eq(f)]
            err[k+str(f)] = book.assert_same(mask(w),mask(prev))
    save(OUT/f'{phase}_weekly.parquet',w)
    save(OUT/f'{phase}_checks.json',dict(bridge=checks,parent=err))
    if phase=='validation':
        t = {(r['arm'],r['fee'],r['period']):r for r in book.compare(w)}
        qualified = [k for k in model.CANDIDATES if model.gate(t,k)] if hasattr(model,'gate') else [
                    k for k in model.CANDIDATES if valid(t,k)]
        save(OUT/'choice.json',dict(selected=next(iter(qualified),None),qualified=qualified,
             validation_lock=sha(OUT/'validation_lock.json'),validation_ledger=sha(OUT/'validation_weekly.parquet')))
        print('qualified',qualified,flush=True)


def eligible():
    c = read(OUT/'choice.json')
    assert c['validation_lock']==sha(OUT/'validation_lock.json') and c['validation_ledger']==sha(OUT/'validation_weekly.parquet')
    return c['selected']


def conditional(model):
    k = eligible()
    if k:
        commit('test',model,[k])
    else:
        save(OUT/'test_lock.json',dict(skipped=True))
        print('validation gate closed',flush=True)


def history(model):
    k = eligible()
    if not k:
        assert read(OUT/'test_lock.json')==dict(skipped=True)
        save(OUT/'test_checks.json',dict(skipped=True))
        print('test untouched',flush=True)
    else:
        assert read(OUT/'test_lock.json')['arms']==[k]
        replay('test',model)

def report():
    data = read(OUT/'choice.json')
    k = eligible()
    stable = True
    for phase in PHASES:
        if phase=='test' and not k:
            assert read(OUT/'test_checks.json')['skipped'] and not (OUT/'test_weekly.parquet').exists()
            continue
        rows = book.compare(pd.read_parquet(OUT/f'{phase}_weekly.parquet'))
        data[phase+'_metrics'] = rows
        tab = {(r['arm'],r['fee'],r['period']):r for r in rows}
        if k:
            stable &= all(tab[k,f,'all']['ci'][0]>0 and tab[k,f,'all']['trim']['10']>0 for f,_ in book.COSTS)
            if phase=='test':
                data['passed'] = all(fullwin(tab,k,f,p) for p in ['all','early'] for f,_ in book.COSTS)
                data['vs_tail'] = all(fullwin(tab,k,f,'all','TAIL') for f,_ in book.COSTS)
                data['robust'] = data['passed'] and stable
        print('verified',phase,len(rows),flush=True)
    data['files'] = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                     and p.name not in ('summary.json','jobs.json','manifest.json')}
    save(OUT/'summary.json',data)


def run(model):
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(model.__file__),sys.argv[2],lambda:inputs()+model.inputs(),
               dict(preflight=['ready.json'],fit=['fit.json'],plan=['validation_allocation.parquet',
               'validation_signals.parquet','validation_lock.json'],validation=['validation_weekly.parquet',
               'validation_checks.json','choice.json'],conditional=['test_lock.json'],history=['test_checks.json'],
               report=['summary.json']),book.PRODUCERS+['sleeve_factorial_a001_report',*model.NEEDS],
               deps=[Path(__file__),Path(book.__file__),book.PARENT,*getattr(model,'DEPS',[])],
               protocol=model.PROTOCOL,packages=getattr(model,'PACKAGES',()))
    else:
        {'preflight':model.preflight,'fit':model.fit,'plan':lambda:commit('validation',model,model.ARMS),
         'validation':lambda:replay('validation',model),'conditional':lambda:conditional(model),
         'history':lambda:history(model),'report':report}[stage]()

