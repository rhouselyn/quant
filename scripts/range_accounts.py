"""Extend the full set admitted by a signed ROOT improvement verdict."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import supplement_accounts as common
from hybrid_persistent import OUT,ROOT,read,save,sha,publish

a,book = common.a,common.book
GROUP = 'range'
STUDY = 'range_vote'
EXTRA = ['RANGE','R1','R4','R5','RM']
common.SERIES[GROUP] = (STUDY,tuple(EXTRA))
ARMS = [*common.CONTROLS,*EXTRA]


def sources(n):
    assert n in (302,303)
    if n==303:
        assert pd.Timestamp.now(tz='Asia/Shanghai')>=a.READY
    gate = read(a.folder(STUDY)/'summary.json')
    assert gate['improved']==gate['selected']==EXTRA
    assert all(gate[k+'_verdict'][arm]['improved'] for k in a.fixed.PHASES for arm in EXTRA)
    spec = dict(arms=ARMS,head='ROOT',extra=[],supplement=EXTRA,group=GROUP,study=STUDY)
    paths,needs = [],[]
    def require(tag,names):
        paths.extend(a.signed(tag,names))
        paths.append(ROOT/f'docs/research_20261214_{tag}_results.md')
        needs.append(tag+'_'+a.run(tag).name+'_report')
    for tag in ('december_lock',GROUP+'_lock'):
        require(tag,['locked.json'])
        h = read(a.run(tag)/'summary.json')
        assert h['days']==304 and h['before_label'] and pd.Timestamp(h['created'])<a.READY
        p = a.run(tag)/'sealed/targets.parquet'
        assert sha(p)==a.sealed_sha(h)
        paths.append(p)
    deps = {STUDY:set(),common.panel(n):{'execution.json','execution.parquet'}}
    for arm in ARMS:
        tag,stage,count = common.parent(GROUP,n,arm)
        deps.setdefault(tag,set()).update([f'{stage}_weekly.parquet',*[f'{stage}_{arm}_{fee}.parquet'
                                                        for fee,_ in book.COSTS]])
    for tag,keys in deps.items():
        require(tag,sorted(keys))
    if n==303:
        prior = a.run(common.batch(GROUP,302))
        assert read(prior/'summary.json')['spec']==spec
        for module in (common,sys.modules[__name__]):
            p = Path(module.__file__)
            assert sha(prior/'source'/p.name)==sha(p)
    data = 'q1_close' if n==303 else 'q1_december'
    paths.extend(a.signed(data,data=True))
    paths.extend(book.locked(a.run('december_book')/'manifest.json',a.marks.CAL))
    needs.append(data+'_'+a.run(data).name+'_verify')
    for tag,modules in [(common.panel(n),(a,common.audit,book,a.marks,a.fixed)),('plain_extension',(common,))]:
        manifest = read(a.run(tag)/'manifest.json')['files']
        for module in modules:
            p = Path(module.__file__)
            src = a.run(tag)/'source'/p.name
            assert sha(src)==sha(p)==manifest[str(src)]
            paths.append(src)
    return spec,list(dict.fromkeys(paths)),list(dict.fromkeys(needs))


def preflight(n):
    spec,_,_ = sources(n)
    tables,checks = [],{}
    for tag,names in [('december_lock',common.CONTROLS),(GROUP+'_lock',EXTRA)]:
        src = a.run(tag)
        lock = read(src/'summary.json')
        raw = pd.read_parquet(src/'sealed/targets.parquet',filters=[('date','<=',a.END[n]),('arm','in',list(names))])
        assert raw.date.max()==a.END[n] and set(raw.arm)==set(names)
        for k,g in raw.groupby('arm'):
            checks[k] = common.digest(g)
            assert checks[k]==lock['targets'][k][str(n)]
        tables.append(raw)
    positions = pd.concat(tables,ignore_index=True)
    assert not positions.duplicated(common.KEYS).any() and positions.target.gt(0.).all()
    totals = positions.groupby(['date','arm']).target.sum().unstack()
    assert len(totals)==n and set(totals)==set(ARMS)
    np.testing.assert_allclose(totals.to_numpy(),1.,atol=1.e-12,rtol=0.)
    path = a.run(common.panel(n))/'execution.parquet'
    assert sha(path)==read(path.with_name('execution.json'))['price']
    market = pd.read_parquet(path)
    t = book.Tape(market,pd.DatetimeIndex(totals.index))
    assert len(market)==580*n and t.schedule.exit_at.iloc[-1].strftime('%Y-%m-%d')==a.EXIT[n]
    assert market.label_available_at.dropna().max()<=pd.Timestamp.now(tz='Asia/Shanghai')
    save(OUT/'positions.parquet',positions)
    save(OUT/'ready.json',dict(arms=ARMS,spec=spec,n=n,checks=checks,panel=sha(path),
         positions=sha(OUT/'positions.parquet'),path_test=a.fixed.review.check()))
    print('checked maturity, account roster and original hashes',n,flush=True)


def main(entry,n):
    tag = common.batch(GROUP,n)
    stage = sys.argv[1]
    assert entry.stem=='run_'+tag
    if stage=='publish':
        _,paths,needs = sources(n)
        steps = dict(preflight=['positions.parquet','ready.json'],settle=['continuous_weekly.parquet','weekly_check.json'],
                    prices=['marks.json',*[f'continuous_{key}_{fee}.parquet' for key in ARMS for fee,_ in book.COSTS]],
                    audit=['continuous_intervals.parquet','continuous_years.parquet','audit.json'],report=['summary.json'])
        publish(entry,sys.argv[2],lambda:paths,steps,needs,protocol=ROOT/f'docs/research_20261214_{tag}_protocol.md',
                deps=a.fixed.deps()+[Path(m.__file__) for m in (a,common.audit,common)]+[Path(__file__)])
    elif stage in ('prices','settle'):
        dict(prices=common.prices,settle=common.settle)[stage](GROUP,n)
    else:
        dict(preflight=preflight,audit=common.audit.audit,report=common.audit.report)[stage](n)
