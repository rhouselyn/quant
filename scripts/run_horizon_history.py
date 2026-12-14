"""Apply the single locked validation winner to the exposed historical window."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import run_horizon_mandate as mandate
import run_scenario_budget as scenario
from hybrid_persistent import O, OUT, ROOT, publish, read, save, sha

PRIOR = O/'horizon_mandate_v1/a001'
SCENARIO = O/'scenario_budget_v1/a001'
ACCEPTANCE = ROOT/'docs/evidence/20261204_b0_long_transfer/acceptance.json'
SNAP = O/'dataset_v2/standard_v1/snapshots/history/weekly.parquet'


def selected():
    summary = read(PRIOR/'summary.json')
    arm = summary['selected']
    assert arm in summary['qualified'] and mandate.eligible(summary['metrics'],arm)
    return arm


def inputs():
    selected()
    old = ROOT/'docs/evidence/20261213_horizon_mandate/summary.json'
    assert sha(old)==sha(PRIOR/'summary.json')
    files = book.sources('test')+[PRIOR/'summary.json',old,ACCEPTANCE]
    files += book.locked(PRIOR/'manifest.json',*(PRIOR/'source'/f for f in
        ('hybrid_portfolio.py','run_horizon_mandate.py','hybrid_persistent.py')))
    files += book.locked(SCENARIO/'manifest.json',SCENARIO/'source/run_scenario_budget.py',
                         scenario.EXPERT/'fit.json',scenario.CONTEXT)
    files += book.locked(scenario.EXPERT/'manifest.json',SNAP)
    for p in [Path(book.__file__),Path(mandate.__file__),Path(__file__).with_name('hybrid_persistent.py')]:
        assert sha(p)==sha(PRIOR/'source'/p.name)
    assert sha(Path(scenario.__file__))==sha(SCENARIO/'source/run_scenario_budget.py')
    return files


def decisions():
    arm = selected()
    scenario.SNAPSHOT = SNAP
    r,active = book.roster('test')
    assert active.all() and active.index[0]==pd.Timestamp('2021-01-08') and active.index[-1]==pd.Timestamp('2026-10-09')
    s = scenario.forecast(r,active.index)
    x = mandate.independent(r,active,s)
    z = book.legacy(active.index,'test')
    a = mandate.portfolio(x,active,z,arms=['BASE','TAIL',arm])
    return r,a,x.join(s).assign(old_long=z.gt(0)).reset_index()


def preflight():
    r,a,x = decisions()
    dates = x.date.iloc[:12]
    tape = book.Tape(pd.read_parquet(book.frame_path('test')),dates)
    checks = {}
    for k,g in a[a.date.isin(dates)].groupby('arm'):
        d = book.orders(r[r.date.isin(dates)],g)
        target = tape.dense(d)
        for fee,rate in book.COSTS:
            checks[k+str(fee)] = book.assert_same(tape.replay(target,fee,rate),tape.bridge(d,fee,rate))
    save(OUT/'ready.json',dict(checks=checks,selected=selected(),parent=sha(PRIOR/'summary.json')))
    save(OUT/'smoke.parquet',a)
    print('preflight',checks,flush=True)


def plan():
    _,a,x = decisions()
    pd.testing.assert_frame_equal(a,pd.read_parquet(OUT/'smoke.parquet'),check_exact=True)
    save(OUT/'allocation.parquet',a)
    save(OUT/'signals.parquet',x)
    save(OUT/'lock.json',{p:sha(OUT/p) for p in ('allocation.parquet','signals.parquet')})
    print('replay lock',selected(),flush=True)


def history():
    assert all(sha(OUT/k)==v for k,v in read(OUT/'lock.json').items())
    a = pd.read_parquet(OUT/'allocation.parquet')
    assert set(a.arm)=={'BASE','TAIL',selected()}
    w,checks = book.settlement(a,'test',bridge=True)
    results = book.compare(w)
    for record in read(ACCEPTANCE)['metrics']:
        if record['phase']=='test' and record['arm']=='LONG_WEIGHTS':
            period = 'early' if record['period']=='through2025' else 'all'
            r = next(r for r in results if r['arm']=='TAIL' and r['fee']==record['fee'] and r['period']==period)
            np.testing.assert_allclose([r['cagr'],r['bp'],r['dd'],r['sharpe']],
                [record['cagr'],record['weekly_bps'],record['max_drawdown'],record['sharpe']],atol=1e-10,rtol=0)
    save(OUT/'weekly.parquet',w)
    save(OUT/'checks.json',checks)
    print('all three 295-week accounts passed',flush=True)


def report():
    rows = book.compare(pd.read_parquet(OUT/'weekly.parquet'))
    tab = {(r['arm'],r['fee'],r['period']):r for r in rows}
    k = selected()
    gains = {}
    for fee,_ in book.COSTS:
        a,b = tab[k,fee,'all'],tab['BASE',fee,'all']
        gains[fee] = bool(a['delta']>0 and a['sharpe']>b['sharpe'] and a['dd']<b['dd']
                          and a['cagr']>b['cagr'] and tab[k,fee,'early']['cagr']>tab['BASE',fee,'early']['cagr'])
    save(OUT/'summary.json',dict(selected=k,metrics=rows,historical_checks=gains,
         validation_strict=k in read(PRIOR/'summary.json')['strict'],
         files={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                and p.name not in ('summary.json','jobs.json','manifest.json')}))
    print(k,gains,flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(__file__),sys.argv[2],inputs,
            dict(preflight=['ready.json','smoke.parquet'],plan=['allocation.parquet','signals.parquet','lock.json'],
                 history=['weekly.parquet','checks.json'],report=['summary.json']),
            ['horizon_mandate_a001_report','hybrid_benchmark_a001_test','hybrid_weight_bridge_a001_history'],
            deps=[Path(book.__file__),Path(mandate.__file__),Path(scenario.__file__),book.PARENT],
            protocol=mandate.PROTOCOL)
    else:
        {'preflight':preflight,'plan':plan,'history':history,'report':report}[stage]()
