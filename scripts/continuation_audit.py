"""Validate both net accounts and within-week risks on the calendar that was actually observed."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import continuation_account as accounts
from hybrid_persistent import OUT,ROOT,read,save,sha,cached,publish

book,review = accounts.book,accounts.fixed.review


def blocks(w,metrics):
    original = {(r['arm'],r['fee']):r for r in metrics if r['period']=='all'}
    daily = read(OUT/'marks.json')['files']
    dates = w[['date','entry_at','exit_at']].drop_duplicates().sort_values('date')
    assert dates.date.is_unique and len(dates) in (302,303)
    np.testing.assert_array_equal(dates.exit_at.iloc[:-1],dates.entry_at.iloc[1:])
    days = (dates.exit_at-dates.entry_at).dt.total_seconds().to_numpy()/86400
    f = w.pivot(index='date',columns=['arm','fee'],values='net').sort_index()
    assert f.notna().all().all() and set(f)==set(original)
    out = {}
    for k in f:
        arm,fee = k
        source = OUT/f'continuous_{arm}_{fee}.parquet'
        assert sha(source)==daily[source.name]
        parts = review.blocks(pd.read_parquet(source),f.index)
        np.testing.assert_allclose(parts[:,2]-1.,f[k],atol=1.e-12,rtol=0.)
        actual = review.pairs.statistics(f[k].to_numpy()[None,:],days[None,:])[0]
        np.testing.assert_allclose(actual,[original[k][name] for name in review.pairs.BASIC],atol=1e-12,rtol=0)
        out[k] = parts
    return f,days,original,out


def audit(n):
    w = accounts.ledger()
    spec = read(OUT/'ready.json')['spec']
    f,days,items,parts = blocks(w,book.compare(w))
    assert len(f)==n
    compare = [(k,b) for k in spec['arms'] for b in ('BASE','TAIL') if k!=b]
    for k in spec['extra']:
        compare.extend([(k,accounts.PEER[k]),(k,spec['head'])])
    pairs = list(dict.fromkeys(compare))
    bands = []
    for length in (4,8,13):
        bands.append(cached(OUT/f'continuous_{length}.parquet',
              lambda:review.sample(parts,f,days,items,length,pairs)))
    panel = pd.concat(bands,ignore_index=True).assign(phase='continuous')
    assert len(panel)==len(pairs)*6 and (panel.joint_daily<=panel.joint).all()
    save(OUT/'continuous_intervals.parquet',panel)
    save(OUT/'continuous_years.parquet',review.leave_out(f,days,pairs).assign(phase='continuous'))
    save(OUT/'audit.json',dict(bands=sha(OUT/'continuous_intervals.parquet'),
         deletions=sha(OUT/'continuous_years.parquet')))
    print(n,'weeks',len(pairs),'paired comparisons',flush=True)


def subset(group):
    path = np.r_[1.,(1.+group.net.to_numpy()).cumprod()]
    return dict(weeks=len(group),compound=float(path[-1]-1.),bp=float(group.net.mean()*1.e4),
                turn=float(group.turnover.mean()),dd=float(1.-np.min(path/np.maximum.accumulate(path))),
                gross_bp=float(group.gross_ret.mean()*1.e4),trade_bp=float(group.trading_cost.mean()*1.e4),
                borrow_bp=float(group.borrow_cost.mean()*1.e4),missing=int(group.missing.sum()),
                fallback=int(group.close_fallback.sum()),long=float(group.long_w.mean()),
                short=float(group.short_w.mean()))


def verdict(marks,allmetrics,arm):
    cases = {}
    for f,_ in book.COSTS:
        row,base = (next(q for q in allmetrics if q['fee']==f and q['period']=='all' and q['arm']==k)
                    for k in (arm,'BASE'))
        union,ref = (next(q['dd'] for q in marks if q['fee']==f and q['period']=='all'
                        and not q['stress'] and q['arm']==k) for k in (arm,'BASE'))
        cases[str(f)] = dict(annual_pp=100.*(row['cagr']-base['cagr']),bp=row['bp']-base['bp'],
                      sharpe=row['sharpe']-base['sharpe'],weekly=100.*(base['dd']-row['dd']),
                      union=100.*(ref-union))
    full = all(v>1.e-10 for d in cases.values() for v in d.values())
    tolerance = all(v>=(-.03 if k=='sharpe' else -1.)-1.e-10 for d in cases.values() for k,v in d.items())
    risk = all(d['weekly']>1.e-10 and d['sharpe']>1.e-10 and d['annual_pp']>=-2.-1.e-10
               and d['union']>=2.-1.e-10 for d in cases.values())
    return dict(gaps=cases,compatible=tolerance,full=full,risk=risk,
                material=all(d['union']>=1.-1.e-10 for d in cases.values()))


def report(n):
    checks = read(OUT/'audit.json')
    for name,label in (('intervals','bands'),('years','deletions')):
        assert sha(OUT/f'continuous_{name}.parquet')==checks[label]
    w = accounts.ledger()
    cfg = read(OUT/'ready.json')['spec']
    marks = read(OUT/'marks.json')['paths']
    metrics = book.compare(w)
    d = dict(spec=cfg,checks=read(OUT/'weekly_check.json')['checks'],continuous_metrics=metrics,paths=marks,
             intervals=pd.read_parquet(OUT/'continuous_intervals.parquet').to_dict('records'),
             years=pd.read_parquet(OUT/'continuous_years.parquet').to_dict('records'))
    d['verdict'] = {k:verdict(marks,metrics,k) for k in cfg['arms'] if k!='BASE'}
    for length in ([1,6,7] if n==302 else [1,8]):
        selected = []
        for (k,fee),g in w.groupby(['arm','fee']):
            segment = g.iloc[295:301] if length==6 else g.iloc[-length:]
            assert len(segment)==length
            selected.append(dict(arm=k,fee=int(fee),**subset(segment)))
        d[f'added{length}'] = selected
    d['opportunity'] = bool(w[w.arm.eq('BASE')].long_target.iloc[-1]>.5)
    d['tail_week'] = {str(f):float(g[g.arm.eq('TAIL')].net.iloc[-1]-g[g.arm.eq('BASE')].net.iloc[-1])*1.e4
                      for f,g in w.groupby('fee')}
    if cfg['head']:
        x = w[w.fee.eq(10)].pivot(index='date',columns='arm',values='long_target')
        diff = x.BASE!=x[cfg['head']]
        d['head_change'] = dict(history=int(diff.iloc[:295].sum()),extra=int(diff.iloc[295:].sum()),
                                latest=bool(diff.iloc[-1]))
    d['last_extra_hedge'] = {}
    for k,original in [('TREND','JOINT'),('SCALED','JOINT'),('XTREND','XJOINT'),('XVOTE','XJOINT')]:
        if k in cfg['arms'] and original in cfg['arms']:
            def hedge(arm):
                a = w[w.arm.eq(arm)].iloc[-1]
                return float(min(a.long_target,a.short_target))
            d['last_extra_hedge'][k] = hedge(k)-hedge(original)
    d['files'] = accounts.fixed.stamp()
    save(OUT/'summary.json',d)
    print(n,'weeks',len(cfg['arms']),'accounts verified',flush=True)


def main(script,n):
    tag = 'candidate_extension' if n==302 else 'close_ledger'
    assert script.stem=='run_'+tag
    stage = sys.argv[1]
    if stage=='publish':
        spec,files,needs = accounts.sources(n)
        steps = dict(preflight=['ready.json'],prepare=['execution.parquet','execution.json'],
                     settle=['continuous_weekly.parquet','weekly_check.json'],prices=['marks.json',
                          *[f'continuous_{k}_{f}.parquet' for k in spec['arms'] for f,_ in book.COSTS]],
                     audit=['continuous_intervals.parquet','continuous_years.parquet','audit.json'],
                     report=['summary.json'])
        if n==303:
            steps['prepare'].append('opens.parquet')
            files.extend([ROOT/'docs/research_20261214_q1_close_results.md',
                          ROOT/'docs/research_20261214_candidate_extension_results.md'])
        protocol = ROOT/f'docs/research_20261214_{tag}_protocol.md'
        files.append(ROOT/'docs/research_20261214_december_lock_results.md')
        publish(script,sys.argv[2],lambda:files,steps,needs,protocol=protocol,
                deps=accounts.fixed.deps()+[Path(__file__),Path(accounts.__file__)])
    else:
        dict(preflight=accounts.preflight,prepare=accounts.prepare,settle=accounts.settle,
             prices=accounts.prices,audit=audit,report=report)[stage](n)
