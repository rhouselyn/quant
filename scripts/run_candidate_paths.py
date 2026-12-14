"""Apply the original mark-to-market checks to accepted accounts, without new trades."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_path_risk as review
import hybrid_portfolio as book
from hybrid_persistent import O, ROOT, OUT, publish, read, save, sha

PROTOCOL = ROOT/'docs/research_20261213_candidate_paths_protocol.md'
STUDIES = dict(net_hedge='a002',additive_weights='a001',market_state='a002',mean_policy='a001')
SOURCES = {k:O/(k+'_v1')/a for k,a in STUDIES.items()}
PRODUCERS = [f'{k}_{a}_report' for k,a in STUDIES.items()]+['daily_marks_a001_report','paired_risk_a001_report']
BOOKS = dict(net_hedge=['BASE','TAIL','BOUND'],additive_weights=['REAL','TRACE'],
             market_state=['ENCODED'],mean_policy=['BLEND'])


def inputs():
    files = review.source_files()
    for tag,s in SOURCES.items():
        root = ROOT/'docs/evidence'/('20261213_'+tag)
        assert sha(s/'summary.json')==sha(root/'summary.json')==read(root/'archive.json')['summary.json']
        assert sha(root/'receipts.json')==read(root/'archive.json')['receipts.json']
        files.extend(root/f for f in ('summary.json','archive.json','receipts.json'))
        stages = ['validation','test'] if tag in ('net_hedge','additive_weights') else ['validation']
        keys = ['weekly','allocation']+(['weights'] if tag=='additive_weights' else [])
        files.extend(book.locked(s/'summary.json',*(s/f'{p}_{f}.parquet' for p in stages for f in keys)))
        if tag in ('market_state','mean_policy'):
            assert 'test_metrics' not in read(s/'summary.json')
    return files


def approved(phase):
    r,active = book.roster(phase)
    accounts,metrics,intents = [],[],{}
    for tag,arms in BOOKS.items():
        if phase=='test' and tag in ('market_state','mean_policy'):
            continue
        s = SOURCES[tag]
        table = read(s/'summary.json')[phase+'_metrics']
        w = pd.read_parquet(s/f'{phase}_weekly.parquet')
        a = pd.read_parquet(s/f'{phase}_allocation.parquet')
        for k in arms:
            assert set(w.loc[w.arm==k,'fee'])=={10,30}
            accounts.append(w[w.arm==k])
            metrics.extend(row for row in table if row['arm']==k)
            chosen = a[a.arm==k]
            assert list(chosen.date)==list(active.index)
            own = r
            if tag=='additive_weights':
                weights = pd.read_parquet(s/f'{phase}_weights.parquet')
                own = r.merge(weights[book.KEY+[k]],on=book.KEY,how='left',validate='many_to_one')
                own['tail'] = np.where(own.side.eq(1),own[k],own.equal)
                assert own['tail'].notna().all()
            intents[k] = book.orders(own,chosen)
    ledger = pd.concat(accounts,ignore_index=True)
    assert len(intents)==(7 if phase=='validation' else 5)
    return ledger,metrics,intents


def attribute(ledger,phase):
    out = []
    for fee,_ in book.COSTS:
        subset = ledger[ledger.fee==fee].set_index('date')
        a,b = (subset[subset.arm==k] for k in ('BOUND','TAIL'))
        assert a.index.equals(b.index)
        hedge = (a.long_target-b.long_target).abs()
        assert hedge.max()<=.25+1e-12
        use = hedge>1e-12
        side = np.where(b.long_target>0,'long',np.where(b.short_target>0,'short','cash'))
        df = pd.DataFrame(dict(date=a.index,side=side,hedge=hedge,used=use,
            previously=use.shift(fill_value=False),
            gross=(a.gross_ret-b.gross_ret)*1e4,cost_saved=(b.trading_cost-a.trading_cost)*1e4,
            borrow_saved=(b.borrow_cost-a.borrow_cost)*1e4,delta=(a.net-b.net)*1e4)).reset_index(drop=True)
        np.testing.assert_allclose(df.delta,df.gross+df.cost_saved+df.borrow_saved,rtol=0,atol=1e-8)
        out.append(df.assign(fee=fee,phase=phase))
    df = pd.concat(out,ignore_index=True)
    save(OUT/f'{phase}_marginal.parquet',df)
    by_side,annual = [],[]
    for fee,g in df.groupby('fee'):
        tot = len(g)
        cols = ['gross','cost_saved','borrow_saved','delta']
        for (side,h,prev),q in g.groupby(['side','used','previously']):
            by_side.append(dict(fee=int(fee),phase=phase,side=side,protected=bool(h),previous=bool(prev),
                n=len(q),**{k:float(q[k].sum()/tot) for k in cols}))
        for y,q in g.groupby(g.date.dt.year):
            annual.append(dict(fee=int(fee),phase=phase,year=int(y),n=len(q),protected=int(q.used.sum()),
                **{k:float(q[k].sum()/tot) for k in cols},within_year_bp=float(q.delta.mean())))
        assert abs(sum(r['delta'] for r in by_side if r['fee']==fee)-g.delta.mean())<1e-8
        assert abs(sum(r['delta'] for r in annual if r['fee']==fee)-g.delta.mean())<1e-8
    return by_side,annual

def preflight():
    inputs()
    n = review.check()
    for p in ('validation','test'):
        ledger,metrics,intents = approved(p)
        review.matrix(ledger,metrics)
        for v in intents.values():
            assert not v.duplicated(book.KEY+['side']).any()
            assert v.groupby('date').target.sum().le(1+1e-12).all()
    save(OUT/'ready.json',dict(synthetic=n,approved=True))


def replay(phase):
    ledger,metrics,intents = approved(phase)
    comparisons = [(k,b) for k in intents if k not in ('BASE','TAIL') for b in ('BASE','TAIL')]
    data = review.analyze(phase,ledger,metrics,intents,comparisons)
    data['marginal'],data['annual'] = attribute(ledger,phase)
    save(OUT/f'{phase}.json',data)


def report():
    phases = ('validation','test')
    data = review.collect(phases)
    for k in ('marginal','annual'):
        data[k] = [item for phase in phases for item in read(OUT/f'{phase}.json')[k]]
    rows = {(r['phase'],r['arm'],r['fee'],r['stress']):r for r in data['paths'] if r['period']=='all'}
    status = {}
    for arm in ('BOUND','REAL','TRACE'):
        changes = {}
        for adverse in (False,True):
            delta = [(rows[p,arm,f,adverse]['dd']-rows[p,'BASE',f,adverse]['dd'])*100
                     for p in phases for f,_ in book.COSTS]
            changes['adverse' if adverse else 'normal'] = delta
        passed = read(SOURCES['net_hedge']/'summary.json')['passed'] if arm=='BOUND' else (
            read(SOURCES['additive_weights']/'summary.json')['verdict'][arm]['passed'])
        status[arm] = dict(**changes,weekly=passed,daily=bool(passed and max(changes['normal'])<-1e-10),
                           adverse_improved=max(changes['adverse'])<-1e-10)
    assert len(data['paths'])==68 and len(data['intervals'])==96 and len(data['years'])==132
    data['status'] = status
    data['files'] = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                     and p.name not in ('summary.json','jobs.json','manifest.json')}
    save(OUT/'summary.json',data)
    print('daily results',status,flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(__file__),sys.argv[2],inputs,dict(preflight=['ready.json'],
                validation=['validation.json','validation_intervals.parquet','validation_marginal.parquet','validation_years.parquet'],
                history=['test.json','test_intervals.parquet','test_marginal.parquet','test_years.parquet'],
                report=['summary.json']),PRODUCERS,deps=review.deps(),protocol=PROTOCOL)
    else:
        {'preflight':preflight,'validation':lambda:replay('validation'),
         'history':lambda:replay('test'),'report':report}[stage]()

