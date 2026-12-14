"""Bound active weight relative to the original P6 short, per eligible week."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import run_sleeve_factorial as parent
from hybrid_persistent import O, OUT, ROOT, publish, read, save, sha

SOURCE = O/'sleeve_factorial_v1/a001'
PHASES = ('validation','test')
REFS = ['BASE','TAIL','TAIL_T2']
ARMS = REFS+['BUDGET','HALVES']


def inputs():
    files = parent.inputs()
    archive = ROOT/'docs/evidence/20261213_sleeve_factorial'
    checksum = read(archive/'archive.json')['summary.json']
    assert sha(SOURCE/'summary.json') == sha(archive/'summary.json') == checksum
    files += [archive/'summary.json',archive/'archive.json']
    return files+book.locked(SOURCE/'summary.json', *(
        SOURCE/f'{phase}_{suffix}.parquet' for phase in PHASES for suffix in ('weekly','allocation')))


def union(a, b):
    assert len(a)==len(b)==10 and len(set(a))==len(set(b))==10
    a,b = set(a),set(b)
    k = len(b-a)
    theta = min(.5,1/k) if k else 0.
    weights = {}
    for s in sorted(a|b):
        old,new = float(s in a)/10,float(s in b)/10
        weights[s] = (old,old,new,(1-theta)*old+theta*new,(old+new)*.5)
    w = np.array(list(weights.values()))
    assert w.max()<=.1+1e-15 and w.min()>=0
    np.testing.assert_allclose(w.sum(0),1,atol=1e-14,rtol=0)
    np.testing.assert_allclose(.5*np.abs(w-w[:,0:1]).sum(0),[0,0,k/10,min(.10,k*.05),k*.05],
                               atol=1e-14,rtol=0)
    return weights,k,theta

def design(phase):
    (a,b),active = parent.rosters(phase)
    sign = book.legacy(active.index,phase)
    assert active.equals(sign.notna())
    def shorts(g):
        return g[g.side==-1].groupby('date').symbol.agg(tuple).to_dict()
    old,new = map(shorts,(a,b))
    singles = a[a.side==1][['date','symbol','side','equal','tail']].copy()
    assert not singles.duplicated(book.KEY).any()
    long = singles[['date','symbol','side']].copy()
    for arm in ARMS:
        long[arm] = singles['equal' if arm=='BASE' else 'tail']*singles.date.map(sign).gt(0)
    shorts_by_date, decisions = [], []
    for date in active.index:
        isshort = active[date] and sign[date]<=0
        w,k,theta = ({},0,0.)
        if active[date]:
            w,k,theta = union(old[date],new[date])
            shorts_by_date.extend((date,s,-1,*[x*int(isshort) for x in u]) for s,u in w.items())
        for i,arm in enumerate(ARMS):
            target = np.array([row[i] for row in w.values()])*int(isshort)
            allocated = [0.,0.,1.,theta,.5][i]
            decisions.append(dict(date=date,arm=arm,short=int(isshort),long=int(sign[date]>0),
                                  k=k if isshort else None,theta=allocated if isshort else None,
                                  replaced=k*allocated*.1,hhi=float(target@target),n_short=int((target>0).sum()),
                                  n_long=int(sign[date]>0)*20))
    both = pd.concat([long,pd.DataFrame(shorts_by_date,columns=long.columns)],ignore_index=True)
    both = both.sort_values(['date','side','symbol']).reset_index(drop=True)
    assert not both.duplicated(book.KEY+['side']).any()
    np.testing.assert_allclose(both.groupby('date')[ARMS].sum(),np.tile(active.to_numpy(float)[:,None],(1,len(ARMS))),
                               rtol=0,atol=1e-12)
    for arm,r in zip(REFS,(a,a,b)):
        baseline = book.decision(arm,active,sign.gt(0),'tail' if arm!='BASE' else 'equal')
        reference = book.orders(r,baseline)
        ref = reference.set_index(book.KEY+['side']).target
        actual = both.set_index(book.KEY+['side'])[arm]
        np.testing.assert_allclose(ref.reindex(actual.index,fill_value=0),actual,atol=1e-12,rtol=0)
        assert ref.index.difference(actual.index).empty
    return both,pd.DataFrame(decisions)


def preflight():
    for k in range(11):
        a,b = list(range(10)),list(range(k,k+10))
        w,_,_ = union(a,b)
        assert union(a[::-1],b[::-1])[0]==w
        rev,_,_ = union(b,a)
        assert all(v[-1]==rev[s][-1] for s,v in w.items())
        hhi = np.square(np.array(list(w.values()))).sum(0)
        assert hhi[-1]-1e-12 <= hhi[-2] <= .1+1e-12
        if k<=2:
            assert all(v[-2]==v[-1] for v in w.values())
    for phase in PHASES:
        both,d = design(phase)
        assert d.groupby('arm').size().eq(153 if phase=='validation' else 295).all()
        assert int(((d.long+d.short)==0).sum())==(65 if phase=='validation' else 0)
        assert (d.loc[d.arm.eq('BUDGET'),'replaced']<=.1+1e-15).all()
    save(OUT/'ready.json',{'union_cases':11,'reference_checks':6})


def plan():
    locked = {}
    for phase in PHASES:
        for key,x in zip(('intents','decisions'),design(phase)):
            p = OUT/f'{phase}_{key}.parquet'
            save(p,x)
            locked[p.name] = sha(p)
    save(OUT/'lock.json',locked)

def settle(phase):
    for file,digest in read(OUT/'lock.json').items():
        assert sha(OUT/file)==digest
    frame = pd.read_parquet(OUT/f'{phase}_intents.parquet')
    ds = pd.read_parquet(OUT/f'{phase}_decisions.parquet')
    both,d = design(phase)
    pd.testing.assert_frame_equal(frame,both,check_exact=True)
    pd.testing.assert_frame_equal(ds,d,check_exact=True)
    dates = pd.DatetimeIndex(frame.date.unique())
    tape = book.Tape(pd.read_parquet(book.frame_path(phase)),dates)
    ref = pd.read_parquet(SOURCE/f'{phase}_weekly.parquet')
    results, checks = [], {}
    for arm in ARMS:
        g = ds[ds.arm.eq(arm)]
        intent = frame[book.KEY+['side']].assign(target=frame[arm])
        target = tape.dense(intent)
        np.testing.assert_allclose(target.sum(2),g[['long','short']],rtol=0,atol=1e-12)
        for fee,rate in book.COSTS:
            w = tape.replay(target,fee,rate)
            if arm in REFS:
                checks[f'{arm}_{fee}'] = book.assert_same(w,ref[(ref.arm==arm)&(ref.fee==fee)])
            else:
                checks[f'{arm}_{fee}'] = book.assert_same(w,tape.bridge(intent,fee,rate))
            stress = tape.replay(target,fee,rate,penalty=.2)
            results.append(w.assign(arm=arm,fee=fee,net_missing20=stress.net.to_numpy(),
                                    long_target=g.long.to_numpy(),short_target=g.short.to_numpy()))
        print(phase,arm,flush=True)
    save(OUT/f'{phase}_weekly.parquet',pd.concat(results,ignore_index=True))
    save(OUT/f'{phase}_checks.json',checks)


def summarize(phase):
    ds = pd.read_parquet(OUT/f'{phase}_decisions.parquet')
    weeks = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
    rows = book.compare(weeks)
    by = {(r['arm'],r['fee']):r for r in rows if r['period']=='all'}
    diag, gates = {}, {}
    for arm in ARMS:
        f = ds[(ds.arm==arm)&(ds.short==1)]
        diag[arm] = dict(n=len(f),k=f.k.mean(),theta=f.theta.mean(),active=f.replaced.mean(),
                         hhi=f.hhi.mean(),count=f.n_short.mean(),over_budget=int((f.k>2).sum()))
    for arm in ARMS[3:]:
        gates[arm] = dict(base=True,tail=True,trim=True)
        for fee,_ in book.COSTS:
            r = by[arm,fee]
            subset = weeks[weeks.fee==fee].set_index('date')
            x = subset[subset.arm==arm]
            y = subset[subset.arm=='TAIL']
            b,l = by['BASE',fee],by['TAIL',fee]
            assert x.index.equals(y.index)
            inc = (x.net-y.net).to_numpy()*1e4
            decomposition = {c:float((x[c]-y[c]).mean()*1e4) for c in ('gross_ret','trading_cost','borrow_cost')}
            diff = decomposition['gross_ret']-decomposition['trading_cost']-decomposition['borrow_cost']
            assert abs(diff-inc.mean())<1e-8 and abs(inc.mean()-r['vs_tail'])<1e-8
            trim = {str(k):float(np.sort(inc)[:-k].mean()) for k in (1,3,5,10)}
            r.update(trim_tail=trim,vs_tail_components=decomposition)
            gates[arm]['base'] &= all(r[k]>b[k] for k in ('cagr','bp','sharpe')) and r['dd']<b['dd']
            gates[arm]['tail'] &= all(r[k]>l[k] for k in ('cagr','bp','sharpe')) and r['dd']<=l['dd']
            gates[arm]['trim'] &= trim['5']>0
    return rows,diag,gates


def report():
    summary = {}
    for phase in PHASES:
        rows,diag,gates = summarize(phase)
        summary[phase+'_metrics'] = rows
        summary[phase+'_diagnostics'] = diag
        summary[phase+'_gates'] = gates
    summary['passed'] = all(summary[phase+'_gates']['BUDGET'][g] for phase in PHASES
                            for g in ('base','tail')) and summary['test_gates']['BUDGET']['trim']
    summary['files'] = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                        and p.name not in ('summary.json','jobs.json','manifest.json')}
    save(OUT/'summary.json',summary)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(__file__),sys.argv[2],inputs,dict(preflight=['ready.json'],
                plan=[f'{phase}_{name}.parquet' for phase in PHASES for name in ('intents','decisions')]+['lock.json'],
                validation=['validation_weekly.parquet','validation_checks.json'],
                history=['test_weekly.parquet','test_checks.json'],report=['summary.json']),
                ['sleeve_factorial_a001_report'],deps=[Path(parent.__file__),Path(book.__file__),book.PARENT],
                protocol=ROOT/'docs/research_20261213_short_disagreement_protocol.md')
    else:
        {'preflight':preflight,'plan':plan,'validation':lambda:settle('validation'),
         'history':lambda:settle('test'),'report':report}[stage]()

