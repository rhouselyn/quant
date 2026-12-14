"""Cash in place of an opposite book on independently disputed weeks."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import hybrid_portfolio as book
from hybrid_persistent import O, OUT, ROOT, read, save, sha, publish

PARENTS = dict(validation=O/'horizon_mandate_v1/a001',test=O/'horizon_history_v1/a001')
MARKET = O/'market_bar_v1/a001/context.parquet'
CANDIDATES = ('CONFLICT_VOL','CONFLICT_HALF')
REFS = ('BASE','TAIL','QUORUM')


def inputs():
    files = book.locked(PARENTS['validation']/'manifest.json',MARKET)
    for phase,root in PARENTS.items():
        files += book.sources(phase)
        files += book.locked(root/'summary.json',root/'allocation.parquet',root/'signals.parquet',root/'weekly.parquet')
        archival = ROOT/'docs/evidence'/('20261213_'+root.parent.name.removesuffix('_v1'))/'summary.json'
        assert sha(archival)==sha(root/'summary.json')
        files.append(archival)
    return files


def scale(x):
    ratio = x.bar_vol60.div(x.bar_vol5.replace(0,np.nan)).fillna(1).clip(.5,1)
    oppose = x.active & x.fast.gt(0).ne(x.old_long) & x.trend.gt(0).ne(x.old_long) & x.dual.eq(~x.old_long)
    return pd.DataFrame(dict(conflict=oppose,ALWAYS_VOL=ratio,CONFLICT_VOL=ratio.where(oppose,1.),
                             CONFLICT_HALF=np.where(oppose,.5,1.)),index=x.index)


def plan_for(phase,arms):
    root = PARENTS[phase]
    _,active = book.roster(phase)
    x = pd.read_parquet(root/'signals.parquet').set_index('date')[['fast','trend','dual','old_long']]
    z = book.legacy(active.index,phase)
    assert x.index.equals(active.index) and z.notna().equals(active)
    assert x.old_long.equals(z.gt(0))
    v = pd.read_parquet(MARKET,columns=['bar_vol5','bar_vol60']).sort_index()
    v['bar_date'] = v.index
    x = x.assign(active=active).join(v.reindex(x.index,method='ffill',tolerance=pd.Timedelta(days=14)))
    assert (x.bar_date<=x.index).all() and (x[['bar_vol5','bar_vol60']]>=0).all().all()
    s = scale(x)
    n = len(s)//2
    pd.testing.assert_frame_equal(s.iloc[:n],scale(x.iloc[:n]),check_exact=True)
    assert s.conflict.sum()==(20 if phase=='validation' else 71)
    old = x.old_long.astype(float)
    q = old.where(~s.conflict,.25+.5*old)
    decisions = [book.decision(k,active,q if k=='QUORUM' else old,'equal' if k=='BASE' else 'tail') for k in REFS]
    parent = pd.read_parquet(root/'allocation.parquet')
    for k,d in zip(REFS,decisions):
        pd.testing.assert_frame_equal(d.reset_index(drop=True),parent[parent.arm.eq(k)][d.columns].reset_index(drop=True),
                                      check_exact=True)
    for k in ['ALWAYS_VOL',*arms]:
        g = s[k]
        fixed = g.where(active).groupby(old).transform('mean').clip(0,1)
        assert fixed.notna().all()
        decisions += [book.decision(k,active,old,'tail',g),book.decision('MATCH_'+k,active,old,'tail',fixed)]
        for side in [0,1]:
            m = active & old.eq(side)
            np.testing.assert_allclose(g[m].sum(),fixed[m].sum(),atol=1e-12,rtol=0)
    return pd.concat(decisions,ignore_index=True),x.join(s[['conflict','ALWAYS_VOL',*arms]]).reset_index()

def validate_data():
    a,x = plan_for('validation',CANDIDATES)
    r,active = book.roster()
    dates = active.index[:32]
    t = book.Tape(pd.read_parquet(book.frame_path('validation')),dates)
    checks = {}
    for k,g in a[a.date.isin(dates)].groupby('arm'):
        d = book.orders(r[r.date.isin(dates)],g)
        for fee,rate in book.COSTS:
            checks[k+str(fee)] = book.assert_same(t.replay(t.dense(d),fee,rate),t.bridge(d,fee,rate))
    toy = pd.DataFrame(dict(active=True,bar_vol5=[0,1,4,3],bar_vol60=[1,2,1,1],
                            fast=-1.,trend=-1.,dual=[0.,0.,0.,1.],old_long=True))
    np.testing.assert_allclose(scale(toy).CONFLICT_VOL,[1,1,.5,1])
    save(OUT/'ready.json',checks)
    print('preflight',max(checks.values()),flush=True)


def plan(phase):
    lock = {}
    if phase=='test':
        k = read(OUT/'choice.json')['selected']
        if not k:
            save(OUT/'test_lock.json',{'skipped':True})
            return
    a,x = plan_for(phase,CANDIDATES if phase=='validation' else [k])
    for label,frame in [('allocation',a),('signals',x)]:
        p = OUT/f'{phase}_{label}.parquet'
        save(p,frame)
        lock[p.name] = sha(p)
    save(OUT/f'{phase}_lock.json',lock)
    print(phase,'orders locked',list(a.arm.unique()),flush=True)


def settle(phase):
    lock = read(OUT/f'{phase}_lock.json')
    if lock.get('skipped'):
        assert phase=='test' and not read(OUT/'choice.json')['selected']
        save(OUT/'test_checks.json',lock)
        print('skipping history',flush=True)
        return
    assert all(sha(OUT/k)==v for k,v in lock.items())
    a = pd.read_parquet(OUT/f'{phase}_allocation.parquet')
    arms = CANDIDATES if phase=='validation' else [read(OUT/'choice.json')['selected']]
    pd.testing.assert_frame_equal(a,plan_for(phase,arms)[0],check_exact=True)
    w,checks = book.settlement(a,phase)
    prev = pd.read_parquet(PARENTS[phase]/'weekly.parquet')
    for ref in REFS:
        for fee,_ in book.COSTS:
            sub = lambda df: df[df.arm.eq(ref)&df.fee.eq(fee)]
            checks[f'{ref}_{fee}'] = book.assert_same(sub(w),sub(prev))
    save(OUT/f'{phase}_weekly.parquet',w)
    save(OUT/f'{phase}_checks.json',checks)
    if phase=='validation':
        tab = {(r['arm'],r['fee'],r['period']):r for r in book.compare(w)}
        def better(k,fee):
            a,b,t = (tab[j,fee,'all'] for j in (k,'BASE','TAIL'))
            return (a['delta']>0 and a['cagr']>b['cagr'] and a['sharpe']>b['sharpe']
                    and a['dd']<min(b['dd'],t['dd']) and min(tab[k,fee,y]['delta'] for y in ('early','2020'))>0)
        passed = [k for k in CANDIDATES if all(better(k,f) for f,_ in book.COSTS)]
        save(OUT/'choice.json',dict(qualified=passed,selected=next(iter(passed),None)))
        print('validation gate',passed,flush=True)


def report():
    data = read(OUT/'choice.json')
    for phase in PARENTS:
        if phase=='test' and not data['selected']:
            assert read(OUT/'test_checks.json')['skipped']
            continue
        w = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
        data[phase+'_metrics'] = rows = book.compare(w)
        tab = {(r['arm'],r['fee'],r['period']):r for r in rows}
        if phase=='test':
            k = data['selected']
            def passes(f):
                a = tab[k,f,'all']
                both = all(tab[k,f,p]['delta']>0 and tab[k,f,p]['cagr']>tab['BASE',f,p]['cagr']
                           and tab[k,f,p]['dd']<tab['BASE',f,p]['dd']
                           and tab[k,f,p]['sharpe']>tab['BASE',f,p]['sharpe'] for p in ('all','early'))
                return both and tab['TAIL',f,'all']['dd']-a['dd']>=.01 and a['bp']>tab['MATCH_'+k,f,'all']['bp']
            data['passed'] = all(passes(f) for f,_ in book.COSTS)
            data['robust'] = data['passed'] and all(tab[k,f,'all']['ci'][0]>0 and tab[k,f,'all']['trim']['10']>0
                                                     for f,_ in book.COSTS)
        print(phase,'verified',len(rows),flush=True)
    data['files'] = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                     and p.name not in ('summary.json','manifest.json','jobs.json')}
    save(OUT/'summary.json',data)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(__file__),sys.argv[2],inputs,
                dict(preflight=['ready.json'],plan=['validation_allocation.parquet','validation_signals.parquet','validation_lock.json'],
                     validation=['validation_weekly.parquet','validation_checks.json','choice.json'],
                     conditional=['test_lock.json'],history=['test_checks.json'],report=['summary.json']),
                book.PRODUCERS+['market_bar_a001_build','horizon_mandate_a001_report','horizon_history_a001_report'],
                deps=[Path(book.__file__),book.PARENT],protocol=ROOT/'docs/research_20261213_conflict_cash_protocol.md')
    else:
        {'preflight':validate_data,'plan':lambda:plan('validation'),'validation':lambda:settle('validation'),
         'conditional':lambda:plan('test'),'history':lambda:settle('test'),'report':report}[stage]()

