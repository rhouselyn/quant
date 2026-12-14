"""Two frozen short rosters x long weights x quorum. No fitting or signal selection."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import hybrid_portfolio as book
from hybrid_persistent import O, OUT, ROOT, publish, read, save, sha

TRANSFER = O/'p6_transfer_v1/a001'
T2 = TRANSFER/'book_results/T2'
PHASES = dict(validation=O/'horizon_mandate_v1/a001',test=O/'horizon_history_v1/a001')
# Bit order: long tail, T2 short, quorum.
ARMS = ('BASE','TAIL','T2','TAIL_T2','Q','QUORUM','Q_T2','Q_TAIL_T2')
CANDIDATES = ('Q_TAIL_T2','TAIL_T2')


def file(phase,kind):
    return T2/(('history' if phase=='test' else phase)+'-'+kind+'.parquet')


def inputs():
    receipt = TRANSFER/'returned/accepted.json'
    meta = TRANSFER/'book_results/complete.json'
    delivery = TRANSFER/'delivery.json'
    assert sha(meta)==read(delivery)['portfolio'] and sha(receipt)==read(delivery)['source_receipt']
    accepted = read(receipt)
    assert sha(T2/'complete.json')==read(meta)['arms']['T2']==accepted['files']['book_results/T2/complete.json']
    assert any(v=='p6x-book-T2-0' for v in accepted['active'].values())
    assert all(accepted['jobs'][j][1:3]==['COMPLETED','0:0'] for j,v in accepted['active'].items() if 'T2' in v)
    files = [receipt,meta,delivery]
    for phase,root in PHASES.items():
        files += book.sources(phase)
        files += book.locked(T2/'complete.json',file(phase,'rosters'),file(phase,'weeks'))
        files += book.locked(root/'summary.json',root/'allocation.parquet',root/'weekly.parquet')
        archive = ROOT/'docs/evidence'/('20261213_'+root.parent.name.removesuffix('_v1'))/'summary.json'
        assert sha(archive)==sha(root/'summary.json')
        files.append(archive)
    return files


def rosters(phase):
    original,active = book.roster(phase)
    t = pd.read_parquet(file(phase,'rosters')).query("control=='HYBRID'")
    key = ['date','side','rank','symbol']
    def check(a,b):
        pd.testing.assert_frame_equal(a[key].sort_values(key).reset_index(drop=True),
                                      b[key].sort_values(key).reset_index(drop=True),check_dtype=False)
    check(original,t[t.leg=='BASE'])
    long = original[original.side==1]
    check(long,t[(t.leg=='SHORT')&(t.side==1)])
    short = t[(t.leg=='SHORT')&(t.side==-1)][key].assign(equal=.1,tail=.1)
    assert not short.duplicated(['date','symbol']).any()
    assert short.groupby('date').size().eq(10).all() and set(short.date)==set(active[active].index)
    new = pd.concat([long,short],ignore_index=True).sort_values(key)
    return [original,new],active


def design(phase):
    a = pd.read_parquet(PHASES[phase]/'allocation.parquet')
    frames = []
    for k,arm in enumerate(ARMS):
        base = a[a.arm.eq('QUORUM' if k&4 else 'BASE')]
        frames.append(base.assign(arm=arm,kind='tail' if k&1 else 'equal',t2=bool(k&2)))
    out = pd.concat(frames,ignore_index=True)
    assert out.groupby('arm').size().eq(295 if phase=='test' else 153).all()
    return out


def preflight():
    errors = {}
    for phase in PHASES:
        books,active = rosters(phase)
        a = design(phase)
        dates = active.index[:18] if phase=='validation' else active.index[:6]
        tape = book.Tape(pd.read_parquet(book.frame_path(phase)),dates)
        for k,arm in enumerate(ARMS):
            r = books[int(bool(k&2))]
            intent = book.orders(r,a[a.arm.eq(arm)])
            prefix = book.orders(r[r.date.isin(dates)],a[a.arm.eq(arm)&a.date.isin(dates)])
            pd.testing.assert_frame_equal(intent[intent.date.isin(dates)],prefix,check_exact=True)
            target = tape.dense(prefix)
            for fee,rate in book.COSTS:
                w = tape.replay(target,fee,rate)
                errors[f'{phase}_{arm}_{fee}'] = book.assert_same(w,tape.bridge(prefix,fee,rate))
        print('checked',phase,flush=True)
    save(OUT/'ready.json',errors)


def plan():
    lock = {}
    for phase in PHASES:
        f = OUT/f'{phase}_allocation.parquet'
        save(f,design(phase))
        lock[f.name] = sha(f)
    save(OUT/'lock.json',lock)
    print('all targets frozen',flush=True)


def calculate(phase):
    f = OUT/f'{phase}_allocation.parquet'
    assert sha(f)==read(OUT/'lock.json')[f.name]
    a = pd.read_parquet(f)
    pd.testing.assert_frame_equal(a,design(phase),check_exact=True)
    books,active = rosters(phase)
    results = []
    for t2 in (False,True):
        w,_ = book.settlement(a[a.t2.eq(t2)],phase,(books[int(t2)],active))
        results.append(w)
    w = pd.concat(results,ignore_index=True)
    t2ref = pd.read_parquet(file(phase,'weeks')).query("control=='HYBRID' and leg=='SHORT'")
    ref = pd.read_parquet(PHASES[phase]/'weekly.parquet')
    checks = {}
    for arm in ('BASE','TAIL','QUORUM','T2'):
        expected = t2ref if arm=='T2' else ref[ref.arm.eq(arm)]
        for fee,_ in book.COSTS:
            checks[f'{arm}_{fee}'] = book.assert_same(w[w.arm.eq(arm)&w.fee.eq(fee)],expected[expected.fee.eq(fee)])
    save(OUT/f'{phase}_weekly.parquet',w)
    save(OUT/f'{phase}_checks.json',checks)


def attribution(w):
    records = []
    for fee,g in w.groupby('fee'):
        net = g.pivot(index='date',columns='arm',values='net')[list(ARMS)].to_numpy()*1e4
        effects = net.copy()
        for bit in (1,2,4):
            for i in range(8):
                if i&bit:
                    effects[:,i] -= effects[:,i-bit]
        np.testing.assert_allclose(effects.sum(1),net[:,7],rtol=0,atol=1e-10)
        pairs = {}
        for k in (1,2,3,4,5,6,7):
            for j in range(8):
                if j==k or j&k!=j:
                    continue
                d = net[:,k]-net[:,j]
                pairs[ARMS[k]+' vs '+ARMS[j]] = dict(bp=float(d.mean()),ci=np.quantile(d[book.blocks(len(d))].mean(1),[.025,.975]).tolist(),
                    trim10=float(np.sort(d)[:-10].mean()))
        records.append(dict(fee=int(fee),effects=dict(zip(['base','L','S','LxS','Q','LxQ','SxQ','LxSxQ'],
            effects.mean(0).tolist())),pairs=pairs))
    return records


def report():
    summary = {}
    for phase in PHASES:
        w = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
        summary[phase+'_metrics'] = book.compare(w)
        summary[phase+'_effects'] = attribution(w)
    for arm in CANDIDATES:
        better,robust = True,True
        for phase in PHASES:
            tab = {(r['arm'],r['fee'],r['period']):r for r in summary[phase+'_metrics']}
            for fee,_ in book.COSTS:
                a,b = tab[arm,fee,'all'],tab['BASE',fee,'all']
                better &= a['cagr']>b['cagr'] and a['dd']<b['dd'] and a['sharpe']>b['sharpe'] and a['delta']>0
                splits = ['early','2020'] if phase=='validation' else ['early']
                robust &= (a['delta']>=2 and min(a['trim']['10'],a['ci'][0])>0
                           and all(tab[arm,fee,p]['delta']>0 for p in splits))
        summary[arm] = dict(better=bool(better),robust=bool(better and robust))
        print(arm,summary[arm],flush=True)
    summary['files'] = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                        and p.name not in ('summary.json','jobs.json','manifest.json')}
    save(OUT/'summary.json',summary)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(__file__),sys.argv[2],inputs,dict(preflight=['ready.json'],
                plan=['validation_allocation.parquet','test_allocation.parquet','lock.json'],
                validation=['validation_weekly.parquet','validation_checks.json'],
                history=['test_weekly.parquet','test_checks.json'],report=['summary.json']),
                ['horizon_mandate_a001_report','horizon_history_a001_report'],
                deps=[Path(book.__file__),book.PARENT],
                protocol=ROOT/'docs/research_20261213_sleeve_factorial_protocol.md')
    else:
        {'preflight':preflight,'plan':plan,'validation':lambda:calculate('validation'),
         'history':lambda:calculate('test'),'report':report}[stage]()
