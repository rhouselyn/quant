"""Identical accounting for the fixed 302-week prefix and the single newly settled exit."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_scenarios as fixed
import run_daily_marks as marks
from hybrid_persistent import ROOT,O,OUT,read,sha,save,cached,publish

ARCH = ROOT/'docs/evidence'
EXE = O/'m6_history_v1/source/f4ee7fd25745fbe5'
ORIGINAL = pd.Timestamp('2026-10-09')
END = {302:pd.Timestamp('2026-11-27'),303:pd.Timestamp('2026-12-04')}
EXIT = {302:'2026-12-07',303:'2026-12-14'}
READY = pd.Timestamp('2026-12-14 18:00',tz='Asia/Shanghai')
ARMS = ('BASE','TAIL','T2','TAIL_T2','QUORUM')
GUARDS = ('BUDGET','JOINT','TREND','SCALED')
PEER = dict(XTAIL='TAIL',XBUDGET='BUDGET',XJOINT='JOINT',XTREND='TREND',XVOTE='TREND')


def folder(tag):
    return ARCH/(('20261213_' if tag in ('december_book','q1_december') else '20261214_')+tag)


def run(tag):
    return O/(tag+'_v1')/read(folder(tag)/'manifest.json')['attempt']


def sealed_sha(summary):
    # The publishing host stored relative paths with its native separator.
    def lookup(name):
        values = [v for k,v in summary[name].items() if k.replace('\\','/')=='sealed/targets.parquet']
        if len(values)!=1:
            raise ValueError('no unique sealed target entry')
        return values[0]
    h = lookup('components')
    assert h==lookup('files')
    return h


def signed(tag,files=(),data=False):
    archive = folder(tag)
    hashes = read(archive/'archive.json')
    ids = ['manifest.json','summary.json','receipts.json']
    assert all(sha(archive/n)==hashes[n] for n in ids)
    dest = run(tag)
    assert sha(dest/'manifest.json')==hashes['manifest.json']
    source = [archive/f for f in [*ids,'archive.json']]+[dest/'manifest.json']
    if not data:
        assert sha(dest/'summary.json')==hashes['summary.json']
        if tag=='december_lock':
            p = dest/'sealed/targets.parquet'
            assert sha(p)==sealed_sha(read(dest/'summary.json'))
            source.append(p)
            files = [f for f in files if dest/f!=p]
        return source+book.locked(dest/'summary.json',*(dest/f for f in files))
    m = dest/'snapshot/manifest.json'
    assert sha(m)==hashes['snapshot_manifest.json']==sha(archive/'snapshot_manifest.json')
    assert all(sha(Path(p))==h for p,h in read(m)['sources'].items())
    assert all(sha(dest/'snapshot'/k)==h for k,h in read(m)['files'].items())
    return source+[m,archive/'snapshot_manifest.json',*map(Path,read(m)['sources']),
                   *[dest/'snapshot'/k for k in read(m)['files']]]


def upstream(spec,n):
    answer = {k:('december_book','weekly.parquet') for k in ARMS}
    answer.update({k:('risk_rebuild','continuous_weekly.parquet') for k in GUARDS})
    if spec['head']:
        answer[spec['head']] = ('matched_loss','test_weekly.parquet')
    answer.update({k:('matched_portfolio','test_weekly.parquet') for k in spec['extra']})
    assert set(spec['arms'])==set(answer)
    if n==303:
        return {k:('candidate_extension','continuous_weekly.parquet') for k in answer}
    return answer


def sources(n):
    files = signed('december_lock',['sealed/targets.parquet','locked.json'])
    proof = read(run('december_lock')/'summary.json')
    assert proof['before_label'] and pd.Timestamp(proof['created'])<READY
    spec = proof['spec']
    needs = ['december_lock_'+run('december_lock').name+'_report']
    files += signed('december_book',['execution.parquet','execution.json','eligibility.parquet','lock.json'])
    files += fixed.inputs()
    d = run('december_book')
    files += book.locked(d/'manifest.json',book.frame_path('test'),marks.CAL)
    for batch,name in sorted(set(upstream(spec,n).values())):
        others = [name]
        if n==303:
            others += [f'continuous_{k}_{fee}.parquet' for k in spec['arms'] for fee,_ in book.COSTS]
        files += signed(batch,others)
        needs.append(batch+'_'+run(batch).name+'_report')
    if n==303:
        assert pd.Timestamp.now(tz='Asia/Shanghai')>=READY
        assert read(folder('q1_close')/'summary.json')['accounts']==sha(run('december_lock')/'summary.json')
        deps = [p for path in (EXE/'scripts',EXE/'src/quant_mvp') for p in path.rglob('*.py')]
        files += book.locked(d/'manifest.json',*deps)
        assert sha(run('candidate_extension')/'source/continuation_account.py')==sha(Path(__file__))
    source = 'q1_close' if n==303 else 'q1_december'
    files += signed(source,data=True)
    needs += [source+'_'+run(source).name+'_verify','december_book_'+d.name+'_report',*fixed.NEEDS]
    return spec,list(dict.fromkeys(files)),list(dict.fromkeys(needs))


def preflight(n):
    spec,_,_ = sources(n)
    checked = read(run('december_lock')/'summary.json')
    assert checked['days']==304
    assert n in END and len(spec['arms'])>=9
    save(OUT/'ready.json',dict(arms=spec['arms'],n=n,spec=spec,targets=sealed_sha(checked),
            path_test=fixed.review.check()))
    print(n,'dates',len(spec['arms']),'locked accounts',flush=True)


def intent(n):
    config = read(OUT/'ready.json')
    sealed = run('december_lock')/'sealed/targets.parquet'
    assert sha(sealed)==config['targets']
    targets = pd.read_parquet(sealed,filters=[('date','<=',END[n])])
    assert targets.date.max()==END[n] and not targets.duplicated(book.KEY+['side','arm']).any()
    table = targets.groupby(['date','arm']).target.sum().unstack()
    assert len(table)==n and set(table)==set(config['arms'])
    np.testing.assert_allclose(table.to_numpy(),1.,atol=1.e-12,rtol=0)
    return targets


def extra_execution():
    """Apply the same archived price/eligibility builder to the one-day addition."""
    assert pd.Timestamp.now(tz='Asia/Shanghai')>=READY
    os.chdir(ROOT)
    sys.path[:0] = [str(EXE/'scripts'),str(EXE/'src')]
    import build_dataset_replay_inputs as builder
    import evaluate_dataset_three_year as ev
    for lib in (ev,builder):
        assert Path(lib.__file__).parent==EXE/'scripts'
    source = run('q1_close')
    snapshot = source/'snapshot'
    assert read(snapshot/'manifest.json')['end_exclusive']=='2026-12-15T00:00:00+08:00'
    cols = ['date','symbol','open','close']
    filters = [('date','>=',pd.Timestamp('2025-10-01'))]
    rt = pd.read_parquet(source/'raw.parquet',columns=cols+['volume'],filters=filters)
    hf = pd.read_parquet(source/'hfq.parquet',columns=cols,filters=filters)
    cal = pd.DatetimeIndex(pd.read_parquet(marks.CAL,columns=['trade_date']).trade_date)
    tape = builder.execution_tape(rt,hf,cal,pd.Timestamp('2026-12-15'))
    save(OUT/'opens.parquet',tape[tape.date>=ORIGINAL])
    ev.TEST_START = ORIGINAL
    f,schedule,_ = ev.phase_proxy(snapshot,read(snapshot/'manifest.json'),OUT/'opens.parquet',
                                  run('december_book')/'eligibility.parquet',phase='test')
    np.testing.assert_array_equal(schedule.date,pd.date_range(ORIGINAL,END[303],freq='W-FRI'))
    assert len(f)==580*9 and f.date.max()==END[303]
    assert f.label_available_at.dropna().max()==READY
    assert f.loc[f.label_available_at.isna(),['long_r','short_r']].isna().all().all()
    return f


def prepare(n):
    holdings = intent(n)
    old = pd.read_parquet(run('december_book')/'execution.parquet')
    assert old.date.min()==ORIGINAL and old.date.max()==END[302] and len(old)==580*8
    ext = extra_execution() if n==303 else old
    a,b = [x.set_index(book.KEY).sort_index() for x in (old,ext)]
    pd.testing.assert_frame_equal(a,b.loc[a.index,a.columns],check_dtype=False,check_exact=False,rtol=0,atol=1.e-12)
    base = pd.read_parquet(book.frame_path('test'),columns=list(ext.columns),filters=[('date','<=',ORIGINAL)])
    full = pd.concat([base,ext[ext.date>ORIGINAL]],ignore_index=True)
    dates = pd.DatetimeIndex(holdings.date.unique()).sort_values()
    t = book.Tape(full,dates)
    assert str(t.schedule.exit_at.max().date())==EXIT[n]
    assert len(full)==n*580 and full.label_available_at.dropna().max()<=pd.Timestamp.now(tz='Asia/Shanghai')
    save(OUT/'execution.parquet',full)
    save(OUT/'execution.json',dict(price=sha(OUT/'execution.parquet'),weeks=n,exit=EXIT[n],
                                  arms=read(OUT/'ready.json')['arms'],prefix=len(old)))
    print('matched',len(old),'prior stock rows, exit',EXIT[n],flush=True)


def execution(n):
    file = OUT/'execution.parquet'
    assert sha(file)==read(OUT/'execution.json')['price']
    h = intent(n)
    t = book.Tape(pd.read_parquet(file),pd.DatetimeIndex(h.date.unique()).sort_values())
    return h,t


def manual(holdings,raw,fee,rate,penalty=0.):
    """Signed sparse balance recursion, independent of weekly and daily account logic."""
    frame = holdings.merge(raw,on=book.KEY,validate='many_to_one',how='left')
    assert frame.entry_at.notna().all()
    prior,rows = {},[]
    for dt,g in frame.groupby('date'):
        position,price = {},{}
        for r in g.itertuples():
            if (r.long_entry if r.side==1 else r.short_entry):
                key = (r.side,r.symbol)
                position[key] = r.target
                v = r.long_r if r.side==1 else r.short_r
                price[key] = v if np.isfinite(v) else -r.side*penalty
        traded = sum(abs(position.get(k,0.)-prior.get(k,0.)) for k in sorted(position.keys()|prior.keys()))
        gross = sum(k[0]*w*price[k] for k,w in position.items())
        buy,sell = [sum(w for k,w in position.items() if k[0]==side) for side in (1,-1)]
        elapsed = (g.exit_at.iloc[0]-g.entry_at.iloc[0]).total_seconds()/86400
        cost,borrow = traded*fee/10000.,sell*rate*elapsed/365.
        net = gross-cost-borrow
        rows.append(dict(date=dt,net=net,gross_ret=gross,turnover=traded,trading_cost=cost,
                         borrow_cost=borrow,long_w=buy,short_w=sell))
        prior = {k:w*(1.+price[k])/(1.+net) for k,w in position.items()}
    return pd.DataFrame(rows)


def settle(n):
    h,t = execution(n)
    spec = read(OUT/'ready.json')['spec']
    source = upstream(spec,n)
    checks,accounts = {},[]
    for arm,g in h.groupby('arm'):
        batch,file = source[arm]
        previous = pd.read_parquet(run(batch)/file,filters=[('arm','=',arm)])
        target = t.dense(g)
        for f,r in book.COSTS:
            q = t.replay(target,f,r)
            extra = t.replay(target,f,r,penalty=.20)
            ref = previous[previous.fee==f]
            assert len(ref)==(295 if file=='test_weekly.parquet' else 302)
            checks[arm+str(f)] = dict(prefix=book.assert_same(q.iloc[:len(ref)],ref),
               sparse=book.assert_same(q,manual(g,t.raw,f,r)),adverse=book.assert_same(extra,manual(g,t.raw,f,r,.20)))
            np.testing.assert_allclose(extra.net.iloc[:len(ref)],ref.net_missing20,rtol=0.,atol=1.e-12)
            accounts.append(q.assign(arm=arm,fee=f,net_missing20=extra.net.to_numpy(),
                            long_target=target[:,0].sum(1),short_target=target[:,1].sum(1)))
        print('two ledgers checked',arm,flush=True)
    save(OUT/'continuous_weekly.parquet',pd.concat(accounts,ignore_index=True))
    save(OUT/'weekly_check.json',dict(weekly=sha(OUT/'continuous_weekly.parquet'),checks=checks))


def ledger():
    p = OUT/'continuous_weekly.parquet'
    assert sha(p)==read(OUT/'weekly_check.json')['weekly']
    return pd.read_parquet(p)


def prices(n):
    h,t = execution(n)
    w = ledger()
    source = run('q1_close' if n==303 else 'q1_december')
    marks.RAW,marks.HFQ = source/'raw.parquet',source/'hfq.parquet'
    market = marks.market(t)
    paths,errors,hashes = [],{},{}
    for arm,g in h.groupby('arm'):
        target = t.dense(g)
        tracks = marks.paths(t,market,target*t.fill)
        for f,r in book.COSTS:
            file = OUT/f'continuous_{arm}_{f}.parquet'
            a = w[(w.arm==arm)&(w.fee==f)]
            def make():
                main = marks.account(t,tracks,a)
                stressed = marks.account(t,tracks,t.replay(target,f,r,penalty=.20))
                assert main.time.equals(stressed.time)
                return main.assign(nav_missing20=stressed.nav)
            v = cached(file,make)
            assert len(v[v.node=='week'])==n and len(v[v.node=='close'])==len(market[0])-1
            hashes[file.name] = sha(file)
            if n==303:
                old = pd.read_parquet(run('candidate_extension')/file.name)
                pd.testing.assert_frame_equal(old,v.iloc[:len(old)],check_exact=False,rtol=0,atol=1.e-10)
                errors[file.name] = float((old.nav-v.nav.iloc[:len(old)]).abs().max())
            for stress in (False,True):
                b = v.assign(nav=v.nav_missing20) if stress else v
                q = a.assign(net=a.net_missing20) if stress else a
                rows = marks.summaries(q,b)
                paths.extend(dict(phase='continuous',arm=arm,fee=f,stress=stress,**x) for x in rows)
        print('daily checked',arm,flush=True)
    save(OUT/'marks.json',dict(paths=paths,prefix=errors,files=hashes))
