"""Reprice independently sealed additions against the same mature execution tape and daily quotes."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import continuation_audit as audit
from hybrid_persistent import ROOT, OUT, read, save, sha, cached, publish

a, book = audit.accounts,audit.book
marks = a.marks
CONTROLS = ('BASE','TAIL','ROOT','XBUDGET','XJOINT','TREND')
SERIES = {'dual':('sync_guard',('XBOTH','XSYNC')),'plain':('plain_guard',('DEPTH','UNION','SPLIT'))}
KEYS = ['date','arm','side','symbol']


def batch(kind,n):
    assert n in (302,303)
    return kind+('_extension' if n==302 else '_close')


def panel(n):
    return 'candidate_extension' if n==302 else 'close_ledger'


def selected(group,decision):
    """The 302-week accounts are never selected on their extension performance."""
    names = SERIES[group][1]
    result = [k for k in names if k in decision['full'] or k in decision['watch']]
    for k in names:
        if k not in decision['selected']:
            assert k not in result
            continue
        assert (k in result)==any(all(decision[p+'_verdict'][k][mode] for p in ('validation','test'))
                                 for mode in ('full','watch'))
    if 'XBOTH' in result:
        for p in ('validation','test'):
            identity = decision[p+'_diagnostics']['XBOTH']['identity']
            assert max(identity[k]['error'] for k in ('intents','weekly','scenarios'))<1.e-12
    return result


def last_input(group,n):
    return SERIES[group][0] if n==302 else batch(group,302)


def parent(group,n,key):
    if key in CONTROLS:
        return panel(n),'continuous',n
    return last_input(group,n),('test' if n==302 else 'continuous'),(295 if n==302 else 302)


def sources(group,n):
    assert n in a.END
    if n==303:
        assert pd.Timestamp.now(tz='Asia/Shanghai')>=a.READY
    study = SERIES[group][0]
    decision = read(a.folder(study)/'summary.json')
    add = selected(group,decision)
    if not add:
        raise ValueError('no common gate passed; leave the supplement unpriced')
    spec = dict(arms=[*CONTROLS,*add],head='ROOT',extra=[],supplement=add,group=group,study=study)
    paths = []
    needs = []
    def signed(tag,names):
        paths.extend(a.signed(tag,list(dict.fromkeys(names))))
        needs.append(tag+'_'+a.run(tag).name+'_report')
        paths.append(ROOT/f'docs/research_20261214_{tag}_results.md')
    for tag in ('december_lock',group+'_lock'):
        signed(tag,['locked.json'])
        lock = read(a.run(tag)/'summary.json')
        assert lock['days']==304 and lock['before_label'] and pd.Timestamp(lock['created'])<a.READY
        sealed = a.run(tag)/'sealed/targets.parquet'
        assert sha(sealed)==a.sealed_sha(lock)
        paths.append(sealed)
    deps = {study:[],panel(n):['execution.parquet','execution.json']}
    for k in spec['arms']:
        tag,phase,_ = parent(group,n,k)
        deps.setdefault(tag,[]).extend([phase+'_weekly.parquet',*[f'{phase}_{k}_{f}.parquet' for f,_ in book.COSTS]])
    for tag,names in deps.items():
        signed(tag,names)
    if n==303:
        prefix = a.run(batch(group,302))
        assert read(prefix/'summary.json')['spec']==spec
        assert sha(prefix/'source'/Path(__file__).name)==sha(Path(__file__))
    data = 'q1_close' if n==303 else 'q1_december'
    paths.extend(a.signed(data,data=True))
    paths.extend(book.locked(a.run('december_book')/'manifest.json',marks.CAL))
    needs.append(data+'_'+a.run(data).name+'_verify')
    origin = a.run(panel(n))/'source'
    for m in (a,audit,book,marks,a.fixed):
        src = origin/Path(m.__file__).name
        assert sha(src)==sha(Path(m.__file__))==read(a.run(panel(n))/'manifest.json')['files'][str(src)]
        paths.append(src)
    return spec,list(dict.fromkeys(paths)),list(dict.fromkeys(needs))


def digest(x):
    q = x.loc[x.target.gt(0.),KEYS+['target']].sort_values(KEYS).reset_index(drop=True)
    return sha256(q.to_csv(index=False,lineterminator='\n',float_format='%.17g').encode()).hexdigest()


def preflight(group,n):
    spec,_,_ = sources(group,n)
    items,signatures = [],{}
    for tag,keys in [('december_lock',CONTROLS),(group+'_lock',spec['supplement'])]:
        src = a.run(tag)
        snapshot = read(src/'summary.json')
        path = src/'sealed/targets.parquet'
        assert sha(path)==a.sealed_sha(snapshot)
        frame = pd.read_parquet(path,filters=[('date','<=',a.END[n]),('arm','in',list(keys))])
        assert frame.date.max()==a.END[n] and set(frame.arm)==set(keys)
        for key,z in frame.groupby('arm'):
            signatures[key] = digest(z)
            assert signatures[key]==snapshot['targets'][key][str(n)]
        items.append(frame)
    positions = pd.concat(items,ignore_index=True)
    assert not positions.duplicated(KEYS).any() and positions.target.gt(0.).all()
    totals = positions.groupby(['date','arm']).target.sum().unstack()
    assert len(totals)==n and set(totals)==set(spec['arms']) and np.isfinite(totals).all().all()
    np.testing.assert_allclose(totals.to_numpy(),1.,atol=1.e-12,rtol=0.)
    panel_file = a.run(panel(n))/'execution.parquet'
    assert sha(panel_file)==read(panel_file.with_name('execution.json'))['price']
    raw = pd.read_parquet(panel_file)
    dates = pd.DatetimeIndex(totals.index)
    v = book.Tape(raw,dates)
    assert len(raw)==580*n and v.schedule.exit_at.iloc[-1].strftime('%Y-%m-%d')==a.EXIT[n]
    assert raw.label_available_at.dropna().max()<=pd.Timestamp.now(tz='Asia/Shanghai')
    save(OUT/'positions.parquet',positions)
    save(OUT/'ready.json',dict(arms=spec['arms'],spec=spec,n=n,checks=signatures,panel=sha(panel_file),
         positions=sha(OUT/'positions.parquet'),path_test=a.fixed.review.check()))
    print('verified locked positions and current calendar',n,spec['arms'],flush=True)


def tape(n):
    meta = read(OUT/'ready.json')
    p = OUT/'positions.parquet'
    file = a.run(panel(n))/'execution.parquet'
    assert meta['panel']==sha(file) and meta['positions']==sha(p)
    z = pd.read_parquet(p)
    dates = pd.DatetimeIndex(z.date.unique()).sort_values()
    assert len(dates)==n and dates[-1]==a.END[n]
    return z,book.Tape(pd.read_parquet(file),dates)


def settle(group,n):
    h,t = tape(n)
    checks,accounts = {},[]
    for name,frame in h.groupby('arm'):
        tag,phase,count = parent(group,n,name)
        ref = pd.read_parquet(a.run(tag)/(phase+'_weekly.parquet'),filters=[('arm','=',name)])
        v = t.dense(frame)
        for fee,rate in book.COSTS:
            original = ref[ref.fee.eq(fee)]
            assert len(original)==count
            result,stress = [t.replay(v,fee,rate,penalty=p) for p in (0.,.2)]
            err = dict(prefix=book.assert_same(result.iloc[:count],original),
                       sparse=book.assert_same(result,a.manual(frame,t.raw,fee,rate)),
                       adverse=book.assert_same(stress,a.manual(frame,t.raw,fee,rate,.2)))
            assert max(err.values())<1.e-12
            np.testing.assert_allclose(stress.net.iloc[:count],original.net_missing20,rtol=0.,atol=1.e-12)
            checks[name+str(fee)] = err
            accounts.append(result.assign(arm=name,fee=fee,net_missing20=stress.net.to_numpy(),
                        long_target=v[:,0].sum(1),short_target=v[:,1].sum(1)))
        print('weekly positions reconciled',name,flush=True)
    save(OUT/'continuous_weekly.parquet',pd.concat(accounts,ignore_index=True))
    save(OUT/'weekly_check.json',dict(weekly=sha(OUT/'continuous_weekly.parquet'),checks=checks))


def prices(group,n):
    h,t = tape(n)
    weekly = a.ledger()
    source = a.run('q1_close' if n==303 else 'q1_december')
    marks.RAW,marks.HFQ = source/'raw.parquet',source/'hfq.parquet'
    quotes = marks.market(t)
    paths,files,errors = [],{},{}
    for arm,hold in h.groupby('arm'):
        prior,phase,count = parent(group,n,arm)
        v = t.dense(hold)
        records = marks.paths(t,quotes,t.fill*v)
        for f,rate in book.COSTS:
            q = weekly[weekly.arm.eq(arm)&weekly.fee.eq(f)]
            target = OUT/f'continuous_{arm}_{f}.parquet'
            def make():
                b = marks.account(t,records,q)
                c = marks.account(t,records,t.replay(v,f,rate,penalty=.2))
                pd.testing.assert_series_equal(b.time,c.time)
                return b.assign(nav_missing20=c.nav)
            frame = cached(target,make)
            assert frame.node.eq('week').sum()==n and frame.node.eq('close').sum()==len(quotes[0])-1
            original = pd.read_parquet(a.run(prior)/f'{phase}_{arm}_{f}.parquet')
            assert original.node.eq('week').sum()==count
            cols = ['date','time','node','nav','nav_missing20']
            pd.testing.assert_frame_equal(original[cols],frame.iloc[:len(original)][cols],
                                         check_exact=False,rtol=0.,atol=1.e-10)
            errors[target.name] = float((original.nav-frame.nav.iloc[:len(original)]).abs().max())
            files[target.name] = sha(target)
            for stress in (False,True):
                out = marks.summaries(q.assign(net=q.net_missing20) if stress else q,
                                       frame.assign(nav=frame.nav_missing20) if stress else frame)
                paths.extend(dict(phase='continuous',arm=arm,fee=f,stress=stress,**row) for row in out)
        print('verified prior and continuous marks',arm,flush=True)
    save(OUT/'marks.json',dict(paths=paths,prefix=errors,files=files))


def main(entry,group,n):
    stage = sys.argv[1]
    tag = batch(group,n)
    assert entry.stem=='run_'+tag
    if stage=='publish':
        config,paths,needs = sources(group,n)
        steps = dict(preflight=['positions.parquet','ready.json'],settle=['continuous_weekly.parquet','weekly_check.json'],
                    prices=['marks.json',*[f'continuous_{key}_{f}.parquet' for key in config['arms'] for f,_ in book.COSTS]],
                    audit=['continuous_intervals.parquet','continuous_years.parquet','audit.json'],report=['summary.json'])
        protocol = ROOT/f'docs/research_20261214_{tag}_protocol.md'
        inputs = lambda:paths
        publish(entry,sys.argv[2],inputs,steps,needs,protocol=protocol,
                deps=a.fixed.deps()+[Path(m.__file__) for m in (a,audit)]+[Path(__file__)])
    elif stage=='audit':
        audit.audit(n)
    elif stage=='report':
        audit.report(n)
    else:
        dict(preflight=preflight,settle=settle,prices=prices)[stage](group,n)
