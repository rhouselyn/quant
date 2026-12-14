"""Audit the exact daily protection rule and the 302-week extension without parameter changes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_scenarios as fixed
import risk_observations as detail
import risk_attribution as metrics
import run_daily_marks as daily
from hybrid_persistent import OUT,ROOT,save,read,cached,sha,publish

obs = detail.obs
PROTOCOL = ROOT/'docs/research_20261214_risk_rebuild_protocol.md'


def preflight():
    detail.inputs()
    x = [0.]*252+[.1]*20
    for arm in detail.passed():
        q = detail.risk.compute(x,[-v for v in x],0.,-.03,arm)
        assert q['hedge']==.25 and not q['enough']
        assert detail.risk.compute(x,[-v for v in x],0.,.03,arm)['hedge']==0.
    save(OUT/'ready.json',dict(selected=detail.passed(),path_checks=fixed.review.check()))


def execution(phase):
    ds,orders = detail.frozen(phase)
    dates = pd.DatetimeIndex(ds.date.unique())
    if phase=='validation':
        raw = pd.read_parquet(book.frame_path('validation'))
        assert len(dates)==153
    else:
        dec = obs.source('december_book')
        new = pd.read_parquet(dec/'execution.parquet')
        assert sha(dec/'execution.parquet')==read(dec/'execution.json')['sha256']
        old = pd.read_parquet(book.frame_path('test'),columns=list(new.columns),
                              filters=[('date','<=',obs.ORIGINAL)])
        raw = pd.concat([old,new[new.date>obs.ORIGINAL]],ignore_index=True)
        assert len(dates)==302 and dates[294]==obs.ORIGINAL and dates[-1]==raw.date.max()==obs.END
    t = book.Tape(raw,dates)
    if phase=='continuous':
        assert str(t.schedule.exit_at.iloc[-1].date())=='2026-12-07'
    targets = {}
    for k,v in orders.groupby('arm',sort=False):
        a = ds[ds.arm==k]
        assert list(a.date)==list(dates)
        targets[k] = t.dense(v)
        np.testing.assert_allclose(targets[k].sum(2),a[['long','short']],rtol=0,atol=1.e-12)
    return t,targets


def settle(phase):
    t,targets = execution(phase)
    sub = 'validation' if phase=='validation' else 'test'
    refs = {k:pd.read_parquet(k/f'{sub}_weekly.parquet') for k in (detail.MAIN,detail.NET)}
    refs[detail.PARENT] = pd.read_parquet(detail.PARENT/f'{phase}_weekly.parquet')
    ledgers,errors = [],{}
    for k,target in targets.items():
        prior = refs[(detail.MAIN if k=='TREND' else detail.NET) if k in detail.passed() else detail.PARENT]
        for fee,rate in book.COSTS:
            current = t.replay(target,fee,rate)
            saved = prior[prior.arm.eq(k)&prior.fee.eq(fee)]
            assert len(saved)==(153 if phase=='validation' else 295 if k in detail.passed() else 302)
            errors[f'{k}_{fee}'] = book.assert_same(current.iloc[:len(saved)],saved)
            adverse = t.replay(target,fee,rate,penalty=.2)
            ledgers.append(current.assign(arm=k,fee=fee,net_missing20=adverse.net.to_numpy(),
                           long_target=target[:,0].sum(1),short_target=target[:,1].sum(1)))
    file = OUT/f'{phase}_weekly.parquet'
    save(file,pd.concat(ledgers,ignore_index=True))
    save(OUT/f'{phase}_checks.json',dict(errors=errors,weekly=sha(file)))
    print(phase,'largest weekly error',max(errors.values()),flush=True)


def ledger(phase):
    file = OUT/f'{phase}_weekly.parquet'
    assert sha(file)==read(OUT/f'{phase}_checks.json')['weekly']
    return pd.read_parquet(file)


def prices():
    t,targets = execution('continuous')
    w = ledger('continuous')
    daily.RAW,daily.HFQ = obs.Q1/'raw.parquet',obs.Q1/'hfq.parquet'
    market = daily.market(t)
    paths,errors,hashes = [],{},{}
    earlier = {}
    for folder in (fixed.review.DAILY,obs.source('joint_budget'),detail.MAIN,detail.NET):
        for r in read(folder/'summary.json')['paths']:
            if r['phase']=='test' and r['period']=='all':
                earlier[r['arm'],r['fee'],r['stress']] = r['dd']
    for k,target in targets.items():
        tracks = daily.paths(t,market,target*t.fill)
        for fee,rate in book.COSTS:
            f = OUT/f'continuous_{k}_{fee}.parquet'
            g = w[w.arm.eq(k)&w.fee.eq(fee)]
            def make():
                normal = daily.account(t,tracks,g)
                adverse = daily.account(t,tracks,t.replay(target,fee,rate,penalty=.20))
                assert normal.time.equals(adverse.time)
                return normal.assign(nav_missing20=adverse.nav)
            points = cached(f,make)
            hashes[f.name] = sha(f)
            for stress in (False,True):
                p = points if not stress else points.assign(nav=points.nav_missing20)
                q = g if not stress else g.assign(net=g.net_missing20)
                out = daily.summaries(q,p)
                previous = daily.summaries(q.iloc[:295],p[p.date<=obs.ORIGINAL])[0]
                err = abs(previous['dd']-earlier[k,fee,stress])
                assert err<1.e-10,(k,fee,stress,err)
                errors[f'{k}_{fee}_{int(stress)}'] = float(err)
                paths.extend(dict(phase='continuous',arm=k,fee=fee,stress=stress,**r) for r in out)
        print('valued',k,flush=True)
    save(OUT/'marks.json',dict(paths=paths,errors=errors,files=hashes))


def audit():
    rows,deleted,contributions = [],[],[]
    marks = read(OUT/'marks.json')
    assert all(sha(OUT/k)==v for k,v in marks['files'].items())
    for phase in obs.PHASES:
        t,targets = execution(phase)
        w = ledger(phase)
        ds = pd.read_parquet(OUT/f'{phase}_decisions.parquet')
        sizes = [153] if phase=='validation' else [295,302]
        for fee,rate in book.COSTS:
            part = cached(OUT/f'{phase}_fees_{fee}.parquet',lambda:metrics.prices(t,targets,fee,rate,w))
            rows.append(part)
            if phase=='continuous':
                paths = {k:pd.read_parquet(OUT/f'continuous_{k}_{fee}.parquet') for k in targets}
            for n in sizes:
                contributions.extend(metrics.contribution(w,ds,fee,k,n) for k in detail.passed())
                if phase=='continuous':
                    x = metrics.omissions(w,paths,fee,n)
                    for k in targets:
                        seen = x[x.arm.eq(k)&x.removed.eq(0)].iloc[0]
                        if n==302:
                            expected, = [r['dd'] for r in marks['paths'] if r['arm']==k and r['fee']==fee
                                         and not r['stress'] and r['period']=='all']
                            assert abs(seen['mark']-expected)<1.e-10
                        old = part[part.arm.eq(k)&part.weeks.eq(n)&part.extra.eq(0)].iloc[0]
                        for field in ('cagr','bp','dd','sharpe'):
                            assert abs(old[field]-seen[field])<1.e-10
                    deleted.append(x)
            print('cost and exposure',phase,fee,flush=True)
    save(OUT/'friction.parquet',pd.concat(rows,ignore_index=True))
    save(OUT/'omissions.parquet',pd.concat(deleted,ignore_index=True))
    save(OUT/'contributions.json',contributions)


def report():
    data = dict(selected=detail.passed(),paths=read(OUT/'marks.json')['paths'],changes=read(OUT/'contributions.json'))
    table = pd.read_parquet(OUT/'friction.parquet')
    for phase in obs.PHASES:
        w = ledger(phase)
        data[phase+'_metrics'] = book.compare(w)
        data[phase+'_checks'] = read(OUT/f'{phase}_checks.json')
        for row in data[phase+'_metrics']:
            if row['period']=='all':
                v = table[(table.weeks==row['weeks'])&(table.arm==row['arm'])&
                          (table.fee==row['fee'])&(table.extra==0)]
                assert len(v)==1
                for field in ('cagr','bp','sharpe','dd'):
                    assert abs(row[field]-v[field].iloc[0])<1.e-10
    for n in (1,6,7):
        small = []
        for (k,f),g in w.groupby(['arm','fee']):
            v = g.iloc[295:301] if n==6 else g.iloc[-n:]
            path = np.r_[1.,(1.+v.net).cumprod()]
            small.append(dict(arm=k,fee=int(f),weeks=n,compound=float(path[-1]-1.),
                         bp=float(v.net.mean()*1.e4),turn=float(v.turnover.mean()),
                         dd=float(1.-(path/np.maximum.accumulate(path)).min())))
        data['added'+str(n)] = small
    data['files'] = fixed.stamp()
    save(OUT/'summary.json',data)
    print('verified',len(w),len(data['paths']),len(table),flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for p in obs.PHASES:
            steps[p+'_plan'] = [f'{p}_{k}.parquet' for k in ('decisions','intents','shocks')]+[p+'_lock.json']
            steps[p] = [p+'_weekly.parquet',p+'_checks.json']
        steps.update(prices=['marks.json'],audit=['friction.parquet','omissions.parquet','contributions.json'],
                     report=['summary.json'])
        needs = list(dict.fromkeys(fixed.NEEDS+obs.dependencies()+['downside_guard_a001_report',
             'net_exposure_a001_report','policy_rebuild_a001_report']))
        modules = (obs,obs.policy,detail,detail.risk,detail.stress,detail.stress.limits,metrics,metrics.friction)
        recovery = [ROOT/'docs/research_20261214_risk_rebuild_recovery.md',
                    ROOT/'docs/evidence/20261214_risk_rebuild_recovery/a001.json',
                    ROOT/'tests/test_risk_attribution.py']
        publish(Path(__file__),sys.argv[2],lambda:list(detail.inputs())+recovery,steps,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(v.__file__) for v in modules])
    elif stage.endswith('_plan'):
        detail.plan(stage.split('_')[0])
    elif stage in obs.PHASES:
        settle(stage)
    else:
        dict(preflight=preflight,prices=prices,audit=audit,report=report)[stage]()
