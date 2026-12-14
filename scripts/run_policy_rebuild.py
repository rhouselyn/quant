"""Rebuild candidate portfolios as an offline decision module, price costs and extend the ledger."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_scenarios as fixed
import implementation_friction as friction
import policy_observations as obs
import run_daily_marks as daily
from hybrid_persistent import OUT, ROOT, read, save, sha, cached, publish

PROTOCOL = ROOT/'docs/research_20261213_policy_rebuild_protocol.md'


def preflight():
    obs.inputs()
    selection = obs.policies()
    sample = obs.policy.Observation('2000-01-01',True,True,{str(k):.05 for k in range(20)},
             [str(n) for n in range(10)],[str(n) for n in range(10,20)],.5,-.01,
             {str(k):(-.05,.02) for k in range(20)})
    for d in obs.policy.replay([sample],selection):
        assert d.facts['turn']==1. or abs(d.facts['turn']-1.)<1.e-12
        if d.policy in ('BOUND','JOINT','LINK'):
            assert d.facts['hedge']>0.
    save(OUT/'ready.json',dict(selected=selection,calendar='2026-11-27',dependencies=obs.dependencies()))


def execution(phase):
    ds,w = obs.frozen(phase)
    dates = pd.DatetimeIndex(ds.date.unique())
    plans = {k:g.drop(columns='arm') for k,g in w.groupby('arm')}
    if phase=='validation':
        raw = pd.read_parquet(book.frame_path(phase))
        assert len(dates)==153
    else:
        dec = obs.source('december_book')
        ext = pd.read_parquet(dec/'execution.parquet')
        assert sha(dec/'execution.parquet')==read(dec/'execution.json')['sha256']
        earlier = pd.read_parquet(book.frame_path('test'),columns=list(ext.columns),
                                  filters=[('date','<=',obs.ORIGINAL)])
        raw = pd.concat([earlier,ext[ext.date>obs.ORIGINAL]],ignore_index=True)
        assert len(dates)==302 and dates[-1]==obs.END and raw.date.max()==obs.END
        existing = pd.read_parquet(dec/'targets.parquet',filters=[('date','<=',obs.END)])
        for k in ('T2','QUORUM'):
            assert k in set(existing.arm)
            plans[k] = existing[existing.arm.eq(k)].drop(columns='arm')
    t = book.Tape(raw,dates)
    targets = {k:t.dense(g) for k,g in plans.items()}
    for k,a in ds.groupby('arm'):
        np.testing.assert_allclose(targets[k].sum(2),a[['long','short']],rtol=0,atol=1.e-12)
    return t,targets


def settle(phase):
    t,targets = execution(phase)
    prefix = 'validation' if phase=='validation' else 'test'
    roots = ('joint_budget','short_disagreement')
    refs = [pd.read_parquet(obs.source(tag)/f'{prefix}_weekly.parquet') for tag in roots]
    if phase=='continuous':
        refs.append(pd.read_parquet(obs.source('december_book')/'weekly.parquet'))
        assert t.schedule.exit_at.iloc[-1].date().isoformat()=='2026-12-07'
    groups,errors = [],{}
    for k,target in targets.items():
        for fee,rate in book.COSTS:
            w = t.replay(target,fee,rate)
            seen = []
            for i,previous in enumerate(refs):
                prior = previous[previous.arm.eq(k)&previous.fee.eq(fee)]
                if len(prior):
                    errors[f'{k}_{fee}_{i}'] = book.assert_same(w.iloc[:len(prior)],prior)
                    seen.append(len(prior))
            assert seen and max(seen)>=(153 if phase=='validation' else 295)
            adverse = t.replay(target,fee,rate,penalty=.2)
            groups.append(w.assign(arm=k,fee=fee,net_missing20=adverse.net.to_numpy(),
                          long_target=target[:,0].sum(axis=1),short_target=target[:,1].sum(axis=1)))
    w = pd.concat(groups,ignore_index=True)
    save(OUT/f'{phase}_weekly.parquet',w)
    save(OUT/f'{phase}_checks.json',dict(checks=errors,weekly=sha(OUT/f'{phase}_weekly.parquet')))
    print(phase,'ledger checked',len(errors),max(errors.values()),flush=True)


def ledger(phase):
    file = OUT/f'{phase}_weekly.parquet'
    assert sha(file)==read(OUT/f'{phase}_checks.json')['weekly']
    return pd.read_parquet(file)


def prices():
    marks,errors = [],{}
    phase = 'continuous'
    t,targets = execution(phase)
    daily.RAW,daily.HFQ = obs.Q1/'raw.parquet',obs.Q1/'hfq.parquet'
    market = daily.market(t)
    w = ledger(phase)
    old = {}
    for source in [fixed.review.DAILY,obs.source('joint_budget')]:
        for row in read(source/'summary.json')['paths']:
            if row['phase']=='test' and row['period']=='all':
                old[row['arm'],row['fee'],row['stress']] = row['dd']
    for k,target in targets.items():
        tracks = daily.paths(t,market,target*t.fill)
        for fee,rate in book.COSTS:
            one = w[w.arm.eq(k)&w.fee.eq(fee)]
            def create():
                normal = daily.account(t,tracks,one)
                adverse = daily.account(t,tracks,t.replay(target,fee,rate,penalty=.2))
                assert normal.time.equals(adverse.time)
                return normal.assign(nav_missing20=adverse.nav)
            points = cached(OUT/f'{phase}_{k}_{fee}.parquet',create)
            for stress in (False,True):
                a = points if not stress else points.assign(nav=points.nav_missing20)
                weekly = one if not stress else one.assign(net=one.net_missing20)
                stats = daily.summaries(weekly,a)
                before = daily.summaries(weekly.iloc[:295],a[a.date<=obs.ORIGINAL])[0]
                err = float(abs(before['dd']-old[k,fee,stress]))
                assert err<=1.e-10,(k,fee,stress,err)
                errors[f'{k}_{fee}_{int(stress)}'] = err
                marks.extend(dict(phase=phase,arm=k,fee=int(fee),stress=stress,**r) for r in stats)
        print('marked',phase,k,flush=True)
    save(OUT/'marks.json',dict(paths=marks,checks=errors))


def costs():
    rows = []
    for phase in obs.PHASES:
        t,targets = execution(phase)
        w = ledger(phase)
        for fee,rate in book.COSTS:
            p = OUT/f'{phase}_fees_{fee}.parquet'
            part = cached(p,lambda:pd.DataFrame(friction.sensitivity(t,targets,fee,rate,w)))
            rows.append(part)
            print('costs',phase,fee,len(part),flush=True)
    save(OUT/'friction.parquet',pd.concat(rows,ignore_index=True))


def report():
    w = ledger('continuous')
    data = dict(paths=read(OUT/'marks.json')['paths'],mark_errors=read(OUT/'marks.json')['checks'],
                selected=read(OUT/'ready.json')['selected'])
    table = pd.read_parquet(OUT/'friction.parquet')
    for phase in obs.PHASES:
        book_data = ledger(phase)
        data[phase+'_metrics'] = book.compare(book_data)
        data[phase+'_checks'] = read(OUT/f'{phase}_checks.json')
        data[phase+'_lock'] = read(OUT/f'{phase}_lock.json')
        for r in data[phase+'_metrics']:
            if r['period']!='all':
                continue
            v = table[table.weeks.eq(r['weeks'])&table.arm.eq(r['arm'])&table.fee.eq(r['fee'])&table.extra.eq(0)]
            assert len(v)==1
            for field in ('bp','cagr','sharpe','dd'):
                assert abs(r[field]-v[field].iloc[0])<1.e-10
    for n in (1,6,7):
        sample = []
        for (arm,fee),g in w.groupby(['arm','fee']):
            v = g.iloc[295:301] if n==6 else g.iloc[-n:]
            assert len(v)==n
            nav = np.r_[1.,(1.+v.net).cumprod()]
            sample.append(dict(arm=arm,fee=int(fee),weeks=n,compound=float(nav[-1]-1.),
                          bp=float(v.net.mean()*1.e4),turn=float(v.turnover.mean()),
                          dd=float(1.-np.min(nav/np.maximum.accumulate(nav)))))
        data[f'added{n}'] = sample
    data['files'] = fixed.stamp()
    data['files'].update({p.name:sha(p) for p in OUT.glob('*_observations.jsonl')})
    save(OUT/'summary.json',data)
    print('audited',len(w),'settlements',len(data['paths']),'risk paths',len(table),'fee cases',flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'],
                     validation_plan=['validation_observations.jsonl','validation_decisions.parquet',
                                      'validation_intents.parquet','validation_lock.json'],
                     continuous_plan=['continuous_observations.jsonl','continuous_decisions.parquet',
                                      'continuous_intents.parquet','continuous_lock.json'],
                     validation=['validation_weekly.parquet','validation_checks.json'],
                     continuous=['continuous_weekly.parquet','continuous_checks.json'],
                     prices=['marks.json'],costs=['friction.parquet'],report=['summary.json'])
        needs = list(dict.fromkeys(fixed.NEEDS+obs.dependencies()))
        publish(Path(__file__),sys.argv[2],obs.inputs,steps,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(x.__file__) for x in (obs,obs.policy,friction)])
    else:
        dict(preflight=preflight,validation_plan=lambda:obs.commit('validation'),
             continuous_plan=lambda:obs.commit('continuous'),validation=lambda:settle('validation'),
             continuous=lambda:settle('continuous'),prices=prices,costs=costs,report=report)[stage]()
