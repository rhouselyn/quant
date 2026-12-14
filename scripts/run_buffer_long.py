"""Replace a virtual long sleeve's persistent memory by prior planned positions or zero."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import leg_trial as legs
import long_tail as tail
from hybrid_persistent import O, OUT, ROOT, publish, read, save

audit, book, fixed, c = legs.audit, legs.book, legs.fixed, legs.c
PARENTS = dict(ONBOOK='SPLIT',FRESH='SPLIT')
PROTOCOL = ROOT/'docs/research_20261214_buffer_long_protocol.md'


def inputs():
    src = legs.sources()+audit.signed('b0_origin',['validation_long.parquet','continuous_long.parquet'])
    src += audit.signed('sign_delay')
    assert read(audit.run('b0_origin')/'summary.json')['accepted']
    return list(dict.fromkeys(src+[ROOT/'tests/test_buffer_long.py',
         ROOT/'docs/research_20261214_b0_origin_results.md',ROOT/'docs/research_20261214_sign_delay_protocol.md']))


def project(names,proposal,memory,arm):
    if arm not in PARENTS or len(names)!=20 or len(set(names))!=20:
        raise ValueError('invalid arm or long roster')
    last = np.array([memory.get(k,0.) for k in names]) if arm=='ONBOOK' else np.zeros(20)
    weight,dual = tail.project(proposal,last)
    assert abs(weight.sum()-1.)<1.e-12 and weight.min()>=.025-1.e-12 and weight.max()<=.075+1.e-12
    return weight,last,dual


def prior_label(previous):
    if previous is None:
        return 'initial'
    if not previous:
        return 'cash'
    v = sum(previous.values())
    return 'short' if v<1.e-12 else ('long' if v>1.-1.e-12 else 'protected')


def observations(phase,panel,roster):
    side = c.reference(phase,'scenarios').set_index('date',verify_integrity=True)
    assert set(side.arm)=={'SPLIT'} and side.index.equals(panel.index[panel.active])
    name = 'validation' if phase=='validation' else 'continuous'
    q = pd.read_parquet(audit.run('b0_origin')/f'{name}_long.parquet',filters=[('date','<=',panel.index[-1])])
    assert pd.DatetimeIndex(q.date.unique()).equals(panel.index) and len(q)==len(panel)*20
    observations = []
    for date,row in panel.iterrows():
        if not row.active:
            observations.append(None)
            continue
        g = q.loc[q.date.eq(date)].sort_values('symbol')
        r = roster[roster.date.eq(date)]
        long = r[r.side.eq(1)].sort_values('symbol')
        assert list(long.symbol)==list(g.symbol) and g.session.max()<=date
        np.testing.assert_allclose(long.unit,g.weight,rtol=0,atol=1.e-12)
        names,moves,last = legs.price_moves(date)
        assert last==pd.Timestamp(row.through)
        s_loss = legs.losses(r,names,moves,-1)
        m = -moves[:,names.get_indexer(g.symbol)]
        assert names.get_indexer(g.symbol).min()>=0
        up = bool(side.at[date,'main_long'])
        h = legs.hedge(up,row.trend,m@g.weight.to_numpy(),s_loss)
        assert abs(h-side.at[date,'hedge'])<1.e-12
        assert abs((1.-h if up else h)-(row.up if up else row.down))<1.e-12
        observations.append((date,up,h,row.trend,m,s_loss,g))
    return observations


def simulate(arm,cases):
    prev = None
    out,targets = [],[]
    for case in cases:
        if case is None:
            prev = {}
            continue
        date,up,base,trend,m,s_loss,g = case
        weight,last,dual = project(g.symbol,g.proposal.to_numpy(),prev or {},arm)
        if arm=='FRESH' or last.sum()<1.e-12:
            np.testing.assert_allclose(weight,g.reset,rtol=0,atol=1.e-12)
        h = legs.hedge(up,trend,m@weight,s_loss)
        share = 1.-h if up else h
        move = .5*np.abs(g.weight.to_numpy()-weight).sum()
        change = .5*np.abs(g.weight.to_numpy()*(1.-base if up else base)-share*weight).sum()
        out.append(dict(arm=arm,date=date,main_long=up,hedge=h,original=base,long_target=share,
                        after=prior_label(prev),prior_share=float(sum((prev or {}).values())),overlap=float(last.sum()),
                        unchanged=int((np.abs(last-weight)<1.e-12).sum()),dual=dual,unit_move=move,
                        position_move=change,hedge_change=abs(h-base)))
        prev = dict(zip(g.symbol,share*weight,strict=True))
        targets.append(pd.DataFrame(dict(date=date,symbol=list(g.symbol),side=1,unit=weight)))
    return pd.DataFrame(out).set_index('date'),pd.concat(targets,ignore_index=True)


def design(phase,arms):
    panel,roster,_ = c.decode(phase)
    cases = observations(phase,panel,roster)
    alloc,orders = [c.reference(phase,'allocation')],[c.reference(phase,'intents')]
    scenarios = []
    for k in arms:
        f,long = simulate(k,cases)
        for stop in (panel.index.get_loc(f.index[0])+1,len(cases)//2,len(cases)-1):
            prefix,sub = simulate(k,cases[:stop])
            pd.testing.assert_frame_equal(prefix,f.iloc[:len(prefix)],check_exact=True)
            pd.testing.assert_frame_equal(sub,long.iloc[:len(sub)],check_exact=True)
        updated = pd.concat([long,roster[roster.side.eq(-1)]],ignore_index=True)
        legs.add_orders(k,panel,updated,f,alloc,orders)
        scenarios.append(f.reset_index())
    return dict(allocation=pd.concat(alloc,ignore_index=True),intents=pd.concat(orders,ignore_index=True),
                scenarios=pd.concat(scenarios,ignore_index=True))


def summarize(q):
    q['simpler'] = []
    if 'FRESH' in q['selected'] and all(q[p+'_verdict']['FRESH']['gates']['simpler'] for p in fixed.PHASES):
        q['simpler'].append('FRESH')
    q['changes'] = {}
    for p in (fixed.PHASES if q['selected'] else ('validation',)):
        summary = {}
        for k,g in pd.read_parquet(OUT/f'{p}_scenarios.parquet').groupby('arm',sort=False):
            def detail(f):
                return dict(weeks=len(f),unit=int(f.unit_move.gt(1.e-12).sum()),
                    position=int(f.position_move.gt(1.e-12).sum()),guard=int(f.hedge_change.gt(1.e-12).sum()),
                    avg_unit=float(f.unit_move.mean()),avg_position=float(f.position_move.mean()),
                    avg_guard=float(f.hedge_change.mean()),max_guard=float(f.hedge_change.max()))
            summary[k] = dict(total=detail(g),after={t:detail(a) for t,a in g.groupby('after')})
        q['changes'][p] = summary


def preflight():
    data = inputs()
    names = list(range(20))
    p = np.arange(1.,21.)/210.
    old = {k:.05 for k in names}
    a,b = [project(names,p,old,k)[0] for k in PARENTS]
    assert np.max(np.abs(a-b))>1.e-3
    np.testing.assert_allclose(project(names,p,{},'ONBOOK')[0],b,rtol=0.,atol=1.e-14)
    assert prior_label(dict.fromkeys(names,0.))=='short'
    save(OUT/'ready.json',dict(inputs=len(data),parents=PARENTS,previous='planned long targets',cash='clear'))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(preflight=['ready.json'],**legs.trial.stages())
        needs = fixed.NEEDS+[read(audit.run(k)/'jobs.json')[-1]['id'] for k in
                             ('root_kit','plain_guard','day_root','b0_origin','sign_delay')]
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,
                deps=legs.trial.deps()+[Path(m.__file__) for m in (legs,tail)])
    elif cmd=='preflight':
        preflight()
    else:
        legs.LegTrial(PARENTS,design).run(cmd,summarize)
