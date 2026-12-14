"""Revalue a capped short sleeve before choosing a cost-aware minority allocation."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_scenarios as fixed
import hybrid_portfolio as book
import run_net_hedge as hedge
import run_short_disagreement as short
from hybrid_persistent import O, OUT, ROOT, read, save, sha, publish

LIMIT = O/'short_disagreement_v1/a001'
REFS = dict(BASE=fixed.NET,TAIL=fixed.NET,BOUND=fixed.NET,BUDGET=LIMIT,HALVES=LIMIT)
PROTOCOL = ROOT/'docs/research_20261213_joint_budget_protocol.md'
CANDIDATES = ('JOINT','LINK')


def inputs():
    return (fixed.inputs()+fixed.parent(LIMIT,'short_disagreement',['intents','weekly'])
            +hedge.inputs()+short.inputs())


def combine(a,b):
    """Create unmasked baskets, even if the old direction is long or short."""
    long = a.loc[a.side==1,['date','side','symbol','equal','tail']]
    def lookup(r):
        return r[r.side==-1].groupby('date').symbol.agg(tuple).to_dict()
    p,q = lookup(a),lookup(b)
    assert set(p)==set(q)
    rows = []
    for d in sorted(p):
        w,k,theta = short.union(p[d],q[d])
        rows.extend((d,-1,s,v[3],v[4],k,theta) for s,v in w.items())
    shorts = pd.DataFrame(rows,columns=['date','side','symbol','budget','halves','k','theta'])
    def make(col):
        r = pd.concat([long,shorts[['date','side','symbol']].assign(equal=shorts[col],tail=shorts[col])])
        r = r.sort_values(['date','side','symbol']).reset_index(drop=True)
        assert not r.duplicated(book.KEY+['side']).any()
        np.testing.assert_allclose(r.groupby(['date','side'])['tail'].sum(),1.,atol=1e-12,rtol=0)
        return r
    return make('budget'),make('halves'),shorts.groupby('date')[['k','theta']].first()


def target(share,h):
    return share*(1.-h)+(1.-share)*h


def design(phase,arms):
    assert set(arms)<=set(CANDIDATES)
    (orig,other),active = short.parent.rosters(phase)
    budget,halves,changes = combine(orig,other)
    sign = book.legacy(active.index,phase)
    assert sign.notna().equals(active)
    primary = sign.gt(0).astype(float)
    a = pd.read_parquet(fixed.NET/f'{phase}_allocation.parquet')
    orders = [a[a.arm.eq(k)] for k in ('BASE','TAIL','BOUND')]
    h = (orders[2].set_index('date').long_target-primary).abs()
    assert h.index.equals(active.index) and h.le(.25+1e-12).all()
    orders.extend(book.decision(k,active,primary,'tail') for k in ('BUDGET','HALVES'))
    signals = pd.DataFrame(dict(active=active,old_long=sign.gt(0),BOUND_hedge=h)).join(changes)
    assert signals.k.notna().equals(active)
    if 'LINK' in arms:
        orders.append(book.decision('LINK',active,target(primary,h),'tail'))
    if 'JOINT' in arms:
        state = hedge.risk(phase,orig,active)
        prev = hedge.solve(orig,state,'BOUND')
        np.testing.assert_allclose(prev.hedge,h,atol=1e-12,rtol=0)
        forecast = hedge.scenario.forecast(budget.assign(equal=budget['tail']),active.index)
        np.testing.assert_allclose(forecast.p_up,state.p_up,atol=1e-14,rtol=0)
        signals = signals.join(state[['fast','slow','p_up','worst','risk']].add_prefix('BOUND_'))
        state['fast'] = forecast.edge+(.12-.0835)*7/365
        state['risk'] = forecast.risk
        state['worst'] = np.minimum(-state.old_sign*state.fast,-state.old_sign*state.slow)
        assert np.isfinite(state.loc[active,['worst','fast','slow','risk']]).all().all()
        own = hedge.solve(budget,state,'BOUND')
        assert own.hedge.le(.25).all() and (own.hedge[~active]==0).all()
        assert state.worst[own.hedge.gt(0)].gt(0).all()
        signals = signals.join(state[['fast','worst','risk']]).join(own.add_prefix('JOINT_'))
        orders.append(book.decision('JOINT',active,target(primary,own.hedge),'tail'))
    frames = []
    reference = pd.read_parquet(LIMIT/f'{phase}_intents.parquet').set_index(book.KEY+['side'])
    for plan in orders:
        k = plan.arm.iloc[0]
        r = orig if k in ('BASE','TAIL','BOUND') else halves if k=='HALVES' else budget
        intent = book.orders(r,plan).assign(arm=k)
        if k in ('BUDGET','HALVES'):
            v = intent.set_index(book.KEY+['side']).target
            assert v.index.is_unique and v.index.sort_values().equals(reference.index.sort_values())
            np.testing.assert_allclose(v,reference[k].reindex(v.index),atol=1e-12,rtol=0)
        frames.append(intent)
    return dict(intents=pd.concat(frames,ignore_index=True),allocation=pd.concat(orders,ignore_index=True),
                signals=signals.rename_axis('date').reset_index())


def gate(phase,arm,res):
    values = {(r['arm'],r['fee'],r['period']):r for r in res['metrics']}
    marks = {(r['arm'],r['fee'],r['period']):r['dd'] for r in res['paths'] if not r['stress']}
    checks = {}
    for f,_ in book.COSTS:
        if phase=='validation':
            for p in ('early','2020'):
                checks[f'{f}_{p}_bp'] = values[arm,f,p]['delta']
        for p in (('all',) if phase=='validation' else ('all','early')):
            a,b = values[arm,f,p],values['BASE',f,p]
            for field in ('bp','cagr','sharpe','dd'):
                checks[f'{f}_{p}_{field}'] = (a[field]-b[field])*(-1 if field=='dd' else 1)
            checks[f'{f}_{p}_daily'] = marks['BASE',f,p]-marks[arm,f,p]
    return dict(passed=all(v>0. for v in checks.values()),differences=checks,
                material=all(v>=.01 for k,v in checks.items() if k.endswith('_daily')))


def attribution(w,signals,pairs):
    rows = []
    for fee,g in w.groupby('fee'):
        old = signals.set_index('date')
        z = {k:v.set_index('date') for k,v in g.groupby('arm')}
        for arm,ref in pairs:
            assert z[arm].index.equals(z[ref].index) and old.index.equals(z[arm].index)
            d = (z[arm][book.CHECKS]-z[ref][book.CHECKS])*1e4
            np.testing.assert_allclose(d.net,d.gross_ret-d.trading_cost-d.borrow_cost,atol=1e-10,rtol=0)
            for side,part in [('all',d),('long',d[old.old_long]),('short',d[old.active&~old.old_long])]:
                assert len(part)>10
                net = np.sort(part.net)
                rows.append(dict(arm=arm,base=ref,fee=int(fee),direction=side,count=len(net),
                                 gross=part.gross_ret.sum()/len(d),trading=-part.trading_cost.sum()/len(d),
                                 borrow=-part.borrow_cost.sum()/len(d),contribution=part.net.sum()/len(d),
                                 mean=float(net.mean()),trim5=float(net[:-5].mean()),trim10=float(net[:-10].mean())))
    return rows


def preflight():
    inputs()
    for k in range(11):
        p,q = list(range(10)),list(range(k,k+10))
        w,_,_ = short.union(p,q)
        assert max(x[3] for x in w.values())<=.1+1e-15
    save(OUT/'ready.json',dict(unions=11,rolls=fixed.review.check()))


def settle(phase):
    arms,data = fixed.check_lock(phase,design)
    pairs = [(a,b) for a in ['BUDGET','HALVES',*arms] for b in ('BASE','TAIL','BOUND')]
    pairs.extend((k,'BUDGET') for k in arms)
    if len(arms)==2:
        pairs.append(('JOINT','LINK'))
    res = fixed.replay(phase,data,REFS,pairs)
    res['gates'] = {k:gate(phase,k,res) for k in ['BUDGET','HALVES',*arms]}
    signals = data['signals']
    res['attribution'] = attribution(pd.read_parquet(OUT/f'{phase}_weekly.parquet'),signals,pairs)
    if 'JOINT' in arms:
        res['changes'] = dict(used=int(signals.JOINT_hedge.gt(0).sum()),
            changed=int((signals.JOINT_hedge-signals.BOUND_hedge).abs().gt(1e-12).sum()),
            mean=float(signals.JOINT_hedge.mean()),mean_disagreement=float(signals.k.mean()))
    else:
        res['changes'] = {}
    save(OUT/f'{phase}.json',res)
    if phase=='validation':
        chosen = [a for a in arms if res['gates'][a]['passed']]
        save(OUT/'choice.json',dict(selected=chosen,files={k:sha(OUT/k) for k in
              ('validation_lock.json','validation_weekly.parquet','validation.json')}))
        print('selected',chosen,flush=True)


def selected():
    r = read(OUT/'choice.json')
    assert all(sha(OUT/k)==v for k,v in r['files'].items())
    assert r['selected']==[k for k in CANDIDATES if read(OUT/'validation.json')['gates'][k]['passed']]
    return r['selected']


def plan(phase):
    arms = selected() if phase=='test' else CANDIDATES
    fixed.seal(phase,arms,design(phase,arms))


def report():
    arms = selected()
    assert arms==read(OUT/'test_lock.json')['arms']
    data = fixed.gather(fixed.PHASES)
    data['selected'] = arms
    for phase in fixed.PHASES:
        detail = read(OUT/f'{phase}.json')
        for k in ('attribution','changes','gates'):
            data[phase+'_'+k] = detail[k]
    data['passed'] = [k for k in arms if data['test_gates'][k]['passed']]
    data['material'] = [k for k in data['passed'] if all(data[p+'_gates'][k]['material'] for p in fixed.PHASES)]
    save(OUT/'summary.json',data)
    print('passed',data['passed'],'material',data['material'],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        stages = dict(preflight=['ready.json'],plan=['validation_lock.json','validation_intents.parquet'],
                      validation=['validation.json','choice.json','validation_weekly.parquet','validation_intervals.parquet'],
                      conditional=['test_lock.json','test_intents.parquet'],
                      history=['test.json','test_weekly.parquet','test_intervals.parquet'],report=['summary.json'])
        scripts = [Path(m.__file__) for m in (short,hedge,hedge.scenario,hedge.hybrid_trial)]
        publish(Path(__file__),sys.argv[2],inputs,stages,fixed.NEEDS+['short_disagreement_a001_report'],
                deps=fixed.deps()+scripts,protocol=PROTOCOL)
    else:
        dict(preflight=preflight,plan=lambda:plan('validation'),validation=lambda:settle('validation'),
             conditional=lambda:plan('test'),history=lambda:settle('test'),report=report)[stage]()
