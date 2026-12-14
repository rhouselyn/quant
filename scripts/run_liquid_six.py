"""Single P6 basket, two capital allocations and two established risk rules."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import liquid_legs as liq
import run_lite_guard as old
import continuation_account as audit
from hybrid_persistent import ROOT, O, P6, OUT, read, save, sha

trial,book,risk = old.trial,old.book,old.risk
PROTOCOL = ROOT/'docs/research_20261214_liquid_six_protocol.md'
STUDY = audit.run('lite_guard')
MASK = audit.run('name_supply')
TRAIN = O/'rolling_short_v1/a001'
HIST = P6/'P6_MUON_SQRELU/seed42/oof_source.parquet'
ARMS = ('FLOWSP','PULSE6','FLOWPU')
PAIRS = [('FLOWPU','PULSE6'),('FLOWSP','FLOWPU')]
REFS = {**dict.fromkeys(('BASE','TAIL','PULSE','SPLIT'),old.PLAIN),'PLAIN6':STUDY}
NEEDS = [*old.NEEDS,'lite_guard_a001_report','name_supply_a001_report','rolling_short_a001_report']
DEPS = old.DEPS + [Path(m.__file__) for m in (liq,old,audit)]


def inputs():
    paths = old.inputs()+audit.signed('lite_guard',
        [f'{p}_{k}.parquet' for p in ('validation','test') for k in ('weekly','allocation','intents','scenarios')])
    paths += audit.signed('name_supply',['validation_screens.parquet','continuous_screens.parquet'])
    p = ROOT/'docs/evidence/20261213_rolling_short'
    assert sha(TRAIN/'summary.json') == sha(p/'summary.json') == read(p/'archive.json')['summary.json']
    paths.extend([p/'archive.json',p/'summary.json'])
    paths += book.locked(TRAIN/'summary.json',TRAIN/'orders.parquet',TRAIN/'availability.parquet')
    paths += book.locked(TRAIN/'manifest.json',HIST)
    paths += [ROOT/f'docs/research_20261214_{k}_results.md' for k in ('lite_guard','name_supply')]
    paths.append(ROOT/'tests/test_liquid_legs.py')
    return paths


def amounts(first,last):
    cal = pd.DatetimeIndex(pd.read_parquet(risk.marks.CAL,columns=['trade_date']).trade_date)
    i,j = cal.searchsorted([first,last],side='right')
    grid = cal[i-20:j]
    assert len(grid)>=20
    df = pd.read_parquet(risk.marks.RAW,columns=book.KEY+['amount'],
                 filters=[('date','>=',grid[0]),('date','<=',grid[-1])])
    return df.pivot(index='date',columns='symbol',values='amount').reindex(grid)


def training():
    d = pd.read_parquet(TRAIN/'availability.parquet').set_index('date')
    days = d.index[d.fit]
    assert len(days)==355 and d.loc[days,'maturity'].max()<pd.Timestamp('2018-01-01',tz='Asia/Shanghai')
    # Retain all 358 original weekly targets when calculating turnover, even unpriced weeks.
    orders = pd.read_parquet(TRAIN/'orders.parquet')
    raw = amounts(d.index.min(),d.index.max())
    tradable = []
    turnover = []
    prev = {}
    for day,g in orders[orders.chosen].sort_values(book.KEY).groupby('date'):
        w,v = liq.dollars(raw,day,g.symbol.tolist())
        tradable += [dict(date=day,symbol=k,flow=weight,flat=.1) for k,weight in w.items()]
        event = dict(date=day)
        for label,weights in [('flat',dict.fromkeys(w,.1)),('flow',w)]:
            before = prev.get(label,{})
            event[label] = sum(abs(before.get(k,0.)-weights.get(k,0.)) for k in sorted(set(weights)|set(before)))
            prev[label] = weights
        turnover.append(event)
    assert len(turnover)==len(d)==358
    prices = pd.read_parquet(HIST,columns=book.KEY+['label_available_at','short_r'])
    frame = pd.DataFrame(tradable).merge(prices,on=book.KEY,how='left',validate='one_to_one')
    may = frame.label_available_at.lt(pd.Timestamp('2018-01-01',tz='Asia/Shanghai'))
    r = -frame.short_r.where(may)
    base = pd.DataFrame(turnover).set_index('date').loc[days].add_prefix('turn_')
    for label in ('flow','flat'):
        base[label] = (r*frame[label]).groupby(frame.date).sum(min_count=10).reindex(days)
    base['delta'] = base.flow-base.flat
    base['turn_gap'] = base.turn_flow-base.turn_flat
    assert base.delta.notna().any() and np.isfinite(base.turn_gap).all()
    save(OUT/'train_proxy.parquet',base.reset_index())
    def stat(x):
        return dict(weeks=len(x),complete=int(x.delta.count()),bp=float(x.delta.mean()*1e4),
                    turn=float(x.turn_gap.mean()),flat=float(x.flat.mean()*1e4),flow=float(x.flow.mean()*1e4))
    return dict(total=stat(base),years={str(y):stat(x) for y,x in base.groupby(base.index.year)},
                file=sha(OUT/'train_proxy.parquet'))


def proposals(phase,arms):
    raw = old.KIT/f'{phase}.npz'
    with np.load(raw,allow_pickle=False) as data:
        events = json.loads(data['observations'].tobytes())
        matrix = {k:data[f'x{k}'] for k in old.root.SEEDS}
    valid = [v for v in events if v['market']['active']]
    dates = pd.DatetimeIndex([v['market']['date'] for v in valid])
    amount = amounts(dates[0],dates[-1])
    close = risk.close_panel(dates[0],dates[-1])
    models = old.root.weights(old.KIT/'weights')
    states,unit = [],[]
    for j,(day,v) in enumerate(zip(dates,valid,strict=True)):
        m = {k:v['market'][k] for k in ('date','active','p6','b0','trend')}
        x = dict(symbols=v['features']['symbols'],**{f'x{k}':a[j] for k,a in matrix.items()})
        records,weights = liq.step(m,x,close,amount,models,['PLAIN6',*arms])
        if j in (0,len(dates)//2,len(dates)-1):
            result = liq.step(m,x,close.loc[:day],amount.loc[:day],models,['PLAIN6',*arms])
            assert result==(records,weights)
        states.extend(records)
        unit.extend(weights)
    return pd.DataFrame(states),pd.DataFrame(unit)


def design(phase,arms):
    decisions,unit = proposals(phase,arms)
    _,active = book.roster(phase)
    allocations, orders = [], []
    for k,src in REFS.items():
        for category,bucket in [('allocation',allocations),('intents',orders)]:
            g = pd.read_parquet(src/f'{phase}_{category}.parquet',filters=[('arm','=',k)])
            bucket.append(g[['date','arm','side','symbol','target']] if category=='intents' else g)
    for key in ['PLAIN6',*arms]:
        plan = decisions[decisions.arm.eq(key)].set_index('date')
        assert plan.index.equals(active[active].index)
        up = plan.main_long
        same = plan.hedge.groupby(up).transform('mean')
        np.testing.assert_allclose(plan.hedge.groupby(up).sum(),same.groupby(up).sum(),atol=1.e-12,rtol=0.)
        for name,h in ([(key,plan.hedge)] if key=='PLAIN6' else [(key,plan.hedge),('MATCH_'+key,same)]):
            long = h.where(~up,1.-h).reindex(active.index,fill_value=0.)
            schedule = book.decision(name,active,long,'tail')
            weights = unit[liq.RULES[key][0]].to_numpy()
            frame = unit[book.KEY+['side']].copy()
            share = frame.date.map(long).to_numpy()
            frame['target'] = weights*np.where(frame.side.eq(1),share,1.-share)
            frame = frame[frame.target.gt(0.)].assign(arm=name)
            assert not frame.duplicated(book.KEY+['side']).any()
            if key=='PLAIN6':
                ref = orders[list(REFS).index('PLAIN6')]
                idx = book.KEY+['side']
                a = frame.set_index(idx).target.sort_index()
                b = ref[ref.target.gt(0.)].set_index(idx).target.sort_index()
                assert a.index.equals(b.index)
                np.testing.assert_allclose(a,b,atol=1.e-12,rtol=0.)
                orig = pd.read_parquet(STUDY/f'{phase}_scenarios.parquet').set_index('date')
                np.testing.assert_array_equal(plan.main_long,orig.main_long)
                np.testing.assert_allclose(plan.hedge,orig.hedge,atol=1.e-12,rtol=0.)
                continue
            allocations.append(schedule)
            orders.append(frame)
    # The stress labels enter only as a consistency audit after orders are fixed.
    prior = 'validation' if phase=='validation' else 'continuous'
    screen = pd.read_parquet(MASK/f'{prior}_screens.parquet',
        columns=book.KEY+['p6','LIQUID'],filters=[('date','<=',active.index[-1])])
    v = unit[unit.side.eq(-1)].merge(screen[screen.p6],on=book.KEY,how='left',validate='one_to_one')
    assert v.LIQUID.notna().all() and v.LIQUID.eq(v.liquid.gt(.1)).all()
    return dict(scenarios=decisions[decisions.arm.isin(arms)].reset_index(drop=True),unit=unit,
         allocation=pd.concat(allocations,ignore_index=True),intents=pd.concat(orders,ignore_index=True))


def preflight():
    sources = inputs()
    smoke = pd.DataFrame(np.ones((25,10)),index=pd.date_range('2014-01-01',periods=25),
                         columns=[f's{i}' for i in range(10)])
    weights,_ = liq.dollars(smoke,smoke.index[19],list(smoke.columns)[::-1])
    assert [weights[k] for k in smoke.columns]==[.12]*5+[.08]*5
    smoke.iloc[20:] *= 1.e5
    assert weights==liq.dollars(smoke,smoke.index[19],list(smoke.columns))[0]
    proof = training()
    data = design('validation',ARMS)
    assert data['unit'].date.nunique()==140
    save(OUT/'ready.json',dict(sources=len(sources),train=proof,original=True,checks=True))


def diagnose(arms,frames,ledger):
    g = frames['scenarios']
    info = {}
    for name in arms:
        a = g[g.arm.eq(name)]
        q = dict(protected=int(a.hedge.gt(0.).sum()),average_hedge=float(a.hedge.mean()),long=int(a.main_long.sum()))
        for f,_ in book.COSTS:
            tab = ledger[ledger.fee.eq(f)].groupby('arm')[
                ['gross_ret','turnover','net','trading_cost','borrow_cost']].mean()
            q[str(f)] = {k:(tab.loc[name]-tab.loc[k]).to_dict()
                        for k in ('PLAIN6','PULSE6','SPLIT','PULSE') if k in tab.index}
        info[name] = q
    assert read(OUT/'ready.json')['train']['file'] == sha(OUT/'train_proxy.parquet')
    return info


if __name__=='__main__':
    trial.run(sys.modules[__name__])
