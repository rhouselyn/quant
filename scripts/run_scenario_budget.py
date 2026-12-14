"""Freeze scenario-implied expected returns, then choose a net-of-cost allocation."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
from hybrid_persistent import O, ROOT, OUT, publish, read, save, sha

EXPERT = O/'side_experts_v1/a001'
CONTEXT = O/'market_bar_v1/a001/context.parquet'
SNAPSHOT = O/'dataset_v2/standard_v1/snapshots/validation/weekly.parquet'
CANDIDATES = ['COST','COST_TAIL']
ARMS = ['BASE','TAIL','HALF','TRAIN','HARD','SOFT',*CANDIDATES,'MATCH']
GRID = np.array(sorted(range(101),key=lambda i:(abs(i-50),-i)),float)/100
INTEREST = 7*.0835/365


def inputs():
    files = book.sources()
    files += book.locked(EXPERT/'complete.json',EXPERT/'fit.json',EXPERT/'validation_predictions.csv')
    files += book.locked(EXPERT/'manifest.json',CONTEXT,SNAPSHOT)
    prior = book.PRIOR/'fit.json'
    assert sha(prior)==sha(ROOT/'docs/evidence/20261213_hybrid_oof/fit.json')
    return files+[prior]


def forecast(r,dates):
    model = read(EXPERT/'fit.json')
    assert pd.Timestamp(model['last_available'])<pd.Timestamp('2018-01-01',tz='Asia/Shanghai')
    bars = pd.read_parquet(CONTEXT,columns=model['bars']).sort_index()
    bars = bars.reindex(dates,method='ffill',tolerance=pd.Timedelta(days=14))
    z = np.clip((bars.to_numpy()-model['scaling']['median'])/model['scaling']['scale'],-5,5)
    head = model['heads']['PROB']
    logits = np.column_stack([z,z.clip(min=0)])@head['coef']+head['bias']
    p = np.where(np.isfinite(logits),1/(1+np.exp(-logits.clip(-60,60))),head['prior'])
    columns = model['features']
    raw = pd.read_parquet(SNAPSHOT,columns=book.KEY+columns+['observed'])
    x = raw.loc[raw.observed & raw.date.isin(dates)].set_index(book.KEY)[columns].sort_index()
    assert x.index.is_unique and len(columns)==30
    x = (2*x.replace([np.inf,-np.inf],np.nan).groupby(level=0).rank(pct=True)-1).fillna(0)
    residual = x.to_numpy()@np.asarray(model['slopes']).T
    returns = pd.DataFrame(residual,columns=['down','up'],index=x.index)
    f = r.merge(returns,on=book.KEY,how='left',validate='many_to_one')
    table = pd.DataFrame(dict(p_up=p),index=dates)
    for k in ['down','up']:
        f[k] = (f[k].fillna(0)+model[k])*f.side*f.equal
        side = f.groupby(['date','side'])[k].sum().unstack()
        table['long_'+k] = side[1]
        table['short_'+k] = side[-1]-INTEREST
        table['gap_'+k] = table['long_'+k]-table['short_'+k]
    table['edge'] = (1-p)*table.gap_down+p*table.gap_up
    table['risk'] = p*(1-p)*(table.gap_up-table.gap_down)**2
    return table


def optimise(r,table,initial=None):
    prev = {} if initial is None else initial.copy()
    rows = []
    for date,g in r.groupby('date',sort=True):
        row = table.loc[date]
        if g.side.eq(-1).sum()==0:
            rows.append((date,0.,0.,0.,0.,0.,0.))
            prev = {}
            continue
        assert np.isfinite(row.edge) and row.risk>=0
        assets = {(s,x):w for s,x,w in g[['side','symbol','equal']].itertuples(index=False,name=None)}
        target = {k:v*(GRID if k[0]>0 else 1-GRID) for k,v in assets.items()}
        movement = sum(abs(target.get(k,0)-prev.get(k,0)) for k in sorted(prev.keys()|target.keys()))
        penalty = 2*row.risk*(GRID-.5)**2
        objective = GRID*row.edge-penalty
        j = int(np.argmax(objective-.001*movement))
        prev = {k:v[j] for k,v in target.items()}
        rows.append((date,float(row.edge>0),GRID[objective.argmax()],GRID[j],
                     movement[j],penalty[j],objective[j]-.001*movement[j]))
    return pd.DataFrame(rows,columns=['date','hard','soft','cost','target_turn','risk_charge',
                                      'objective_above_short']).set_index('date'),prev


def decisions():
    r,active = book.roster()
    t = forecast(r,active.index)
    a,end = optimise(r,t)
    np.testing.assert_array_equal(a.index,t.index)
    cut = t.index[76]
    left,mid = optimise(r[r.date<cut],t.loc[t.index<cut])
    right,again = optimise(r[r.date>=cut],t.loc[t.index>=cut],mid)
    pd.testing.assert_frame_equal(a,pd.concat([left,right]),check_exact=True)
    assert again==end
    f = read(book.PRIOR/'fit.json')['frequency']
    m = a.loc[active,'cost'].mean()
    rules = dict(HALF=.5,TRAIN=f,HARD=a.hard,SOFT=a.soft,COST=a.cost,COST_TAIL=a.cost,MATCH=m)
    alloc = [book.decision(k,active,s,'tail' if k=='COST_TAIL' else 'equal') for k,s in rules.items()]
    # Only the following two reference accounts receive the legacy direction signal.
    z = book.legacy(active.index)
    assert z.notna().equals(active)
    alloc += [book.decision(k,active,z.gt(0),'tail' if k=='TAIL' else 'equal') for k in ['BASE','TAIL']]
    return pd.concat(alloc,ignore_index=True),t.join(a).reset_index()


def preflight():
    a,t = decisions()
    assert set(a.arm)==set(ARMS)
    ref = pd.read_csv(EXPERT/'validation_predictions.csv',parse_dates=['date'])
    ref = ref.loc[ref.arm.eq('P6_PROB')].sort_values('date')
    assert list(t.date)==list(ref.date)
    err = float(np.abs(t.p_up.to_numpy()-ref.p_up.to_numpy()).max())
    assert err<=1e-10
    r,active = book.roster()
    sample = active.index[:17]
    tape = book.Tape(pd.read_parquet(book.frame_path('validation')),sample)
    checks = {}
    for k,g in a[a.date.isin(sample)].groupby('arm'):
        d = book.orders(r[r.date.isin(sample)],g)
        target = tape.dense(d)
        for fee,rate in book.COSTS:
            w = tape.replay(target,fee,rate)
            checks[k+str(fee)] = book.assert_same(w,tape.bridge(d,fee,rate))
    print('preflight',err,max(checks.values()),flush=True)
    save(OUT/'ready.json',dict(bridges=checks,probability_error=err,split_recovery=True))


def plan():
    a,t = decisions()
    save(OUT/'allocation.parquet',a)
    save(OUT/'signals.parquet',t)
    save(OUT/'lock.json',{k:sha(OUT/k) for k in ('allocation.parquet','signals.parquet')})
    print('wrote plans',len(a),flush=True)


def validation():
    assert all(sha(OUT/k)==v for k,v in read(OUT/'lock.json').items())
    a = pd.read_parquet(OUT/'allocation.parquet')
    w,errors = book.settlement(a)
    save(OUT/'weekly.parquet',w)
    save(OUT/'checks.json',errors)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(__file__),sys.argv[2],inputs,
                dict(preflight=['ready.json'],plan=['allocation.parquet','signals.parquet','lock.json'],
                     validation=['weekly.parquet','checks.json'],report=['summary.json']),
                book.PRODUCERS+['side_experts_a001_history'],
                deps=[Path(book.__file__),book.PARENT],
                protocol=ROOT/'docs/research_20261213_scenario_budget_protocol.md')
    else:
        {'preflight':preflight,'plan':plan,'validation':validation,
         'report':lambda:book.report(CANDIDATES)}[stage]()
