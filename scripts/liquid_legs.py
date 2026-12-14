"""P6 with an explicit, bounded turnover-based short basket; no outside roster."""
import numpy as np
import pandas as pd

import root_slim as root

RULES = dict(PLAIN6=('equal','SPLIT'), PULSE6=('equal','PULSE'),
             FLOWSP=('liquid','SPLIT'), FLOWPU=('liquid','PULSE'))


def dollars(amounts, day, p6):
    root.identifiers(p6,10)
    if not amounts.index.is_monotonic_increasing or not amounts.index.is_unique:
        raise ValueError('invalid exchange calendar')
    past = amounts.loc[:day,p6].tail(20).fillna(0.)
    if len(past)!=20 or past.shape[1]!=10 or (past<0.).any().any() or not np.isfinite(past.to_numpy()).all():
        raise ValueError('invalid turnover panel')
    values = past.median().to_dict()
    names = sorted(p6,key=lambda s:(-values[s],s))
    weights = {s:(.12 if s in names[:5] else .08) for s in p6}
    return weights,values


def step(market, features, panel, amount, models, arms):
    root.keys(market, ('date','active','b0','p6','trend'))
    if not market['active']:
        raise ValueError('cash weeks are carried separately')
    d = pd.Timestamp(root.as_day(market['date']))
    p6 = market['p6']
    flow, stats = dollars(amount,d,p6)
    prices = panel.loc[:d].tail(282)
    if len(prices)!=282 or not prices.index.is_monotonic_increasing or not prices.index.is_unique:
        raise ValueError('expected 282 past closes')
    change = (prices/prices.shift(1)-1.).iloc[10:]
    if change.notna().sum(1).min()<100:
        raise ValueError('insufficient returns')
    filled = change.T.fillna(change.median(axis=1)).T
    personal = filled[p6].to_numpy()
    buy = market['b0']
    stress = -filled[list(buy)].to_numpy() @ np.asarray(list(buy.values()))
    session = change.index.strftime('%Y-%m-%d').tolist()
    data = dict(version='plain/1',market=dict(market,t2=p6),features=features,
                shock=dict(date=market['date'],sessions=session,through=session[-1],
                           long=stress,short=personal.mean(1)))
    # P6 is passed twice only to the old schema checker. No alternate list is loaded.
    _,x = root.inspect(data)
    vote = root.direction(x,features['symbols'],models)
    up = vote['main_long']
    slow = (market['trend']+.12*7/365)*(1 if up else -1)
    choices = dict(equal=dict.fromkeys(p6,.10),liquid=flow)
    facts = {}
    for k in sorted({RULES[a][0] for a in arms}):
        risk = personal.mean(1) if k=='equal' else personal @ np.asarray(list(flow.values()))
        facts[k] = root.guards(stress,risk,slow) if up else root.guards(risk,stress,slow)
    signals = []
    for name in arms:
        kind,guard = RULES[name]
        f = facts[kind]
        signals.append(dict(date=d,through=session[-1],arm=name,score=vote['score'],main_long=up,
              hedge=f['protect'][guard],slow_signed=slow,d5=f['five']['observed'],
              d20=f['twenty']['observed'],loss=f['loss'],limit=f['budget']))
    base = [dict(date=d,side=1,symbol=s,equal=w,liquid=w,median20=None) for s,w in sorted(buy.items())]
    base.extend(dict(date=d,side=-1,symbol=s,equal=.1,liquid=choices['liquid'][s],median20=stats[s])
                for s in sorted(p6))
    return signals,base
