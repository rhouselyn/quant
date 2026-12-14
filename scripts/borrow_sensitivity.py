"""Stress test stock-level borrowing without crediting any proceeds from unfilled shorts."""
import numpy as np
import pandas as pd

FRACTIONS = (100,75,50,25,0)


def constrained(orders,percent):
    if percent not in FRACTIONS:
        raise ValueError('unregistered fill rate')
    if not orders.side.isin((1,-1)).all() or not orders.target.ge(0).all():
        raise ValueError('invalid position')
    z = orders.copy()
    z.loc[z.side.eq(-1),'target'] *= percent/100.
    return z


def relative(a,b):
    return dict(annual_pp=(a['cagr']-b['cagr'])*100.,bp=a['bp']-b['bp'],
                 sharpe=a['sharpe']-b['sharpe'],week_saved_pp=(b['dd']-a['dd'])*100.,
                 mark_saved_pp=(b['mark']-a['mark'])*100.)


def classify(q):
    eps = 1.e-10
    return dict(full=min(q.values())>eps,risk=q['week_saved_pp']>eps and q['mark_saved_pp']>=2.-eps
                and q['sharpe']>eps and q['annual_pp']>=-2.-eps)


def compare(table):
    base = {(a['n'],a['fee'],a['percent']):a for a in table if a['arm']=='BASE'}
    units = sorted({q['arm'] for q in table}-{'BASE'})
    assert len(base)==30
    summary = {}
    for arm in units:
        checks = {}
        for p in FRACTIONS:
            cases = {str(row['n'])+'_'+str(row['fee']):classify(relative(row,base[row['n'],row['fee'],p]))
                     for row in table if row['arm']==arm and row['percent']==p}
            assert len(cases)==6
            checks[str(p)] = {k:all(v[k] for v in cases.values()) for k in ('full','risk')}
        summary[arm] = dict(schedule=checks,
                  **{k:all(checks[str(p)][k] for p in (100,50,0)) for k in ('full','risk')})
    return summary


def difference(net,ref,indices):
    d = (net-ref)*1.e4
    if not np.isfinite(d).all():
        raise ValueError('nonfinite weekly return')
    lo,hi = np.quantile(d[indices].mean(axis=1),[.025,.975])
    return dict(point=float(d.mean()),lower=float(lo),upper=float(hi))
