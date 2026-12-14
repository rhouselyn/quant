"""Keep both tickets and direction fixed and vary only the allocation on those tickets."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import downside_contribution as weight
import holding_stress as prices
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import rotation_trial as trial
from hybrid_persistent import ROOT, OUT, save


PROTOCOL = ROOT/'docs/research_20261214_downside_contribution_protocol.md'
ARMS = ('LONG','SHORT','BOTH','TAIL_SHORT')
TAIL_GATE = True
NEEDS = book.PRODUCERS
DEPS = [Path(x.__file__) for x in (weight,prices,prices.limits)]


def inputs():
    return book.sources('validation')+book.sources('test')


def size_book(r,active,panel):
    rows,checks = [],[]
    for (date,side),g in r.groupby(['date','side']):
        if not active.at[date]:
            continue
        stocks = g.symbol.tolist()
        x,m,start,end = weight.samples(panel,date,stocks)
        assert end<=date and len(x)==60 and len(stocks)==(20 if side==1 else 10)
        w,c = weight.size(x,side)
        eq = g.equal.to_numpy()
        assert abs(w.sum()-1.)<1.e-12 and np.all(w/eq>=.5-1.e-12) and np.all(w/eq<=1.5+1.e-12)
        risk = lambda v:float(np.sqrt(np.mean(np.maximum(-side*(x@v),0.)**2)))
        checks.append(dict(date=date,side=side,start=start,end=end,imputed=float(m.mean()),
                  rms=risk(eq),weighted=risk(w),transfer=float(.5*np.abs(w-eq).sum()),
                  count_min=int((w/eq<=.5+1.e-12).sum()),count_max=int((w/eq>=1.5-1.e-12).sum())))
        rows.append(g[['date','side','symbol','equal','tail']].assign(contribution=c,
                loss_share=c*eq,weighted=w,observed=(~m).sum(0)))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(checks)


def design(phase,arms):
    r,active = book.roster(phase)
    signal = book.legacy(active.index,phase)
    assert signal.notna().equals(active)
    long = signal.gt(0)
    panel = prices.close_panel(active.index[0],active.index[-1])
    stocks,diag = size_book(r,active,panel)
    alloc,orders = trial.references(phase,r,active,long)
    live = stocks[stocks.date.map(long).eq(stocks.side.eq(1))].copy()
    keys = book.KEY+['side']
    same = orders[0][orders[0].target>0.]
    assert live.set_index(keys).index.sort_values().equals(same.set_index(keys).index.sort_values())
    for arm in arms:
        assert arm in ARMS
        ref = 'tail' if arm=='TAIL_SHORT' else 'equal'
        a = book.decision(arm,active,long,ref)
        a['kind'] = arm
        alloc.append(a)
        change = (live.side.eq(1)&(arm in ('LONG','BOTH'))) | (live.side.eq(-1)&(arm!='LONG'))
        w = live.weighted.where(change,live[ref])
        q = live[keys].assign(arm=arm,target=w)
        np.testing.assert_allclose(q.groupby('date').target.sum(),1.,rtol=0.,atol=1.e-12)
        orders.append(q)
    assert len(diag)==2*active.sum()
    return dict(allocation=pd.concat(alloc,ignore_index=True),intents=pd.concat(orders,ignore_index=True),
                scenarios=diag.assign(active=diag.date.map(long).eq(diag.side.eq(1))),weights=stocks)


def diagnose(arms,data,w):
    rows = data['scenarios']
    out = {}
    for s,part in rows[rows.active].groupby('side'):
        out[str(s)] = dict(weeks=len(part),mean_transfer=float(part.transfer.mean()),
                   imputed=float(part.imputed.mean()),max_imputed=float(part.imputed.max()),
                   rms=float(part.rms.mean()),weighted=float(part.weighted.mean()),
                   smaller=int((part.rms>part.weighted+1.e-12).sum()),
                   at_lower=int(part.count_min.sum()),at_upper=int(part.count_max.sum()))
    for k in arms:
        out[k] = {}
        for fee,frame in w.groupby('fee'):
            table = frame.pivot(index='date',columns='arm',values='net')
            diff = (table[k]-table.TAIL)*1.e4
            out[k][str(fee)] = dict(bp=float(diff.mean()),trim10=float(np.sort(diff)[:-10].mean()),
                by_year={str(y):float(g.mean()) for y,g in diff.groupby(diff.index.year)},
                deleted={str(y):float(diff[diff.index.year!=y].mean()) for y in diff.index.year.unique()})
    return out


def preflight():
    inputs()
    assert weight.checks()
    r,active = book.roster('validation')
    full = prices.close_panel(active.index[0],active.index[-1])
    cut = active.index[len(active)//2]
    x = r[r.date<=cut]
    a = size_book(x,active,full)
    b = size_book(x,active,prices.close_panel(active.index[0],cut))
    for frame,other in zip(a,b,strict=True):
        pd.testing.assert_frame_equal(frame,other,check_exact=True)
    save(OUT/'ready.json',dict(prefix=len(a[0]),paths=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])
