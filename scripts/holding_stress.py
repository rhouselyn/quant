"""Risk scenarios for a weekly roster, constructed without future returns or orders."""
import numpy as np
import pandas as pd

import hybrid_portfolio as book
import run_daily_marks as marks
import scenario_limits as limits


def close_panel(start,end):
    cal = pd.DatetimeIndex(pd.read_parquet(marks.CAL,columns=['trade_date']).trade_date)
    assert cal.is_unique and cal.is_monotonic_increasing
    i,j = cal.searchsorted([start,end],side='right')
    assert i>=282
    cal = cal[i-282:j]       # five more sessions for the limited carry of prices
    assert cal[-1]<=end
    def load(p):
        g = pd.read_parquet(p,columns=book.KEY+marks.COLS+['volume','amount'],
                           filters=[('date','>=',cal[0]),('date','<=',cal[-1])])
        return g[marks.valid(g)].set_index(book.KEY,verify_integrity=True)
    raw,adj = load(marks.RAW),load(marks.HFQ)
    valid = adj[adj.index.isin(raw.index)]
    prices = valid.close.unstack('symbol').reindex(cal).ffill(limit=5)
    assert (prices>0).sum(axis=1).min()>=100
    return prices


class Scenarios:
    def __init__(self,prices):
        assert prices.index.is_unique and prices.index.is_monotonic_increasing
        assert prices.columns.is_unique
        values = prices.to_numpy(float)
        assert (np.isnan(values)|(np.isfinite(values)&(values>0))).all()
        self.calendar = prices.index
        self.names = prices.columns
        self.move = np.full((len(values),5,len(self.names)),np.nan)
        for i in range(1,6):
            self.move[i:,i-1] = values[i:]/values[:-i]-1.
        self.missing = ~np.isfinite(self.move)
        assert ((~self.missing[10:]).sum(axis=2)>=100).all()
        proxy = np.nanmedian(self.move[10:],axis=2,keepdims=True)
        self.move[10:] = np.where(self.missing[10:],proxy,self.move[10:])
        assert np.isfinite(self.move[10:]).all()

    def stress(self,date,g,kind):
        end = self.calendar.searchsorted(date,side='right')
        assert end>=282 and self.calendar[end-1]<=date
        name = self.names.get_indexer(g.symbol)
        if np.any(name<0):
            raise ValueError('absent symbol')
        q = self.move[end-272:end][:,:,name]
        missing = self.missing[end-272:end][:,:,name]
        w = g[kind].to_numpy(float)
        assert np.all(w>0) and abs(w.sum()-1.)<1e-12
        side = int(g.side.iloc[0])
        assert g.side.eq(side).all() and side in (-1,1)
        loss = (-side*q)@w
        return loss,float((missing@w).mean()),end

    def label(self,end,idx):
        day = end-20+idx//5
        return self.calendar[day-idx%5-1],self.calendar[day]


def levels(g,date,old_long,h,scenarios,arms,confirm):
    side = 1 if old_long else -1
    main,opp = g[g.side==side],g[g.side==-side]
    both = {}
    for arm in arms:
        kind = 'REAL' if arm=='REAL_COVER' else 'tail'
        if kind not in both:
            a,ma,end = scenarios.stress(date,main,kind)
            b,mb,end_b = scenarios.stress(date,opp,kind)
            assert end==end_b
            prior = np.maximum(0,a[:252].max(axis=1))
            budget = limits.tail_average(prior)
            both[kind] = a[252:].ravel(),b[252:].ravel(),ma,mb,end,budget
        a,b,ma,mb,end,budget = both[kind]
        floor = float(h) if arm=='BOUND_COVER' else 0.
        ceiling = 0. if arm=='CASH' else .5
        rule = limits.allocate(a,b,budget,floor,ceiling)
        if confirm:
            other = limits.reference_lp(a,b,budget,floor,ceiling)
            np.testing.assert_allclose(other,[rule.main,rule.opposite],atol=1e-8,rtol=0)
        assert rule.adverse<=budget+1e-11
        start,stop = scenarios.label(end,rule.binding)
        worst_start,worst_stop = scenarios.label(end,int(a.argmax()))
        assert start<stop<=date and worst_start<worst_stop<=date
        yield dict(date=date,arm=arm,side=side,main=rule.main,opposite=rule.opposite,
                   cash=rule.cash,floor=floor,budget=budget,adverse=rule.adverse,
                   adverse_unprotected=max(0.,float(a.max())),excess=max(0.,float(a.max())-budget),
                   worst_start=worst_start,worst_end=worst_stop,active_start=start,active_end=stop,
                   main_imputed=ma,opposite_imputed=mb,most_recent=scenarios.calendar[end-1])


def decisions(r,active,long,h,prices,arms,confirm=False):
    sc = Scenarios(prices)
    rows = []
    for date,g in r.groupby('date',sort=True):
        if active.at[date]:
            rows.extend(levels(g,date,long.at[date],h.at[date],sc,arms,confirm))
    d = pd.DataFrame(rows)
    assert not d.duplicated(['date','arm']).any() and len(d)==len(arms)*active.sum()
    assert (d.cash>=-1e-12).all() and (d.main>=d.opposite-1e-12).all()
    np.testing.assert_allclose(d.main+d.opposite+d.cash,1.,rtol=0,atol=1e-12)
    return d
