"""Intraperiod mark-to-market of the frozen factorial accounts, with original weekly endpoints."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import run_sleeve_factorial as factorial
from hybrid_persistent import O, OUT, ROOT, read, save, sha, cached, publish

STUDY = O/'sleeve_factorial_v1/a001'
SNAP = O/'dataset_v2/standard_v1/snapshots'
DATA = ROOT/'data/akshare_580_daily'
RAW,HFQ = DATA/'daily_raw/daily.parquet',DATA/'daily_hfq/daily.parquet'
CAL = ROOT/'data/ashare_v2/calendar/sina_trade_dates.parquet'
PROTOCOL = ROOT/'docs/research_20261213_daily_marks_protocol.md'
COLS = ['open','high','low','close']
EPS = 1e-10


def inputs():
    sources = [RAW,HFQ,CAL]
    for phase in ('validation','history'):
        m = SNAP/phase/'manifest.json'
        assert all(sha(p)==read(m)['sources'][str(p)] for p in (RAW,HFQ,CAL))
        assert sha(ROOT/'scripts/build_dataset_snapshot.py')==read(m)['builder_sha256']
        sources.append(m)
    assert sha(STUDY/'source/run_sleeve_factorial.py')==sha(Path(factorial.__file__))
    sources += book.locked(STUDY/'manifest.json',STUDY/'source/run_sleeve_factorial.py')
    sources += book.locked(STUDY/'summary.json',*[STUDY/f'{phase}_{k}.parquet' for phase in factorial.PHASES
                                               for k in ('allocation','weekly')])
    a = ROOT/'docs/evidence/20261213_sleeve_factorial/summary.json'
    assert sha(a)==sha(STUDY/'summary.json')
    return sources+[a,ROOT/'scripts/build_dataset_snapshot.py']+factorial.inputs()


def valid(q):
    prices = q[COLS].to_numpy(float)
    return (np.isfinite(prices).all(1)&(prices>0).all(1)&
            q.low.le(q[['open','close']].min(axis=1))&q.high.ge(q[['open','close']].max(axis=1))&
            np.isfinite(q.volume)&(q.volume>0)&np.isfinite(q.amount)&(q.amount>=0))


def market(t):
    start = t.schedule.entry_at.iloc[0].tz_localize(None).normalize()
    end = t.schedule.exit_at.iloc[-1].tz_localize(None).normalize()
    dates = pd.DatetimeIndex(pd.read_parquet(CAL,columns=['trade_date']).trade_date)
    cal = dates[(dates>=start)&(dates<=end)]
    assert cal[0]==start and cal[-1]==end and cal.is_unique and cal.is_monotonic_increasing
    def load(path):
        f = pd.read_parquet(path,columns=book.KEY+COLS+['volume','amount'],
                            filters=[('date','>=',start),('date','<=',end)])
        return f[valid(f)].set_index(book.KEY,verify_integrity=True)
    raw,adj = load(RAW),load(HFQ)
    g = adj[adj.index.isin(raw.index)]
    opening,closing = [g[k].unstack('symbol').reindex(index=cal,columns=t.names).to_numpy(float) for k in ['open','close']]
    points = list(t.schedule.entry_at)+[t.schedule.exit_at.iloc[-1]]
    assert all(a.hour==9 and a.minute==30 for a in points)
    edges = cal.get_indexer(pd.DatetimeIndex(points).tz_localize(None).normalize())
    assert (np.diff(edges)>0).all() and edges[0]==0 and edges[-1]+1==len(cal)
    return cal,edges,opening,closing


def mark(entry,close,weights,sign):
    """Use a past value only, even when later information is present in the array."""
    assert close.shape==(len(close),len(weights)) and len(entry)==len(weights)==len(sign)
    bad = ~np.isfinite(entry)
    value = entry.copy()
    out = []
    for quotes in close:
        known = np.isfinite(quotes)
        value = np.where(known,quotes,value)
        ret = np.divide(value,entry,out=np.ones_like(value),where=~bad)-1.
        out.append((float((weights*sign)@ret),int((~known|bad).sum()),float(weights[~known|bad].sum())))
    return np.array(out,dtype=float)


def balance(marked,fee,borrow_cost,days,passed):
    assert days>0 and (passed>0).all() and (passed<days).all()
    return marked-fee-borrow_cost*passed/days


def limits(v):
    nav = v.nav.to_numpy()
    assert (nav>0).all() and np.isfinite(nav).all()
    dd = 1-nav/np.maximum.accumulate(nav)
    bottom = int(np.argmax(dd))
    peak = int(np.argmax(nav[:bottom+1]))
    later = np.flatnonzero(nav[bottom+1:]>=nav[peak])
    date = lambda i:v.at[i,'time'].isoformat()
    return dict(dd=float(dd[bottom]),peak=date(peak),trough=date(bottom),signal=str(v.at[bottom,'date'].date()),
                recovery=date(bottom+1+int(later[0])) if len(later) else None,
                days_to_recover=float((v.at[bottom+1+int(later[0]),'time']-v.at[bottom,'time']).total_seconds()/86400)
                                    if len(later) else None)


def paths(t,data,held):
    cal,edge,opening,closing = data
    result = []
    for i,(a,b) in enumerate(zip(edge,edge[1:])):
        side,j = np.where(held[i]>0)
        sign = np.where(side==0,1.,-1.)
        assets = t.asset[i,side,j]
        obs = np.isfinite(assets)
        entry = opening[a,j]
        exit_ = opening[b,j]
        priced = np.isfinite(entry)&np.isfinite(exit_)
        assert (obs==priced).all(),(i,int(np.sum(obs!=priced)))
        actual = exit_[obs]/entry[obs]-1.
        error = float(np.max(np.abs(actual-assets[obs]),initial=0.))
        assert error<EPS
        when = (cal[a:b]+pd.Timedelta(hours=15)).tz_localize('Asia/Shanghai')
        start,finish = t.schedule.entry_at.iloc[i],t.schedule.exit_at.iloc[i]
        assert (when>start).all() and (when<finish).all()
        passed = np.array((when-start).total_seconds()/86400.)
        assert abs((finish-start).total_seconds()/86400.-t.days[i])<EPS
        values = mark(entry,closing[a:b,j],held[i,side,j],sign)
        result.append((when,passed,values,int((~np.isfinite(entry)).sum()),error))
    return result


def account(t,tracks,w):
    # Cost, borrow and the net endpoint are taken from a newly reconciled weekly replay.
    capital = 1.
    rows = [(w.date.iloc[0],w.entry_at.iloc[0],'start',1.,0,0.)]
    for i,g in enumerate(w.itertuples()):
        when,elapsed,values,missing,error = tracks[i]
        gain = balance(values[:,0],g.trading_cost,g.borrow_cost,g.borrow_days,elapsed)
        rows.extend((g.date,d,'close',capital*(1+r),int(n),bad)
                    for d,r,n,bad in zip(when,gain,values[:,1],values[:,2]))
        capital *= 1+g.net
        rows.append((g.date,g.exit_at,'week',capital,0,0.))
    df = pd.DataFrame(rows,columns=['date','time','node','nav','missing_marks','unpriced_weight'])
    assert df.time.is_unique and df.time.is_monotonic_increasing
    np.testing.assert_allclose(df[df.node=='week'].nav,(1+w.net).cumprod(),atol=EPS,rtol=0)
    return df


def summaries(w,daily):
    results = []
    years = w.date.dt.year
    periods = dict(all=years>0)
    if years.min()>2020:
        periods['early'] = years<2026
    for key,mask in periods.items():
        g = w[mask]
        a = daily[daily.date.isin(g.date)].reset_index(drop=True)
        weekly = a[a.node!='close'].reset_index(drop=True)
        close = a[(a.node!='week')|(a.index==a.index[-1])].reset_index(drop=True)
        path = limits(a)
        wdd = limits(weekly)['dd']
        cdd = limits(close)['dd']
        r = g.net.to_numpy()
        nav = np.r_[0.,np.log1p(r).cumsum()]
        independent = float(-np.expm1(nav-np.maximum.accumulate(nav)).min())
        assert abs(wdd-independent)<EPS and path['dd']+EPS>=max(wdd,cdd)
        results.append(dict(period=key,weeks=len(g),week_dd=wdd,close_dd=cdd,**path,
                    extra=path['dd']-wdd,closes=int(a.node.eq('close').sum()),
                    unavailable=int(a.missing_marks.sum()),max_unpriced=float(a.unpriced_weight.max()),
                    missing_outcomes=int(g.missing.sum()),close_fallback=int(g.close_fallback.sum())))
    return results


def run(phase):
    prior = pd.read_parquet(STUDY/f'{phase}_weekly.parquet')
    a = pd.read_parquet(STUDY/f'{phase}_allocation.parquet')
    books,active = factorial.rosters(phase)
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),active.index)
    market_data = market(t)
    errors,rows = {},[]
    for i,k in enumerate(factorial.ARMS):
        frame = books[int(bool(i&2))]
        intent = book.orders(frame,a[a.arm.eq(k)])
        target = t.dense(intent)
        details = paths(t,market_data,target*t.fill)
        checks = dict(entry_missing=sum(x[3] for x in details),asset_error=max(x[4] for x in details))
        for f,rate in book.COSTS:
            old = prior[prior.arm.eq(k)&prior.fee.eq(f)]
            weekly = t.replay(target,f,rate)
            checks[f'fee_{f}'] = book.assert_same(weekly,old)
            stressed = t.replay(target,f,rate,penalty=.2)
            np.testing.assert_allclose(stressed.net,old.net_missing20,atol=1e-12,rtol=0)
            def make():
                base = account(t,details,weekly)
                stress = account(t,details,stressed)
                assert base.time.equals(stress.time)
                return base.assign(nav_missing20=stress.nav)
            path = OUT/f'{phase}_{k}_{f}.parquet'
            daily = cached(path,make)
            assert int(daily.node.eq('close').sum())==len(market_data[0])-1
            for alternate,w in ((False,weekly),(True,stressed)):
                v = daily if not alternate else daily.assign(nav=daily.nav_missing20)
                rows.extend(dict(arm=k,fee=f,phase=phase,stress=alternate,**r) for r in summaries(w,v))
        errors[k] = checks
        print('reconciled',phase,k,checks,flush=True)
    save(OUT/f'{phase}.json',dict(rows=rows,checks=errors))


def preflight():
    inputs()
    price = np.array([100.,20.,np.nan])
    q = np.array([[110.,18.,5.],[np.nan,19.,3.],[90.,np.nan,2.]])
    weights = np.array([.5,.4,.1])
    sign = np.array([1.,-1.,1.])
    output = mark(price,q,weights,sign)
    np.testing.assert_allclose(output,[[.09,1,.1],[.07,2,.6],[-.03,2,.5]],atol=1e-14,rtol=0)
    np.testing.assert_array_equal(output[:1],mark(price,q[:1],weights,sign))
    np.testing.assert_allclose(balance(output[:,0],.01,.07,7.,np.array([.5,1.5,2.5])),[.075,.045,-.065],
                               atol=1e-14,rtol=0)
    assert mark(price[:0],q[:,:0],weights[:0],sign[:0]).sum()==0.
    save(OUT/'ready.json',dict(bridge=True,no_future=True,cash=True))


def report():
    rows,checks = [],{}
    for phase in factorial.PHASES:
        data = read(OUT/f'{phase}.json')
        rows += data['rows']
        checks[phase] = data['checks']
    table = {(r['phase'],r['period'],r['arm'],r['fee'],r['stress']):r for r in rows}
    assert len(table)==len(rows)==96
    result = {}
    for k in factorial.ARMS:
        for stress in (False,True):
            changes = [table[p,'all',k,f,stress]['dd']-table[p,'all','BASE',f,stress]['dd']
                       for p in factorial.PHASES for f,_ in book.COSTS]
            result[k+('_adverse' if stress else '')] = dict(changes=changes,improved=max(changes)<-1e-12)
    files = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.json','.parquet') and
             p.name not in ('summary.json','manifest.json','jobs.json')}
    save(OUT/'summary.json',dict(paths=rows,checks=checks,vs_base=result,files=files))
    print('complete',len(rows),'paths',flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(__file__),sys.argv[2],inputs,dict(preflight=['ready.json'],
            validation=['validation.json'],history=['test.json'],report=['summary.json']),
            ['sleeve_factorial_a001_report'],deps=[Path(book.__file__),book.PARENT,Path(factorial.__file__)],
            protocol=PROTOCOL)
    else:
        dict(preflight=preflight,validation=lambda:run('validation'),history=lambda:run('test'),report=report)[stage]()

