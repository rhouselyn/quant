"""Shared execution and paired validation for the matched B0/P6 research accounts.

Order decisions get the roster and pre-trade targets only. The replay path reads
fills and returns after the dated allocations have been committed to disk.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid_persistent import O, P6, OUT, read, save, sha

BENCH = O/'hybrid_benchmark_v1/a001'
PURE = O/'pure_hybrid_rosters_v1/a001'
BRIDGE = O/'hybrid_weight_bridge_v1/a001'
REF = O/'rank_risk_v1/a005'
PARENT = BENCH/'source/rank_risk_parent.py'
PRIOR = O/'hybrid_independent_v1/a001'
KEY = ['date','symbol']
COSTS = ((10,.0835),(30,.12))
CHECKS = ['net','gross_ret','turnover','trading_cost','borrow_cost','long_w','short_w']
PRODUCERS = ['hybrid_benchmark_a001_validation','pure_hybrid_rosters_a001_history',
             'hybrid_weight_bridge_a001_history','hybrid_independent_a001_report']


def frame_path(phase):
    return P6/f'orders/{phase}/P6_MUON_SQRELU_linear/L20.parquet'


def locked(meta, *paths):
    files = read(meta)['files']
    for p in paths:
        expected = files.get(str(p)) or files.get(p.name)
        assert expected and sha(p)==expected, p
    return [meta,*paths]


def sources(phase='validation'):
    assert phase in ('validation','test')
    paths = locked(BENCH/'manifest.json',frame_path(phase),PARENT,REF/'validation_calendar.csv')
    paths += locked(BENCH/f'{phase}.json',BENCH/f'{phase}_orders.parquet',BENCH/f'{phase}_weeks.parquet')
    paths += locked(PURE/'complete.json', PURE/f'{phase}_events.parquet')
    paths += locked(BRIDGE/'complete.json', BRIDGE/f'{phase}_weeks.parquet')
    if phase=='test':
        paths += locked(BENCH/'manifest.json',O/'bce_final_audit_v1/complete_calendar_signals.csv')
    return paths


def roster(phase='validation'):
    r = pd.read_parquet(BENCH/f'{phase}_orders.parquet').sort_values(['date','side','rank'])
    assert not r.duplicated(['date','symbol','side']).any()
    dates = pd.DatetimeIndex(r.date.unique()).sort_values()
    q = r.groupby(['date','side']).size().unstack(fill_value=0)
    active = q[-1].eq(10)
    assert q[1].eq(20).all() and q[-1].isin([0,10]).all()
    assert (len(dates),int(active.sum())) == ((153,140) if phase=='validation' else (295,295))
    tail = pd.read_parquet(PURE/f'{phase}_events.parquet',columns=KEY+['desired','side'],
                           filters=[('arm','=','L_TAIL40')])
    assert tail.side.eq(1).all() and tail.desired.gt(0).all()
    idx = pd.MultiIndex.from_frame(r.loc[r.side==1,KEY])
    assert idx.sort_values().equals(pd.MultiIndex.from_frame(tail[KEY]).sort_values())
    r = r.merge(tail,on=KEY+['side'],how='left',validate='one_to_one')
    r['equal'] = np.where(r.side==1,.05,.1)
    r['tail'] = r.desired.fillna(r.equal)
    np.testing.assert_allclose(r.groupby(['date','side'])['tail'].sum(),1,atol=1e-10,rtol=0)
    return r.drop(columns='desired'), active


def legacy(dates, phase='validation'):
    p,field = ((REF/'validation_calendar.csv','logit') if phase=='validation'
               else (O/'bce_final_audit_v1/complete_calendar_signals.csv','fixed_5'))
    z = pd.read_csv(p,parse_dates=['date']).set_index('date')[field].reindex(dates)
    assert z.notna().sum()==(140 if phase=='validation' else 295)
    return z


def decision(arm, active, share, kind='equal', gross=1.):
    s = np.broadcast_to(np.asarray(share,float),(len(active),))
    g = np.broadcast_to(np.asarray(gross,float),(len(active),))
    assert ((s>=0)&(s<=1)&(g>=0)&(g<=1)).all() and kind in ('equal','tail')
    return pd.DataFrame(dict(arm=arm,date=active.index,kind=kind,
                             long_target=np.where(active,s*g,0.),short_target=np.where(active,(1-s)*g,0.)))


def orders(r, allocation):
    assert allocation.date.is_unique
    a = allocation.set_index('date')
    assert a.index.equals(pd.DatetimeIndex(r.date.unique()))
    d = r.merge(allocation[['date','long_target','short_target','kind']],on='date',validate='many_to_one')
    w = np.where(d.kind.eq('tail'), d['tail'], d.equal)
    d['target'] = w*np.where(d.side.eq(1),d.long_target,d.short_target)
    assert np.isfinite(d.target).all() and d.target.ge(0).all()
    assert d.groupby('date').target.sum().max() <= 1+1e-12
    return d[['date','symbol','side','target']]


class Tape:
    """Signed stock legs stay distinct even when their underlying symbols coincide."""
    def __init__(self, raw, dates):
        f = raw.loc[raw.date.isin(dates)].sort_values(KEY)
        self.raw = f
        self.dates = pd.DatetimeIndex(dates)
        self.schedule = f[['date','entry_at','exit_at','borrow_days']].drop_duplicates().reset_index(drop=True)
        assert self.dates.equals(pd.DatetimeIndex(self.schedule.date))
        assert (f.decision_at < f.entry_at).all() and (f.entry_at < f.exit_at).all()
        np.testing.assert_array_equal(self.schedule.exit_at.iloc[:-1],self.schedule.entry_at.iloc[1:])
        self.names = pd.Index(f.symbol.unique()).sort_values()
        assert pd.MultiIndex.from_product([self.dates,self.names]).equals(pd.MultiIndex.from_frame(f[KEY]))
        def panels(fields):
            return np.stack([f[c].to_numpy().reshape(len(dates),len(self.names)) for c in fields],axis=1)
        self.fill = panels(['long_entry','short_entry']).astype(bool)
        self.close = panels(['long_close','short_close']).astype(bool)
        self.asset = panels(['long_r','short_r']).astype(float)
        self.miss = ~np.isfinite(self.asset)
        self.allowed = f.short_ok.to_numpy(bool).reshape(len(dates),len(self.names))
        self.days = self.schedule.borrow_days.to_numpy(float)

    def dense(self, intent):
        assert not intent.duplicated(['date','symbol','side']).any()
        it = self.dates.get_indexer(intent.date)
        ix = self.names.get_indexer(intent.symbol)
        k = intent.side.eq(-1).to_numpy()
        assert (it>=0).all() and (ix>=0).all() and intent.side.isin([-1,1]).all()
        assert self.allowed[it[k],ix[k]].all()
        target = np.zeros(self.asset.shape)
        target[it,k.astype(int),ix] = intent.target.to_numpy(float)
        assert (target>=0).all() and (target.sum((1,2))<=1+1e-12).all()
        return target

    def replay(self, target, fee, rate, penalty=0.):
        held = target*self.fill
        lw,sw = held.sum(axis=2).T
        ret = np.where(self.miss, np.array([[-penalty],[penalty]]), self.asset)
        gross = ((held[:,0]*ret[:,0])-(held[:,1]*ret[:,1])).sum(axis=1)
        borrow = sw*rate*self.days/365
        traded = np.empty(len(gross))
        previous = np.zeros_like(held[0])
        for i,weights in enumerate(held):
            traded[i] = np.abs(weights-previous).sum()
            factor = 1.+gross[i]-borrow[i]-traded[i]*fee/10000
            assert factor>0
            previous = weights*(1.+ret[i])/factor
        cost = traded*fee/10000
        return self.schedule.assign(net=gross-borrow-cost, gross_ret=gross, turnover=traded,
            trading_cost=cost,borrow_cost=borrow,long_w=lw,short_w=sw,
            missing=((held>0)&self.miss).sum((1,2)),close_fallback=((held>0)&self.close).sum((1,2)))

    def bridge(self, intent, fee, rate):
        import rank_risk_parent as parent
        p = {d:{(s,k):w for k,s,w in grp[['symbol','side','target']].itertuples(index=False,name=None) if w>0}
             for d,grp in intent.groupby('date')}
        g,_ = parent.replay(self.raw,self.dates,(20,10,0.,0.),fee,rate,
                            target_picker=lambda x,*_:p.get(x.date.iloc[0],{}))
        return g


def assert_same(left,right):
    assert list(left.date)==list(right.date)
    error = float(np.max(np.abs(left[CHECKS].to_numpy()-right[CHECKS].to_numpy())))
    assert error<=1e-12,error
    return error


def settlement(alloc,phase='validation',roster_override=None,bridge=False):
    r,active = roster(phase) if roster_override is None else roster_override
    t = Tape(pd.read_parquet(frame_path(phase)),active.index)
    base = pd.read_parquet(BENCH/f'{phase}_weeks.parquet')
    tail = pd.read_parquet(BRIDGE/f'{phase}_weeks.parquet')
    tail = tail[tail.arm==('LONG_WEIGHTS' if phase=='validation' else 'BOTH_WEIGHTS')]
    results, checks = [], {}
    for arm,a in alloc.groupby('arm',sort=False):
        d = orders(r,a)
        target = t.dense(d)
        np.testing.assert_allclose(target.sum(2),a[['long_target','short_target']],atol=1e-12,rtol=0)
        for fee,rate in COSTS:
            w = t.replay(target,fee,rate)
            if arm=='BASE' or (arm=='TAIL' and phase=='validation'):
                z = base if arm=='BASE' else tail
                checks[f'{arm}_{fee}'] = assert_same(w,z[z.fee==fee])
            if bridge:
                checks[f'{arm}_independent_{fee}'] = assert_same(w,t.bridge(d,fee,rate))
            stress = t.replay(target,fee,rate,penalty=.20)
            results.append(w.assign(arm=arm,fee=fee,net_missing20=stress.net.to_numpy(),
                                    long_target=a.long_target.to_numpy(),short_target=a.short_target.to_numpy()))
        print('settled',phase,arm,flush=True)
    return pd.concat(results,ignore_index=True), checks


def metrics(g):
    r = g.net.to_numpy(float)
    nav = np.r_[1.,np.cumprod(1.+r)]
    days = (g.exit_at.iloc[-1]-g.entry_at.iloc[0]).total_seconds()/86400
    sd = r.std(ddof=1)
    return dict(weeks=len(g), cagr=float(nav[-1]**(365.2425/days)-1),
                bp=float(r.mean()*10000),sharpe=float(r.mean()/sd*np.sqrt(52)) if sd>1e-12 else 0.,
                dd=float((1-nav/np.maximum.accumulate(nav)).max()),turn=float(g.turnover.mean()),
                long=float(g.long_w.mean()),short=float(g.short_w.mean()),
                miss=int(g.missing.sum()),proxy=int(g.close_fallback.sum()),
                missing20_bp=float(g.net_missing20.mean()*1e4))


def blocks(n,seed=42):
    starts = np.random.default_rng(seed).integers(0,n,(5000,(n+7)//8,1))
    return ((starts+np.arange(8))%n).reshape(5000,-1)[:,:n]


def compare(w,base='BASE',secondary='TAIL'):
    results = []
    for fee,g in w.groupby('fee'):
        ref = g[g.arm.eq(base)]
        idx = blocks(len(ref))
        sec = g[g.arm.eq(secondary)]
        for arm,a in g.groupby('arm'):
            assert list(a.date)==list(ref.date)==list(sec.date)
            delta = (a.net.to_numpy()-ref.net.to_numpy())*10000
            second = (a.net.to_numpy()-sec.net.to_numpy())*10000
            years = a.date.dt.year
            periods = {'all':np.ones(len(a),bool),'early':(years<2020 if years.min()==2018 else years<2026)}
            periods.update({str(y):years==y for y in years.unique()})
            for period,mask in periods.items():
                q = np.asarray(mask)
                row = dict(arm=arm,fee=int(fee),period=period,**metrics(a.loc[q]),
                           delta=float(delta[q].mean()),vs_tail=float(second[q].mean()))
                if period=='all':
                    row.update(ci=np.quantile(delta[idx].mean(1),[.025,.975]).tolist(),
                               tail_ci=np.quantile(second[idx].mean(1),[.025,.975]).tolist(),
                               trim={str(k):float(np.sort(delta)[:-k].mean()) for k in (1,3,5,10)})
                results.append(row)
    return results


def passed(rows,arm,base='BASE',require_ci=True):
    tab = {(r['arm'],r['fee'],r['period']):r for r in rows}
    for fee, _ in COSTS:
        a,b = tab[arm,fee,'all'],tab[base,fee,'all']
        if not (a['delta']>=2 and a['cagr']>b['cagr'] and a['sharpe']>b['sharpe'] and a['dd']<b['dd']):
            return False
        if require_ci and a['ci'][0]<=0:
            return False
        if any(tab[arm,fee,s]['delta']<=0 for s in ('early','2020')):
            return False
    return True


def report(candidates):
    w = pd.read_parquet(OUT/'weekly.parquet')
    results = compare(w)
    qualify = [arm for arm in candidates if passed(results,arm)]
    def worst(arm):
        return min(r['delta'] for r in results if r['period']=='all' and r['arm']==arm)
    selected = max(qualify,key=worst) if qualify else None
    save(OUT/'summary.json',dict(selected=selected,qualified=qualify,metrics=results,
         files={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                and p.name not in ('summary.json','jobs.json','manifest.json')}))
    print('validation gate',selected,flush=True)

