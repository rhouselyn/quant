"""Per-symbol replay of matched ROOT portfolios, including short-side borrow and daily marks."""
import numpy as np
import pandas as pd

import hybrid_portfolio as book
import run_daily_marks as marks

SLOTS = ('selected','last')
GUARDS = ('PULSE','DEPTH','SPLIT','UNION')
BASIC = ('U','L','T','B')
ARMS = (*BASIC,*GUARDS,*('MATCH_'+k for k in GUARDS))
KEYS = ['slot','init','arm','fee','weeks']
MEASURES = ['cagr','bp','sharpe','dd','mark','turn','gross','trade','borrow']
COLUMNS = ['annual_pp','bp','sharpe','week_saved_pp','mark_saved_pp','turn_pp','gross','trade','borrow']
COMPS = [('L','U'),('B','T'),('T','U'),('B','L'),('B','U')]
COMPS += [(k,a) for k in GUARDS for a in ['B','MATCH_'+k,'U']]
COMPS += [(k,'SPLIT') for k in GUARDS if k!='SPLIT']


def match(h,signs,active):
    """One constant ex-post hedge for each main side of each account on this window only."""
    w = np.zeros_like(h)
    for side in (False,True):
        select = (signs==side)&active[None,:]
        amount = np.sum(h*select,axis=1)
        count = np.sum(select,axis=1)
        value = np.divide(amount,count,out=np.zeros_like(amount),where=count>0)
        w += select*value[:,None]
        np.testing.assert_allclose(np.sum(select*w,axis=1),amount,rtol=0.,atol=1.e-12)
    return w


def plans(signs,active,events):
    assert signs.shape[1]==len(active)
    assert np.array_equal(signs[:,~active],np.zeros_like(signs[:,~active]))
    goals = {k:signs.astype(float) for k in BASIC}
    for k in GUARDS:
        h = np.where(signs,events[k,True],events[k,False])
        assert np.isfinite(h).all() and h.min()>=0. and h.max()<=.25
        assert not h[:,~active].any()
        for name,budget in ((k,h),('MATCH_'+k,match(h,signs,active))):
            goals[name] = np.where(signs,1.-budget,budget)
    x = np.stack([goals[k] for k in ARMS])
    np.testing.assert_array_equal(x>.5,np.broadcast_to(signs,x.shape))
    return x


def switches():
    """Whether each portfolio uses the adjusted long/short unit roster."""
    return np.array([k not in ('U','T') for k in ARMS]),np.array([k not in ('U','L') for k in ARMS])


def price(tape,shares,universe,quotes,fee,rate):
    cal,bounds,opening,closing = quotes
    n = len(tape.dates)
    arms,count,times = shares.shape
    assert times==n and arms==len(ARMS) and not ((shares<0.)|(shares>1.)).any()
    use_long,use_short = switches()
    shape = (arms,count)
    def empty():
        return np.zeros(shape)
    previous = {}
    capital,high,top = (np.ones(shape) for _ in range(3))
    joint,dd = empty(),empty()
    net = np.zeros_like(shares)
    totals = {k:empty() for k in ('turn','trade','borrow','gross')}
    raw = tape.raw[['date','symbol','short_ok','long_entry','short_entry','long_r','short_r']]
    eligible = universe.merge(raw,on=['date','symbol'],validate='m:1',how='left',indicator=True)
    assert eligible._merge.eq('both').all()
    byday = {d:x for d,x in eligible.groupby('date')}
    zero = empty()
    for j,day in enumerate(tape.dates):
        a,b = bounds[j:j+2]
        entry = cal[a]+pd.Timedelta(hours=9,minutes=30)
        elapsed = (cal[a:b]+pd.Timedelta(hours=15)-entry).total_seconds().to_numpy()/86400.
        assert entry==tape.schedule.entry_at.iloc[j].tz_localize(None) and max(elapsed)<tape.days[j]
        current = {}
        gross,perday = empty(),empty()
        daily = np.zeros((b-a,*shape))
        if day in byday:
            for s in byday[day].itertuples():
                long = s.side==1
                assert long or s.short_ok
                if not (s.long_entry if long else s.short_entry):
                    continue
                x = s.long_r if long else s.short_r
                x = float(x) if np.isfinite(x) else 0.
                share = shares[:,:,j] if long else 1.-shares[:,:,j]
                weight = np.where(use_long if long else use_short,s.adjusted,s.original)
                position = share*weight[:,None]
                stock = (s.side,s.symbol)
                assert stock not in current
                current[stock] = position,x
                gross += position*s.side*x
                if not long:
                    perday += position*(rate/365.)
                index = tape.names.get_loc(s.symbol)
                start = opening[a,index]
                if np.isfinite(start):
                    past = start
                    for i,px in enumerate(closing[a:b,index]):
                        if np.isfinite(px):
                            past = px
                        daily[i] += position*s.side*(past/start-1.)
        change = sum((np.abs(current.get(key,(zero,0.))[0]-previous.get(key,zero))
                      for key in sorted(set(current)|set(previous))),empty())
        trading = change*(fee/1.e4)
        interest = perday*tape.days[j]
        pnl = gross-trading-interest
        assert np.isfinite(pnl).all() and pnl.min()>-1.
        for k,v in (('turn',change),('trade',trading*1.e4),('borrow',interest*1.e4),('gross',gross*1.e4)):
            totals[k] += v
        for d,part in enumerate(elapsed):
            current_nav = capital*(1.+daily[d]-trading-perday*part)
            assert (current_nav>0.).all()
            high = np.maximum(high,current_nav)
            joint = np.maximum(joint,1.-current_nav/high)
        net[:,:,j] = pnl
        capital *= 1.+pnl
        top = np.maximum(top,capital)
        dd = np.maximum(dd,1.-capital/top)
        high = np.maximum(high,capital)
        joint = np.maximum(joint,1.-capital/high)
        previous = {key:q*(1.+move)/(1.+pnl) for key,(q,move) in current.items()}
    value = np.mean(net,axis=2)
    length = (tape.schedule.exit_at.iloc[-1]-tape.schedule.entry_at.iloc[0]).total_seconds()/86400.
    assert abs(length-sum(tape.days))<1.e-10
    results = dict(cagr=capital**(365.2425/length)-1.,bp=value*1.e4,
        sharpe=np.sqrt(52.)*value/net.std(axis=2,ddof=1),dd=dd,mark=joint,
        **{k:v/n for k,v in totals.items()})
    np.testing.assert_allclose(results['bp'],results['gross']-results['trade']-results['borrow'],atol=1.e-10,rtol=0.)
    return net,results


def individual(tape,shares,universe,quotes,charges):
    """Independent dense weekly and daily references for groups 1 and 39 in both slots."""
    d = tape.dates.get_indexer(universe.date)
    assert d.min()>=0 and shares.shape==(len(ARMS),78,len(tape.dates))
    choices = {}
    # Full legs separately (their sum is two before applying the side percentages).
    for side in (1,-1):
        g = universe[universe.side.eq(side)]
        for k in ('original','adjusted'):
            choices[side,k] = tape.dense(g.assign(target=g[k]))
    err = dict(net=0.,joint=0.)
    count = 0
    for arm,name in enumerate(ARMS):
        longs = choices[1,'original' if name in ('U','T') else 'adjusted']
        shorts = choices[-1,'original' if name in ('U','L') else 'adjusted']
        for i in (0,38,39,77):
            x = shares[arm,i,:,None,None]
            target = x*longs+(1.-x)*shorts
            tracks = marks.paths(tape,quotes,tape.fill*target)
            for f,rate in book.COSTS:
                net,metrics = charges[f]
                ref = tape.replay(target,f,rate)
                daily = marks.account(tape,tracks,ref)
                err['net'] = max(err['net'],float(np.max(np.abs(net[arm,i]-ref.net.to_numpy()))))
                err['joint'] = max(err['joint'],float(abs(metrics['mark'][arm,i]-marks.limits(daily)['dd'])))
                count += 1
    assert err['net']<1.e-12 and err['joint']<1.e-10,err
    return dict(cases=count,**err)

def pairs(frame):
    def within(arm):
        sub = frame[frame.arm==arm]
        return sub.set_index(['slot','weeks','fee','init'],verify_integrity=True).sort_index()
    assert set(frame.arm)==set(ARMS) and len(frame)==len(ARMS)*39*2*3*2
    details = []
    for a,b in COMPS:
        x,y = within(a),within(b)
        assert x.index.equals(y.index) and x.pattern.equals(y.pattern)
        diff = (x[MEASURES]-y[MEASURES])*np.array([100.,1.,1.,-100.,-100.,100.,1.,1.,1.])
        diff.columns = COLUMNS
        details.append(diff.assign(pair=a+'-'+b).reset_index())
    table = pd.concat(details,ignore_index=True)
    def select(k):
        return table[table.pair==k].set_index(['slot','weeks','fee','init'],verify_integrity=True)[['bp','gross','trade','borrow']]
    long = .5*(select('L-U')+select('B-T'))
    short = .5*(select('T-U')+select('B-L'))
    np.testing.assert_allclose(long+short,select('B-U'),atol=1.e-10,rtol=0.)
    contribution = pd.concat([x.assign(side=k).reset_index() for k,x in [('long',long),('short',short)]],
                             ignore_index=True)
    return table,contribution


def judge(d):
    rules = {'mean':['bp'],'risk':COLUMNS[2:5],'full':COLUMNS[:5]}
    decisions = []
    for (slot,pair,weeks),g in d.groupby(['slot','pair','weeks']):
        assert g.init.nunique()==39 and g.groupby('init').size().eq(2).all() and set(g.fee)=={10,30}
        record = dict(slot=slot,pair=pair,weeks=weeks)
        median = g.groupby('fee')[COLUMNS].median()
        for k,fields in rules.items():
            win = (g[fields]>1.e-10).all(axis=1).groupby(g.init).all()
            record[k] = int(win.sum())
            record[k+'_passed'] = bool(win.sum()>=26 and (median[fields]>1.e-10).all().all())
            record[k+'_ids'] = ','.join(map(str,win[win].index))
        for fee in [10,30]:
            record.update({f'{k}_{fee}':v for k,v in median.loc[fee].items()})
        decisions.append(record)
    verdict = pd.DataFrame(decisions)
    result = {}
    for pair,q in verdict.groupby('pair'):
        assert len(q)==6
        outcome = {}
        for k in rules:
            all_ids = [set(map(int,value.split(','))) if value else set() for value in q[k+'_ids']]
            outcome[k] = dict(pass_both=bool(q[k+'_passed'].all()),
                common=sorted(set.intersection(*all_ids)),minimum=int(q[k].min()))
        result[pair] = outcome
    return verdict,result
