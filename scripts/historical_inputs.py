"""Causal input-only implementation for the frozen 30-column encoder. No target generator."""
import numpy as np
import pandas as pd

BARS = ['open','high','low','close','volume','amount']
PRICE = ['ret1','ret2','ret5','ret10','ret20','ret60','oc','hl','close_pos',
         'vol5','vol20','vol60','mom5','mom20','mom60','vlog','vchg','volume_z5','volume_z20',
         'volume_z60','range5','range20','range60','amount_z20']
PATH = ['d_on','d_in','dfront','d_onn','d_back','d_mon']
FEATURES = PRICE+PATH
MARKET = ['market_ret1','market_ret4','market_ret12','market_vol20','breadth','activity']
KEY = ['date','symbol']


def bar_features(b):
    c = np.log(b.close)
    q = {f'ret{k}':c.diff(k) for k in (1,2,5,10,20,60)}
    lv = np.log1p(b.volume)
    la = np.log1p(b.amount.clip(lower=0))
    q.update(oc=np.log(b.close/b.open),hl=np.log(b.high/b.low),
             close_pos=(b.close-b.low)/(b.high-b.low).clip(lower=1.e-6),vlog=lv,vchg=lv.diff())
    for k in (5,20,60):
        q[f'vol{k}'] = q['ret1'].rolling(k).std()
        q[f'mom{k}'] = b.close/b.close.rolling(k).mean()-1.
        q[f'volume_z{k}'] = (lv-lv.rolling(k).mean())/(lv.rolling(k).std()+1.e-6)
        q[f'range{k}'] = q['hl'].rolling(k).mean()
    q['amount_z20'] = (la-la.rolling(20).mean())/(la.rolling(20).std()+1.e-6)
    return pd.DataFrame(q)[PRICE].replace([np.inf,-np.inf],np.nan)


def paths(d):
    c,o = np.log(d.close),np.log(d.open)
    p = pd.DataFrame(dict(week=d.week,ret=c.diff(),gap=o-c.shift(1),intraday=c-o,amount=d.amount))
    p = p.loc[p.ret.notna()].copy()
    if p.empty:
        return pd.DataFrame(columns=PATH,index=pd.DatetimeIndex([]),dtype=float)
    g = p.groupby('week',sort=True)
    size = g.ret.transform('size')
    before = g.cumcount()
    after = size-1-before
    p['contrast'] = p.ret*((before<size//2).astype(int)-(after<size//2).astype(int))
    p['recent'] = p.amount.where(after<2,0.)
    v = p.groupby('week',sort=True)
    cash = v.amount.sum()
    return pd.DataFrame(dict(d_on=v.gap.sum(),d_in=v.intraday.sum(),dfront=v.contrast.sum(),
                  d_onn=v.gap.min(),d_back=v.recent.sum()/cash.where(cash>0),d_mon=v.ret.first()))


def one(daily,calendar):
    """Apply the endpoint filter before aggregation, including on partial weeks."""
    if not calendar.is_monotonic_increasing or not calendar.is_unique or not (calendar.weekday==4).all():
        raise ValueError('weekly calendar')
    d = daily.loc[daily.date<=calendar[-1],['date',*BARS]].sort_values('date').reset_index(drop=True)
    if d.date.duplicated().any():
        raise ValueError('duplicate sessions')
    d['week'] = d.date.dt.to_period('W-FRI').dt.end_time.dt.normalize()
    if len(d):
        lag = (d.week-d.date).dt.days
        assert lag.between(0,6).all() and d.week.max()<=calendar[-1]
    b = d.groupby('week',sort=True)[BARS].agg(dict(open='first',high='max',low='min',close='last',
                                                        volume='sum',amount='sum')).dropna(subset=['close'])
    values = bar_features(b)
    values = values.reindex(calendar.union(b.index)).ffill().reindex(calendar)
    out = pd.concat([b.reindex(calendar),values,paths(d).reindex(calendar).ffill()],axis=1)
    out['observed'] = out.close.notna()&out.volume.gt(0)
    out.index.name = 'date'
    return out


def market(close,amount):
    opened = close.notna().any(axis=1)
    c = close.loc[opened]
    dx = c/c.shift(1)-1.
    move = dx.mean(axis=1)
    level = np.log1p(move).fillna(0.).cumsum()
    volume = np.log1p(amount.loc[opened].sum(axis=1,min_count=1))
    h = pd.DataFrame(dict(market_ret1=move,market_ret4=level.diff(4),market_ret12=level.diff(12),
                market_vol20=move.rolling(20,min_periods=16).std(),
                breadth=(dx>0.).sum(axis=1)/dx.notna().sum(axis=1).replace(0,np.nan),
                activity=volume-volume.rolling(20,min_periods=16).mean()))
    return h.reindex(close.index).ffill()


def normalize(raw,obs,market_values,cut):
    if not 0<cut<len(raw) or raw.shape[:2]!=obs.shape or len(market_values)!=len(raw):
        raise ValueError('invalid dimensions or fit cutoff')
    valid = obs & np.isfinite(raw).all(axis=2)
    hist = np.vstack([np.zeros((1,valid.shape[1]),int),valid.cumsum(axis=0)])
    use = np.zeros_like(valid)
    use[39:] = valid[39:]&((hist[40:]-hist[:-40])>=32)
    fit = raw[:cut][valid[:cut]]
    if not len(fit):
        raise ValueError('empty training set')
    center,scale = fit.mean(0),fit.std(0)+1.e-6
    z = np.clip((np.nan_to_num(raw)-center)/scale,-8.,8.)
    x = np.zeros_like(z,dtype=np.float32)
    for i,mask in enumerate(valid):
        if i:
            x[i] = x[i-1]
        if mask.any():
            a = z[i,mask]
            x[i,mask] = ((a-a.mean(0))/(a.std(0)+1.e-6)).clip(-6.,6.)
        elif not i:
            x[i] = 0.
    train = market_values[:cut]
    train = train[np.isfinite(train).all(axis=1)]
    if not len(train):
        raise ValueError('market training history')
    m = (market_values-train.mean(0))/(train.std(0)+1.e-6)
    return x,np.nan_to_num(m.clip(-6.,6.)).astype(np.float32),use


def ranks(s,valid):
    s = np.where(valid,s,np.nan)
    good = np.isfinite(s).any(axis=1)
    out = np.full(s.shape,np.nan,dtype=np.float32)
    part = s[good]
    out[good] = (part-np.nanmean(part,axis=1,keepdims=True))/(np.nanstd(part,axis=1,keepdims=True)+1.e-6)
    return out


def choose(score,available,names,eligible):
    order = np.argsort(-score,kind='stable')
    ok = available & np.isfinite(score)
    first = [i for i in order if ok[i]][:50]
    last = [i for i in reversed(order) if ok[i] and i not in first and names[i].split('.')[0] in eligible][:10]
    if len(first)<40 or len(last)<10:
        return []
    return first[:40]+last
