"""Causal stock and market features for self-selected portfolios. No model or order data."""
import numpy as np
import pandas as pd

import historical_inputs as bars

START = pd.Timestamp('2000-01-07')
END = pd.Timestamp('2026-10-09')
PRE = pd.Timestamp('2018-01-01')
ZONE = 'Asia/Shanghai'
GRID = pd.date_range(START,END,freq='W-FRI')
TAPE = ['date','symbol','decision_at','entry_at','exit_at','borrow_days','label_available_at',
        'amount','short_ok','short_snapshot','long_entry','short_entry','long_close','short_close','long_r','short_r']
VENUES = dict(SZ='margin_eligibility',SH='margin_eligibility_sse_short')


def normalize(raw,obs):
    if (raw.ndim!=3 or raw.shape[2]!=30 or obs.shape!=raw.shape[:2] or obs.dtype!=bool):
        raise ValueError('expected weekly 30-feature panel and observation mask')
    valid = obs&np.isfinite(raw).all(2)
    available = valid.copy()
    c = np.vstack([np.zeros((1,valid.shape[1]),np.int32),np.cumsum(valid,axis=0)])
    for w in (20,40,80):
        available[:w-1] = False
        if len(raw)>=w:
            available[w-1:] &= c[w:]-c[:-w]>=w*4//5
    x = np.zeros(raw.shape,np.float32)
    for i,idx in enumerate(valid):
        if idx.any():
            row = raw[i,idx].astype(float)
            x[i,idx] = np.clip((row-row.mean(0))/(row.std(0)+1.e-6),-6.,6.)
    return x,valid,available


def liquid(available,amount,short_ok):
    if (available.shape!=amount.shape or short_ok.shape!=amount.shape or available.dtype!=bool or
            short_ok.dtype!=bool or amount.ndim!=2):
        raise ValueError('misaligned eligibility')
    flow = np.where(available&np.isfinite(amount)&(amount>0.),amount,np.nan)
    ranks = pd.DataFrame(flow).rank(axis=1,pct=True).to_numpy()
    return (ranks>.6)&short_ok&available


def before(sources,dates,names):
    # A venue is ineligible before its first recorded snapshot. No fallback across exchanges.
    times = pd.DatetimeIndex(dates)
    if not (times.is_unique and times.is_monotonic_increasing and pd.Index(names).is_unique):
        raise ValueError('invalid dates or symbols')
    marks = np.full((len(times),len(names)),np.datetime64('NaT'),dtype='datetime64[ns]')
    valid = np.zeros(marks.shape,bool)
    venue = np.array([s.split('.')[-1].replace('SS','SH') for s in names])
    if not set(venue)<=set(VENUES):
        raise ValueError('unsupported symbol')
    code = np.array([s.split('.')[0] for s in names])
    for ex in VENUES:
        snapshots = sources[ex]
        days = pd.DatetimeIndex(sorted(snapshots))
        slots = days.searchsorted(times,side='left')-1
        cols = venue==ex
        for j in np.unique(slots[slots>=0]):
            active = slots==j
            assert (times[active]>days[j]).all()
            marks[np.ix_(active,cols)] = days[j].to_datetime64()
            valid[np.ix_(active,cols)] = np.isin(code[cols],list(snapshots[days[j]]))
    return valid,marks


def market(close,flow):
    values = bars.market(close,flow)[bars.MARKET].to_numpy(float)
    fit = values[(close.index<PRE)&np.isfinite(values).all(1)&close.notna().any(axis=1).to_numpy()]
    center = np.mean(fit,axis=0)
    scale = np.maximum(np.std(fit,axis=0),1.e-6)
    assert np.isfinite([center,scale]).all() and len(fit)>100
    x = np.nan_to_num((values-center)/scale).clip(-6.,6.).astype(np.float32)
    return x,center,scale


def clock(frame):
    group = frame.groupby('date',sort=True)
    keys = ['decision_at','entry_at','exit_at','borrow_days']
    if group[keys].nunique().ne(1).any().any():
        raise ValueError('multiple clocks for one week')
    c = group[keys].first()
    c['label'] = group.label_available_at.max()
    cutoff = c.exit_at.dt.normalize()+pd.Timedelta(hours=18)
    c['ready'] = c.label.combine(cutoff,max)
    if c.isna().any().any() or not ((c.decision_at<c.entry_at)&(c.entry_at<c.exit_at)&(c.exit_at<=c.ready)).all():
        raise ValueError('bad maturity')
    if not (c.decision_at.is_monotonic_increasing and c.ready.is_monotonic_increasing):
        raise ValueError('unsorted publication')
    if not (c.borrow_days==(c.exit_at-c.entry_at).dt.days).all():
        raise ValueError('wrong holding length')
    return c
