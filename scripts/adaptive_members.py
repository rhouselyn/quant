"""Causal windowing and transparent votes for trading model ensembles."""
import numpy as np
import pandas as pd

WINDOWS = ('W1','W4','W5','M1')
RULES = ('WIN','RANK')


def clock(frame,active):
    """A week becomes readable only after exit and final label publication."""
    z = frame.groupby('date',sort=True)
    if not z.decision_at.nunique().eq(1).all() or not z.exit_at.nunique().eq(1).all():
        raise ValueError('ambiguous weekly clock')
    c = z.agg(decision=('decision_at','first'),exit=('exit_at','first'),published=('label_available_at','max'))
    assert c.index.equals(active.index) and not c.isna().any().any()
    assert (c.decision<c.exit).all() and c.decision.is_monotonic_increasing
    for key in ('decision','exit','published'):
        c[key] = c[key].dt.tz_convert('Asia/Shanghai')
    c['ready'] = c.published.combine(c.exit.dt.normalize()+pd.Timedelta(hours=18),max)
    assert c.ready.is_monotonic_increasing and (c.ready>=c.exit).all()
    c['active'] = active
    return c


def windows(c,key):
    """Indices refer to the full calendar, including ineligible/cash weeks."""
    if key not in WINDOWS:
        raise ValueError(key)
    days = pd.DatetimeIndex(c.decision)
    ready = pd.DatetimeIndex(c.ready)
    valid = np.flatnonzero(c.active)
    start = days[valid[0]]
    if not ready.is_monotonic_increasing:
        raise ValueError('unsorted maturity')
    result = []
    for i,when in enumerate(days):
        cutoff = ready.searchsorted(when,side='left')
        known = valid[valid<cutoff]
        if key=='M1':
            end = when.normalize().replace(day=1)
            prior = end-pd.DateOffset(months=1)
            known = known[(ready[known]>=prior)&(ready[known]<end)] if start<=prior else known[:0]
        else:
            width = int(key[1:])
            known = known[-width:] if len(known)>=width else known[:0]
        assert np.all(known<i) and np.all(ready[known]<when)
        result.append(known)
    return result


def votes(values,rule):
    """Integer tickets. Equal performance gets equal tickets, including ties for first."""
    x = np.asarray(values,float)
    if x.ndim==0 or x.shape[-1]<1 or not np.isfinite(x).all():
        raise ValueError('invalid historical values')
    if rule=='WIN':
        return (x==x.max(axis=-1,keepdims=True)).astype(np.int64)
    if rule=='RANK':
        diff = x[..., :,None]-x[...,None,:]
        # Twice (1 + number beaten + half the number tied with this member).
        return 1+2*(diff>0.).sum(-1)+(diff==0.).sum(-1)
    raise ValueError(rule)


def normalize(v):
    v = np.asarray(v,float)
    return v/v.sum(axis=-1,keepdims=True)


def evidence(net,known):
    """Only index already matured outcomes, even when later observations are missing."""
    r = np.asarray(net)[known]
    if not np.isfinite(r).all() or (r<=-1.).any():
        raise ValueError('invalid realized model return')
    return np.log1p(r).sum(axis=0)


def rank_descending(scores):
    """Lower integer ranks are better. The input is sorted by ascending symbol."""
    scores = np.asarray(scores)
    assert np.isfinite(scores).all()
    order = np.argsort(-scores,axis=-1,kind='stable')
    return np.argsort(order,axis=-1,kind='stable')


def hierarchy(z,long_ranks,short_ranks,performance,rule,layer):
    # Scores [seed, epoch, name], ranks [seed, name], performance = epoch, long, short.
    if layer not in ('E','S','H'):
        raise ValueError(layer)
    ew,lw,sw = (votes(v,rule) for v in performance)
    if layer=='S':
        ew = np.ones_like(ew)
    else:
        score = (z*ew[:,:,None]).sum(1)/ew.sum(1)[:,None]
        long_ranks = rank_descending(score)
    if layer=='E':
        lw,sw = np.ones_like(lw),np.ones_like(sw)
    # Do not use floats for the final average. Ties must be unaffected by representation.
    a = np.argsort(lw@long_ranks,kind='stable')
    b = np.argsort(sw@short_ranks,kind='stable')
    return a[:20],b[:10],(normalize(ew),normalize(lw),normalize(sw))
