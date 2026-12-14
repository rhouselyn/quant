"""Capital allocation across pre-registered restart accounts, using strictly mature weeks."""
import numpy as np
import pandas as pd

import adaptive_members as clock

WINDOWS = {'POOL39':None,'P1':'W1','P4':'W4','P5':'W5','PM':'M1'}


def weights(net):
    if net.ndim!=2 or net.shape[1]!=39 or not np.isfinite(net).all() or (net<=-1.).any():
        raise ValueError('expected complete realized account returns')
    score = np.round(np.log1p(net).sum(axis=0),12)
    # The tie includes the current member. The first and last midranks are half a rank from the endpoints.
    rank = np.sum(score[:,None]>score[None,:],axis=1)+.5*np.sum(score[:,None]==score[None,:],axis=1)
    w = (.5+rank/39.)/39.
    if abs(w.sum()-1.)>1.e-12 or w.max()>=3.*w.min():
        raise ValueError('invalid group weights')
    return w


def history(frame,i,window):
    if window is None:
        return []
    when = frame.decision.iloc[i]
    prior = [(j,p) for j,p in enumerate(frame.ready.iloc[:i]) if p<when and frame.active.iloc[j]]
    if window=='M1':
        first = when.normalize().replace(day=1)
        lo = first-pd.DateOffset(months=1)
        if frame.loc[frame.active,'decision'].iloc[0]>lo:
            return []
        return [j for j,p in prior if lo<=p<first]
    count = int(window[1:])
    return [j for j,_ in prior[-count:]] if len(prior)>=count else []


def allocate(frame,net,shares,name,start):
    if shares.shape!=net.shape or shares.shape!=(len(frame),39) or not 0<=start<len(frame):
        raise ValueError('one observation per week and per restart')
    key = WINDOWS[name]
    bank = clock.windows(frame,key) if key else [[] for _ in range(len(frame))]
    times = pd.DatetimeIndex(frame.decision)
    ready = pd.DatetimeIndex(frame.ready)
    if not (times<ready).all() or not times.is_monotonic_increasing:
        raise ValueError('noncausal timing')
    rows = []
    for i in np.flatnonzero(frame.active):
        if i<start:
            continue
        known = np.array(bank[i],int)
        np.testing.assert_array_equal(known,np.array(history(frame,i,key),int))
        assert (ready[known]<times[i]).all()
        v = weights(net[known])
        hidden = np.where((ready<times[i])[:,None],net,np.nan)
        np.testing.assert_array_equal(v,weights(hidden[known]))
        allocation = float(v@shares[i])
        equal = float(shares[i].mean())
        share = shares[i]
        if not -1.e-12<=allocation<=1.+1.e-12 or not np.isfinite(share).all():
            raise ValueError('invalid position')
        rows.append(dict(date=frame.index[i],arm=name,decision=times[i],
                         known=','.join(frame.index[known].strftime('%Y-%m-%d')),
                         through=ready[known[-1]].isoformat() if len(known) else '',
                         observations=len(known),effective=1./float(v@v),long_target=float(np.clip(allocation,0.,1.)),
                         long_votes=int((share>.5).sum()),min_long=float(share.min()),max_long=float(share.max()),
                         equal=equal,difference=allocation-equal,redistributed=float(abs(v-1./39.).sum()/2.),
                         **{f'w{j+1:02}':float(w) for j,w in enumerate(v)}))
    return pd.DataFrame(rows)
