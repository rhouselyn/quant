"""P6 selection with a bounded rank tilt on strictly mature epoch and seed books."""
import numpy as np
import pandas as pd

import adaptive_members as clock
import stock_origin as policy


def tickets(performance):
    """Half uniform, half proportional to one-based performance ranks. All sums are integral."""
    v = clock.votes(performance,'RANK')
    return v+v.shape[-1]+1


def ballot(net,known,joint):
    z = clock.evidence(net,known)
    if z.shape!=(20,):
        raise ValueError('expected 15 epochs and five static seed outcomes')
    epoch = tickets(z[:15].reshape(5,3))
    seed = tickets(z[15:]) if joint else np.ones(5,dtype=np.int64)
    return epoch,seed


def schedule(net,calendar,key,joint):
    choices = []
    for i,known in enumerate(clock.windows(calendar,key)):
        ew,sw = ballot(net,known,joint)
        stop = int(calendar.ready.searchsorted(calendar.decision.iloc[i],side='left'))
        assert stop<=i
        # Deliberately make every not-yet-published result unreadable.
        masked = np.asarray(net).copy()
        masked[stop:] = np.nan
        for actual,early in zip((ew,sw),ballot(masked,known,joint),strict=True):
            np.testing.assert_array_equal(actual,early)
        choices.append((known,ew,sw))
    return choices


class Pool:
    def __init__(self,values,amount,allowed,features,heads):
        if values.shape!=(5,3,580) or features.shape!=(580,30) or amount.shape!=(580,) or allowed.shape!=(580,):
            raise ValueError('invalid weekly short scores')
        ok = np.isfinite(values[0,0])
        if not np.all(np.isfinite(values)==ok):
            raise ValueError('different coverage across P6 forecasts')
        ix = np.flatnonzero(ok)
        flow = amount[ix]
        valid = np.isfinite(flow)&(flow>0.)
        rank = pd.Series(np.where(valid,flow,np.nan)).rank(pct=True).to_numpy()
        self.use = (rank>.6)&allowed[ix]
        self.ids = ix[self.use]
        if len(self.ids)<10:
            raise ValueError('insufficient liquid short universe')
        self.x = values[:,:,ix]
        self.f = features[self.ids]
        self.heads = heads
        self.static = self.fit(np.ones((5,3),int))
        self.original = self.pick(self.static,np.ones(5,int))

    def adjust(self,raw):
        z = policy.normalize(raw)[:,self.use]
        return np.stack([policy.short_rank(x,self.f,self.heads[s]) for x,s in zip(z,policy.SEEDS,strict=True)])

    def fit(self,ew):
        if np.shape(ew)!=(5,3) or not (ew>0).all() or not np.isfinite(ew).all():
            raise ValueError('bad within-seed tickets')
        full = self.x.mean(1)
        changed = np.ptp(ew,axis=1)>0
        if changed.any():
            full[changed] = (self.x[changed]*ew[changed,:,None]).sum(1)/ew[changed].sum(1)[:,None]
        return np.argsort(self.adjust(full),axis=1)

    def pick(self,ranks,sw):
        if np.shape(sw)!=(5,) or sw.dtype.kind not in 'iu' or not (sw>0).all():
            raise ValueError('bad seed tickets')
        return self.ids[np.argsort(sw@ranks,kind='stable')[:10]]

    def shadows(self):
        by_epoch = np.stack([self.adjust(self.x[:,e])[:,:10] for e in range(3)],axis=1)
        by_seed = np.argsort(self.static,axis=1)[:,:10]
        return self.ids[np.vstack([by_epoch.reshape(15,10),by_seed])]
