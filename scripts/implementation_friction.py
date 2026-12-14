"""Re-price entry turnover under incremental costs while carrying actual drift."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Drift:
    income: np.ndarray
    current: np.ndarray
    previous: np.ndarray

    @classmethod
    def prepare(cls,tape,target,rate):
        own = target*tape.fill
        asset = np.where(tape.miss,0.,tape.asset)
        gross = np.sum(own[:,0]*asset[:,0]-own[:,1]*asset[:,1],axis=1)
        interest = own[:,1].sum(axis=1)*rate*tape.days/365
        before = np.zeros_like(own)
        before[1:] = (own*(1.+asset))[:-1]
        touched = (before!=0)|(own!=0)
        widths = touched.sum(axis=(1,2))
        width = max(int(widths.max()),1)
        i,j,k = np.where(touched)
        col = np.arange(len(i))-np.repeat(np.cumsum(widths)-widths,widths)
        def compact(a):
            z = np.zeros((len(gross),width))
            z[i,col] = a[i,j,k]
            return z
        return cls(gross-interest,compact(own),compact(before))

    def price(self,fees):
        fees = np.asarray(fees,float)
        assert fees.ndim==1 and fees.min()>=0.
        previous = np.ones(len(fees))
        result = np.empty((len(self.income),len(fees)))
        unit = fees/1e4
        for i,(new,old) in enumerate(zip(self.current,self.previous)):
            turnover = np.sum(np.abs(new-old/previous[:,None]),axis=1)
            result[i] = self.income[i]-unit*turnover
            previous = 1.+result[i]
        assert np.isfinite(result).all() and result.min()>-1.
        return result

    def thresholds(self,fee,base,windows):
        net = self.price(fee+np.arange(51))
        bounds,done = {},{}
        for n in windows:
            gain = (net[:n]-base[:n,None]).mean(0)*1.e4
            assert np.all(np.diff(gain)<0.)
            if gain[0]<=1.e-10:
                done[n] = 0.
            elif gain[-1]>0.:
                done[n] = None
            else:
                k = int(np.where(gain<=0.)[0][0])
                bounds[n] = [float(k-1),float(k)]
        if bounds:
            for _ in range(16):
                candidate = np.array([np.mean(pair) for pair in bounds.values()])
                values = self.price(fee+candidate)
                for j,(n,bracket) in enumerate(bounds.items()):
                    pos = (values[:n,j]-base[:n]).mean()>0.
                    bracket[0 if pos else 1] = float(candidate[j])
            done.update({n:float(np.mean(pair)) for n,pair in bounds.items()})
        return done


def statistics(net,span):
    nav = np.r_[1.,np.cumprod(1.+net)]
    mean = net.mean()
    return dict(bp=float(1.e4*mean),cagr=float(nav[-1]**(365.2425/span)-1.),
                dd=float((1.-nav/np.maximum.accumulate(nav)).max()),
                sharpe=float(mean*np.sqrt(52)/net.std(ddof=1)))


def sensitivity(tape,targets,fee,rate,weekly):
    records = []
    windows = [153] if len(tape.dates)==153 else [295,302]
    offsets = [0,2,5]
    spans = {n:(tape.schedule.exit_at.iloc[n-1]-tape.schedule.entry_at.iloc[0]).total_seconds()/86400
             for n in windows}
    controls = {}
    for k in ['BASE',*[arm for arm in targets if arm!='BASE']]:
        target = targets[k]
        calculator = Drift.prepare(tape,target,rate)
        costs = [fee+s for s in offsets]
        grid = calculator.price(costs)
        saved = weekly[weekly.arm.eq(k)&weekly.fee.eq(fee)]
        np.testing.assert_allclose(grid[:,0],saved.net,rtol=0,atol=1.e-12)
        for i,bp in enumerate(costs[1:],start=1):
            truth = tape.replay(target,bp,rate)
            np.testing.assert_allclose(grid[:,i],truth.net,rtol=0,atol=1.e-12)
        if k=='BASE':
            original = grid[:,0]
        threshold = calculator.thresholds(fee,original,windows) if k!='BASE' else {n:0. for n in windows}
        for n in windows:
            for i,extra in enumerate(offsets):
                row = statistics(grid[:n,i],spans[n])
                if k=='BASE':
                    controls[n,i] = row
                records.append(dict(arm=k,weeks=n,fee=int(fee),extra=extra,threshold=threshold[n],**row,
                    **{f'{label}_{field}':row[field]-controls[n,b][field]
                       for label,b in [('solo',0),('both',i)] for field in row}))
    return records
