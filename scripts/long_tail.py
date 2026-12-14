"""Reconstruct a capped and buffered B0 long sleeve from lagged daily channels only."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


class CausalConv(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.padding = 2*dilation
        self.conv = nn.Conv1d(24,24,3,dilation=dilation)

    def forward(self,x):
        return x+F.gelu(self.conv(F.pad(x,(self.padding,0))))


class Tail(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv1d(7,24,4,stride=4)
        self.mix = nn.Sequential(*(CausalConv(i) for i in (1,2,4)))
        self.summary = nn.Sequential(nn.Linear(48,40),nn.LayerNorm(40),nn.GELU(),nn.Linear(40,2))

    def forward(self,x):
        h = self.mix(F.gelu(self.patch(x.transpose(1,2))))
        return self.summary(torch.cat([h[:,:,-1],h.mean(-1)],dim=-1))


def models(folder):
    torch.set_num_threads(4)
    nets = []
    for s in (42,43):
        checkpoint = torch.load(Path(folder)/f'TAIL_{s}.pt',map_location='cpu',weights_only=True)
        net = Tail().cpu().eval()
        net.load_state_dict(checkpoint['net'],strict=True)
        nets.append(net)
    return nets


def channels(close,opened,high,low,volume,amount):
    close = close.where(volume.gt(0.)&close.gt(0.))
    opened = opened.where(close.notna()&opened.gt(0.))
    previous = close.shift()
    vol = volume.where(volume.gt(0.))
    rel = np.log(vol/vol.rolling(20,min_periods=10).median())
    cash = amount.where(close.notna()&amount.gt(0.)).rank(axis=1,pct=True)*2.-1.
    return np.stack([100.*(close/previous-1.),100.*(opened/previous-1.),100.*(close/opened-1.),
                     100.*(high/low.where(low.gt(0.))-1.),rel,cash],axis=-1)


def transform(raw,center,scale):
    x = np.clip((raw-center)/scale,-6.,6.)
    ok = np.isfinite(x)
    return np.concatenate([np.where(ok,x,0.),ok.all(-1)[...,None]],axis=-1).astype(np.float32)


def weights(v):
    a = 1.+.5*torch.tanh((v-v.mean(-1,keepdim=True))/.65)
    return a/a.sum(-1,keepdim=True)


@torch.no_grad()
def forecast(x,networks):
    """Symbols must be in ascending ticker order before entering the trained networks."""
    if x.shape!=(20,32,7) or x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError('expected 32 daily observations for each of twenty names')
    if len(networks)!=2 or not np.isin(x[:,:,-1],[0.,1.]).all():
        raise ValueError('wrong networks or indicator')
    values = torch.from_numpy(np.ascontiguousarray(x))
    eligible = (values[:,:,-1].mean(1)>=.75)&values[:,-1,-1].bool()
    base = np.full(20,.05)
    scores = np.zeros((2,20))
    idx = np.flatnonzero(eligible.numpy())
    if len(idx)>=2:
        votes = torch.stack([net(values[eligible])[:,0] for net in networks])
        if not torch.isfinite(votes).all():
            raise ValueError('nonfinite prediction')
        scores[:,idx] = votes.numpy()
        w = weights(votes.mean(0)).double().numpy()
        base[idx] = w/w.sum()*base[idx].sum()
    return base,eligible.numpy(),scores


def project(proposal,previous):
    """Constrained proximal projection. Previous need not sum to one on today's symbols."""
    v,p = np.asarray(proposal,float),np.asarray(previous,float)
    if v.shape!=(20,) or p.shape!=v.shape or not np.isfinite([v,p]).all():
        raise ValueError('invalid projection inputs')
    if abs(v.sum()-1.)>1.e-12 or v.min()<0. or p.min()<0. or p.sum()>1.+1.e-12:
        raise ValueError('invalid long budget')
    base = np.full(20,.05)
    def propose(dual):
        residual = v-dual*base-p
        candidate = p+np.sign(residual)*np.maximum(np.abs(residual)-.40*base,0.)
        return np.clip(candidate,.5*base,1.5*base)
    lo,hi = -4.,4.
    total = base.sum()
    for _ in range(54):
        mid = .5*(lo+hi)
        if propose(mid).sum()>total:
            lo = mid
        else:
            hi = mid
    dual = .5*(lo+hi)
    result = propose(dual)
    if abs(result.sum()-1.)>2.e-13:
        raise ArithmeticError('infeasible projection')
    return result,dual


def at_date(series,day,stocks,previous,nets):
    names,days = pd.Index(series['names']),pd.DatetimeIndex(series['dates'])
    t = days.searchsorted(day,side='right')-1
    ids = sorted(stocks)
    if len(set(ids))!=20 or len(ids)!=20 or not names.is_unique or not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError('invalid roster or date index')
    ix = names.get_indexer(ids)
    if t<31 or ix.min()<0 or days[t]>day or (day-days[t]).days>16:
        raise ValueError('missing history')
    window = series['x'][(t+np.arange(-31,1))[:,None],ix].transpose(1,0,2).copy()
    proposal,known,z = forecast(window,nets)
    last = np.array([previous.get(s,0.) for s in ids])
    result,dual = project(proposal,last)
    return dict(zip(ids,result.tolist(),strict=True)),dict(symbol=ids,session=days[t],score42=z[0],score43=z[1],
                    usable=known,proposal=proposal,prior=last,dual=dual,weight=result)
