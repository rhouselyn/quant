"""Frozen B0 and P6 inference on one observed calendar date. No targets or realized returns."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml

import historical_inputs as h

SEEDS = (42,43,44,45,46)
SIDES = ('B0','P6')
VENUES = dict(SZ='margin_eligibility',SH='margin_eligibility_sse_short')


def mask(valid):
    if valid.ndim!=2 or valid.dtype!=bool:
        raise ValueError('expected date by name observation mask')
    counts = np.vstack([np.zeros((1,valid.shape[1]),dtype=int),valid.cumsum(0)])
    z = valid.copy()
    for width in (20,40,80):
        z[:width-1] = False
        z[width-1:] &= counts[width:]-counts[:-width]>=width*4//5
    return z


def scaling(raw,observed,market,prep):
    if prep['feature_names']!=h.FEATURES or prep['market_names']!=h.MARKET or prep['normalization']!='legacy_z':
        raise ValueError('different features or scaler')
    if raw.ndim!=3 or raw.shape[1:]!=(580,30) or market.shape!=(len(raw),6) or observed.shape!=raw.shape[:2]:
        raise ValueError('invalid shape')
    valid = observed&np.isfinite(raw).all(2)
    available = mask(valid)
    x = (np.nan_to_num(raw)-np.array(prep['feature_mean']))/np.array(prep['feature_std'])
    x = np.clip(x,-8.,8.)
    out = np.zeros_like(x,dtype=np.float32)
    for i,ok in enumerate(valid):
        if i:
            out[i] = out[i-1]
        if np.any(ok):
            section = x[i,ok]
            out[i,ok] = ((section-section.mean(0))/(section.std(0)+1.e-6)).clip(-6.,6.)
    m = (market-np.array(prep['market_mean']))/np.array(prep['market_std'])
    return out,np.nan_to_num(m.clip(-6.,6.)).astype(np.float32),available


def shortlists(snapshots,dates,names):
    """Each venue uses its own strictly prior snapshot. Unclosed quarters never enter."""
    col = pd.Index(names)
    if not col.is_unique or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError('invalid symbols or calendar')
    venues = np.array([n.split('.')[1].replace('SS','SH') for n in names])
    if not set(venues)<=set(VENUES):
        raise ValueError('unknown exchange')
    codes = np.array([n.split('.')[0] for n in names])
    use = np.zeros((len(dates),len(col)),dtype=bool)
    latest = {}
    for venue in VENUES:
        s = snapshots[venue]
        keys = pd.DatetimeIndex(sorted(s))
        source = []
        for i,t in enumerate(dates):
            k = keys.searchsorted(t,side='left')-1
            if k<0:
                source.append(None)
                continue
            asof = keys[k]
            assert asof<t
            use[i] |= (venues==venue)&np.isin(codes,list(s[asof]))
            source.append(asof)
        latest[venue] = source
    return use,latest


def activate(lib):
    if str(lib) not in sys.path:
        sys.path.insert(0,str(lib))
    import quant_mvp.financial_return as model
    if Path(model.__file__).resolve()!=(lib/'quant_mvp/financial_return.py').resolve():
        raise RuntimeError('wrong model package')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    return model


def network(lib,run,prep,epoch):
    cfg = yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8-sig'))
    if cfg.get('market_history') or cfg.get('daily_path') or cfg.get('industry_ids_path'):
        raise ValueError('unexpected side input')
    assert cfg['lookback']==40 and cfg['matched_lookbacks']==[20,40,80] and cfg['train_end']==939
    assert cfg['feature_names']==h.FEATURES
    model = activate(lib)
    net = model.build_model(cfg,np.array(prep['industry_ids'],dtype=np.int64),prep).cpu().eval()
    states = torch.load(run/f'epoch_{epoch}.pt',weights_only=True,map_location='cpu')
    net.load_state_dict(states,strict=True)
    return net


@torch.inference_mode()
def scores(net,x,m,ok,side):
    if x.shape!=(40,580,30) or m.shape!=(6,) or ok.shape!=(580,) or ok.dtype!=bool:
        raise ValueError('invalid week')
    if not (np.isfinite(x).all() and np.isfinite(m).all() and ok.any()):
        raise ValueError('no usable signal')
    a = torch.from_numpy(np.ascontiguousarray(x.transpose(1,0,2)[None]))
    result = net(a,None,torch.from_numpy(m[None]),torch.from_numpy(ok[None]))
    if side=='B0':
        raw = result[2]
    elif side=='P6':
        np.testing.assert_array_equal(result['available'][0].numpy(),ok)
        raw = result.get('decision_score',result['mu_log'])
    else:
        raise ValueError(side)
    assert tuple(raw.shape)==(1,580)
    v = raw[0].numpy().astype(float)
    v[~ok] = np.nan
    if not np.isfinite(v[ok]).all():
        raise ValueError('nonfinite stock score')
    return v


def normalize(x):
    if not np.isfinite(x).all():
        raise ValueError('nonfinite cross section')
    return (x-x.mean(axis=-1,keepdims=True))/(x.std(axis=-1,keepdims=True)+1.e-12)


def short_rank(z,features,head):
    """Input arrays are already restricted to the eligible liquid names, in ticker order."""
    ix = np.argsort(z,kind='stable')
    top = ix[:50]
    if len(top)<10 or not np.isfinite(features[top]).all():
        raise ValueError('incomplete short list')
    b = -z[top]
    x = np.column_stack([features[top],b,np.arange(1,len(b)+1)/len(b),b-b[9]])
    v = torch.tensor((x-head['center'].numpy())/head['scale'].numpy(),dtype=torch.float32)
    w = head['state']
    y = torch.nn.functional.linear(v,w['0.weight'],w['0.bias']).flatten().tanh().numpy()
    priority = b+.25*y
    if not np.isfinite(priority).all():
        raise ValueError('bad short ranking')
    ix[:len(top)] = top[np.lexsort((top,-priority))]
    return ix


def rank(values,side,names,amount,eligibility,features,heads=None):
    """Return universe indices, per-seed ranks and selected universe indices in trade order."""
    if values.ndim!=3 or values.shape[:2]!=(5,3) or values.shape[-1]!=len(names):
        raise ValueError('expected five matched banks of three scores')
    if not pd.Index(names).is_monotonic_increasing or not pd.Index(names).is_unique:
        raise ValueError('universe must be sorted to break ties')
    ok = np.isfinite(values[0,0])
    if not np.all(np.isfinite(values)==ok):
        raise ValueError('unmatched coverage')
    eligible = np.flatnonzero(ok)
    x = values[:,:,eligible]
    if side=='B0':
        v = normalize(x).mean(1)
        order = np.argsort(-v,axis=1,kind='stable')
        count = 20
    elif side=='P6':
        v = normalize(x.mean(1))
        liquidity = amount[eligible]
        valid = np.isfinite(liquidity)&(liquidity>0.)
        pct = pd.Series(np.where(valid,liquidity,np.nan)).rank(pct=True).to_numpy()
        offered = (pct>.6)&eligibility[eligible]
        eligible = eligible[offered]
        order = np.stack([short_rank(v[j,offered],features[eligible],heads[s]) for j,s in enumerate(SEEDS)])
        count = 10
    else:
        raise ValueError(side)
    ranks = np.argsort(order,axis=1)
    assert ranks.shape==(5,len(eligible)) and len(eligible)>=count
    best = np.argsort(ranks.sum(0),kind='stable')[:count]
    return eligible,ranks,eligible[best]
