"""One decision from one as-of slice. No targets, legacy signals or later dates."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml

import historical_inputs as h
import root_slim as slim
import root_jack as jack

ARMS = slim.RULES+('JACK',)
CUT = 939
S = slim.SEEDS
FINAL = '2026-11-27'


def params(output,s):
    if s not in S:
        raise ValueError('unexpected seed')
    return output/('abl2000_base' if s==42 else f'abl2000_base_s{s}')


def config(output,s):
    q = yaml.safe_load((params(output,s)/'config.yaml').read_text(encoding='utf8'))
    assert q['seed']==s and q['feature_names']==h.FEATURES and q['train_end']==CUT
    assert q['n_stocks']==580 and q['lookback']==40 and q['min_history_weeks']==32
    assert q['market_features']==6 and not q.get('daily_n_days') and not q.get('market_history')
    return q


def encoder(output,lib,s,industries):
    if str(lib) not in sys.path:
        sys.path.insert(0,str(lib))
    import quant_mvp.hierarchy as module
    if Path(module.__file__).resolve()!=(lib/'quant_mvp/hierarchy.py').resolve():
        raise RuntimeError('wrong hierarchy implementation')
    torch.set_num_threads(4)
    network = module.HierarchicalRanker(config(output,s),np.asarray(industries,np.int64)).cpu().eval()
    network.load_state_dict(torch.load(params(output,s)/'best.pt',map_location='cpu',weights_only=True))
    return network


def forward(network,x,market,mask):
    if x.shape!=(40,580,30) or market.shape!=(6,) or mask.shape!=(580,) or mask.dtype!=bool:
        raise ValueError('a single decision needs exactly 40 stock observations and one market observation')
    if not (np.isfinite(x).all() and np.isfinite(market).all()):
        raise ValueError('nonfinite encoder input')
    inputs = np.ascontiguousarray(x.transpose(1,0,2)[None])
    with torch.inference_mode():
        _,z,score,_ = network(torch.from_numpy(inputs),None,
                              torch.from_numpy(market[None,:]),torch.from_numpy(mask[None,:]))
        z,score = z.numpy()[0],score.numpy()[0]
    if z.shape!=(580,128) or score.shape!=(580,) or not (np.isfinite(z[mask]).all() and np.isfinite(score[mask]).all()):
        raise ValueError('invalid encoder output')
    return z,score


def trend(index,day):
    """Last observed weekly index, ignoring holidays without manufacturing zero returns."""
    if not index.index.is_unique or not index.index.is_monotonic_increasing or index.index.max()>day:
        raise ValueError('index includes future data or duplicate dates')
    prices = index[index>0].resample('W-FRI').last().dropna()
    if len(prices)<61 or not pd.Timedelta(0)<=day-prices.index[-1]<=pd.Timedelta(days=14):
        raise ValueError('index does not cover requested date')
    q = np.log(prices)
    return float((q.iloc[-1]-q.iloc[-21])/20.+(q.iloc[-1]-q.iloc[-61])/60.)


def shocks(panel,market):
    """Rebuild the final 272 daily losses for these exact baskets, not a proxy index."""
    if len(panel)!=282 or not panel.columns.is_unique or not panel.index.is_unique or not panel.index.is_monotonic_increasing:
        raise ValueError('expected one 282-session panel')
    if panel.index[-1]>pd.Timestamp(market['date']):
        raise ValueError('future price')
    px = panel.ffill(limit=5).to_numpy(float)
    if not (np.isnan(px)|(np.isfinite(px)&(px>0.))).all():
        raise ValueError('invalid close')
    r = px[10:]/px[9:-1]-1.
    if np.isfinite(r).sum(1).min()<100:
        raise ValueError('insufficient cross section for median')
    r = np.where(np.isfinite(r),r,np.nanmedian(r,axis=1,keepdims=True))
    sessions = panel.index[10:].strftime('%Y-%m-%d').tolist()
    stress = dict(date=market['date'],through=sessions[-1],sessions=sessions)
    long,short,_,_ = slim.baskets(market)
    for key,basket,side in [('long',long,1),('short',short,-1)]:
        ids = panel.columns.get_indexer(list(basket))
        if (ids<0).any():
            raise ValueError('basket outside the eligible panel')
        stress[key] = ((-side*r[:,ids])@np.array(list(basket.values()))).tolist()
    return stress


def case(snapshot,observations):
    """No rank cache. Derive the proxy list from three independent stock networks."""
    row,x,m,mask,index,panel = snapshot
    day = pd.Timestamp(slim.as_day(row['date']))
    if day.dayofweek!=4 or row['through']!=row['date'] or row['start']!=(day-pd.Timedelta(weeks=39)).date().isoformat():
        raise ValueError('wrong weekly as-of date')
    if row['quarter']!=str((day-pd.offsets.QuarterEnd(1)).to_period('Q')):
        raise ValueError('wrong eligibility quarter')
    if row['latest'] is not None and pd.Timestamp(row['latest'])>=day:
        raise ValueError('ineligible as-of date')
    if set(observations)!=set(S):
        raise ValueError('three stock encoders are required')
    names = np.asarray(row['symbols'],str)
    if len(set(names))!=len(names) or len(names)!=580:
        raise ValueError('invalid stock universe')
    z = [h.ranks(observations[s][1][None,:],mask[None,:]) for s in S]
    ids = h.choose(np.mean(z,axis=0)[0],mask,names,set(row['rz']))
    market = dict(date=row['date'],active=bool(ids))
    if not ids:
        if row['quarter']!='2017Q4' or row['rz'] or row['baskets'] is not None:
            raise ValueError('unexpected missing basket')
        return dict(version='plain/1',market=market,features=None,shock=None)
    if panel.index[-1].date().isoformat()!=row['session']:
        raise ValueError('mismatched exchange session')
    features = dict(symbols=names[ids].tolist())
    for s in S:
        features[f'x{s}'] = np.column_stack([observations[s][0][ids],np.r_[np.ones(40),-np.ones(10)]]).tolist()
    market.update(**row['baskets'],trend=trend(index,day))
    item = dict(version='plain/1',market=market,features=features,shock=shocks(panel,market))
    slim.inspect(item)
    return item


def load(path):
    with np.load(path,allow_pickle=False) as a:
        row = slim.parse(a['meta'].tobytes())
        x,m,mask = a['stock'],a['market'],a['available']
        index = pd.Series(a['index_price'],index=pd.DatetimeIndex(a['index_dates']))
        panel = pd.DataFrame(a['close'],index=pd.DatetimeIndex(a['sessions']),columns=a['columns'])
    return row,x,m,mask,index,panel


def infer(data,models,output,lib):
    info,x,m,mask,_,_ = data
    heads = {s:forward(encoder(output,lib,s,info['industries']),x,m,mask) for s in S}
    return jack.step(case(data,heads),models)
