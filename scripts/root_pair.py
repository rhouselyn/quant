"""Generate one historical ROOT decision from closes and pre-trade stock-level borrow fractions."""
from __future__ import annotations

import argparse
import json
from datetime import date
import math
from pathlib import Path

import numpy as np

import root_jack
import root_six
import root_slim as core

RULES = ('SPLIT','PULSE','JACK','PLAIN6','DEPTH','UNION')
LITE = 'PLAIN6'


def panel(path):
    with np.load(path, allow_pickle=False) as source:
        if sorted(source.files) != ['close','sessions','symbols']:
            raise ValueError('expected close, sessions and symbols only')
        if source['sessions'].dtype.kind != 'U' or source['symbols'].dtype.kind != 'U':
            raise ValueError('calendar and symbols must be text')
        return dict(sessions=source['sessions'].tolist(), symbols=source['symbols'].tolist(),
                    close=source['close'])


def returns(prices, day, through):
    """Fill no more than five sessions, then reconstruct a cross-sectional return panel."""
    core.keys(prices, ('close','sessions','symbols'))
    core.identifiers(prices['symbols'], 580)
    sessions = [core.as_day(s) for s in prices['sessions']]
    if (len(sessions) != 282 or sessions != sorted(set(sessions)) or sessions[-1] != core.as_day(through)
            or sessions[-1] > core.as_day(day)):
        raise ValueError('invalid price cutoff')
    x = np.asarray(prices['close'])
    if (x.shape != (282,580) or x.dtype.kind not in 'fiu' or np.isinf(x).any() or (x <= 0.).any()):
        raise ValueError('need 282 by 580 positive adjusted closes or NaN')
    x = x.astype(np.float64, copy=False)
    grid = np.arange(len(x), dtype=int)[:,None]
    last = np.maximum.accumulate(np.where(np.isfinite(x), grid, -1), axis=0)
    use = (last >= 0) & (grid-last <= 5)
    px = np.where(use, np.take_along_axis(x, last.clip(min=0), axis=0), np.nan)
    moves = px[10:]/px[9:-1]-1.
    if np.isinf(moves).any() or np.isfinite(moves).sum(1).min() < 100:
        raise ValueError('not enough valid daily returns')
    moves = np.where(np.isfinite(moves),moves,np.nanmedian(moves,axis=1,keepdims=True))
    return sessions[10:], dict(zip(prices['symbols'],moves.T,strict=True))


def baskets(m, lite):
    if lite:
        return m['b0'],dict.fromkeys(m['p6'],.1)
    return core.baskets(m)[:2]


def prepare(case, prices, lite):
    """Construct only the observations consumed by the relevant decision rule."""
    core.keys(case, ('version','market','features','through'))
    if case['version'] != 'pair/1':
        raise ValueError('a pair/1 observation is required')
    m = case['market']
    d = core.as_day(m['date'])
    if date.fromisoformat(d).weekday() != 4:
        raise ValueError('the week is identified by Friday')
    result = dict(version='six/1' if lite else 'plain/1', market=m, features=case['features'], shock=None)
    if m['active'] is False:
        if case['through'] is not None or prices is not None:
            raise ValueError('cash week takes no prices')
        return result, {}
    fields = ('date','active','trend','b0','p6')
    core.keys(m, fields if lite else (*fields,'t2'))
    if m['active'] is not True or not isinstance(m['b0'],dict):
        raise ValueError('invalid eligibility or stock weights')
    core.identifiers(list(m['b0']),20)
    for k in (('p6',) if lite else ('p6','t2')):
        core.identifiers(m[k],10)
    sessions, moves = returns(prices, d, case['through'])
    buy,sell = baskets(m,lite)
    if not set(buy).union(sell).union(case['features']['symbols']) <= moves.keys():
        raise ValueError('stock not found in price panel')
    def loss(w,side):
        weights = np.array([core.number(a) for a in w.values()])
        return (np.column_stack([moves[s] for s in w]) @ (-side*weights)).tolist()
    result['shock'] = dict(date=d,through=sessions[-1],sessions=sessions,
                           long=loss(buy,1),short=loss(sell,-1))
    return result, sell


def explain(case, prices, lite, models):
    item,sell = prepare(case,prices,lite)
    answer = (root_six if lite else root_jack).step(item, models)
    return answer,sell,item['shock']


def limit(orders, candidates, fractions):
    """Handle both sides separately, including a name shared by the two legs."""
    core.keys(fractions, candidates)
    if any(not 0. <= core.number(w) <= 1. for w in fractions.values()):
        raise ValueError('supply is a fraction between zero and one')
    seen = set()
    for pos in orders:
        core.keys(pos,('side','symbol','weight'))
        side, symbol = pos['side'], pos['symbol']
        key = (side, symbol)
        if (type(side) is not int or side not in (1,-1) or key in seen or
                not isinstance(symbol,str) or not symbol.strip() or core.number(pos['weight']) <= 0.
                or (side == -1 and symbol not in candidates)):
            raise ValueError('invalid input position')
        seen.add(key)
    def total(positions,side):
        return math.fsum(row['weight'] for row in positions if row['side'] == side)
    original_l, original_s = total(orders,1), total(orders,-1)
    if orders and abs(original_l+original_s-1.)>1.e-10:
        raise ValueError('expected a fully allocated target')
    short = math.fsum(p['weight']*fractions[p['symbol']] for p in orders if p['side']==-1)
    if original_l >= original_s:
        buy = original_l-(original_s-short)
    else:
        buy = original_l*(short/original_s)
    ratio = min(1., max(0., buy/original_l)) if original_l else 0.
    positions = []
    for row in orders:
        factor = ratio if row['side']==1 else fractions[row['symbol']]
        amount = row['weight']*factor
        if amount > 0.:
            positions.append(dict(row,weight=amount))
    l,s = total(positions,1), total(positions,-1)
    if (abs(l-buy)>1.e-12 or abs(s-short)>1.e-12 or (l-s)*(original_l-original_s)<-1.e-12
            or l>original_l+1.e-12 or s>original_s+1.e-12):
        raise ArithmeticError('post-limit accounting error')
    return dict(full_long=original_l,full_short=original_s,long=l,short=s,net=l-s,
                cash=max(0.,1.-l-s),gross=l+s,targets=positions)


def run(case, prices, models, arm, availability, top=5):
    if arm not in RULES or type(top) is not int or not 0<=top<=50:
        raise ValueError('invalid strategy or number of stock effects')
    res, sell, _ = explain(case, prices, arm==LITE, models)
    if not isinstance(availability,dict):
        if not 0. <= core.number(availability) <= 1.:
            raise ValueError('supply must be between zero and one')
        availability = dict.fromkeys(sell,availability)
    detail = limit(res['targets'][arm], sell, availability)
    reason, risk = res['decision'], res['facts']
    if res['active']:
        reason = dict(reason,omit=reason['omit'][:top])
        risk = dict(risk,protection_before_supply=risk['protect'][arm])
    return dict(date=res['date'],arm=arm,active=res['active'],decision=reason,facts=risk,
                capacity=availability,**detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--closes',type=Path)
    parser.add_argument('--arm',choices=RULES,required=True)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--top',type=int,default=5)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--fractions',type=Path,help='JSON map from each short candidate to its permitted fraction')
    group.add_argument('--uniform',type=float,help='identical fraction for every short candidate, 0 to 1')
    opts = parser.parse_args()
    try:
        read = lambda p: core.parse(p.read_text(encoding='utf-8-sig'))
        case = read(opts.case)
        prices = panel(opts.closes) if opts.closes else None
        supply = read(opts.fractions) if opts.fractions else opts.uniform
        if opts.fractions and not isinstance(supply,dict):
            raise ValueError('expected a complete map of borrow fractions')
        result = run(case,prices,core.weights(opts.weights),opts.arm,supply,opts.top)
        print(json.dumps(result,allow_nan=False,ensure_ascii=False,indent=2))
    except (OSError,KeyError,ValueError,TypeError,ArithmeticError,IndexError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
