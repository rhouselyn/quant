"""One historical FLOWSP decision from dated prices and turnover. No order or network I/O."""
from __future__ import annotations

import argparse
from datetime import date
import json
import math
from pathlib import Path

import numpy as np

import root_pair as pair

core = pair.core
ARM = 'FLOWSP'


def turnover(data,p6,calendar):
    core.keys(data,('symbols','sessions','amount'))
    core.identifiers(data['symbols'],10)
    if set(data['symbols'])!=set(p6) or data['sessions']!=calendar[-20:] or len(data['sessions'])!=20:
        raise ValueError('turnover must have all P6 names and the last 20 sessions')
    a = np.asarray(data['amount'])
    if a.shape!=(20,10) or a.dtype.kind not in 'fiu' or np.isinf(a).any() or (a<0.).any():
        raise ValueError('need 20 by 10 nonnegative daily turnover values or NaN')
    amounts = np.median(np.where(np.isnan(a),0.,a.astype(float)),axis=0)
    if not np.isfinite(amounts).all():
        raise ValueError('nonfinite median')
    med = dict(zip(data['symbols'],amounts.tolist(),strict=True))
    ranks = sorted(p6,key=lambda s:(-med[s],s))
    weights = {s:(.12 if s in ranks[:5] else .08) for s in p6}
    return weights,[dict(symbol=s,median=med[s],weight=weights[s]) for s in ranks]


def explain(case,prices,data,models):
    core.keys(case,('version','market','features','through'))
    if case['version']!='flow/1':
        raise ValueError('a flow/1 observation is required')
    m = case['market']
    d = core.as_day(m['date'])
    if date.fromisoformat(d).weekday()!=4:
        raise ValueError('expected Friday')
    if m['active'] is False:
        if data is not None:
            raise ValueError('unexpected cash-week turnover')
        item,_ = pair.prepare(dict(case,version='pair/1'),prices,True)
        pair.root_six.step(item,models)
        return dict(date=d,arm=ARM,active=False,decision=None,facts=None,ranking=[],targets=[]),{}
    core.keys(m,('date','active','b0','p6','trend'))
    if m['active'] is not True or not isinstance(m['b0'],dict):
        raise ValueError('invalid market data')
    core.identifiers(list(m['b0']),20)
    core.identifiers(m['p6'],10)
    sessions,moves = pair.returns(prices,d,case['through'])
    sell,order = turnover(data,m['p6'],sessions)
    buy = m['b0']
    if not set(buy).union(sell).union(case['features']['symbols'])<=moves.keys():
        raise ValueError('unknown stock')
    def shock(w,side):
        a = np.column_stack([moves[s] for s in w])
        return (a@np.array([-side*core.number(u) for u in w.values()])).tolist()
    losses = dict(date=d,sessions=sessions,through=sessions[-1],long=shock(buy,1),short=shock(sell,-1))
    # For validation of the 50 symbols, B0, and ROOT features, use one P6 list for both schema slots.
    _,values = core.inspect(dict(version='plain/1',market=dict(m,t2=m['p6']),
                                 features=case['features'],shock=losses))
    decision = core.direction(values,case['features']['symbols'],models)
    main = 1 if decision['main_long'] else -1
    a,b = (losses[k] for k in ('long','short'))
    slow = main*(m['trend']+.12*7/365)
    risks = core.guards(a,b,slow) if main==1 else core.guards(b,a,slow)
    h = risks['protect']['SPLIT']
    risks.update(through=sessions[-1],protection_before_supply=h,pulse=risks['protect']['PULSE'],
                 depth=risks['protect']['DEPTH'],protect={ARM:h})
    positions = []
    for side,unit in [(1,buy),(-1,sell)]:
        target = 1.-h if side==main else h
        if target>0.:
            positions.extend(dict(side=side,symbol=k,weight=v*target) for k,v in sorted(unit.items()))
    if not 0.<=h<=.25 or abs(math.fsum(r['weight'] for r in positions)-1.)>1.e-12:
        raise ArithmeticError('invalid combined exposure')
    return dict(date=d,arm=ARM,active=True,decision=decision,facts=risks,ranking=order,targets=positions),sell


def run(case,prices,amounts,models,availability,top=5):
    if type(top) is not int or not 0<=top<=50:
        raise ValueError('expected 0 to 50 stock effects')
    q,sell = explain(case,prices,amounts,models)
    if not isinstance(availability,dict):
        if not 0.<=core.number(availability)<=1.:
            raise ValueError('supply is a fraction between zero and one')
        availability = dict.fromkeys(sell,availability)
    after = pair.limit(q.pop('targets'),sell,availability)
    if q['active']:
        q['decision']['omit'] = q['decision']['omit'][:top]
    return dict(**q,capacity=availability,**after)


def amounts(path):
    with np.load(path,allow_pickle=False) as raw:
        if sorted(raw.files)!=['amount','sessions','symbols'] or any(
                raw[k].dtype.kind!='U' for k in ('sessions','symbols')):
            raise ValueError('expected Unicode sessions and symbols, and an amount matrix')
        return dict(amount=raw['amount'],sessions=raw['sessions'].tolist(),symbols=raw['symbols'].tolist())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case',type=Path,required=True)
    cli.add_argument('--closes',type=Path)
    cli.add_argument('--amounts',type=Path)
    cli.add_argument('--weights',type=Path)
    cli.add_argument('--top',type=int,default=5)
    how = cli.add_mutually_exclusive_group(required=True)
    how.add_argument('--uniform',type=float)
    how.add_argument('--fractions',type=Path)
    opt = cli.parse_args()
    try:
        read = lambda path:core.parse(path.read_text(encoding='utf-8-sig'))
        data = amounts(opt.amounts) if opt.amounts else None
        closes = pair.panel(opt.closes) if opt.closes else None
        limits = read(opt.fractions) if opt.fractions else opt.uniform
        if opt.fractions and not isinstance(limits,dict):
            raise ValueError('expected a complete map of fractions')
        result = run(read(opt.case),closes,data,core.weights(opt.weights),limits,opt.top)
        print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    except (OSError,TypeError,ArithmeticError,IndexError,KeyError,ValueError) as e:
        cli.error(str(e))


if __name__=='__main__':
    main()
