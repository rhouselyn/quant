"""Replay a historical ROOT portfolio from raw model observations. No access to a broker."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import market_models as engine
import root_flow as flow

pair = flow.pair
week, policy, tail = engine.week,engine.policy,engine.tail
read, checked = engine.read,engine.checked
RULES = (*pair.RULES,flow.ARM)
LITE = (pair.LITE,flow.ARM)
START,RESET,STOP = '2018-01-05','2021-01-08','2026-11-27'
FIRST = '2018-04-06'
PROXY = ('stock','market','mask','proxy_mask','index_dates','index_price','sessions','close','meta')
ACTIVE = ('eligible','amount','features','turnover')


def label(day):
    if not isinstance(day,str) or len(day)!=10 or not START<=day<=STOP or pd.Timestamp(day).weekday()!=4:
        raise ValueError('unsupported historical decision date')
    if str(pd.Timestamp(day).date())!=day:
        raise ValueError('use a frozen Friday label YYYY-MM-DD')
    return day


def fields(path,expected):
    with np.load(path,allow_pickle=False) as src:
        if set(src.files)!=set(expected):
            raise ValueError('missing or unexpected observation fields')
        return {k:src[k] for k in expected}


def decode(item,day):
    active = label(day)>=FIRST
    if set(item)!=set(PROXY+(ACTIVE if active else ())):
        raise ValueError('incorrect input schema')
    row = week.slim.parse(item['meta'].tobytes())
    week.slim.keys(row,('date','through','start','session','quarter','rz','latest'))
    d = pd.Timestamp(day)
    if row['date']!=day or row['through']!=day or row['start']!=str((d-pd.Timedelta(weeks=39)).date()):
        raise ValueError('invalid feature clock')
    if row['quarter']!=str((d-pd.offsets.QuarterEnd(1)).to_period('Q')):
        raise ValueError('invalid short eligibility clock')
    if (row['latest'] is not None and pd.Timestamp(row['latest'])>=d) or bool(row['rz'])!=active:
        raise ValueError('proxy eligibility problem')
    if (item['stock'].shape!=(40,580,30) or item['market'].shape!=(6,)
            or not np.isfinite(item['stock']).all() or not np.isfinite(item['market']).all()):
        raise ValueError('invalid weekly input')
    for k in ('mask','proxy_mask'):
        if item[k].shape!=(580,) or item[k].dtype!=bool or not item[k].any():
            raise ValueError('invalid eligibility mask')
    if np.any(item['mask']&~item['proxy_mask']):
        raise ValueError('wrong eligibility masks')
    if active and (item['features'].shape!=(580,30) or item['amount'].shape!=(580,) or
                   item['eligible'].shape!=(580,) or item['eligible'].dtype!=bool or item['turnover'].shape!=(20,580)):
        raise ValueError('invalid trading observations')
    calendar = pd.DatetimeIndex(item['sessions'])
    if (len(calendar)!=282 or not calendar.is_unique or not calendar.is_monotonic_increasing
            or calendar[-1]>d or str(calendar[-1].date())!=row['session']):
        raise ValueError('end of close panel must be known')
    return row


def selected(key,score,names,item,heads):
    side = 'B0' if key=='B0' else 'P6'
    if score.shape!=(5,3,len(names)) or not np.all(np.isfinite(score)==item['mask']):
        raise ValueError('stock scores and coverage do not match')
    indices,ranks,chosen = policy.rank(score,side,names,item.get('amount'),item.get('eligible'),
                                       item.get('features'),heads.get(key))
    rows = []
    for i in chosen:
        k = np.searchsorted(indices,i)
        if indices[k]!=i:
            raise ValueError('selected a name outside the ranked pool')
        rows.append(dict(symbol=str(names[i]),rank_sum=int((ranks[:,k]+1).sum()),
                         seed_ranks=(ranks[:,k]+1).tolist()))
    return names[chosen].tolist(),rows


def proxy(item,row,scores,names):
    mask = item['proxy_mask']
    if scores['z'].shape!=(3,580,128) or scores['score'].shape!=(3,580):
        raise ValueError('unexpected stock encodings')
    z = [week.h.ranks(a[None,:],mask[None,:]) for a in scores['score']]
    ids = week.h.choose(np.mean(z,axis=0)[0],mask,names,set(row['rz']))
    if not ids:
        if row['rz']:
            raise ValueError('could not assemble proxy group')
        return None
    result = dict(symbols=names[ids].tolist())
    for i,seed in enumerate(week.S):
        result[f'x{seed}'] = np.column_stack([scores['z'][i][ids],np.r_[np.ones(40),-np.ones(10)]]).tolist()
    return result


def advance(day,names,raw,history,prev,nets):
    chosen,ranks = selected('B0',raw,names,{'mask':np.isfinite(raw[0,0])},{})
    weights,result = tail.at_date(history,pd.Timestamp(day),chosen,prev,nets)
    positions = {}
    for i,s in enumerate(result['symbol']):
        positions[s] = dict(proposal=float(result['proposal'][i]),previous=float(result['prior'][i]),
              score42=float(result['score42'][i]),score43=float(result['score43'][i]),
              usable=bool(result['usable'][i]),weight=float(result['weight'][i]))
    for r in ranks:
        r.update(positions[r['symbol']])
    return weights,ranks


def build(day,item,scores,history,previous,models):
    row = decode(item,day)
    names = np.asarray(models.info['names'])
    if not np.array_equal(names,history['names']) or not np.all(np.isfinite(scores['B0'])==item['mask']):
        raise ValueError('stock input misalignment')
    if day in (START,RESET) and previous:
        raise ValueError('must reset long memory between evaluation periods')
    weights,ranks = advance(day,names,scores['B0'],history,previous,models.nets)
    f = proxy(item,row,scores,names)
    data = dict(b0=ranks)
    market = dict(date=day,active=f is not None)
    amounts,prices,through = None,None,None
    if f is not None:
        for key in models.sides[1:]:
            code = key.lower()
            market[code],data[code] = selected(key,scores[key],names,item,models.heads)
        index = pd.Series(item['index_price'],index=pd.DatetimeIndex(item['index_dates']))
        market.update(b0=weights,trend=week.trend(index,pd.Timestamp(day)))
        sessions = pd.DatetimeIndex(item['sessions']).strftime('%Y-%m-%d').tolist()
        prices = dict(sessions=sessions,close=item['close'],symbols=names.tolist())
        through = sessions[-1]
        ix = pd.Index(names).get_indexer(market['p6'])
        if ix.min()<0:
            raise ValueError('unknown P6 constituent')
        amounts = dict(sessions=sessions[-20:],symbols=market['p6'],amount=item['turnover'][:,ix])
    case = dict(version='pair/1',market=market,features=f,through=through)
    return dict(case=case,prices=prices,amounts=amounts,ranks=data),weights


def observation(data,arm):
    if arm not in RULES:
        raise ValueError('unknown rule')
    case = data['case']
    if arm not in LITE:
        return case
    market = {k:v for k,v in case['market'].items() if k!='t2'}
    return dict(case,version='flow/1' if arm==flow.ARM else 'pair/1',market=market)


def decide(data,models,arm,available,top=5):
    case = observation(data,arm)
    if arm==flow.ARM:
        return flow.run(case,data['prices'],data['amounts'],models.weights,available,top)
    return pair.run(case,data['prices'],models.weights,arm,available,top)



def score_fields(active,sides):
    return tuple(k for k in sides if active or k=='B0')+('z','score')


def inputs(folder,info,day,models,rescore=False):
    s = info['weeks'][day]
    path = folder/'observations'/f'{day}.npz'
    item = fields(checked(path,s['raw']),PROXY+(ACTIVE if day>=FIRST else ()))
    decode(item,day)
    if rescore:
        return item,models.rescore(item,day>=FIRST)
    path = folder/'original'/f'{day}.npz'
    needed = score_fields(day>=FIRST,models.sides)
    with np.load(checked(path,s['score']),allow_pickle=False) as src:
        if set(src.files)!=set(score_fields(day>=FIRST,('B0','P6','T2'))):
            raise ValueError('unexpected cached fields')
        return item,{k:src[k] for k in needed}


def calendar(path,until):
    q = fields(path,('dates','names','x','center','scale'))
    end = pd.DatetimeIndex(q['dates']).searchsorted(pd.Timestamp(until),side='right')
    return dict(names=q['names'],dates=q['dates'][:end],x=q['x'][:end])


def past(folder,info,day,history,models):
    begin = RESET if day>=RESET else START
    state = {}
    for date in info['weeks']:
        if begin<=date<day:
            path = folder/'original'/f'{date}.npz'
            with np.load(checked(path,info['weeks'][date]['score']),allow_pickle=False) as src:
                raw = src['B0']
            state,_ = advance(date,history['names'],raw,history,state,models.nets)
    return state


def locate(root,day):
    label(day)
    a = root/'docs/evidence/20261214_market_origin'
    ids = read(a/'archive.json')
    manifest = read(checked(a/'manifest.json',ids['manifest.json']))
    summary = read(checked(a/'summary.json',ids['summary.json']))
    folder = root/'outputs/market_origin_v1'/manifest['attempt']
    info = read(checked(folder/'observations.json',summary['files']['observations.json']))
    if day not in info['weeks'] or sorted(info['weeks'])!=list(info['weeks']):
        raise ValueError('not in the frozen evaluation calendar')
    for name in info['modules']:
        checked(Path(__file__).resolve().with_name(name),manifest['files'][str(folder/'source'/name)])
    return folder,info,summary


def run(root,day,arm,available=1.,rescore=False,positions=False,explain=False,top=5):
    if arm not in RULES:
        raise ValueError('unsupported strategy')
    folder,info,summary = locate(root,day)
    lite = arm in LITE
    for family,hashes in info['assets'].items():
        if (lite and family in ('T2','other')) or (not rescore and family in ('rank','other','proxy','B0')):
            continue
        for name,h in hashes.items():
            if not rescore and family in ('P6','T2') and name not in (r['head'] for r in info[family].values()):
                continue
            checked(root/name,h)
    models = engine.Banks(root,info,second=not lite,strict=rescore)
    series = calendar(root/info['calendar'],day)
    previous = past(folder,info,day,series,models)
    item,scores = inputs(folder,info,day,models,rescore)
    data,_ = build(day,item,scores,series,previous,models)
    q = decide(data,models,arm,available,top)
    response = {k:q[k] for k in ('date','arm','active','full_long','full_short','long','short','net','cash','gross')}
    response.update(mode='single-week-forward' if rescore else 'stock-forward-cache',positions=len(q['targets']),
                    acceptance=summary['accepted'])
    if q['active']:
        d,f = q['decision'],q['facts']
        response.update(score=d['score'],main_long=d['main_long'],flips=d['flips'],
                        protection=f['protection_before_supply'])
    if positions:
        response['targets'] = q['targets']
    if explain:
        response.update(rankings=data['ranks'],direction=q['decision'],risk=q['facts'],available=q['capacity'],
                        proxy=None if not q['active'] else data['case']['features']['symbols'])
        if arm==flow.ARM:
            response['turnover_order'] = q['ranking']
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date',required=True)
    parser.add_argument('--arm',choices=RULES,default='SPLIT')
    parser.add_argument('--rescore',action='store_true',help='compute current stock outputs from frozen networks')
    parser.add_argument('--positions',action='store_true')
    parser.add_argument('--explain',action='store_true',help='include ranks, model margins, and protection tests')
    parser.add_argument('--top',type=int,default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--uniform',type=float,default=1.)
    group.add_argument('--fractions',type=Path,help='JSON fractions keyed by every current short candidate')
    opts = parser.parse_args()
    try:
        available = week.slim.parse(opts.fractions.read_text(encoding='utf-8-sig')) if opts.fractions else opts.uniform
        if opts.fractions and not isinstance(available,dict):
            raise ValueError('need a complete map of borrow fractions')
        root = Path(__file__).resolve().parents[1]
        result = run(root,opts.date,opts.arm,available,opts.rescore,opts.positions,opts.explain,opts.top)
        print(json.dumps(result,allow_nan=False,ensure_ascii=False,indent=2))
    except (OSError,ValueError,RuntimeError,KeyError,IndexError,TypeError,ArithmeticError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
