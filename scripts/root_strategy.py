"""Offline ROOT research decisions from an explicit, pre-trade case. No market or broker access."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from math import fsum,isfinite
from pathlib import Path

import brier_decision as head
import independent_portfolio as policy

ARMS = ('ROOT',*policy.LAYERS,*policy.RULES)
MEMBERS = (42,43,44)
VERSION = 'root/1'


def parse(text):
    def distinct(pairs):
        d = dict(pairs)
        if len(d)!=len(pairs):
            raise ValueError('duplicate key in input')
        return d
    return json.loads(text,object_pairs_hook=distinct)


def check_day(day):
    if not isinstance(day,str) or date.fromisoformat(day).isoformat()!=day:
        raise ValueError('use YYYY-MM-DD')
    return day


def load_models(folder=None):
    if not folder:
        local = Path(__file__).resolve().parent/'weights'
        if not local.is_dir():
            return head.read_models('ROOT')
        folder = local
    folder = Path(folder)
    index = parse((folder/'index.json').read_text('utf8'))
    if set(index)!={f's{s}.json' for s in MEMBERS}:
        raise ValueError('model index does not contain the three expected seeds')
    models = {}
    for s,step in zip(MEMBERS,(100,14,81),strict=True):
        name = f's{s}.json'
        raw = (folder/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=index[name]:
            raise ValueError('weight hash mismatch')
        rec = parse(raw)
        if (rec['seed'],rec['objective'],rec['arm'],rec['chosen'])!=(s,'ROOT','RESID',step):
            raise ValueError('wrong model identity')
        models[s] = rec
    return models


def positions(rows):
    p = {}
    for row in rows:
        s,k,w = row['side'],row['symbol'],row['weight']
        if set(row)!={'side','symbol','weight'} or type(s) is not int or s not in (1,-1):
            raise ValueError('invalid holding')
        if not isinstance(k,str) or not k.strip() or (s,k) in p or not isfinite(w) or not 0.<w<=1.:
            raise ValueError('invalid or duplicate signed position')
        p[s,k] = w
    if p and abs(fsum(p.values())-1.)>1.e-10:
        raise ValueError('weights must sum to one')
    return p


def holdings(p):
    a = [dict(symbol=str(k),side=int(s),weight=float(w)) for (s,k),w in sorted(p.items())]
    positions(a)
    return a


def state(day,weights):
    return dict(version=VERSION,policy='XJOINT',date=day,positions=holdings(weights))


def previous(obj,day):
    if obj is None:
        return {}
    if (set(obj)!={'version','policy','date','positions'} or obj['version']!=VERSION or
            obj['policy']!='XJOINT' or check_day(obj['date'])>=day):
        raise ValueError('expected an earlier XJOINT state')
    return positions(obj['positions'])


def validate(item):
    if set(item)!={'version','market','shock','features','previous'} or item['version']!=VERSION:
        raise ValueError('unexpected keys or input version')
    obs = item['market']
    day = check_day(obs['date'])
    prior = previous(item['previous'],day)
    if obs['active'] is False:
        if set(obs)!={'date','active'} or item['features'] is not None or item['shock'] is not None:
            raise ValueError('cash week must not supply an active schedule')
        return day,None,prior
    if obs['active'] is not True or set(obs)!=set(policy.Market.__annotations__):
        raise ValueError('expect only pre-trade market fields')
    market = policy.Market.pretrade(obs)
    for ids in (list(market.b0),market.p6,market.t2):
        if not all(isinstance(x,str) and x.strip() for x in ids) or len(ids)!=len(set(ids)):
            raise ValueError('invalid list or duplicate names')
    if any(len(v)!=2 or not all(isfinite(x) for x in v) for v in market.forecasts.values()):
        raise ValueError('require finite down/up scenarios')
    if not (set(market.b0)|set(market.p6)|set(market.t2))<=set(market.forecasts):
        raise ValueError('a traded symbol has no forecast')
    if set(item['features'])!={'symbols','x42','x43','x44'} or item['features']['symbols'] is None:
        raise ValueError('expect the input roster and three embeddings')
    q = item['shock']
    if set(q)!={'date','through','long','short','sessions'} or q['date']!=day or check_day(q['through'])>day:
        raise ValueError('shock is from another or future date')
    dates = [check_day(x) for x in q['sessions']]
    if len(dates)!=272 or sorted(set(dates))!=dates or dates[-1]!=q['through']:
        raise ValueError('expected 272 ordered price sessions through the cutoff')
    for leg in ('long','short'):
        if len(q[leg])!=len(dates) or not all(isfinite(x) for x in q[leg]):
            raise ValueError('missing daily losses')
    return day,market,prior


def step(item,models):
    """Pure single-week computation. Carry only returned next_state to the next week."""
    day,market,prior = validate(item)
    if not market:
        return dict(date=day,active=False,decision=None,facts=None,targets={k:[] for k in ARMS},
                    next_state=state(day,{}))
    z = head.explain(models,dict(**item['features'],b0=list(market.b0),p6=market.p6))
    scores = [r['score'] for r in z['heads']]
    plans,shadow = policy.targets(market,scores,item['shock'],prior)
    orders = {'ROOT':holdings(positions(z.pop('orders')))}
    facts = dict(plans['XJOINT'][1])
    if facts['choose_long']!=z['choose_long'] or abs(facts['score']-z['score'])>1.e-12:
        raise ValueError('inconsistent direction')
    for k,(weights,record) in plans.items():
        orders[k] = holdings(weights)
        adj = fsum(w for (side,_),w in weights.items() if (side==1)!=z['choose_long'])
        if abs(adj-record['hedge'])>1.e-12:
            raise ValueError('hedge did not reconcile')
    facts['protect'] = {k:q['hedge'] for k,(_,q) in plans.items()}
    facts.pop('hedge')
    return dict(date=day,active=True,decision=z,facts=facts,targets=orders,next_state=state(day,shadow))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True,help='JSON with market, three embeddings, shock and previous state')
    parser.add_argument('--weights',type=Path,help='exported ROOT weight folder')
    parser.add_argument('--arm',choices=ARMS,help='only print holdings for this policy')
    parser.add_argument('--top',default=5,type=int,help='number of input contributions, 0 to 50')
    args = parser.parse_args()
    if not 0<=args.top<=50:
        parser.error('top must be in 0..50')
    try:
        result = step(parse(args.case.read_text('utf-8-sig')),load_models(args.weights))
        if result['active']:
            result['decision']['tokens'] = result['decision']['tokens'][:args.top]
        if args.arm:
            result['targets'] = {args.arm:result['targets'][args.arm]}
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    except (OSError,ValueError,KeyError,TypeError,IndexError,ArithmeticError) as e:
        parser.error(str(e))


if __name__=='__main__':
    main()
