"""Reproduce historical TREND and SCALED orders using only the Python standard library."""
import csv
import hashlib
import json
from math import fsum,isfinite,sqrt
from pathlib import Path

import hybrid_decision as core

VALID = ('TREND','SCALED')


def fingerprint(obs):
    basket = [obs.date,obs.active,obs.old_long,sorted(obs.b0.items()),sorted(obs.p6),sorted(obs.t2)]
    return hashlib.sha256(json.dumps(basket,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def risk(values):
    return sqrt(fsum(max(0.,x)**2 for x in values)/len(values))


def compute(a,b,h0,slow,mode):
    if mode not in VALID or len(a)!=272 or len(b)!=272 or not all(isfinite(x) for v in (a,b) for x in v):
        raise ValueError('invalid strategy or losses')
    if not 0.<=h0<=.25 or abs(h0*100-round(h0*100))>1.e-10 or not isfinite(slow):
        raise ValueError('invalid floor or slow forecast')
    series = [(1-h0)*x+h0*y for x,y in zip(a,b)]
    history = sorted(risk(series[j:j+20]) for j in range(233))
    # Linear interpolation at the 90th percentile of 233 observations.
    limit = .2*history[208]+.8*history[209]
    observed = risk(series[-20:])
    h = h0
    def evaluate(u):
        return risk([(1.-u)*x+u*y for x,y in zip(a[-20:],b[-20:])])
    if observed<=limit+1.e-14:
        reason = 'normal'
    elif slow>=0.:
        reason = 'trend_agrees'
    elif h0>=.25:
        reason = 'already_full'
    elif mode=='SCALED':
        reason = 'scale_net'
        h = max(h0,min(.25,(1.-(1.-2.*h0)*limit/observed)/2.))
    else:
        options = [(i/100.,evaluate(i/100.)) for i in range(round(h0*100),26)]
        best = min(v for _,v in options)
        h = next(u for u,v in options if v<=max(limit,best)+1.e-14)
        reason = 'first_feasible' if best<=limit+1.e-14 else 'least_bad'
    after = evaluate(h)
    return dict(floor=h0,hedge=h,reason=reason,observed=observed,ceiling=limit,after=after,
                enough=after<=limit+1.e-14,extra=h-h0,signed_slow=slow)


def decide(obs,shock,mode,prior,shadow):
    if mode not in VALID or shock['date']!=obs.date or fingerprint(obs)!=shock['fingerprint']:
        raise ValueError('wrong observation, basket or strategy')
    if shadow.date!=obs.date or shadow.policy!='JOINT':
        raise ValueError('missing concurrent shadow decision')
    if not obs.active:
        if shock['main'] or shock['other']:
            raise ValueError('no market shocks expected on a cash week')
        return core.Decision(mode,obs.date,{},dict(active=False,reason='flat',long=0.,short=0.,hedge=0.,
                                                   turn=core.turnover({},prior)))
    if not shock['through'] or shock['through']>obs.date:
        raise ValueError('future shocks')
    f = shadow.facts
    q = compute(shock['main'],shock['other'],f['hedge'],f['slow']*(1 if obs.old_long else -1),mode)
    l,s,k,ratio,moved = core.sleeves(obs,'JOINT')
    buy = 1.-q['hedge'] if obs.old_long else q['hedge']
    sell = 1.-buy
    target = {(side,name):share*w for side,leg,share in [(1,l,buy),(-1,s,sell)]
              for name,w in leg.items() if share>0.}
    if abs(fsum(target.values())-1.)>1.e-10:
        raise ValueError('unexpected exposure')
    facts = dict(active=True,old_long=obs.old_long,long=buy,short=sell,k=k,ratio=ratio,
                 short_replaced=sell*moved,fast=f['fast'],slow=f['slow'],net=buy-sell,
                 floor_reason=f['reason'],through=shock['through'],turn=core.turnover(target,prior),**q)
    return core.Decision(mode,obs.date,target,facts)


def replay(observations,shocks,policies=VALID):
    previous = {}
    last = ''
    for obs,shock in zip(observations,shocks,strict=True):
        if obs.date<=last:
            raise ValueError('dates must be strictly increasing')
        last = obs.date
        shadow = core.decide(obs,'JOINT',previous.get('JOINT'))
        previous['JOINT'] = shadow.orders
        for name in policies:
            result = decide(obs,shock,name,previous.get(name,{}),shadow)
            previous[name] = result.orders
            yield result


def inputs(rows):
    for r in rows:
        yield {k:json.loads(v) if k in ('main','other') else v for k,v in r.items()}


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Read sealed observations and current-basket one-day losses')
    parser.add_argument('--phase',choices=['validation','continuous'],default='continuous')
    parser.add_argument('--policy',choices=VALID,default='TREND')
    parser.add_argument('--date',help='YYYY-MM-DD. Earlier observations are replayed first.')
    parser.add_argument('--archive',type=Path,default=Path(__file__).resolve().parents[1]/'docs/evidence')
    args = parser.parse_args()
    def checked(folder,name):
        root = args.archive/folder
        hashes = json.loads((root/'archive.json').read_text(encoding='utf8'))
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=hashes[name]:
            raise ValueError('archive hash mismatch')
        return path.open('r',encoding='utf-8-sig',newline='')
    with checked('20261213_policy_rebuild',args.phase+'_observations.jsonl') as f, \
         checked('20261214_risk_rebuild',args.phase+'_shocks.csv') as g:
        observations = (core.Observation(**json.loads(line)) for line in f)
        found = False
        for result in replay(observations,inputs(csv.DictReader(g)),[args.policy]):
            if args.date is None or result.date==args.date:
                print(json.dumps(result.record(),separators=(',',':'),allow_nan=False))
                found = True
            if args.date and result.date>=args.date:
                break
        if not found:
            parser.error('no sealed decision on the given date')


if __name__=='__main__':
    main()
