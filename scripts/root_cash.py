"""Same signed exposure as SPLIT, with an optional short / long pair and explicit cash."""
import math

import numpy as np
import root_slim as root

RULES = ('SINGLE','PAIRSAFE')
EPS = 1.e-12


def measure(loss):
    x = root.vector(loss,(20,))
    return np.array([*(np.sqrt(np.mean(np.maximum(x[-n:],0.)**2)) for n in (5,20)),float(root.paths(x))])


def guard(main,other,h):
    if not 0.<=root.number(h)<=.25:
        raise ValueError('invalid size')
    a,b = root.vector(main,(20,)),root.vector(other,(20,))
    extra = h*(4*.003+.12*7/365.)/5.
    single = measure((1.-2*h)*a)
    hedge = measure((1.-h)*a+h*b+extra)
    use = h>0. and all(hedge<=single+EPS) and any(hedge<single-EPS)
    return dict(keep=bool(use),single=single.tolist(),hedge=hedge.tolist(),premium=extra)


def exposure(up,h,keep):
    if not 0.<=root.number(h)<=.25:
        raise ValueError('invalid hedge')
    c = h if keep else 0.
    p = 1.-2.*h+c
    return (p,c) if up else (c,p)


def step(item,models):
    full = root.step(item,models)
    if not full['active']:
        return dict(date=full['date'],active=False,targets={k:[] for k in RULES})
    long,short,_,_ = root.baskets(item['market'])
    x = item['shock']
    up = full['decision']['main_long']
    h = full['facts']['protect']['SPLIT']
    a,b = (x['long'],x['short']) if up else (x['short'],x['long'])
    evidence = guard(a[-20:],b[-20:],h)
    targets = {}
    for rule in RULES:
        buy,sell = exposure(up,h,rule=='PAIRSAFE' and evidence['keep'])
        targets[rule] = [dict(symbol=ticker,side=s,weight=w*amount)
            for s,amount,leg in ((1,buy,long),(-1,sell,short)) if amount
            for ticker,w in sorted(leg.items())]
        if abs(math.fsum(r['side']*r['weight'] for r in targets[rule])-(1 if up else -1)*(1.-2*h))>EPS:
            raise ValueError('exposure mismatch')
    return dict(date=full['date'],active=True,main_long=up,protect=h,guard=evidence,targets=targets,
                score=full['decision']['score'],split=full['targets']['SPLIT'])
