"""Offline, single-decision implementation of the frozen hybrid research rules.

Only standard Python is required. The caller supplies *pre-trade* forecasts and
rosters. Keys (side, symbol) are distinct across sides. Nothing here queries a
broker, prices future outcomes, or changes the project's production configuration.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import fsum, isclose, isfinite
from pathlib import Path

VALID = ('BASE','TAIL','TAIL_T2','BUDGET','HALVES','BOUND','JOINT','LINK')


@dataclass(frozen=True)
class Observation:
    date: str
    active: bool
    old_long: bool
    b0: dict[str,float]                       # TAIL weights before scaling
    p6: list[str]
    t2: list[str]
    probability_up: float
    trend: float
    forecasts: dict[str,tuple[float,float]]    # stock returns (down state, up state)


@dataclass(frozen=True)
class Decision:
    policy: str
    date: str
    orders: dict[tuple[int,str],float]
    facts: dict

    def record(self):
        return dict(date=self.date,policy=self.policy,**self.facts,orders=[
            dict(side=s,symbol=k,weight=v) for (s,k),v in sorted(self.orders.items())])


def _finite(weights):
    return all(isfinite(v) and v>=0. for v in weights.values())


def sleeves(obs,policy):
    """Return unit baskets. Overlapping short names retain a single combined weight."""
    if len(obs.b0)!=20 or not _finite(obs.b0) or min(obs.b0.values())<=0:
        raise ValueError('expected 20 positive B0 weights')
    if abs(fsum(obs.b0.values())-1.)>1.e-10:
        raise ValueError('B0 weights do not sum to one')
    a,b = set(obs.p6),set(obs.t2)
    if any(n!=10 for n in (len(obs.p6),len(obs.t2),len(a),len(b))):
        raise ValueError('expected two sets of 10 short names')
    k = len(b-a)
    fraction = min(.5,1./k) if k else 0.
    if policy not in ('BUDGET','JOINT','LINK'):
        fraction = {'TAIL_T2':1.,'HALVES':.5}.get(policy,0.)
    long = {s:.05 if policy=='BASE' else w for s,w in obs.b0.items()}
    short = {s:((1.-fraction)*int(s in a)+fraction*int(s in b))/10. for s in sorted(a|b)}
    short = {s:w for s,w in short.items() if w>0.}
    moved = fsum(short.get(s,0.) for s in b-a)
    if abs(fsum(short.values())-1.)>1.e-12 or abs(moved-k*fraction/10.)>1.e-12:
        raise ValueError('invalid short budget')
    return long,short,k,fraction,moved


def valuation(obs,long,short):
    """The long-minus-short edge adds the avoided borrowing cost exactly once."""
    p = obs.probability_up
    if not 0.<=p<=1. or not isfinite(obs.trend):
        raise ValueError('invalid macro forecast')
    gap = tuple(fsum(w*obs.forecasts[k][j] for side in (long,short) for k,w in side.items())
                for j in (0,1))
    if not all(isfinite(x) for x in gap):
        raise ValueError('nonfinite stock forecast')
    borrow = .12*7/365
    fast = (1.-p)*gap[0]+p*gap[1]+borrow
    slow = obs.trend+borrow
    opposite = -1. if obs.old_long else 1.
    return dict(gap_down=gap[0],gap_up=gap[1],borrow=borrow,fast=fast,slow=slow,
                variance=p*(1.-p)*(gap[1]-gap[0])**2,
                worst=min(opposite*fast,opposite*slow))


def turnover(a,b):
    return fsum(abs(a.get(k,0.)-b.get(k,0.)) for k in set(a)|set(b))


def decide(obs,policy,prior=None,inherited=None):
    if policy not in VALID:
        raise ValueError('unknown research policy')
    prior = {} if prior is None else prior
    if not _finite(prior) or fsum(prior.values())>1.+1.e-10 or any(s not in (-1,1) for s,k in prior):
        raise ValueError('invalid previous target')
    if not obs.active:
        return Decision(policy,obs.date,{},dict(reason='flat',turn=turnover({},prior),
                        active=False,long=0.,short=0.,hedge=0.))
    l,s,k,ratio,moved = sleeves(obs,policy)
    estimate = valuation(obs,l,s)

    def plan(h):
        buy = 1.-h if obs.old_long else h
        return {(side,name):weight*share for side,leg,share in [(1,l,buy),(-1,s,1.-buy)]
                if share>0. for name,weight in leg.items()}

    full = turnover(plan(0.),prior)

    def price(h):
        positions = plan(h)
        turn = turnover(positions,prior)
        gain = h*estimate['worst']
        fee = .003*(turn-full)
        risk = 2.*estimate['variance']*h*h
        return positions,dict(hedge=h,turn=turn,adverse_gain=gain,fee=fee,risk=risk,benefit=gain-fee-risk)

    reason,choice = 'old',price(0.)
    if policy=='LINK':
        if inherited is None or not 0.<=inherited<=.25:
            raise ValueError('LINK needs the same-date BOUND protection')
        reason,choice = 'inherited',price(inherited)
    elif policy in ('BOUND','JOINT'):
        if estimate['worst']<=0.:
            reason = 'no_consensus'
        else:
            choice = max((price(j/100.) for j in range(26)),key=lambda item:item[1]['benefit'])
            reason = 'covered' if choice[1]['hedge'] else 'cost'
    holdings,details = choice
    buy = fsum(v for (side,_),v in holdings.items() if side==1)
    sell = fsum(v for (side,_),v in holdings.items() if side==-1)
    if not _finite(holdings) or not isclose(buy+sell,1.,abs_tol=1.e-10):
        raise ValueError('invalid target allocation')
    return Decision(policy,obs.date,holdings,dict(reason=reason,active=True,old_long=bool(obs.old_long),
        probability_up=obs.probability_up,long=buy,short=sell,k=k,ratio=ratio,
        moved=moved,short_replaced=moved*sell,full_turn=full,**estimate,**details))


def replay(observations,policies):
    """Return consecutive decisions. A cash week clears every prior target."""
    requested = tuple(policies)
    if not requested or len(set(requested))!=len(requested):
        raise ValueError('policies must be nonempty and unique')
    order = list(requested)
    if 'LINK' in order:
        order = ['BOUND',*[x for x in order if x!='BOUND']]
    prev = {}
    last = ''
    for obs in observations:
        if obs.date<=last:
            raise ValueError('dates must be strictly increasing')
        last = obs.date
        hedge = None
        for policy in order:
            d = decide(obs,policy,prev.get(policy),hedge)
            prev[policy] = d.orders
            if policy=='BOUND':
                hedge = d.facts['hedge']
            if policy in requested:
                yield d


def main():
    import argparse
    cli = argparse.ArgumentParser(description='Replay archived decisions. Accepts one observation per JSON line.')
    cli.add_argument('observations',type=Path)
    cli.add_argument('--policy',choices=VALID,default='BOUND')
    cli.add_argument('--date',help='Only print a particular decision. Earlier rows supply its prior target.')
    args = cli.parse_args()
    found = False
    with args.observations.open(encoding='utf-8-sig') as f:
        rows = (Observation(**json.loads(line)) for line in f if line.strip())
        for d in replay(rows,[args.policy]):
            if args.date is None or d.date==args.date:
                print(json.dumps(d.record(),ensure_ascii=False,allow_nan=False))
                found = True
            if args.date and d.date>=args.date:
                break
    if not found:
        cli.error('no decision on that date')


if __name__=='__main__':
    main()
