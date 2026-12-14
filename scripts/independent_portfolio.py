"""Decision engine using only fresh direction scores, market forecasts, rosters and past shocks."""
from dataclasses import dataclass
from math import fsum,isfinite

from hybrid_decision import sleeves,turnover
from risk_decision import compute

LAYERS = ('XTAIL','XBUDGET')
RULES = ('XJOINT','XTREND','XVOTE')


@dataclass(frozen=True)
class Market:
    date: str
    active: bool
    b0: dict
    p6: list
    t2: list
    probability_up: float
    trend: float
    forecasts: dict

    @classmethod
    def pretrade(cls,record):
        # Allowlist stops any legacy score, prior position or realized return entering the policy.
        return cls(**{k:record[k] for k in cls.__annotations__})


def consensus(values):
    if len(values)!=3 or not all(isfinite(v) for v in values):
        raise ValueError('three finite independent direction scores required')
    norm = fsum(map(abs,values))
    z = fsum(values)
    return z/3.,max(0.,1.-abs(z)/norm) if norm else 1.


def positions(baskets,long_main,h):
    if not 0.<=h<=.25:
        raise ValueError('invalid protection')
    buy = 1.-h if long_main else h
    target = {(side,k):v*f for side,leg,f in [(1,baskets[0],buy),(-1,baskets[1],1.-buy)]
              if f>0. for k,v in leg.items()}
    if abs(fsum(target.values())-1.)>1.e-10 or not all(isfinite(v) and v>0. for v in target.values()):
        raise ValueError('invalid holding weights')
    return target


def ordinary(market,legs,long_main,prior):
    p = market.probability_up
    if not 0<=p<=1 or not isfinite(market.trend):
        raise ValueError('invalid macro data')
    down,up = [fsum(market.forecasts[k][j]*v for leg in legs for k,v in leg.items()) for j in (0,1)]
    if not all(map(isfinite,[down,up])):
        raise ValueError('invalid stock forecast')
    short_fee = .12*7./365.
    fast = (1.-p)*down+p*up+short_fee
    slow = market.trend+short_fee
    variance = p*(1.-p)*(up-down)**2
    opposite = -1. if long_main else 1.
    edge = min(opposite*fast,opposite*slow)
    full = positions(legs,long_main,0.)
    standard = turnover(full,prior)

    def value(h):
        difference = turnover(positions(legs,long_main,h),prior)-standard
        return edge*h-.003*difference-2.*variance*h*h

    h = max((i/100. for i in range(26)),key=value) if edge>0. else 0.
    return dict(fast=fast,slow=slow,conservative_edge=edge,uncertainty=variance,
                estimated_gain=value(h),floor=h)


def targets(market,logits,losses,prior):
    """One week. prior contains only this system's previous XJOINT target."""
    if not market.active:
        if logits is not None or losses is not None:
            raise ValueError('no inputs for inactive weeks')
        return {},{}
    if losses['through']>market.date or not losses['through'] or losses['date']!=market.date:
        raise ValueError('unexpected price clock')
    score,v = consensus(logits)
    long_main = score>0.
    benchmark = sleeves(market,'TAIL')[:2]
    long,short,k,rho,moved = sleeves(market,'BUDGET')
    legs = (long,short)
    info = ordinary(market,legs,long_main,prior)
    h0 = info['floor']
    a,b = losses['long'],losses['short']
    if not long_main:
        a,b = b,a
    shock = compute(a,b,h0,info['slow']*(1. if long_main else -1.),'TREND')
    h = shock['hedge']
    vote = h0+v*(h-h0)
    sizing = dict(XTAIL=0.,XBUDGET=0.,XJOINT=h0,XTREND=h,XVOTE=vote)
    common = dict(choose_long=long_main,score=score,disagreement=v,only_t2=k,t2_blend=rho,
                  short_shift=moved,alert=shock['reason'],through=losses['through'],
                  rms=shock['observed'],limit=shock['ceiling'],full_guard=h,**info)
    result = {}
    for key,amount in sizing.items():
        baskets = benchmark if key=='XTAIL' else legs
        result[key] = (positions(baskets,long_main,amount),dict(**common,hedge=amount))
    return result,result['XJOINT'][0]


def replay(markets,signals,shocks):
    previous = {}
    last = ''
    for row in markets:
        if row.date<=last:
            raise ValueError('nonmonotone decisions')
        last = row.date
        plans,previous = targets(row,signals.get(row.date),shocks.get(row.date),previous)
        yield row,plans
