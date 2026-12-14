"""Single-week research weights with an explicit locate assumption. No trading or broker access."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import root_slim as slim
import root_jack as jack

RULES = slim.RULES+('JACK',)
LEVELS = (100,75,50,25,0)
MODES = ('basic','reserve')


def adjust(rows,percent,mode):
    if mode not in MODES or type(percent) is not int or percent not in LEVELS:
        raise ValueError('invalid execution mode or locate percentage')
    seen = set()
    for row in rows:
        slim.keys(row,('side','symbol','weight'))
        if type(row['side']) is not int or row['side'] not in (1,-1) or slim.number(row['weight'])<=0.:
            raise ValueError('invalid position')
        slim.identifiers([row['symbol']],1)
        key = row['side'],row['symbol']
        if key in seen:
            raise ValueError('duplicate position on one side')
        seen.add(key)
    def gross(orders,side):
        return math.fsum(r['weight'] for r in orders if r['side']==side)
    long,short = gross(rows,1),gross(rows,-1)
    if rows and abs(long+short-1.)>1.e-10:
        raise ValueError('expected full allocation before applying supply')
    p = percent/100.
    factor = 1.
    if mode=='reserve' and percent<100:
        if long>short:
            factor = max(0.,1.-(1.-p)*(short/long))
        else:
            factor = p
    orders = []
    for r in rows:
        amount = r['weight']*(factor if r['side']==1 else p)
        if amount>0.:
            orders.append(dict(r,weight=amount))
    buy,sell = gross(orders,1),gross(orders,-1)
    net = buy-sell
    flipped = bool((long-short)*net < -1.e-12)
    if (mode=='reserve' and flipped) or buy>long+1.e-12 or sell>short+1.e-12:
        raise ValueError('allocation violates exposure limits')
    return dict(targets=orders,full_long=long,full_short=short,long=buy,short=sell,gross=buy+sell,
                net=net,cash=max(0.,1.-buy-sell),reversed=flipped,neutral=abs(net)<=1.e-12)


def explain(item,models):
    return jack.step(item,models)


def execute(weekly,arm,percent,mode,top=5):
    if arm not in RULES or type(top) is not int or not 0<=top<=50:
        raise ValueError('invalid rule or number of contributors')
    detail = adjust(weekly['targets'][arm],percent,mode)
    d,f = weekly['decision'],weekly['facts']
    if weekly['active']:
        if (detail['full_long']>detail['full_short'])!=d['main_long']:
            raise ValueError('inconsistent main direction')
        d = dict(d,omit=d['omit'][:top])
        f = dict(f,protection_before_supply=f['protect'][arm])
    return dict(date=weekly['date'],active=weekly['active'],arm=arm,percent=percent,mode=mode,
                decision=d,facts=f,**detail)


def run(item,models,arm,percent,mode,top=5):
    return execute(explain(item,models),arm,percent,mode,top)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--arm',choices=RULES,required=True)
    parser.add_argument('--mode',choices=MODES,required=True)
    parser.add_argument('--percent',choices=LEVELS,type=int,required=True)
    parser.add_argument('--top',type=int,default=5)
    opts = parser.parse_args()
    try:
        case = slim.parse(opts.case.read_text(encoding='utf-8-sig'))
        result = run(case,slim.weights(),opts.arm,opts.percent,opts.mode,opts.top)
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    except (OSError,ArithmeticError,KeyError,IndexError,TypeError,ValueError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
