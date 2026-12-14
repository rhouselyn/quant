"""Optional JACK decision for the offline ROOT slim input format. No trading I/O."""
import argparse
import json
import math
from pathlib import Path

import root_slim as slim


def step(case,models):
    response = slim.step(case,models)
    if not response['active']:
        response['targets']['JACK'] = []
        return response
    d,f = response['decision'],response['facts']
    if len(d['omit'])!=50 or d['flips']!=sum(v['flip'] for v in d['omit']):
        raise ValueError('incomplete omission panel')
    floor = min(.25,d['flips']/50.) if f['opposed'] else 0.
    h = max(f['protect']['SPLIT'],floor)
    f['jack_floor'] = floor
    f['protect']['JACK'] = h
    main = 1 if d['main_long'] else -1
    long,short,_,_ = slim.baskets(case['market'])
    out = []
    for side,basket in ((1,long),(-1,short)):
        size = 1.-h if side==main else h
        if size:
            out.extend(dict(side=side,symbol=name,weight=value*size) for name,value in sorted(basket.items()))
    if not 0.<=h<=.25 or abs(math.fsum(row['weight'] for row in out)-1.)>1.e-12:
        raise ValueError('bad hedge or gross exposure')
    response['targets']['JACK'] = out
    return response


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case',type=Path,required=True)
    cli.add_argument('--weights',type=Path)
    cli.add_argument('--top',type=int,default=5)
    opts = cli.parse_args()
    if not 0<=opts.top<=50:
        cli.error('top must be between 0 and 50')
    try:
        result = step(slim.parse(opts.case.read_text('utf-8-sig')),slim.weights(opts.weights))
        if result['active']:
            result['decision']['omit'] = result['decision']['omit'][:opts.top]
        result['targets'] = {'JACK':result['targets']['JACK']}
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    except (ValueError,KeyError,IndexError,TypeError,ArithmeticError,OSError) as e:
        cli.error(str(e))


if __name__=='__main__':
    main()
