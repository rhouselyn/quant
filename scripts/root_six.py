"""PLAIN6, a two-roster version of SPLIT. No external model for the short adjustment."""
import math

import root_slim as root


def step(item,models):
    """Only 20 B0 weights, 10 P6 symbols, trend, ROOT features and recomputed losses."""
    root.keys(item,('version','market','features','shock'))
    if item['version']!='six/1':
        raise ValueError('expected a six/1 input')
    m = item['market']
    if m['active'] is False:
        date,_ = root.inspect(dict(item,version='plain/1'))
        return dict(date=date,active=False,decision=None,facts=None,targets={'PLAIN6':[]})
    root.keys(m,('date','active','trend','b0','p6'))
    # Reuse just the old type/shape checks: P6 also satisfies the 10-symbol list type.
    date,x = root.inspect(dict(item,version='plain/1',market=dict(m,t2=m['p6'])))
    d = root.direction(x,item['features']['symbols'],models)
    side = 1 if d['main_long'] else -1
    slow = side*(m['trend']+.12*7/365)
    a,b = (item['shock'][k] for k in ('long','short'))
    facts = root.guards(a,b,slow) if side==1 else root.guards(b,a,slow)
    budget = facts['protect']['SPLIT']
    facts['through'] = item['shock']['through']
    facts['protect'] = {'PLAIN6':budget}
    rows = []
    for s,basket in [(1,m['b0']),(-1,dict.fromkeys(m['p6'],.1))]:
        size = 1.-budget if s==side else budget
        if size:
            rows.extend(dict(symbol=n,side=s,weight=w*size) for n,w in sorted(basket.items()))
    if not 0.<=budget<=.25 or abs(math.fsum(r['weight'] for r in rows)-1.)>1.e-10:
        raise ValueError('invalid PLAIN6 allocation')
    return dict(date=date,active=True,decision=d,facts=facts,targets={'PLAIN6':rows})
