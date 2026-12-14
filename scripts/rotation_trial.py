"""One frozen winner at most, with the full validation family archived."""
from pathlib import Path
import sys
import pandas as pd

import hybrid_portfolio as book
import hybrid_scenarios as fixed
from hybrid_persistent import OUT, read, save, sha, publish

REFS = dict(BASE=fixed.NET,TAIL=fixed.NET)


def references(phase,r,active,direction):
    alloc = [book.decision(k,active,direction,kind) for k,kind in [('BASE','equal'),('TAIL','tail')]]
    return alloc,[book.orders(r,q).assign(arm=q.arm.iloc[0]) for q in alloc]


def verdict(out,arm,phase,tail_gate=False):
    metrics = {(r['arm'],r['fee'],r['period']):r for r in out['metrics']}
    risk = {(r['arm'],r['fee'],r['period']):r['dd'] for r in out['paths'] if not r['stress']}
    gates = {}
    reference = 'TAIL' if tail_gate else 'BASE'
    for fee,_ in book.COSTS:
        for period in (('all',) if phase=='validation' else ('all','early')):
            a,b = (metrics[k,fee,period] for k in (arm,'BASE'))
            gains = dict(annual_pp=(a['cagr']-b['cagr'])*100.,bp=a['bp']-b['bp'],sharpe=a['sharpe']-b['sharpe'],
                         week_saved_pp=(b['dd']-a['dd'])*100.,
                         day_saved_pp=(risk['BASE',fee,period]-risk[arm,fee,period])*100.)
            if tail_gate:
                tail = metrics['TAIL',fee,period]
                gains.update(tail_annual_pp=(a['cagr']-tail['cagr'])*100.,tail_bp=a['bp']-tail['bp'])
            if phase=='validation':
                gains.update({p:metrics[arm,fee,p]['delta'] for p in ('early','2020')})
            gates[f'{fee}_{period}'] = gains
    return dict(qualified=all(x>(1.e-10 if tail_gate else 0.) for v in gates.values() for x in v.values()),
                score=min(metrics[arm,f,'all']['vs_tail' if reference=='TAIL' else 'delta'] for f,_ in book.COSTS),
                material=all(q['day_saved_pp']>=1. for q in gates.values()),
                turnover=metrics[arm,10,'all']['turn'],gaps=gates)


def decide(arms,results,phase,tail_gate=False):
    rules = {k:verdict(results,k,phase,tail_gate) for k in arms}
    eligible = [k for k in arms if rules[k]['qualified']]
    selected = sorted(eligible,key=lambda k:(-rules[k]['score'],rules[k]['turnover'],k))[:1]
    return dict(selected=selected,eligible=eligible,verdict=rules)


def settle(model,phase):
    arms,data = fixed.check_lock(phase,model.design)
    refs = getattr(model,'REFS',REFS)
    pairs = [(k,v) for k in arms for v in refs]
    results = fixed.replay(phase,data,refs,pairs)
    results['diagnostics'] = model.diagnose(arms,data,pd.read_parquet(OUT/f'{phase}_weekly.parquet'))
    candidates = getattr(model,'CANDIDATES',arms) if phase=='validation' else arms
    result = decide(candidates,results,phase,getattr(model,'TAIL_GATE',False))
    results.update(result)
    save(OUT/f'{phase}.json',results)
    if phase=='validation':
        save(OUT/'choice.json',dict(**result,files={p:sha(OUT/p) for p in
              ('validation_lock.json','validation_weekly.parquet','validation.json')}))
    print(phase,'qualified',result['eligible'],'selected',result['selected'],flush=True)


def winner(model):
    c = read(OUT/'choice.json')
    assert all(sha(OUT/name)==value for name,value in c['files'].items())
    q = read(OUT/'validation.json')
    result = decide(getattr(model,'CANDIDATES',model.ARMS),q,'validation',getattr(model,'TAIL_GATE',False))
    assert all(c[k]==v for k,v in result.items())
    return c['selected']


def plan(model,phase):
    arms = model.ARMS if phase=='validation' else winner(model)
    if arms:
        fixed.seal(phase,arms,model.design(phase,arms))
    else:
        save(OUT/'test_lock.json',dict(skipped=True))


def history(model):
    if winner(model):
        assert read(OUT/'test_lock.json')['arms']==winner(model)
        settle(model,'test')
    else:
        assert read(OUT/'test_lock.json')['skipped']
        save(OUT/'test.json',dict(skipped=True))


def report(model):
    k = winner(model)
    phases = fixed.PHASES if k else ('validation',)
    if not k:
        assert read(OUT/'test.json')['skipped'] and not (OUT/'test_weekly.parquet').exists()
    data = fixed.gather(phases)
    for p in phases:
        q = read(OUT/f'{p}.json')
        for name in ('verdict','diagnostics','eligible'):
            data[p+'_'+name] = q[name]
    data['selected'] = k
    data['passed'] = data.get('test_eligible',[])
    data['material'] = [a for a in data['passed'] if all(data[p+'_verdict'][a]['material'] for p in phases)]
    save(OUT/'summary.json',data)
    print('selected',k,'passed',data['passed'],flush=True)


def run(model):
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'],plan=['validation_lock.json','validation_allocation.parquet',
            'validation_intents.parquet','validation_scenarios.parquet'],
            validation=['validation.json','choice.json','validation_weekly.parquet',
                        'validation_intervals.parquet','validation_years.parquet'],
            conditional=['test_lock.json'],history=['test.json'],report=['summary.json'])
        publish(Path(model.__file__),sys.argv[2],lambda:fixed.inputs()+model.inputs(),steps,
                list(dict.fromkeys(fixed.NEEDS+list(model.NEEDS))),
                deps=fixed.deps()+[Path(__file__),*model.DEPS],protocol=model.PROTOCOL,
                packages=getattr(model,'PACKAGES',()))
    else:
        dict(preflight=model.preflight,plan=lambda:plan(model,'validation'),
             validation=lambda:settle(model,'validation'),conditional=lambda:plan(model,'test'),
             history=lambda:history(model),report=lambda:report(model))[stage]()
