"""Weekly risk budgets on current baskets, followed by separately sealed execution."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_scenarios as fixed
import hybrid_portfolio as book
import holding_stress as risk
import scenario_limits as limits
from hybrid_persistent import ROOT, OUT, read, save, sha, publish

PROTOCOL = ROOT/'docs/research_20261213_stress_budget_protocol.md'
CANDIDATES = ('COVER','REAL_COVER','BOUND_COVER')
DIAG = 'CASH'


def design(phase,arms,confirm=False):
    r,active,long,h = fixed.baskets(phase)
    cal = risk.close_panel(active.index[0],active.index[-1])
    scenarios = risk.decisions(r,active,long,h,cal,arms,confirm)
    end = active.index[len(active)//2]
    keep = active.loc[:end]
    check = risk.decisions(r[r.date<=end],keep,long.loc[:end],h.loc[:end],cal.loc[:end],arms)
    pd.testing.assert_frame_equal(check,scenarios[scenarios.date<=end],check_exact=True)
    orders = fixed.controls(phase)
    for arm in arms:
        d = scenarios[scenarios.arm==arm].set_index('date')
        own = d[['main','opposite']]
        match = own.groupby(d.side).transform('mean')
        np.testing.assert_allclose(own.groupby(d.side).sum(),match.groupby(d.side).sum(),rtol=0,atol=1e-12)
        for key,v in ((arm,own),('MATCH_'+arm,match)):
            z = v.reindex(active.index,fill_value=0.)
            buy = np.where(long,z.main,z.opposite)
            sell = np.where(long,z.opposite,z.main)
            orders.append(pd.DataFrame(dict(arm=key,date=active.index,kind='tail',long_target=buy,short_target=sell)))
    a = pd.concat(orders,ignore_index=True)
    assert a.groupby('arm').size().eq(len(active)).all() and a.arm.nunique()==4+2*len(arms)
    assert (a.short_target+a.long_target<=1+1e-12).all() and a[['long_target','short_target']].min().min()>=0.
    intents = []
    for k,g in a.groupby('arm',sort=False):
        roster = r.assign(tail=r.REAL) if k in ('REAL','REAL_COVER','MATCH_REAL_COVER') else r
        intent = book.orders(roster,g)
        intents.append(intent.assign(arm=k))
    return dict(intents=pd.concat(intents,ignore_index=True),allocation=a,scenarios=scenarios)


def preflight():
    fixed.inputs()
    example = np.array([[.1,.06],[-.1,.08]])
    toy = limits.allocate(*example,.04)
    np.testing.assert_allclose([toy.main,toy.opposite],limits.reference_lp(*example,.04),atol=1e-9,rtol=0)
    rng = np.random.default_rng(281)
    for _ in range(40):
        x = rng.normal(.01,.04,(2,100))
        floor = rng.uniform(0.,.25)
        m = rng.uniform(0.,.1)
        u = limits.allocate(*x,m,floor)
        np.testing.assert_allclose([u.main,u.opposite],limits.reference_lp(*x,m,floor),atol=1e-8,rtol=0)
    r,active,long,h = fixed.baskets('validation')
    start,mid,end = active.index[[0,34,49]]
    panel = risk.close_panel(start,end)
    before = risk.close_panel(start,mid)
    pd.testing.assert_frame_equal(before,panel.loc[:mid,before.columns],check_exact=True)
    g = r[r.date<=mid]
    args = (g,active.loc[:mid],long.loc[:mid],h.loc[:mid])
    observed = risk.decisions(*args,before,(*CANDIDATES,DIAG),True)
    panel.loc[panel.index>mid] *= 11
    test = risk.decisions(*args,panel,(*CANDIDATES,DIAG))
    pd.testing.assert_frame_equal(observed,test,check_exact=True)
    save(OUT/'ready.json',dict(random=40,prefix=len(observed),path_tests=fixed.review.check()))


def gate(phase,arm,results):
    table = {(q['arm'],q['fee'],q['period']):q for q in results['metrics']}
    marks = {(q['arm'],q['fee'],q['period']):q['dd'] for q in results['paths'] if not q['stress']}
    full,risk_only,matched = True,True,True
    cuts = {}
    for f,_ in book.COSTS:
        matched &= table[arm,f,'all']['bp']>table['MATCH_'+arm,f,'all']['bp']
        if phase=='validation':
            full &= all(table[arm,f,y]['delta']>0. for y in ('early','2020'))
        for p in (['all'] if phase=='validation' else ['all','early']):
            a,b = table[arm,f,p],table['BASE',f,p]
            saving = marks['BASE',f,p]-marks[arm,f,p]
            cuts[str(f)+'_'+p] = saving
            core = a['sharpe']>b['sharpe'] and a['dd']<b['dd']
            full &= core and a['bp']>b['bp'] and a['cagr']>b['cagr'] and saving>=.01
            risk_only &= core and a['cagr']>=b['cagr']-.02 and saving>=.02
    return dict(full=bool(full and matched),watch=bool(risk_only and matched),
                full_without_match=bool(full),watch_without_match=bool(risk_only),
                matched=bool(matched),mark_saved=cuts)


def plan():
    arms = [*CANDIDATES,DIAG]
    fixed.seal('validation',arms,design('validation',arms,True))


def settle(phase):
    keys,data = fixed.check_lock(phase,design)
    comparisons = [(k,ref) for a in keys for k in (a,'MATCH_'+a) for ref in ('BASE','TAIL')]
    comparisons += [(k,'MATCH_'+k) for k in keys]
    results = fixed.replay(phase,data,fixed.references(phase),comparisons)
    diag = {}
    for k,g in data['scenarios'].groupby('arm'):
        diag[k] = dict(n=len(g),breach=int((g.excess>1e-12).sum()),
                       additional=int((g.opposite>(1-g.cash)*g.floor+1e-12).sum()),
                       cash=int((g.cash>1e-12).sum()),mean_cash=float(g.cash.mean()),
                       mean_opposite=float(g.opposite.mean()),mean_budget=float(g.budget.mean()),
                       max_overrun=float((g.adverse-g.budget).max()),
                       mean_imputation=float((g.main_imputed+g.opposite_imputed).mean()*.5))
    results['diagnostics'] = diag
    results['verdict'] = {k:gate(phase,k,results) for k in keys if k in CANDIDATES}
    save(OUT/f'{phase}.json',results)
    if phase=='validation':
        eligible = [k for k,v in results['verdict'].items() if v['full'] or v['watch']]
        save(OUT/'choice.json',dict(selected=eligible,checks=sha(OUT/'validation.json'),
                                    orders=sha(OUT/'validation_lock.json'),ledger=sha(OUT/'validation_weekly.parquet')))
        print('selected',eligible,flush=True)


def selected():
    x = read(OUT/'choice.json')
    assert x['checks']==sha(OUT/'validation.json') and x['orders']==sha(OUT/'validation_lock.json')
    assert x['ledger']==sha(OUT/'validation_weekly.parquet')
    assert x['selected']==[k for k,v in read(OUT/'validation.json')['verdict'].items() if v['full'] or v['watch']]
    return x['selected']


def conditional(replay=False):
    arms = selected()
    if not arms:
        save(OUT/('test.json' if replay else 'test_lock.json'),dict(skipped=True))
    elif replay:
        assert arms==read(OUT/'test_lock.json')['arms']
        settle('test')
    else:
        fixed.seal('test',arms,design('test',arms,True))


def report():
    arms = selected()
    phases = fixed.PHASES if arms else ('validation',)
    if not arms:
        assert read(OUT/'test.json')['skipped'] and not (OUT/'test_weekly.parquet').exists()
    data = fixed.gather(phases)
    for p in phases:
        for k in ('verdict','diagnostics'):
            data[p+'_'+k] = read(OUT/f'{p}.json')[k]
    data['selected'] = arms
    data['passed'] = [k for k in arms if all(data[p+'_verdict'][k]['full'] for p in phases)]
    save(OUT/'summary.json',data)
    print('passed',data['passed'],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(__file__),sys.argv[2],fixed.inputs,
                dict(preflight=['ready.json'],
                     plan=['validation_lock.json','validation_allocation.parquet','validation_scenarios.parquet',
                           'validation_intents.parquet'],
                     validation=['validation.json','choice.json','validation_weekly.parquet',
                                 'validation_intervals.parquet','validation_years.parquet'],
                     conditional=['test_lock.json'],history=['test.json'],report=['summary.json']),
                fixed.NEEDS,deps=fixed.deps()+[Path(risk.__file__),Path(limits.__file__)],
                packages=['scipy'],protocol=PROTOCOL)
    else:
        dict(preflight=preflight,plan=plan,validation=lambda:settle('validation'),
             conditional=conditional,history=lambda:conditional(True),report=report)[stage]()
