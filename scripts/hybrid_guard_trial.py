"""Compare daily-risk controls against the same-week baseline and matched average positions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_scenarios as fixed
from hybrid_persistent import OUT, read, sha, publish, save

REFS = {k:fixed.NET for k in ('BASE','TAIL','BOUND')}


def combine(phase,arms,r,active,long,plans):
    """Match each plan ex post, separately on the old long and old short decisions."""
    frames = [fixed.controls(phase)[0]]
    for arm in arms:
        own = plans[arm].loc[active,['main','other']]
        side = long.loc[active]
        peer = own.groupby(side).transform('mean')
        np.testing.assert_allclose(own.groupby(side).sum(),peer.groupby(side).sum(),atol=1e-12,rtol=0)
        for k,allocation in ((arm,own),('MATCH_'+arm,peer)):
            z = allocation.reindex(active.index,fill_value=0.)
            buy = np.where(long,z.main,z.other)
            sell = np.where(long,z.other,z.main)
            frames.append(pd.DataFrame(dict(arm=k,date=active.index,kind='tail',long_target=buy,short_target=sell)))
    a = pd.concat(frames,ignore_index=True)
    assert a.groupby('arm').size().eq(len(active)).all() and set(a.arm)==(
        set(REFS)|set(arms)|{'MATCH_'+k for k in arms})
    assert a[['long_target','short_target']].min().min()>=0 and (a.long_target+a.short_target<=1.+1e-12).all()
    intents = [book.orders(r,g).assign(arm=k) for k,g in a.groupby('arm',sort=False)]
    return dict(allocation=a,intents=pd.concat(intents,ignore_index=True))


def gate(phase,arm,res):
    table = {(q['arm'],q['fee'],q['period']):q for q in res['metrics']}
    marks = {(q['arm'],q['fee'],q['period']):q['dd'] for q in res['paths'] if not q['stress']}
    full,watch,matched = True,True,True
    delta = {}
    for f,_ in book.COSTS:
        matched &= table[arm,f,'all']['bp']>table['MATCH_'+arm,f,'all']['bp']
        if phase=='validation':
            full &= all(table[arm,f,y]['delta']>0 for y in ('early','2020'))
        for p in (('all',) if phase=='validation' else ('all','early')):
            a,b = table[arm,f,p],table['BASE',f,p]
            saving = marks['BASE',f,p]-marks[arm,f,p]
            delta[f'{f}_{p}'] = saving
            basic = a['sharpe']>b['sharpe'] and a['dd']<b['dd']
            full &= basic and saving>0 and a['bp']>b['bp'] and a['cagr']>b['cagr']
            watch &= basic and saving>=.02 and a['cagr']>=b['cagr']-.02
    return dict(full=bool(full and matched),watch=bool(watch and matched),matched=bool(matched),
                raw_full=bool(full),raw_watch=bool(watch),mark_saved=delta,
                material=all(v>=.01 for v in delta.values()))


def settle(phase,trial):
    arms,plans = fixed.check_lock(phase,trial.design)
    refs = getattr(trial,'REFS',REFS)
    pairs = [(k,ref) for a in arms for k in (a,'MATCH_'+a) for ref in refs]
    pairs.extend((k,'MATCH_'+k) for k in arms)
    pairs.extend((k,v) for k,v in trial.PAIRS if k in arms and v in arms)
    results = fixed.replay(phase,plans,refs,pairs)
    results['diagnostics'] = trial.diagnose(arms,plans,pd.read_parquet(OUT/f'{phase}_weekly.parquet'))
    candidates = getattr(trial,'CANDIDATES',arms)
    results['verdict'] = {k:gate(phase,k,results) for k in arms if k in candidates}
    save(OUT/f'{phase}.json',results)
    if phase=='validation':
        selected = [k for k,v in results['verdict'].items() if v['full'] or v['watch']]
        save(OUT/'choice.json',dict(selected=selected,files={k:sha(OUT/k) for k in
            ('validation_lock.json','validation_weekly.parquet','validation.json')}))
        print('selected',selected,flush=True)


def eligible():
    c = read(OUT/'choice.json')
    assert all(sha(OUT/k)==stamp for k,stamp in c['files'].items())
    assert c['selected']==[k for k,v in read(OUT/'validation.json')['verdict'].items() if v['full'] or v['watch']]
    return c['selected']


def plan(phase,trial):
    arms = trial.ARMS if phase=='validation' else eligible()
    if arms:
        fixed.seal(phase,arms,trial.design(phase,arms))
    else:
        save(OUT/'test_lock.json',dict(skipped=True))


def history(trial):
    if eligible():
        assert eligible()==read(OUT/'test_lock.json')['arms']
        settle('test',trial)
    else:
        assert read(OUT/'test_lock.json')['skipped']
        save(OUT/'test.json',dict(skipped=True))


def report():
    arms = eligible()
    phases = fixed.PHASES if arms else ('validation',)
    if not arms:
        assert read(OUT/'test.json')['skipped'] and not (OUT/'test_weekly.parquet').exists()
    data = fixed.gather(phases)
    for p in phases:
        for k in ('diagnostics','verdict'):
            data[p+'_'+k] = read(OUT/f'{p}.json')[k]
    data['selected'] = arms
    for result in ('full','watch','material'):
        data[result] = [k for k in arms if all(data[p+'_verdict'][k][result] for p in phases)]
    data['passed'] = data['full']
    save(OUT/'summary.json',data)
    print('passed',data['full'],'watch',data['watch'],flush=True)


def run(trial):
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'],plan=['validation_lock.json','validation_allocation.parquet',
            'validation_intents.parquet','validation_scenarios.parquet'],
            validation=['validation.json','choice.json','validation_weekly.parquet',
                        'validation_intervals.parquet','validation_years.parquet'],
            conditional=['test_lock.json'],history=['test.json'],report=['summary.json'])
        publish(Path(trial.__file__),sys.argv[2],lambda:fixed.inputs()+trial.inputs(),steps,
                list(dict.fromkeys(fixed.NEEDS+list(trial.NEEDS))),
                deps=fixed.deps()+[Path(__file__),*trial.DEPS],protocol=trial.PROTOCOL,
                packages=getattr(trial,'PACKAGES',()))
    else:
        dict(preflight=trial.preflight,plan=lambda:plan('validation',trial),
             validation=lambda:settle('validation',trial),conditional=lambda:plan('test',trial),
             history=lambda:history(trial),report=report)[stage]()
