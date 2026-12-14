"""Assess trained raw class-margin regression and its transparent tangent separately."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import hybrid_portfolio as book
import hybrid_scenarios as fixed
import linear_margin as layer
import run_brier_switch as prior
from hybrid_persistent import ROOT,OUT,read,save,sha,publish

PROTOCOL = ROOT/'docs/research_20261214_linear_margin_protocol.md'
SEEDS = prior.SEEDS
REFS = prior.REFS
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def preflight():
    prior.inputs()
    assert max(read(prior.DATA/'dates.json')['train'])=='2017-12-15'
    residual = layer.resume(OUT)
    save(OUT/'ready.json',dict(arms=layer.ARMS,finite_difference=residual,resume=True,
                               paths=fixed.review.check()))


def fit(seed):
    data,mu,sd = prior.model.data(prior.file(seed))
    path = OUT/f'weights_{seed}.pt'
    cp = layer.fit(data,seed,path)
    with np.load(prior.file(seed),allow_pickle=False) as f:
        linear = layer.tangent(cp['winner'],f['base'],mu,sd)
    assert cp['step']==100
    save(OUT/f'fit_{seed}.json',dict(seed=seed,chosen=cp['selected'],loss=cp['loss'],sha=sha(path),
          trace=cp['trace'],mu=mu.tolist(),sd=sd.tolist(),linear=linear,
          params={k:v.tolist() for k,v in cp['winner'].items()}))
    print(seed,'steps',cp['selected'],'validation',cp['loss'],'tangent',linear['error'],flush=True)


def specs():
    ans = {}
    for s in SEEDS:
        f = read(OUT/f'fit_{s}.json')
        file = OUT/f'weights_{s}.pt'
        assert f['sha']==sha(file)
        cp = torch.load(file,map_location='cpu',weights_only=True)
        assert cp['step']==100 and cp['seed']==s==f['seed']
        assert f['trace']==cp['trace'] and np.argmin(np.asarray(f['trace'])[:,1])+1==f['chosen']
        assert all(torch.equal(v,torch.tensor(f['params'][k])) for k,v in cp['winner'].items())
        ans[s] = f
    return ans


def scores(phase,days,arms):
    fits = specs()
    rows = []
    for k in arms:
        q = pd.DataFrame(index=days)
        for seed in SEEDS:
            x = prior.current(phase,seed,days)
            head = fits[seed]
            if k=='LINE':
                m,parts = layer.line(head['linear'],x.numpy())
                alt = np.r_[np.arange(40)[::-1],np.arange(40,50)[::-1]]
                np.testing.assert_allclose(m,layer.line(head['linear'],x.numpy()[:,alt])[0],atol=1e-12,rtol=0)
                for label,a in [('mult',parts[:,:40]),('short',parts[:,40:])]:
                    q[f'{label}_{seed}'] = a.sum(1)
                q[f'reference_{seed}'] = head['linear']['reference']
                np.testing.assert_allclose(q[f'mult_{seed}']+q[f'short_{seed}']+q[f'reference_{seed}'],m,
                                           atol=1e-12,rtol=0)
            else:
                assert k=='CURVE'
                m = layer.curve(head,x)
            q[f'margin_{seed}'] = m
        q['margin'] = q[[f'margin_{s}' for s in SEEDS]].mean(1)
        assert np.isfinite(q.margin).all()
        q['choose_long'] = q.margin>0.
        rows.append(q.assign(arm=k).rename_axis('date').reset_index())
    return pd.concat(rows,ignore_index=True)


def design(phase,arms):
    r,a = book.roster(phase)
    frames = scores(phase,a.index[a],arms)
    ref = fixed.controls(phase)[0]
    plans = [ref[ref.arm.isin(REFS)]]
    for k in arms:
        s = frames.loc[frames.arm==k].set_index('date').choose_long
        assert s.index.equals(a.index[a])
        pure = book.decision(k,a,s.reindex(a.index,fill_value=False))
        eq = book.decision('MATCH_'+k,a,s.mean())
        assert abs(pure.long_target.sum()-eq.long_target.sum())<1.e-12
        plans += [pure,eq]
    alloc = pd.concat(plans,ignore_index=True)
    intents = [book.orders(r,b).assign(arm=k) for k,b in alloc.groupby('arm',sort=False)]
    return dict(allocation=alloc,intents=pd.concat(intents,ignore_index=True),scenarios=frames)


def settle(phase):
    arms,data = fixed.check_lock(phase,design)
    pairs = [(k,v) for a in arms for k in (a,'MATCH_'+a) for v in REFS]
    pairs.extend((k,'MATCH_'+k) for k in arms)
    if len(arms)==2:
        pairs.append(('LINE','CURVE'))
    res = fixed.replay(phase,data,REFS,pairs)
    decisions = data['allocation'].pivot(index='date',columns='arm',values='long_target')
    margins = data['scenarios'].pivot(index='date',columns='arm',values='margin')
    stats = {k:dict(short=int((margins[k]<=0).sum()),disagree=int((decisions[k]!=decisions.BASE).sum()),
              min_abs=float(margins[k].abs().min()),outside=int(margins[k].abs().gt(1).sum())) for k in arms}
    if len(arms)==2:
        stats['linearization'] = dict(mae=float((margins.LINE-margins.CURVE).abs().mean()),
                maximum=float((margins.LINE-margins.CURVE).abs().max()),
                changes=int((decisions.LINE!=decisions.CURVE).sum()))
    res['diagnostics'] = stats
    res['verdict'] = {k:prior.decision(phase,k,res) for k in arms}
    save(OUT/f'{phase}.json',res)
    if phase=='validation':
        passed = [k for k in layer.ARMS if res['verdict'][k]['compatible']]
        files = ['validation.json','validation_lock.json','validation_weekly.parquet',
                 *[f'fit_{i}.json' for i in SEEDS]]
        save(OUT/'choice.json',dict(selected=passed,files={k:sha(OUT/k) for k in files}))
        print('qualified',passed,flush=True)


def selected():
    choice = read(OUT/'choice.json')
    assert all(sha(OUT/name)==s for name,s in choice['files'].items())
    val = read(OUT/'validation.json')
    assert choice['selected']==[k for k in layer.ARMS if prior.decision('validation',k,val)['compatible']]
    return choice['selected']


def plan(phase):
    arms = layer.ARMS if phase=='validation' else selected()
    if arms:
        fixed.seal(phase,arms,design(phase,arms))
    else:
        save(OUT/'test_lock.json',dict(skipped=True))


def history():
    if selected():
        assert read(OUT/'test_lock.json')['arms']==selected()
        settle('test')
    else:
        assert read(OUT/'test_lock.json')['skipped']
        save(OUT/'test.json',dict(skipped=True))


def report():
    arms = selected()
    phases = fixed.PHASES if arms else ('validation',)
    if not arms:
        assert read(OUT/'test.json')['skipped'] and not (OUT/'test_weekly.parquet').exists()
    data = fixed.gather(phases)
    for phase in phases:
        for key in ('verdict','diagnostics'):
            data[phase+'_'+key] = read(OUT/f'{phase}.json')[key]
    data['heads'] = {s:dict(step=f['chosen'],loss=f['loss'],error=f['linear']['error']) for s,f in specs().items()}
    data['selected'] = arms
    for item in ('compatible','improved'):
        data[item] = [k for k in arms if all(data[p+'_verdict'][k][item] for p in phases)]
    save(OUT/'summary.json',data)
    print('compatible',data['compatible'],'improved',data['improved'],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for seed in SEEDS:
            steps['fit_'+str(seed)] = [f'weights_{seed}.pt',f'fit_{seed}.json']
        steps.update(plan=['validation_lock.json','validation_allocation.parquet','validation_intents.parquet',
                         'validation_scenarios.parquet'],
            validation=['validation.json','choice.json','validation_weekly.parquet','validation_intervals.parquet',
                         'validation_years.parquet'],conditional=['test_lock.json'],history=['test.json'],report=['summary.json'])
        publish(Path(__file__),sys.argv[2],prior.inputs,steps,[*fixed.NEEDS,'direction_head_a001_history',
                'gaussian_direction_a001_history'],protocol=PROTOCOL,
                deps=fixed.deps()+[Path(m.__file__) for m in (prior,prior.model,layer)])
    elif stage.startswith('fit_'):
        fit(int(stage.split('_')[1]))
    else:
        dict(preflight=preflight,plan=lambda:plan('validation'),validation=lambda:settle('validation'),
             conditional=lambda:plan('test'),history=history,report=report)[stage]()
