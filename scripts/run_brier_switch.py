"""Compare an independent Brier replacement against fixed_5 on identical B0/P6 holdings."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

import brier_readout as model
import hybrid_portfolio as book
import hybrid_scenarios as fixed
from hybrid_persistent import OUT,ROOT,O,read,save,sha,publish

PROTOCOL = ROOT/'docs/research_20261214_brier_switch_protocol.md'
DATA = O/'bce_old_roster_vectors_v1'
VALID = O/'direction_head_v1/a001'
SEEDS = (42,43,44)
REFS = {k:fixed.NET for k in ('BASE','TAIL')}
EPS = 1.e-10

torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def file(n):
    return DATA/f'old_s{n}_data.npz'


def inputs():
    return fixed.inputs()+book.locked(O/'gaussian_direction_v1/a001/manifest.json',
            DATA/'dates.json',*(file(s) for s in SEEDS),*(VALID/f'val_{s}.pt' for s in SEEDS))


def preflight():
    inputs()
    assert model.resume(OUT)
    dates = read(DATA/'dates.json')
    assert len(dates['train'])==473 and max(dates['train'])=='2017-12-15'
    nparams = {}
    for i in SEEDS:
        tensors,mu,sd = model.data(file(i))
        for mode in model.ARMS:
            net = model.Layer(mode)
            nparams[mode] = sum(t.numel() for t in net.parameters())
            z = net.explain(tensors[0][:8])
            assert z.shape==(8,4) and torch.isfinite(z).all()
        assert len(mu)==len(sd)==129 and (sd>0).all()
    assert nparams['RATIO']<nparams['RESID']
    save(OUT/'ready.json',dict(resume=True,parameters=nparams,dates=len(dates['train']),paths=fixed.review.check()))


def fit(seed):
    tensors,mu,sd = model.data(file(seed))
    folder = OUT/'checkpoints'
    folder.mkdir(exist_ok=True)
    traces = {}
    for mode in model.ARMS:
        path = folder/f'{mode}_{seed}.pt'
        state = model.train(mode,seed,tensors,path)
        traces[mode] = dict(**model.pack(mode,seed,state,mu,sd),checkpoint=sha(path))
        print(seed,mode,state['chosen'],state['best'],flush=True)
    save(OUT/f'fit_{seed}.json',traces)


def verify_models():
    bundle = {}
    for seed in SEEDS:
        fits = read(OUT/f'fit_{seed}.json')
        for mode,q in fits.items():
            path = OUT/'checkpoints'/f'{mode}_{seed}.pt'
            assert sha(path)==q['checkpoint'] and q['arm']==mode and q['seed']==seed
            cp = torch.load(path,weights_only=True,map_location='cpu')
            assert cp['trace']==q['trace'] and cp['steps']==100
            assert all(torch.equal(v,torch.tensor(q['params'][k])) for k,v in cp['params'].items())
            assert q['chosen']==1+int(np.argmin(np.asarray(q['trace'])[:,1]))
            assert q['score']==q['trace'][q['chosen']-1][1]
        bundle[seed] = fits
    return bundle


def current(phase,seed,days):
    dates = pd.DatetimeIndex(read(DATA/'dates.json')[phase])
    with np.load(file(seed),allow_pickle=False) as data:
        if phase=='validation':
            positions = days.get_indexer(dates)
            assert len(positions)==123 and positions.min()>=0
            x = torch.load(VALID/f'val_{seed}.pt',weights_only=True,map_location='cpu')
            np.testing.assert_array_equal(x.numpy()[positions],data['vx'])
        else:
            assert phase=='test' and len(days)==295 and dates.equals(days)
            x = torch.from_numpy(data['hx'])
    assert x.shape==(len(days),50,129)
    return x


def independent(phase,days,arms,heads):
    features = {s:current(phase,s,days) for s in SEEDS}
    records = []
    for mode in arms:
        facts = pd.DataFrame(index=days)
        for s in SEEDS:
            spec = heads[s][mode]
            x = features[s]
            values = model.explain(spec,x)
            np.testing.assert_allclose(values[:17],model.explain(spec,x[:17]),atol=1.e-6,rtol=0.)
            facts[f'weight_{s}'] = 1./len(SEEDS)
            for i,k in enumerate(('long','short','bias','score')):
                facts[f'{k}_{s}'] = values[:,i]
        for field in ('long','short','bias','score'):
            facts[field] = facts[[f'{field}_{s}' for s in SEEDS]].mean(1)
        np.testing.assert_allclose(facts['long']+facts['short']+facts.bias,facts.score,atol=6.e-7,rtol=0.)
        facts['choose_long'] = facts.score.gt(0.)
        facts['arm'] = mode
        records.append(facts.rename_axis('date').reset_index())
    return pd.concat(records,ignore_index=True)


def design(phase,arms):
    baskets,active = book.roster(phase)
    days = active.index[active]
    frozen = verify_models()
    scenarios = independent(phase,days,arms,frozen)
    plans = []
    for mode in arms:
        signal = scenarios[scenarios.arm==mode].set_index('date').choose_long
        assert signal.index.equals(days)
        actual = book.decision(mode,active,signal.reindex(active.index,fill_value=False))
        peer = book.decision('MATCH_'+mode,active,signal.mean())
        assert abs(actual.long_target.sum()-peer.long_target.sum())<1.e-12
        plans.extend([actual,peer])
    ref = fixed.controls(phase)[0]
    alloc = pd.concat([ref[ref.arm.isin(REFS)],*plans],ignore_index=True)
    orders = [book.orders(baskets,v).assign(arm=k) for k,v in alloc.groupby('arm',sort=False)]
    assert set(alloc.kind[~alloc.arm.isin(REFS)])=={'equal'}
    return dict(allocation=alloc,intents=pd.concat(orders,ignore_index=True),scenarios=scenarios)


def decision(phase,arm,data):
    metrics = {(r['arm'],r['fee'],r['period']):r for r in data['metrics']}
    daily = {(r['arm'],r['fee'],r['period']):r['dd'] for r in data['paths'] if not r['stress']}
    gaps,match,segments = {},{},{}
    for fee,_ in book.COSTS:
        match[str(fee)] = metrics[arm,fee,'all']['bp']-metrics['MATCH_'+arm,fee,'all']['bp']
        if phase=='validation':
            segments[str(fee)] = [metrics[arm,fee,p]['delta'] for p in ('early','2020')]
        for period in (('all',) if phase=='validation' else ('all','early')):
            a,b = metrics[arm,fee,period],metrics['BASE',fee,period]
            gaps[f'{fee}_{period}'] = dict(annual_pp=(a['cagr']-b['cagr'])*100.,bp=a['bp']-b['bp'],
                sharpe=a['sharpe']-b['sharpe'],week_saved_pp=(b['dd']-a['dd'])*100.,
                day_saved_pp=(daily['BASE',fee,period]-daily[arm,fee,period])*100.)
    compatible = min(match.values())>EPS and all(x>=(-.03 if k=='sharpe' else -1.)-EPS
                 for v in gaps.values() for k,x in v.items())
    improved = compatible and all(x>EPS for v in gaps.values() for x in v.values()) and all(
        min(q)>EPS for q in segments.values())
    return dict(compatible=compatible,improved=improved,match=match,gaps=gaps,segments=segments)


def settle(phase):
    arms,data = fixed.check_lock(phase,design)
    pairs = [(k,v) for a in arms for k in (a,'MATCH_'+a) for v in REFS]
    pairs.extend((a,'MATCH_'+a) for a in arms)
    if len(arms)>1:
        pairs.append(tuple(arms))
    res = fixed.replay(phase,data,REFS,pairs)
    actual = data['allocation'].pivot(index='date',columns='arm',values='long_target')
    res['diagnostics'] = {}
    for k in arms:
        z = data['scenarios']
        z = z[z.arm==k]
        res['diagnostics'][k] = dict(long=int(z.choose_long.sum()),short=int((~z.choose_long).sum()),
                disagreement=int((actual[k]!=actual.BASE).sum()),min_abs=float(z.score.abs().min()))
    res['verdict'] = {k:decision(phase,k,res) for k in arms}
    save(OUT/f'{phase}.json',res)
    if phase=='validation':
        options = [k for k in model.ARMS if res['verdict'][k]['compatible']]
        files = ['validation_lock.json','validation.json','validation_weekly.parquet',
                 *[f'fit_{s}.json' for s in SEEDS]]
        save(OUT/'choice.json',dict(selected=options[:1],files={k:sha(OUT/k) for k in files}))
        print('replacement candidates',options,'selected',options[:1],flush=True)

def chosen():
    c = read(OUT/'choice.json')
    assert all(sha(OUT/k)==v for k,v in c['files'].items())
    fresh = read(OUT/'validation.json')
    assert [k for k in model.ARMS if decision('validation',k,fresh)['compatible']][:1]==c['selected']
    return c['selected']


def plan(phase):
    arms = model.ARMS if phase=='validation' else chosen()
    if arms:
        fixed.seal(phase,arms,design(phase,arms))
    else:
        save(OUT/'test_lock.json',dict(skipped=True))


def history():
    if chosen():
        assert read(OUT/'test_lock.json')['arms']==chosen()
        settle('test')
    else:
        assert read(OUT/'test_lock.json')['skipped']
        save(OUT/'test.json',dict(skipped=True))


def report():
    winner = chosen()
    if not winner:
        assert read(OUT/'test.json')['skipped'] and not (OUT/'test_weekly.parquet').exists()
    phases = fixed.PHASES if winner else ('validation',)
    data = fixed.gather(phases)
    for p in phases:
        obj = read(OUT/f'{p}.json')
        for k in ['verdict','diagnostics']:
            data[p+'_'+k] = obj[k]
    heads = verify_models()
    data['heads'] = {m:{s:dict(step=heads[s][m]['chosen'],brier=heads[s][m]['score']) for s in SEEDS}
                     for m in model.ARMS}
    data['selected'] = winner
    for k in ('compatible','improved'):
        data[k] = [m for m in winner if all(data[p+'_verdict'][m][k] for p in phases)]
    save(OUT/'summary.json',data)
    print('compatible',data['compatible'],'improved',data['improved'],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for seed in SEEDS:
            steps[f'fit_{seed}'] = [f'fit_{seed}.json']
        steps.update(plan=['validation_lock.json','validation_allocation.parquet','validation_intents.parquet',
                           'validation_scenarios.parquet'],validation=['validation.json','choice.json',
                           'validation_weekly.parquet','validation_intervals.parquet','validation_years.parquet'],
                     conditional=['test_lock.json'],history=['test.json'],report=['summary.json'])
        needs = list(dict.fromkeys(fixed.NEEDS+['direction_head_a001_history','gaussian_direction_a001_history']))
        publish(Path(__file__),sys.argv[2],inputs,steps,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(model.__file__)])
    elif stage.startswith('fit_'):
        fit(int(stage.split('_')[1]))
    else:
        dict(preflight=preflight,plan=lambda:plan('validation'),validation=lambda:settle('validation'),
             conditional=lambda:plan('test'),history=history,report=report)[stage]()
