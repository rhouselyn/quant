"""Average the 100 updates within each trajectory, then verify inference before opening any book."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import legacy_training_check as trainer
import path_average as avg
import root_choices as c
from hybrid_persistent import ROOT,OUT,read,sha,save,publish

book,fixed,audit = c.book,c.fixed,c.audit
PROTOCOL = ROOT/'docs/research_20261214_path_average_protocol.md'
PATHS = audit.run('root_steps')
SEEDS = c.slim.SEEDS
ARMS = ('AVGD','AVGS')
REFS = dict(**c.REFS,FLAT=PATHS)
GATES = ('compatible','full','risk')
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def inputs():
    paths = c.inputs()+fixed.inputs()+book.sources('validation')+book.sources('test')
    paths += audit.signed('root_steps',[f'fit_{s}.json' for s in SEEDS]+
         [f'{p}_{k}.parquet' for p in fixed.PHASES for k in ('intents','allocation','scenarios','weekly')])
    digest = read(PATHS/'summary.json')['files']
    for s in SEEDS:
        source = read(PATHS/f'fit_{s}.json')
        assert source['seed']==s and len(source['trace'])==100
        for j,t in enumerate(source['trace'],start=1):
            p = PATHS/'steps'/f'{s}_{j:03d}.pt'
            assert t['step']==j and t['sha']==digest[str(p.relative_to(PATHS))]==sha(p)
            assert t==read(p.with_suffix('.json'))
            paths.extend([p,p.with_suffix('.json')])
    for m in (trainer,c,c.slim):
        p = Path(m.__file__)
        snapshot = PATHS/'source'/p.name
        assert sha(p)==sha(snapshot)==read(PATHS/'manifest.json')['files'][str(snapshot)]
        paths.append(snapshot)
    paths.extend([ROOT/'tests/test_path_average.py',ROOT/'docs/research_20261214_root_steps_results.md',
                  ROOT/'docs/research_20261214_walk_head_results.md'])
    return list(dict.fromkeys(paths))


def fit(s):
    src = read(PATHS/f'fit_{s}.json')
    states,prev,key = [],'',None
    for j,r in enumerate(src['trace'],start=1):
        p = PATHS/'steps'/f'{s}_{j:03d}.pt'
        assert sha(p)==r['sha']
        q = torch.load(p,map_location='cpu',weights_only=True)
        if key is None:
            key = q['key']
        assert q['key']==key and key[:3]==[s,'ROOT',473]
        assert j==q['step']==r['step'] and prev==q['previous'] and q['loss']==r['loss']
        states.append(q['model'])
        prev = r['sha']
    params,err = avg.average(states)
    for name in ('proj.weight','proj.bias'):
        assert all(torch.equal(v[name],states[9][name]) for v in states[10:])
    return dict(seed=s,center=src['center'],scale=src['scale'],params=params,count=len(states),
                worst=err,elements=sum(v.numel() for v in states[0].values()),last=prev)


def prepare():
    paths = inputs()
    parts = {}
    for seed in SEEDS:
        p = OUT/f'average_{seed}.json'
        data = fit(seed)
        save(p,data)
        parts[p.name] = sha(p)
        print('locked average',seed,data['count'],data['worst'],flush=True)
    save(OUT/'ready.json',dict(files=parts,inputs=len(paths),arms=ARMS))


def scores(features,dates):
    meta = read(OUT/'ready.json')
    assert all(sha(OUT/k)==h for k,h in meta['files'].items())
    frame = pd.DataFrame(index=dates)
    for seed in SEEDS:
        model = read(OUT/f'average_{seed}.json')
        assert model['seed']==seed and model['count']==100
        p = {k:np.asarray(v,dtype=float) for k,v in model['params'].items()}
        x = np.asarray(features[seed],dtype=float)
        assert x.shape==(len(dates),50,129) and np.isfinite(x).all()
        np.testing.assert_array_equal(x[:,:40,-1],1.)
        np.testing.assert_array_equal(x[:,40:,-1],-1.)
        mu,sd = (np.asarray(model[k]) for k in ('center','scale'))
        assert mu.shape==sd.shape==(129,) and (sd>0.).all()
        net = trainer.LegPool().double().eval()
        net.load_state_dict({name:torch.from_numpy(v) for name,v in p.items()},strict=True)
        with torch.inference_mode():
            a = net(torch.from_numpy((x-mu)/sd)).numpy()
        split = np.stack([x[:,:40].mean(1),x[:,40:].mean(1)],axis=1)
        v = c.slim.leg_values(split,dict(p,center=mu,scale=sd))
        b = v.sum(1)+p['output.bias'][0]
        assert np.isfinite(b).all()
        np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
        np.testing.assert_array_equal(a>0.,b>0.)
        for name,value in zip(('long','short','bias','torch','z'),(v[:,0],v[:,1],p['output.bias'][0],a,b),strict=True):
            frame[f'{name}{seed}'] = value
    for stem in ('z','torch'):
        frame[stem] = frame[[stem+str(s) for s in SEEDS]].mean(axis=1)
    np.testing.assert_array_equal(frame.z>0.,frame.torch>0.)
    frame['main_long'] = frame.z>0.
    return frame


def reference(phase,name):
    v = pd.read_parquet(PATHS/f'{phase}_{name}.parquet',filters=[('arm','=','FLAT')])
    return pd.concat([c.reference(phase,name),v],ignore_index=True)


def choose(meta):
    return [k for k in ARMS if any(meta['verdict'][k]['gates'].values())]


def chosen():
    gate = read(OUT/'choice.json')
    assert all(sha(OUT/k)==v for k,v in gate['files'].items())
    assert gate['selected']==choose(read(OUT/'validation.json'))
    return gate['selected']


def design(phase,arms):
    assert arms and arms==(list(ARMS) if phase=='validation' else chosen())
    roster,active = book.roster(phase)
    panel,legs,x = c.decode(phase)
    assert active.equals(panel.active)
    table = scores(x,active.index[active])
    schedules,orders = [],[]
    for name in arms:
        if name=='AVGS':
            allocation = c.choice(panel,name,table.main_long)
        else:
            allocation = book.decision(name,active,table.main_long.astype(float).reindex(active.index,fill_value=0.))
        mu = allocation.long_target.sum()/active.sum()
        match = book.decision('MATCH_'+name,active,mu,'tail' if name=='AVGS' else 'equal')
        assert abs(match.long_target.sum()-allocation.long_target.sum())<1.e-12
        for a in (allocation,match):
            schedules.append(a)
            orders.append(c.orders(legs,a) if name=='AVGS' else book.orders(roster,a).assign(arm=a.arm.iloc[0]))
    schedules.insert(0,reference(phase,'allocation'))
    orders.insert(0,reference(phase,'intents'))
    return dict(allocation=pd.concat(schedules,ignore_index=True),intents=pd.concat(orders,ignore_index=True),
                scenarios=table.rename_axis('date').reset_index())


def plan(phase):
    arms = list(ARMS) if phase=='validation' else chosen()
    if arms:
        fixed.seal(phase,arms,design(phase,arms))
    else:
        save(OUT/'test_lock.json',dict(arms=[],files={},skipped=True))


def evaluate(phase,data,arm,ledger,scenario):
    idx = {(r['arm'],r['fee'],r['period']):dict(r) for r in data['metrics']}
    for r in data['paths']:
        if not r['stress']:
            idx[r['arm'],r['fee'],r['period']]['mark'] = r['dd']
    before_history = phase=='validation'
    windows = ('all',) if before_history else ('all','early')
    slot,comparisons = [],{}
    active = len(scenario)
    for period in windows:
        for fee,_ in book.COSTS:
            def take(key):
                return idx[key,fee,period]
            n = int(take(arm)['weeks'])
            partial = scenario.iloc[:n]
            assert len(partial)==(active if period=='all' else n)
            splits = []
            if before_history:
                for k in ('early','2020'):
                    splits.append(idx[arm,fee,k]['bp']-idx['BASE',fee,k]['bp'])
            check = avg.judge(take(arm),take('BASE'),take('MATCH_'+arm) if period=='all' else None,splits)
            slot.append(check)
            key = f'{n}_{fee}'
            for ref in ('FLAT','SPLIT'):
                w = ledger[ledger.arm.eq(ref)&ledger.fee.eq(fee)].set_index('date')
                direction = w.long_target.loc[pd.DatetimeIndex(partial.date)].to_numpy()>.5
                flips = int((direction!=partial.main_long.to_numpy()).sum())
                gap = avg.difference(take(arm),take(ref))
                comparisons.setdefault(ref,{})[key] = dict(**gap,different=flips,n=len(partial),
                         inside=bool(avg.inside(gap) and flips<=.02*len(partial)))
    effects = {ref:c.effects(ledger,arm,ref) for ref in (('BASE',) if arm=='AVGD' else ('FLAT','SPLIT'))}
    return dict(gates={k:all(v[k] for v in slot) for k in GATES},details=slot,
                comparisons=comparisons,effects=effects,
                compact=arm=='AVGS' and all(g['inside'] for g in comparisons['FLAT'].values()))


def settle(phase):
    if phase=='test' and not chosen():
        assert read(OUT/'test_lock.json')['skipped']
        save(OUT/'test.json',dict(skipped=True))
        return
    arms,frames = fixed.check_lock(phase,design)
    pairs = [(k,v) for k in arms for v in (*REFS,'MATCH_'+k)]
    if set(arms)==set(ARMS):
        pairs.append(('AVGS','AVGD'))
    result = fixed.replay(phase,frames,REFS,pairs)
    ledger = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
    s = frames['scenarios']
    result['verdict'] = {name:evaluate(phase,result,name,ledger,s) for name in arms}
    result['inference'] = dict(n=len(s),long=int(s.main_long.sum()),
              low=float(abs(s.z).min()),max_error=max(float(abs(s['torch'+v]-s['z'+v]).max())
              for v in ['',*map(str,SEEDS)]))
    save(OUT/f'{phase}.json',result)
    if phase=='validation':
        locked = {k:sha(OUT/k) for k in ('ready.json','validation.json','validation_lock.json',
                                           'validation_scenarios.parquet','validation_weekly.parquet')}
        save(OUT/'choice.json',dict(selected=choose(result),files=locked))
        print('eligible for history',chosen(),flush=True)


def report():
    allowed = chosen()
    phases = fixed.PHASES if allowed else ('validation',)
    summary = fixed.gather(phases)
    summary['selected'] = allowed
    decisions = {}
    for phase in phases:
        q = read(OUT/f'{phase}.json')
        summary[phase+'_verdict'] = decisions[phase] = q['verdict']
        summary[phase+'_inference'] = q['inference']
        assert list(q['verdict'])==(list(ARMS) if phase=='validation' else allowed)
    for k in GATES:
        summary[k] = [name for name in allowed if all(v[name]['gates'][k] for v in decisions.values())]
    summary['compact'] = 'AVGS' in allowed and all(v['AVGS']['compact'] for v in decisions.values())
    save(OUT/'summary.json',summary)
    print('gates',{k:summary[k] for k in (*GATES,'compact')},flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(prepare=['ready.json',*[f'average_{s}.json' for s in SEEDS]],
            plan_validation=['validation_lock.json','validation_scenarios.parquet','validation_intents.parquet',
                             'validation_allocation.parquet'],
            settle_validation=['validation.json','validation_weekly.parquet','validation_intervals.parquet',
                               'validation_years.parquet','choice.json'],
            plan_test=['test_lock.json'],settle_test=['test.json'],report=['summary.json'])
        needs = fixed.NEEDS+[read(audit.run(k)/'jobs.json')[-1]['id'] for k in
                             ('root_steps','root_kit','plain_guard','walk_head')]
        deps = fixed.deps()+[Path(m.__file__) for m in (trainer,avg,c,c.slim,audit)]
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,deps=deps)
    elif cmd.startswith('plan_'):
        plan(cmd[5:])
    elif cmd.startswith('settle_'):
        settle(cmd[7:])
    else:
        dict(prepare=prepare,report=report)[cmd]()
