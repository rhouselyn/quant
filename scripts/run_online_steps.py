"""Trial of fully prequential weights on three independently trained Brier trajectories."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import adaptive_members as mix
import brier_readout as layer
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import online_steps as method
import run_brier_switch as bridge
from hybrid_persistent import ROOT,O,OUT,read,save,sha,publish

PROTOCOL = ROOT/'docs/research_20261214_online_steps_protocol.md'
SOURCE = O/'bce_timing_v1/a001'
ARCHIVE = ROOT/'docs/evidence/20261214_bce_timing'
TRAJECTORY = OUT/'steps'
SEEDS = method.SEEDS
REFS = bridge.REFS
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def inputs():
    hashes = read(ARCHIVE/'archive.json')
    files = [ARCHIVE/'archive.json']
    for key in ('summary.json','receipts.json'):
        assert sha(ARCHIVE/key)==hashes[key]
        files.append(ARCHIVE/key)
    assert sha(SOURCE/'summary.json')==hashes['summary.json']
    files += book.locked(SOURCE/'summary.json',*(SOURCE/f'{p}_weekly.parquet' for p in fixed.PHASES))
    proof = ROOT/'docs/evidence/20261214_online_steps_recovery/a001.json'
    assert sha(proof)=='ef592dc941451620d3a5401098e50488c8abd73bc564d00630938806dada6088'
    prev = O/'online_steps_v1/a001'
    h = prev/'validation_lock.json'
    assert sha(h)=='47d591e8ec4714caa13f78e55c63c604c326e55b3947664ed944485040c446bb'
    files.extend([proof,ROOT/'docs/research_20261214_online_steps_recovery.md',h])
    files += book.locked(h,*(prev/k for k in read(h)['files']))
    return bridge.inputs()+files


def preflight():
    inputs()
    assert method.resume(OUT/'preflight')
    dates = read(bridge.DATA/'dates.json')['train']
    assert len(dates)==473 and max(dates)=='2017-12-15'
    p = np.full((6,300),.5)
    p[0,0] = 1.
    p[1,0] = 1.
    y = np.array([1.]+[np.nan]*5)
    z,w = method.decision(p,y,np.array([0]),1)
    assert z>.5 and abs(w[0]/w[1]-np.exp(.5))<1.e-12
    _,a = book.roster('validation')
    t = book.Tape(pd.read_parquet(book.frame_path('validation')),a.index)
    c = mix.clock(t.raw,a)
    for key in (*method.RULES,'AVG'):
        for i,n in enumerate(method.windows(c,key)):
            assert (c.ready.iloc[n]<c.decision.iloc[i]).all()
    save(OUT/'ready.json',dict(resume=True,seeds=SEEDS,steps=100,arms=method.RULES,paths=fixed.review.check()))


def fit(seed):
    train,mu,sd = method.training_only(bridge.file(seed))
    result = method.fit(TRAJECTORY,seed,train)
    save(OUT/f'fit_{seed}.json',dict(seed=seed,steps=result,mu=mu.tolist(),sd=sd.tolist()))
    print('frozen before validation',seed,len(result),flush=True)


def panel(phase):
    r,a = book.roster(phase)
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),a.index)
    c = mix.clock(t.raw,a)
    ref = pd.read_parquet(SOURCE/f'{phase}_weekly.parquet')
    def leg(name,share):
        intent = book.orders(r,book.decision(name,a,share))
        own = t.replay(t.dense(intent),*book.COSTS[0])
        book.assert_same(own,ref.loc[ref.arm.eq(name)&ref.fee.eq(10)])
        return own.gross_ret.to_numpy()-own.borrow_cost.to_numpy()
    gap = leg('BASE__LONG',1.)-leg('BASE__SHORT',0.)
    c['gap'] = np.where(a,gap,np.nan)
    c['winner'] = np.where(a,gap>0.,np.nan)
    forecasts = []
    for seed in SEEDS:
        spec = read(OUT/f'fit_{seed}.json')
        x = bridge.current(phase,seed,a.index[a])
        z = (x-torch.tensor(spec['mu']))/torch.tensor(spec['sd'])
        p = method.predict(TRAJECTORY,spec['steps'],z)
        forecasts.append(p)
    proba = np.full((len(a),300),np.nan)
    proba[a.to_numpy()] = np.hstack(forecasts)
    return c,proba


def design(phase,arms):
    r,a = book.roster(phase)
    c,p = panel(phase)
    first = 0
    if phase=='test':
        validation = read(OUT/'validation_lock.json')
        file = OUT/'validation_evidence.parquet'
        assert sha(file)==validation['files'][file.name]
        past = pd.read_parquet(file).set_index('date')
        observed = np.asarray([json.loads(v) if v else [np.nan]*300 for v in past.pop('probabilities')])
        first = len(past)
        assert first==153 and observed.shape==(153,300)
        c = pd.concat((past,c))
        p = np.vstack((observed,p))
    y = c.winner.to_numpy()
    assert c.index.is_unique and c.ready.is_monotonic_increasing and c.index.is_monotonic_increasing
    assert np.isfinite(p).all(1).sum()==c.active.sum() and np.isfinite(y).sum()==c.active.sum()
    trace,plans = [],[]
    for k in arms:
        z = method.record(p,y,c,k,first)
        length = first+57
        prefix = method.record(p[:length],y[:length],c.iloc[:length],k,first)
        pd.testing.assert_frame_equal(prefix,z.iloc[:len(prefix)],check_exact=True)
        signal = z.set_index('date').choose_long
        assert signal.index.equals(a.index[a])
        actual = book.decision(k,a,signal.reindex(a.index,fill_value=False))
        matching = book.decision('MATCH_'+k,a,signal.mean())
        assert abs(actual.long_target.sum()-matching.long_target.sum())<1.e-12
        plans.extend((actual,matching))
        trace.append(z)
    scenarios = pd.concat(trace,ignore_index=True)
    ctrl = fixed.controls(phase)[0]
    alloc = pd.concat([ctrl[ctrl.arm.isin(REFS)],*plans],ignore_index=True)
    intents = [book.orders(r,q).assign(arm=k) for k,q in alloc.groupby('arm',sort=False)]
    evidence = c.iloc[first:].copy()
    evidence['probabilities'] = [json.dumps(v.tolist(),separators=(',',':'),allow_nan=False) if good else ''
                                 for v,good in zip(p[first:],evidence.active)]
    return dict(allocation=alloc,intents=pd.concat(intents,ignore_index=True),scenarios=scenarios,
                evidence=evidence.rename_axis('date').reset_index())


def verdict(phase,k,res):
    a = bridge.decision(phase,k,res)
    m = {(v['arm'],v['fee']):v for v in res['metrics'] if v['period']=='all'}
    extra = {str(f):m[k,f]['bp']-m['AVG',f]['bp'] for f,_ in book.COSTS}
    beats = min(extra.values())>1.e-10
    return dict(**a,over_static=extra,qualified=a['compatible'] and beats,upgrade=a['improved'] and beats)


def settle(phase):
    arms,data = fixed.check_lock(phase,design)
    pairs = [(k,v) for a in arms for k in (a,'MATCH_'+a) for v in REFS]
    pairs += [(a,'MATCH_'+a) for a in arms]+[(a,'AVG') for a in arms if a!='AVG']
    res = fixed.replay(phase,data,REFS,pairs)
    dep = data['allocation'].pivot(index='date',columns='arm',values='long_target')
    result,checks = {},{}
    for k,z in data['scenarios'].groupby('arm',sort=False):
        if k!='AVG':
            result[k] = verdict(phase,k,res)
        age = (z.decision-z.latest).dt.total_seconds()/86400
        if z.n.max():
            assert age.min()>0
        checks[k] = dict(short=int((~z.choose_long).sum()),changes_vs_avg=int((dep[k]!=dep.AVG).sum()),
                        changes_vs_base=int((dep[k]!=dep.BASE).sum()),effective=float(z.effective.mean()),
                        weights=[float(z[f'w{s}'].mean()) for s in SEEDS],mean_steps=[float(z[f'step{s}'].mean()) for s in SEEDS],
                        min_age=float(age.min()) if z.n.max() else None,ready_first=int(z.n.iloc[0]))
    res.update(verdict=result,diagnostics=checks)
    save(OUT/f'{phase}.json',res)
    if phase=='validation':
        selected = [k for k in method.RULES if result[k]['qualified']][:1]
        files = ['validation_lock.json','validation.json','validation_weekly.parquet',
                 *[f'fit_{s}.json' for s in SEEDS]]
        save(OUT/'choice.json',dict(selected=selected,files={k:sha(OUT/k) for k in files}))
        print('qualified and chosen',selected,flush=True)


def chosen():
    c = read(OUT/'choice.json')
    assert all(sha(OUT/k)==v for k,v in c['files'].items())
    val = read(OUT/'validation.json')
    assert c['selected']==[k for k in method.RULES if verdict('validation',k,val)['qualified']][:1]
    return c['selected']


def plan(phase):
    options = list(method.RULES) if phase=='validation' else chosen()
    if options:
        arms = [*options,'AVG']
        candidate = design(phase,arms)
        if phase=='validation':
            prev = O/'online_steps_v1/a001'
            assert read(prev/'validation_lock.json')['arms']==arms
            for k,current in candidate.items():
                ref = pd.read_parquet(prev/f'validation_{k}.parquet')
                if k=='scenarios':
                    for key in ('earliest','latest'):
                        ref[key] = ref[key].astype(candidate['evidence'].ready.dtype)
                pd.testing.assert_frame_equal(current,ref,check_exact=True)
            print('a001 equality on all inputs, clocks, predictions, votes and stock orders',flush=True)
        fixed.seal(phase,arms,candidate)
    else:
        save(OUT/'test_lock.json',dict(skipped=True))


def history():
    if chosen():
        assert read(OUT/'test_lock.json')['arms']==chosen()+['AVG']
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
        for k in ('verdict','diagnostics'):
            data[p+'_'+k] = read(OUT/f'{p}.json')[k]
    data['selected'] = winner
    for k in ('qualified','upgrade'):
        data[k] = [m for m in winner if all(data[p+'_verdict'][m][k] for p in phases)]
    for seed in SEEDS:
        assert all(sha(TRAJECTORY/f"{seed}_{r['step']:03d}.pt")==r['sha']
                   for r in read(OUT/f'fit_{seed}.json')['steps'])
    save(OUT/'summary.json',data)
    print('qualifies',data['qualified'],'upgrades',data['upgrade'],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = {'preflight':['ready.json']}
        for seed in SEEDS:
            steps[f'fit_{seed}'] = [f'fit_{seed}.json']
        steps.update(plan=['validation_lock.json','validation_allocation.parquet','validation_intents.parquet',
                        'validation_scenarios.parquet','validation_evidence.parquet'],
                     validation=['validation.json','choice.json','validation_weekly.parquet',
                         'validation_intervals.parquet','validation_years.parquet'],
                     conditional=['test_lock.json'],history=['test.json'],report=['summary.json'])
        publish(Path(__file__),sys.argv[2],inputs,steps,[*fixed.NEEDS,'direction_head_a001_history',
                    'bce_timing_a001_report','gaussian_direction_a001_history'],
                deps=fixed.deps()+[Path(m.__file__) for m in (method,mix,bridge,layer)],protocol=PROTOCOL)
    elif stage.startswith('fit_'):
        fit(int(stage.split('_')[1]))
    else:
        dict(preflight=preflight,plan=lambda:plan('validation'),validation=lambda:settle('validation'),
             conditional=lambda:plan('test'),history=history,report=report)[stage]()
