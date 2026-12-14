"""Causal member return ranks on the full unselected ROOT training paths."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch

import root_step_policy as policy
import root_choices as choices
import run_matched_loss as matched
from hybrid_persistent import ROOT,O,OUT,publish,read,sha,save

book,fixed,refs = choices.book,choices.fixed,choices.REFS
SEEDS,ARMS = policy.SEEDS,policy.ARMS
PROTOCOL = ROOT/'docs/research_20261214_root_steps_protocol.md'
SOURCE = O/'matched_loss_v1/a001'
CHECKPOINTS = OUT/'steps'
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


ORIGINAL = O/'root_steps_v1/a001'
EVIDENCE = ROOT/'docs/evidence/20261214_root_steps_recovery/a001.json'
RECOVERY = ROOT/'docs/research_20261214_root_steps_recovery.md'


def recovery_inputs():
    assert sha(EVIDENCE)=='620b054ca3106848911f3fd9d513cdf94874cb9e39a0bfbbeedc7eefa62b150d'
    receipts = read(EVIDENCE)
    assert receipts['jobs_hash']==sha(ORIGINAL/'jobs.json')
    assert receipts['manifest']==sha(ORIGINAL/'manifest.json')
    for name,sig in read(ORIGINAL/'manifest.json')['files'].items():
        assert sha(Path(name))==sig
    files = [RECOVERY,EVIDENCE,ORIGINAL/'jobs.json',ORIGINAL/'manifest.json']
    for item in receipts['receipts'].values():
        if item['state']['state']=='done':
            for k,h in item['outputs'].items():
                assert sha(ORIGINAL/k)==h
                files.append(ORIGINAL/k)
    lock = ORIGINAL/'validation_lock.json'
    assert sha(lock)=='7369b4603f7712dc22e220d301624ed20b0afc27b1b5051bc5353c4e333a6450'
    assert all(sha(ORIGINAL/k)==h for k,h in read(lock)['files'].items())
    assert sha(ORIGINAL/'validation_members.parquet')=='6ae96d340c192174645ebd2fb093892aee164d50e52d8f0296268ba0fe0e2e9b'
    assert sha(ORIGINAL/'validation_weekly.parquet')=='5f83d01eb5ddab8a744ad4d10c949ffe252adf961ba2c041a6f2c572a9282bce'
    assert sha(ORIGINAL/'validation_intervals.parquet')=='6df6c9fe1326c51a4ee0af0939718e6c6fbc4160a5d9b67c1821c6b56dac0e5c'
    assert sha(ORIGINAL/'validation_years.parquet')=='e850af87a4bc39d7398091bb4f29de4e2a096e0aafbe6dfd3fba21402d0b6b48'
    for s in SEEDS:
        fit = read(ORIGINAL/f'fit_{s}.json')
        assert len(fit['trace'])==100
        for rec in fit['trace']:
            path = ORIGINAL/f"steps/{s}_{rec['step']:03d}.pt"
            assert sha(path)==rec['sha'] and rec==read(path.with_suffix('.json'))
            files.extend([path,path.with_suffix('.json')])
    return files+list(ORIGINAL.glob('validation_*.parquet'))


def recover():
    import shutil
    CHECKPOINTS.mkdir(exist_ok=True)
    files = list((ORIGINAL/'steps').glob('*.pt'))+list((ORIGINAL/'steps').glob('*.json'))
    assert len(files)==600
    files += [ORIGINAL/f'fit_{s}.json' for s in SEEDS]
    files += [ORIGINAL/'validation_shadow.json',ORIGINAL/'validation_members.parquet',
              ORIGINAL/'validation_lock.json',*[ORIGINAL/n for n in read(ORIGINAL/'validation_lock.json')['files']]]
    for path in files:
        out = OUT/path.relative_to(ORIGINAL)
        if not out.exists():
            tmp = out.with_suffix('.copy')
            shutil.copyfile(path,tmp)
            assert sha(tmp)==sha(path)
            tmp.replace(out)
        assert sha(out)==sha(path)
    for s in SEEDS:
        assert sha(ORIGINAL/'source/root_step_policy.py')==sha(Path(policy.__file__))
        spec = read(OUT/f'fit_{s}.json')
        tensors,_,_,_ = matched.canonical_data(s)
        # All checkpoints exist. This restores optimizer + RNG and validates the hash chain, with no updates.
        assert policy.fit(CHECKPOINTS,s,tensors[:3])==spec['trace']
    save(OUT/'restored.json',dict(copied=len(files),trained=0,original=sha(EVIDENCE)))
    print('restored 300 checkpoints, shadow accounts and validation target lock',flush=True)


def inputs():
    paths = matched.inputs()+choices.inputs()+recovery_inputs()
    paths += choices.audit.signed('matched_loss',[f'fit_{s}.json' for s in SEEDS])
    for s in SEEDS:
        path = SOURCE/f'ROOT_{s}.pt'
        assert sha(path)==read(SOURCE/f'fit_{s}.json')['ROOT']['checkpoint']
        paths.append(path)
    return paths+[ROOT/f'docs/research_20261214_{tag}_results.md' for tag in ('matched_loss','plain_guard','plain_kit')]


def preflight():
    inputs()
    assert policy.self_check(OUT/'preflight')
    x = np.tile([1.,1.,-1.,0.],(4,75))*.01
    v = policy.weights(x,[0])
    np.testing.assert_allclose(v[:4]*300,[1.25,1.25,.625,.875],rtol=0,atol=1.e-12)
    assert np.array_equal(policy.weights(x*0.,[1,2]),np.full(300,1./300.))
    assert max(read(matched.prior.DATA/'dates.json')['train'])=='2017-12-15'
    p,r,_ = choices.decode('validation')
    t = book.Tape(pd.read_parquet(book.frame_path('validation')),p.index)
    _,prior = choices.identity('validation',t,p,r)
    save(OUT/'ready.json',dict(resume=True,training=473,augmented=634,identity=prior,arms=ARMS,
                               paths=fixed.review.check()))


def fit(seed):
    tensors,mu,sd,_ = matched.canonical_data(seed)
    assert tuple(tensors[0].shape)==(1107,50,129)
    trace = policy.fit(CHECKPOINTS,seed,tensors[:3])
    # Only after ALL 100 updates: verify identity. No validation loss affects any update.
    ref = read(SOURCE/f'fit_{seed}.json')['ROOT']
    assert ref['center']==mu.tolist() and ref['scale']==sd.tolist()
    assert [r['loss'] for r in trace]==[r[0] for r in ref['trace']]
    old = torch.load(SOURCE/f'ROOT_{seed}.pt',weights_only=True,map_location='cpu')
    for n,label in ((10,'early'),(ref['chosen'],'selected'),(100,'model')):
        state = policy.restore(CHECKPOINTS/f'{seed}_{n:03d}.pt',trace[n-1])
        assert all(torch.equal(v,old[label][key]) for key,v in state['model'].items())
    save(OUT/f'fit_{seed}.json',dict(seed=seed,center=mu.tolist(),scale=sd.tolist(),trace=trace,
                                      checked=[10,ref['chosen'],100],max_trace_error=0.,max_weight_error=0.))
    print('sealed all 100 updates, optimizer and RNG',seed,flush=True)


def packed(a):
    return [json.dumps(r.tolist(),allow_nan=False,separators=(',',':')) for r in a]


def shadow(phase):
    assert phase=='validation' or chosen()
    panel,roster,vectors = choices.decode(phase)
    active = panel.active
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),panel.index)
    c = policy.clocks.clock(t.raw,active)
    z = np.zeros((len(c),300))
    for j,s in enumerate(SEEDS):
        np.testing.assert_array_equal(vectors[s],matched.prior.current(phase,s,active.index[active]).numpy())
        z[active.to_numpy(),j*100:(j+1)*100] = policy.predictions(
              CHECKPOINTS,read(OUT/f'fit_{s}.json'),vectors[s])
    # Original identities must match before any new portfolio is run.
    ref,errors = choices.identity(phase,t,panel,roster)
    checked = [100*j+read(OUT/f'fit_{s}.json')['checked'][1]-1 for j,s in enumerate(SEEDS)]
    score = z[active.to_numpy()][:,checked].mean(1)
    np.testing.assert_allclose(score,ref.score,rtol=0,atol=2.e-5)
    np.testing.assert_array_equal(score>0,ref.main_long)
    errors['score'] = float(np.max(np.abs(score-ref.score)))
    def dense(key):
        a = book.decision(key,active,panel[key],'tail')
        return t.dense(choices.orders(roster,a))
    up,down = dense('up'),dense('down')
    net = np.empty_like(z)
    paths = {}
    for j,signal in enumerate(z.T>0):
        key = signal.tobytes()
        if key not in paths:
            targets = np.where(signal[:,None,None],up,down)
            result = t.replay(targets,*book.COSTS[0])
            paths[key] = result.net.to_numpy()
        net[:,j] = paths[key]
    assert np.isfinite(net).all() and not net[~active.to_numpy()].any()
    c['scores'] = packed(z)
    c['shadow'] = packed(net)
    c['up'] = panel.up
    c['down'] = panel.down
    dest = OUT/f'{phase}_members.parquet'
    save(dest,c.rename_axis('date').reset_index())
    save(OUT/f'{phase}_shadow.json',dict(distinct=len(paths),identity=errors,files={dest.name:sha(dest)}))
    print('member ledgers',phase,len(paths),'distinct',flush=True)


def evidence(phase):
    c,first = [],0
    for p in fixed.PHASES:
        f = OUT/f'{p}_members.parquet'
        assert sha(f)==read(OUT/f'{p}_shadow.json')['files'][f.name]
        c.append(pd.read_parquet(f).set_index('date'))
        if p==phase:
            break
        first += len(c[-1])
    d = pd.concat(c)
    assert d.index.is_unique and d.index.is_monotonic_increasing and d.ready.is_monotonic_increasing
    scores = np.asarray([json.loads(a) for a in d.pop('scores')])
    net = np.asarray([json.loads(a) for a in d.pop('shadow')])
    assert scores.shape==net.shape==(len(d),300)
    return first,d,scores,net


def design(phase,arms):
    expected = list(ARMS) if phase=='validation' else chosen()
    assert arms==expected
    first,clock,z,net = evidence(phase)
    panel,roster,_ = choices.decode(phase)
    assert panel.index.equals(clock.index[first:])
    for k in ('active','up','down'):
        np.testing.assert_array_equal(panel[k],clock[k].iloc[first:])
    plans,scenarios = [],[]
    for k in arms:
        f = policy.record(z,net,clock,k,first)
        prefix = first+67
        before = policy.record(z[:prefix],net[:prefix],clock.iloc[:prefix],k,first)
        pd.testing.assert_frame_equal(f.iloc[:len(before)],before,check_exact=True)
        a = choices.choice(panel,k,f.set_index('date').main_long)
        l = a.long_target[panel.active.to_numpy()].to_numpy()
        f['hedge'] = np.minimum(l,1.-l)
        plans.append(a)
        scenarios.append(f)
    return choices.assemble(phase,panel,roster,plans,scenarios)


def select(data):
    return ['FLAT']+[k for k in ARMS[1:] if matched.prior.decision('validation',k,data)['compatible']]


def chosen():
    meta = read(OUT/'choice.json')
    assert all(sha(OUT/k)==v for k,v in meta['files'].items())
    assert meta['selected']==select(read(OUT/'validation.json'))
    return meta['selected']


def plan(phase):
    arms = list(ARMS) if phase=='validation' else chosen()
    fixed.seal(phase,arms,design(phase,arms))


def settle(phase):
    arms,data = fixed.check_lock(phase,design)
    pairs = [(k,v) for a in arms for k in (a,'MATCH_'+a) for v in refs]
    pairs += [(a,'MATCH_'+a) for a in arms]+[(a,'FLAT') for a in arms if a!='FLAT']
    result = fixed.replay(phase,data,refs,pairs)
    ledger = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
    result['verdict'] = {}
    result['diagnostics'] = {}
    for k,z in data['scenarios'].groupby('arm',sort=False):
        tests = matched.prior.decision(phase,k,result)
        vs = {b:choices.incremental(phase,result,k,b) for b in ('FLAT','SPLIT')}
        result['verdict'][k] = dict(**tests,comparisons=vs)
        effects = {b:choices.effects(ledger,k,b) for b in ('FLAT','SPLIT')}
        age = (z.decision-z.latest).dt.total_seconds()/86400.
        if z.n.max()>0:
            assert age.min()>0
        result['diagnostics'][k] = dict(effects=effects,short=int((~z.main_long).sum()),
            covered=int((z.n>0).sum()),sample=len(z),min_age=float(age.min()) if z.n.max()>0 else None,
            effective=float(z.effective.mean()),mean_step=float(z.mean_step.mean()),
            initial=int(z.n.iloc[0]),seed=[float(z[f'w{s}'].mean()) for s in SEEDS],
            epochs=[float(z[f'step{s}'].mean()) for s in SEEDS])
    if phase=='validation':
        for old in ORIGINAL.glob('validation_*.parquet'):
            pd.testing.assert_frame_equal(pd.read_parquet(old),pd.read_parquet(OUT/old.name),check_exact=True)
        print('all a001 validation parquet data are unchanged',flush=True)
    save(OUT/f'{phase}.json',result)
    if phase=='validation':
        files = [f'fit_{s}.json' for s in SEEDS]+['validation_lock.json','validation.json',
                'validation_shadow.json','validation_members.parquet','validation_weekly.parquet']
        save(OUT/'choice.json',dict(selected=select(result),files={k:sha(OUT/k) for k in files}))
        print('approved comparison and eligible arms',chosen(),flush=True)


def report():
    data = fixed.gather(fixed.PHASES)
    selected = data['selected'] = chosen()
    by_phase = {}
    for p in fixed.PHASES:
        q = read(OUT/f'{p}.json')
        data[p+'_shadow'] = read(OUT/f'{p}_shadow.json')
        for k in ('verdict','diagnostics'):
            data[p+'_'+k] = q[k]
        by_phase[p] = q['verdict']
    for key in ('compatible','improved'):
        data[key] = [k for k in selected if all(m[k][key] for m in by_phase.values())]
    data['rotation'] = [k for k in selected if k!='FLAT' and
            all(m[k]['comparisons']['FLAT']['passed'] for m in by_phase.values())]
    data['over_split'] = [k for k in data['rotation'] if
            all(m[k]['comparisons']['SPLIT']['passed'] for m in by_phase.values())]
    for seed in SEEDS:
        for rec in read(OUT/f'fit_{seed}.json')['trace']:
            p = CHECKPOINTS/f"{seed}_{rec['step']:03d}.pt"
            assert sha(p)==rec['sha'] and rec==read(p.with_suffix('.json'))
            for f in (p,p.with_suffix('.json')):
                data['files'][str(f.relative_to(OUT))] = sha(f)
    save(OUT/'summary.json',data)
    print('compatible',data['compatible'],'improved',data['improved'],'rotation',data['rotation'],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        assert sys.argv[2]=='a002'
        steps['recover'] = ['restored.json','validation_shadow.json','validation_lock.json',
                            'validation_members.parquet',*[f'fit_{s}.json' for s in SEEDS]]
        for p in fixed.PHASES:
            steps[f'shadow_{p}'] = [f'{p}_members.parquet',f'{p}_shadow.json']
            steps[f'plan_{p}'] = [f'{p}_lock.json',*[f'{p}_{f}.parquet' for f in ('intents','scenarios','allocation')]]
            steps[f'settle_{p}'] = [f'{p}.json',*[f'{p}_{f}.parquet' for f in ('weekly','intervals','years')]]
            if p=='validation':
                steps[f'settle_{p}'].append('choice.json')
        steps['report'] = ['summary.json']
        for k in ('shadow_validation','plan_validation'):
            steps.pop(k)
        modules = (policy,policy.clocks,choices,choices.slim,choices.audit,matched,matched.canonical,matched.trainer,
                   matched.loss,matched.trial,matched.prior,matched.prior.model)
        publish(Path(__file__),sys.argv[2],inputs,steps,[*fixed.NEEDS,'root_steps_a001_plan_validation','matched_loss_a001_report',
                'root_kit_a001_report','plain_guard_a001_report','plain_kit_a001_report'],
                deps=fixed.deps()+[Path(m.__file__) for m in modules],protocol=PROTOCOL)
    elif stage.startswith('fit_'):
        fit(int(stage.split('_')[1]))
    elif '_' in stage:
        action,p = stage.split('_')
        dict(shadow=shadow,plan=plan,settle=settle)[action](p)
    else:
        dict(preflight=preflight,recover=recover,report=report)[stage]()
