"""Deterministic replacements trained only on the original dated stock inputs and sign labels."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import convex_readout as model
import canonical_training as canonical
import legacy_training_check as trainer
import run_brier_switch as prior
import replacement_trial as trial
from hybrid_persistent import O,ROOT,OUT,read,save,sha,publish

PROTOCOL = ROOT/'docs/research_20261214_convex_head_protocol.md'
PROOF = O/'bce_retrain_null_v1/a002'
SEEDS,ARMS,fixed = prior.SEEDS,model.ARMS,prior.fixed
torch.set_num_threads(4)


def inputs():
    paths = canonical.inputs()+prior.inputs()
    signed = ROOT/'docs/evidence/20261214_bce_retrain_null'
    ready = PROOF/'ready.json'
    assert sha(ready)==sha(signed/'ready.json')==read(signed/'archive.json')['ready.json']
    return paths+[ready,signed/'ready.json',signed/'archive.json',ROOT/'tests/test_convex_readout.py',
                 *[ROOT/f'docs/research_20261214_{tag}_results.md' for tag in
                       ('root_cross','bce_retrain_null','linear_margin','matched_loss')]]


def population(seed):
    order,w,_,rows = canonical.population()
    with np.load(prior.file(seed),allow_pickle=False) as dataset:
        x = dataset['aug_x'][order]
        y = (dataset['aug_y'][order]>0).astype(np.float32)
        np.testing.assert_array_equal(x[rows[:,0]],dataset['base'])
    labels = [trainer.signature(torch.from_numpy(y)),trainer.signature(w)]
    assert labels==read(PROOF/'ready.json')['labels'][:2]
    assert x.shape==(1107,50,129) and len(y)==1107
    # Recover exact nominal weights. The archived torch copy is float32.
    weights = np.zeros(len(order))
    for row in rows:
        alt = row[1:][row[1:]>=0]
        weights[row[0]] = .95 if len(alt) else 1.
        if len(alt):
            weights[alt] = .05/len(alt)
    np.testing.assert_array_equal(weights.astype(np.float32),w.numpy())
    np.testing.assert_allclose(np.where(rows>=0,weights[rows],0.).sum(1),1.,atol=1.e-12,rtol=0.)
    return model.means(x),2.*y-1.,weights


def preflight():
    inputs()
    d = read(prior.DATA/'dates.json')['train']
    assert len(d)==473 and min(d)=='2001-11-23' and max(d)=='2017-12-15'
    assert len(canonical.population()[0])==1107
    save(OUT/'ready.json',dict(arms=ARMS,samples=1107,weeks=473,paired=fixed.review.check(),
                               labels=read(PROOF/'ready.json')['labels'][:2]))


def fit(seed):
    x,t,w = population(seed)
    rec = model.fit(x,t,w)
    rec['checks']['rotation'] = model.rotation_check(x,t,w,rec)
    rec['seed'] = seed
    rec['data'] = [trainer.signature(torch.from_numpy(q)) for q in (x,t,w)]
    save(OUT/f'fit_{seed}.json',rec)
    print(seed,rec['checks'],flush=True)


def infer(phase,days,arms):
    obs = {s:prior.current(phase,s,days).numpy() for s in SEEDS}
    fits = {s:read(OUT/f'fit_{s}.json') for s in SEEDS}
    frames = []
    indices = np.r_[np.arange(40)[::-1],np.arange(40,50)[::-1]]
    for k in arms:
        result = pd.DataFrame(index=days)
        all_contrib = np.zeros((len(days),50))
        for s in SEEDS:
            f,x = fits[s],obs[s]
            assert f['seed']==s
            score,ex = model.explain(f,k,x)
            short,part = model.explain(f,k,x[:19,indices])
            np.testing.assert_allclose(short,score[:19],rtol=0.,atol=model.TOL)
            np.testing.assert_allclose(part,ex[:19,indices],rtol=0.,atol=model.TOL)
            result[f'score_{s}'] = score
            result[f'long_{s}'] = ex[:,:40].sum(1)
            result[f'short_{s}'] = ex[:,40:].sum(1)
            result[f'bias_{s}'] = f[k]['bias']
            all_contrib += ex/len(SEEDS)
        for field in ('long','short','bias','score'):
            result[field] = result[[f'{field}_{s}' for s in SEEDS]].mean(1)
        expanded = all_contrib.sum(1)+result.bias.to_numpy()
        np.testing.assert_allclose(expanded,result.score,atol=model.TOL,rtol=0.)
        np.testing.assert_array_equal(expanded>0.,result.score.gt(0.))
        result = pd.concat([result,pd.DataFrame(all_contrib,index=days,
                              columns=[f'contribution_{j+1}' for j in range(50)])],axis=1)
        result['arm'] = k
        result['long_target'] = result.score.gt(0.).astype(float)
        frames.append(result.rename_axis('date').reset_index())
    return pd.concat(frames,ignore_index=True)


def report():
    checks = {}
    for s in SEEDS:
        fit_ = read(OUT/f'fit_{s}.json')
        assert fit_['seed']==s and fit_['data']==[trainer.signature(torch.from_numpy(q)) for q in population(s)]
        checks[s] = fit_['checks']
    candidate.report(dict(checks=checks,arms=ARMS,validation_used=False))


candidate = trial.Trial(ARMS,infer,[f'fit_{s}.json' for s in SEEDS])
if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        steps.update({f'fit_{s}':[f'fit_{s}.json'] for s in SEEDS})
        steps.update(trial.STEPS)
        deps = fixed.deps()+[Path(m.__file__) for m in (canonical,trainer,model,trial,prior,prior.model)]
        publish(Path(__file__),sys.argv[2],inputs,steps,[*fixed.NEEDS,'root_cross_a001_report',
            'matched_loss_a001_report','bce_retrain_null_a002_original','direction_head_a001_history',
            'gaussian_direction_a001_history'],protocol=PROTOCOL,deps=deps)
    elif stage.startswith('fit_'):
        fit(int(stage.split('_')[1]))
    else:
        dict(preflight=preflight,plan=lambda:candidate.plan('validation'),
             validation=lambda:candidate.settle('validation'),conditional=lambda:candidate.plan('test'),
             history=lambda:candidate.settle('test'),report=report)[stage]()
