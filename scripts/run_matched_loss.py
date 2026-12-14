"""Evaluate new objectives at the exact original sample, seed and representation identities."""
from pathlib import Path
import sys

import numpy as np
import torch

import canonical_training as canonical
import legacy_training_check as trainer
import matched_objectives as loss
import replacement_trial as trial
import run_brier_switch as prior
import hybrid_portfolio as book
import hybrid_scenarios as fixed
from hybrid_persistent import O,ROOT,OUT,publish,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_matched_loss_protocol.md'
RECOVERY = ROOT/'docs/research_20261214_bce_retrain_null_recovery.md'
PROOF = O/'bce_retrain_null_v1/a002'
SEEDS = (42,43,44)
ARMS = loss.ARMS


def inputs():
    identity = read(PROOF/'identity.json')
    assert sum(q['n'] for q in identity.values())==435
    assert all(v['max_error']<2.e-5 and v['disagree']==0 for v in identity.values())
    assert all(row['errors']==dict(parameter=0.,trace=0.) for row in read(PROOF/'original.json'))
    return prior.inputs()+canonical.inputs()+[RECOVERY,PROOF/'identity.json',PROOF/'original.json',PROOF/'ready.json']


def canonical_data(seed):
    active = book.roster('validation')[1]
    tensors,mu,sd,mask = canonical.tensors(seed,active.index[active])
    labels = [trainer.signature(tensors[i]) for i in (1,2,4)]
    assert labels==read(PROOF/'ready.json')['labels']
    return tensors,mu,sd,mask


def preflight():
    inputs()
    assert read(PROOF/'ready.json')['samples']==1107
    checks = loss.self_check(OUT)
    assert max(read(prior.DATA/'dates.json')['train'])=='2017-12-15'
    # The fit consumes only raw vectors, independent labels and a validation calendar.
    for seed in SEEDS:
        tensors,mu,sd,mask = canonical_data(seed)
        x,y,w,vx,vy = tensors
        prior.model.validate(x,y,w,vx[mask],vy)
    save(OUT/'ready.json',dict(checks=checks,inputs=read(PROOF/'ready.json')['labels'],
                               paired=fixed.review.check(),arms=ARMS))


def fit(seed):
    tensors,mu,sd,mask = canonical_data(seed)
    output = {}
    for k in ARMS:
        path = OUT/f'{k}_{seed}.pt'
        fn = loss.Objective(k)
        cp = trainer.train(tensors,seed,path,divisor=473,mask=mask,objective=fn)
        assert cp['epoch']==100 and cp['step']==int(np.argmin(np.asarray(cp['trace'])[:,1]))+1
        assert all(torch.equal(cp['early'][p],cp['model'][p]) for p in ('proj.weight','proj.bias'))
        item = dict(arm='RESID',objective=k,seed=seed,chosen=cp['step'],score=cp['best'],
                    center=mu.tolist(),scale=sd.tolist(),trace=cp['trace'],checkpoint=sha(path),
                    params={p:v.tolist() for p,v in cp['selected'].items()})
        z = trainer.predict(cp,tensors[3])[0]
        assert abs(float(fn(torch.from_numpy(z)[mask],tensors[-1]).mean())-item['score'])<1.e-6
        output[k] = item
        print(seed,k,item['chosen'],item['score'],flush=True)
    save(OUT/f'fit_{seed}.json',output)


def specs():
    heads = {}
    for s in SEEDS:
        fits = read(OUT/f'fit_{s}.json')
        assert tuple(fits)==ARMS
        for k,item in fits.items():
            path = OUT/f'{k}_{s}.pt'
            assert sha(path)==item['checkpoint']
            cp = torch.load(path,weights_only=True,map_location='cpu')
            assert cp['trace']==item['trace'] and cp['epoch']==len(cp['trace'])==100
            assert cp['step']==item['chosen']==int(np.argmin(np.array(cp['trace'])[:,1]))+1
            assert item['score']==cp['trace'][cp['step']-1][1]
            assert cp['key'][-1][0]==item['objective']==k and cp['key'][0]==item['seed']==s
            assert all(torch.equal(t,torch.tensor(item['params'][p])) for p,t in cp['selected'].items())
        heads[s] = fits
    return heads


def infer(phase,days,arms):
    frames = prior.independent(phase,days,arms,specs())
    frames['long_target'] = frames.choose_long.astype(float)
    return frames


def report():
    heads = specs()
    candidate.report({k:{s:dict(step=heads[s][k]['chosen'],loss=heads[s][k]['score'])
                         for s in SEEDS} for k in ARMS})


candidate = trial.Trial(ARMS,infer,[f'fit_{s}.json' for s in SEEDS])
if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for s in SEEDS:
            steps[f'fit_{s}'] = [f'fit_{s}.json',*[f'{k}_{s}.pt' for k in ARMS]]
        steps.update(trial.STEPS)
        needs = fixed.NEEDS+['direction_head_a001_history','gaussian_direction_a001_history',
                              'bce_retrain_null_a002_original']
        modules = (canonical,trainer,loss,trial,prior,prior.model)
        publish(Path(__file__),sys.argv[2],inputs,steps,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(m.__file__) for m in modules])
    elif stage.startswith('fit_'):
        fit(int(stage.split('_')[1]))
    else:
        dict(preflight=preflight,plan=lambda:candidate.plan('validation'),
             validation=lambda:candidate.settle('validation'),conditional=lambda:candidate.plan('test'),
             history=lambda:candidate.settle('test'),report=report)[stage]()
