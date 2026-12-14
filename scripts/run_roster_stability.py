"""Independent SQUARE scores under paired removal of one token per side."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_scenarios as fixed
import hybrid_portfolio as book
import replacement_trial as trial
import roster_stability as model
import run_brier_switch as prior
from hybrid_persistent import ROOT,OUT,O,read,save,sha,publish

PROTOCOL = ROOT/'docs/research_20261214_roster_stability_protocol.md'
SRC = O/'matched_loss_v1/a001'
SEEDS = prior.SEEDS
ARMS = model.ARMS


def inputs():
    evidence = ROOT/'docs/evidence/20261214_matched_loss'
    for f in ['summary.json','receipts.json']:
        assert sha(evidence/f)==read(evidence/'archive.json')[f]
    assert sha(evidence/'summary.json')==sha(SRC/'summary.json')
    assert all(sha(Path(mod.__file__))==sha(SRC/'source'/Path(mod.__file__).name)
               for mod in [prior,prior.model,trial])
    return prior.inputs()+book.locked(SRC/'summary.json',SRC/'choice.json',SRC/'validation_scenarios.parquet',
            *(SRC/f'fit_{s}.json' for s in SEEDS))+[evidence/f for f in ('archive.json','receipts.json','summary.json')]


def specs():
    models = {}
    for seed in SEEDS:
        fits = SRC/f'fit_{seed}.json'
        assert sha(fits)==read(SRC/'choice.json')['files'][fits.name]
        m = read(fits)['SQUARE']
        assert m['seed']==seed and m['objective']=='SQUARE'
        assert len(m['trace'])==100 and 1+np.argmin(np.array(m['trace'])[:,1])==m['chosen']
        models[seed] = m
    return models


def summarize(phase,days):
    heads = specs()
    predictions = {}
    for seed,spec in heads.items():
        x = prior.current(phase,seed,days)
        full,loo = model.enumerate_scores(spec,x)
        z,r = model.naive(spec,x)
        np.testing.assert_allclose(loo,r,atol=1.e-11,rtol=0)
        np.testing.assert_allclose(full,z,atol=1.e-11,rtol=0)
        # Simultaneously invert the name order in both legs. Only deletion indices should permute.
        perm = [*reversed(range(40)),*reversed(range(40,50))]
        a,b = model.enumerate_scores(spec,x[:,perm])
        np.testing.assert_allclose(a,full,atol=1.e-11,rtol=0)
        np.testing.assert_allclose(b[:,::-1,::-1],loo,atol=1.e-11,rtol=0)
        predictions[seed] = full,loo
    raw = model.combine(predictions)
    assert raw['smallest'].min()>1.e-11 and abs(raw['score']).min()>1.e-11
    v = pd.DataFrame(raw,index=days).rename_axis('date')
    if phase=='validation':
        t = pd.read_parquet(SRC/'validation_scenarios.parquet')
        orig = t[t.arm=='SQUARE'].set_index('date')
        np.testing.assert_allclose(v.score,orig.score,atol=3.e-6,rtol=0)
        assert v.choose_long.equals(orig.choose_long)
    return v


def infer(phase,days,arms):
    s = summarize(phase,days)
    available = book.roster(phase)[1]
    assert days.equals(available.index[available])
    dates = available.index
    q,d = [s[key].reindex(dates,fill_value=0).to_numpy(dtype=float) for key in ('support','choose_long')]
    targets = model.allocation(q,d,available.values)
    # Verify sequential decisions by applying only today's available observations.
    for j in range(len(q)):
        prefix = model.allocation(q[:j+1],d[:j+1],available.values[:j+1])
        assert all(values[-1]==targets[k][j] for k,values in prefix.items())
    return pd.concat([s.assign(arm=k,long_target=targets[k][available.values]).reset_index()
                      for k in arms],ignore_index=True)


def preflight():
    inputs()
    active = book.roster('validation')[1]
    records = infer('validation',active.index[active],ARMS)
    assert len(records)==140*len(ARMS)
    save(OUT/'ready.json',dict(arms=ARMS,order_invariant=True,all_400_checked=True,prefix=True,
            steps={s:h['chosen'] for s,h in specs().items()},paths=fixed.review.check()))


def report():
    candidate.report(dict(objective='SQUARE',seeds=read(OUT/'ready.json')['steps']))
    report = read(OUT/'summary.json')
    report['deletions'] = {}
    for phase in fixed.PHASES if report['selected'] else ('validation',):
        z = pd.read_parquet(OUT/f'{phase}_scenarios.parquet').drop_duplicates('date')
        assert len(z)==(140 if phase=='validation' else 295)
        report['deletions'][phase] = dict(unstable=int(z.flips.gt(0).sum()),max_flips=int(z.flips.max()),
             majority_changes=int((z.support.gt(.5)!=z.choose_long).sum()),mean_flips=float(z.flips.mean()),
             min_abs=float(z.smallest.min()))
    save(OUT/'summary.json',report)


candidate = trial.Trial(ARMS,infer,[])
if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'],**trial.STEPS)
        modules = (trial,model,prior,prior.model)
        needs = fixed.NEEDS+['matched_loss_a001_report']
        publish(Path(__file__),sys.argv[2],inputs,steps,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(m.__file__) for m in modules])
    else:
        dict(preflight=preflight,plan=lambda:candidate.plan('validation'),
             validation=lambda:candidate.settle('validation'),conditional=lambda:candidate.plan('test'),
             history=lambda:candidate.settle('test'),report=report)[stage]()
