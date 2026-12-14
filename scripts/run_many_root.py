"""Unselected restarts as both a paired experiment and a complete account."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import many_root as m
import root_admission as gate
import legacy_training_check as trainer
from hybrid_persistent import ROOT,OUT,O,publish,read,save,sha

c,fixed = m.c,m.c.fixed
PROTOCOL = ROOT/'docs/research_20261214_many_root_protocol.md'
SOURCE = O/'matched_loss_v1/a001'
SEEDS = (42,43,44)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def inputs():
    files = c.inputs()+fixed.inputs()
    files += c.audit.signed('root_pairs',['frozen.json','comparisons.parquet','test_scores.parquet','validation_scores.parquet'])
    files += c.audit.signed('matched_loss',[f'fit_{s}.json' for s in SEEDS])
    for s in SEEDS:
        p = SOURCE/f'ROOT_{s}.pt'
        assert sha(p)==read(SOURCE/f'fit_{s}.json')['ROOT']['checkpoint']
        files.append(p)
    for p in fixed.PHASES:
        files += m.book.sources(p)
    return files+[ROOT/f'docs/research_20261214_{tag}_results.md' for tag in ('matched_loss','root_pairs','plain_guard')]


def preflight():
    inputs()
    sample = pd.DataFrame([dict(init=i,fee=f,bp=1. if i<=26 else -.1)
                           for i in m.IDS for f in (10,30)])
    assert m.criteria(sample,['bp'])['passed']
    sample.loc[(sample.init==26)&(sample.fee==30),'bp'] = 0.
    assert not m.criteria(sample,['bp'])['passed']
    save(OUT/'ready.json',dict(arms=m.ARMS,paths=fixed.review.check(),ids=m.IDS,slots=m.SLOTS))


def fixed_heads(x):
    last,selected = [],[]
    for s in SEEDS:
        fit = read(SOURCE/f'fit_{s}.json')['ROOT']
        p = SOURCE/f'ROOT_{s}.pt'
        assert sha(p)==fit['checkpoint']
        cp = torch.load(p,weights_only=True,map_location='cpu')
        raw = (torch.tensor(x[s])-torch.tensor(fit['center']))/torch.tensor(fit['scale'])
        output = trainer.predict(cp,raw)
        selected.append(output[0])
        last.append(output[3])
    return np.stack(last).astype(float),np.stack(selected).astype(float)


def design(phase,arms):
    panel,roster,features = c.decode(phase)
    dates = panel.index[panel.active]
    plans,details = [],[]
    for arm in arms:
        if arm=='FINAL3':
            stack,check = fixed_heads(features)
            prior = c.reference(phase,'scenarios').set_index('date')
            assert prior.index.equals(dates)
            np.testing.assert_array_equal(check.mean(0)>0.,prior.main_long)
            np.testing.assert_allclose(check.mean(0),prior.score,atol=2.e-5,rtol=0.)
        else:
            slot = {'MEAN100':'last','MEANSEL':'selected'}[arm]
            stack = m.scores(phase,slot,dates)
        z = stack.mean(0)
        signal = pd.Series(z>0.,index=dates)
        a = c.choice(panel,arm,signal)
        plans.append(a)
        l = a.long_target[panel.active.to_numpy()].to_numpy()
        details.append(pd.DataFrame(dict(date=dates,arm=arm,score=z,main_long=z>0.,long_target=l,
            hedge=np.minimum(l,1.-l),positive=(stack>0.).sum(0),groups=len(stack))))
    return c.assemble(phase,panel,roster,plans,details)


def diagnose(arm,data,ledger):
    g = data['scenarios']
    z = g[g.arm.eq(arm)]
    return dict(short=int((~z.main_long).sum()),fraction_positive=float((z.positive/z.groups).mean()),
                effects=c.effects(ledger,arm,'SPLIT'))


def report():
    details = study.collect()
    tables = []
    for phase in fixed.PHASES:
        for slot in m.SLOTS:
            name = f'{phase}_audit_{slot}'
            path = OUT/(name+'.parquet')
            assert sha(path)==read(OUT/(name+'.json'))['digest']
            tables.append(pd.read_parquet(path))
    data = pd.concat(tables,ignore_index=True)
    results,deltas = m.summary(data)
    save(OUT/'matched.parquet',data)
    save(OUT/'differences.parquet',deltas)
    details['mechanism'] = results
    details['files'] = fixed.stamp()
    save(OUT/'summary.json',details)
    print('compatible',details['compatible'],'increment',details['increment'],'both',results['both'],flush=True)


study = gate.Gate(m.ARMS,design,['ready.json'],diagnose)
if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'],**study.steps())
        for phase in fixed.PHASES:
            for slot in m.SLOTS:
                key = f'{phase}_audit_{slot}'
                steps[key] = [key+'.parquet',key+'.json']
        steps['report'] = ['summary.json','matched.parquet','differences.parquet']
        publish(Path(__file__),sys.argv[2],inputs,steps,[*fixed.NEEDS,'matched_loss_a001_report',
                'root_pairs_a001_report','plain_guard_a001_report','root_kit_a001_report'],
                deps=fixed.deps()+gate.DEPS+[Path(k.__file__) for k in (m,m.audit,trainer)],protocol=PROTOCOL)
    elif '_audit_' in stage:
        p,slot = stage.split('_audit_')
        path = OUT/(stage+'.parquet')
        save(path,m.diagnose(p,slot))
        save(OUT/(stage+'.json'),dict(digest=sha(path)))
    elif stage in study.steps():
        study.execute(stage)
    else:
        dict(preflight=preflight,report=report)[stage]()
