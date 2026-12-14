"""Paired restart comparison and separate all-vote candidate study."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import paired_head_audit as audit
import run_matched_loss as model
import hybrid_portfolio as book
import hybrid_scenarios as fixed
from hybrid_persistent import OUT,O,ROOT,publish,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_paired_heads_protocol.md'
OLD = O/'bce_retrain_null_v1/a002'
OTHER = O/'matched_loss_v1/a001'
SEEDS = model.SEEDS
TRAIN = model.trainer
TRIAL = model.trial
IDS = range(1,audit.N+1)


def name():
    q = read(OTHER/'choice.json')
    approved = [a for a in model.ARMS if q['verdict'][a]['compatible']] if 'verdict' in q else q['selected']
    assert approved==q['selected']==[a for a in model.ARMS if a in q['selected']]
    assert approved and all(sha(OTHER/f)==h for f,h in q['files'].items())
    return approved[0]


def previous():
    rows = read(OLD/'restarts.json')
    info = {(r['init'],r['encoder']):r for r in rows}
    assert len(rows)==len(info)==3*audit.N
    for i,s in info:
        q = info[i,s]
        assert q['group']=='fresh' and q['shuffle']==0 and q['init'] in IDS
        assert q['seed']==TRAIN.seed_for(i,s) and q['draw']==199+i
    return info


def old_path(i,s):
    return OLD/f'checkpoints/draw_{199+i:03d}_{s}.pt'


def inputs():
    files = model.inputs()
    for tag,src,extras in [('matched_loss',OTHER,['choice.json','validation.json','validation_weekly.parquet']),
                            ('bce_retrain_null',OLD,['restarts.json','signals.json',
                             *[f'{p}_{x}.parquet' for p in fixed.PHASES for x in ('signals','audit')]])]:
        folder = ROOT/('docs/evidence/20261214_'+tag)
        h = read(folder/'archive.json')
        for label in ['manifest.json','summary.json','receipts.json']:
            assert sha(folder/label)==h[label]
            files.append(folder/label)
        assert sha(src/'summary.json')==h['summary.json'] and sha(src/'manifest.json')==h['manifest.json']
        files.extend([src/'manifest.json',folder/'archive.json',ROOT/f'docs/research_20261214_{tag}_results.md'])
        files += book.locked(src/'summary.json',*(src/f for f in extras))
    for (i,s),q in previous().items():
        p = old_path(i,s)
        assert sha(p)==q['file']
        files.append(p)
    for filename in read(OTHER/'choice.json')['files']:
        files.append(OTHER/filename)
    print('paired validation preference',name(),flush=True)
    return files


def preflight():
    inputs()
    assert name() in model.ARMS
    save(OUT/'ready.json',dict(method=name(),n=audit.N,paths=fixed.review.check(),tests=model.loss.self_check(OUT)))


def checkpoint(i,s):
    return OUT/f'checkpoints/g{i:02d}_s{s}.pt'


def load(file):
    return torch.load(file,weights_only=True,map_location='cpu')


def fit(s):
    (OUT/'checkpoints').mkdir(exist_ok=True)
    method = read(OUT/'ready.json')['method']
    assert method==name()
    fn = model.loss.Objective(method)
    train,_,_,mask = model.canonical_data(s)
    rows = []
    for i in IDS:
        seed = TRAIN.seed_for(i,s)
        f = checkpoint(i,s)
        cp = TRAIN.train(train,seed,f,divisor=473,mask=mask,objective=fn)
        assert cp['epoch']==len(cp['trace'])==100
        assert cp['step']==1+int(np.argmin(np.asarray(cp['trace'])[:,1]))
        assert cp['best']==cp['trace'][cp['step']-1][1]
        assert all(torch.equal(cp['early'][x],cp['model'][x]) for x in ('proj.weight','proj.bias'))
        rows.append(dict(init=i,encoder=s,seed=seed,method=method,step=cp['step'],loss=cp['best'],sha=sha(f)))
        print('fit complete',i,s,method,cp['step'],flush=True)
    save(OUT/f'fit_{s}.json',rows)


def rows():
    info = [v for s in SEEDS for v in read(OUT/f'fit_{s}.json')]
    assert [(v['init'],v['encoder']) for v in info]==[(i,s) for s in SEEDS for i in IDS]
    return info


def predict(phase,days):
    predictions = np.zeros((len(SEEDS),audit.N,len(days)),np.float32)
    by_key = {(q['init'],q['encoder']):q for q in rows()}
    method = read(OUT/'ready.json')['method']
    for j,s in enumerate(SEEDS):
        _,mu,sd,_ = model.canonical_data(s)
        x = (model.prior.current(phase,s,days)-mu)/sd
        for i in IDS:
            q = by_key[i,s]
            path = checkpoint(i,s)
            assert q['sha']==sha(path) and q['method']==method
            cp = load(path)
            assert cp['key'][0]==q['seed']==TRAIN.seed_for(i,s) and cp['key'][-1][0]==method
            assert cp['step']==q['step'] and cp['best']==q['loss']
            z = TRAIN.predict(cp,x)[0]
            if i==1:
                np.testing.assert_allclose(z[:17],TRAIN.predict(cp,x[:17])[0],atol=1.e-6,rtol=0.)
            predictions[j,i-1] = z
    return predictions.mean(0)


def infer(phase,days,arms):
    z = predict(phase,days)
    fields = audit.fields(z)
    count = (z>0.).sum(0)
    return pd.concat([pd.DataFrame(dict(date=days,arm=k,score=fields[k][0],long_target=fields[k][1],
                       count=count,dispersion=z.std(0),mean=z.mean(0))) for k in arms],ignore_index=True)


def contrast(phase):
    # This diagnostic is downstream of all economic choices, including the optional history gate.
    assert (OUT/'test.json').is_file()
    selected = read(OUT/'choice.json')['selected']
    if not selected:
        assert read(OUT/'test.json')['skipped'] and not (OUT/'test_weekly.parquet').is_file()
    fresh = previous()
    for i in IDS:
        for s in SEEDS:
            a,b = load(old_path(i,s)),load(checkpoint(i,s))
            assert a['key']==b['key'][:-1] and a['key'][0]==fresh[i,s]['seed']
            assert all(torch.equal(v,b['initial'][k]) for k,v in a['initial'].items())
    active = book.roster(phase)[1]
    days = active.index[active]
    meta, = [v for v in read(OLD/'signals.json')['phases'] if v['phase']==phase]
    assert meta['dates']==days.strftime('%Y-%m-%d').tolist()
    def source(key):
        p = OLD/f'{phase}_{key}.parquet'
        g = pd.read_parquet(p)
        return g[g.slot.eq('selected')&g.group.eq('fresh')].sort_values('init')
    g = source('signals')
    assert g.init.tolist()==list(IDS)
    old = np.stack([np.fromstring(val,sep=',') for val in g.logits])
    new = predict(phase,days)
    stats = audit.audit(phase,old,new,source('audit'))
    scores = pd.DataFrame(new.T,columns=[f'g{i}' for i in IDS]).assign(date=days)
    save(OUT/f'{phase}_raw.parquet',scores)
    save(OUT/f'{phase}_pairs.parquet',stats)
    save(OUT/f'{phase}_pairs.json',dict(scores=sha(OUT/f'{phase}_raw.parquet'),
             comparisons=sha(OUT/f'{phase}_pairs.parquet'),aligned=len(fresh)))
    print(phase,len(stats),'paired comparisons, initial values identical',flush=True)


def report():
    data = []
    for phase in fixed.PHASES:
        meta = read(OUT/f'{phase}_pairs.json')
        assert meta['aligned']==117 and meta['scores']==sha(OUT/f'{phase}_raw.parquet')
        assert meta['comparisons']==sha(OUT/f'{phase}_pairs.parquet')
        data.append(pd.read_parquet(OUT/f'{phase}_pairs.parquet'))
    paired = audit.aggregate(pd.concat(data,ignore_index=True))
    candidate.report(dict(method=name(),fits=rows(),paired=paired))
    print('paired stability',paired['stable'],flush=True)


candidate = TRIAL.Trial(audit.METHODS,infer,[f'fit_{s}.json' for s in SEEDS])

if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for s in SEEDS:
            steps[f'fit_{s}'] = [f'fit_{s}.json',*[str(checkpoint(i,s).relative_to(OUT)) for i in IDS]]
        steps.update({k:v for k,v in TRIAL.STEPS.items() if k!='report'})
        for p in fixed.PHASES:
            steps['contrast_'+p] = [f'{p}_pairs.json',f'{p}_pairs.parquet',f'{p}_raw.parquet']
        steps['report'] = ['summary.json']
        libs = [model,model.canonical,TRAIN,model.loss,TRIAL,model.prior,model.prior.model,audit]
        publish(Path(__file__),sys.argv[2],inputs,steps,fixed.NEEDS+['bce_retrain_null_a002_report','matched_loss_a001_report'],
                deps=fixed.deps()+[Path(m.__file__) for m in libs],protocol=PROTOCOL)
    elif stage.startswith('fit_'):
        fit(int(stage.split('_')[1]))
    elif stage.startswith('contrast_'):
        contrast(stage.split('_')[1])
    else:
        dict(preflight=preflight,plan=lambda:candidate.plan('validation'),
             validation=lambda:candidate.settle('validation'),conditional=lambda:candidate.plan('test'),
             history=lambda:candidate.settle('test'),report=report)[stage]()
