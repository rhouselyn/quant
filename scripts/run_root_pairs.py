"""39 matched initializations, two label schedules and two fixed checkpoint rules."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import root_evidence as review
import run_matched_loss as model
import hybrid_portfolio as book
import hybrid_scenarios as fixed
from hybrid_persistent import OUT,O,ROOT,publish,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_root_pairs_protocol.md'
OLD = O/'bce_retrain_null_v1/a002'
NEW = O/'matched_loss_v1/a001'
SEEDS = model.SEEDS
TRAIN = model.trainer
GROUPS = review.FAMILIES
SLOTS = review.SLOTS
IDS = review.IDS
SHARDS = {f'fit_{s}_{j}':(s,IDS[13*j:13*j+13]) for s in SEEDS for j in range(3)}


def baseline():
    expected = {}
    for family,name in zip(GROUPS,('restarts','matched'),strict=True):
        for row in read(OLD/f'{name}.json'):
            k,s = row['init'],row['encoder']
            assert row['group']==family and (k,s) in [(i,n) for i in IDS for n in SEEDS]
            assert row['shuffle']==(0 if family=='fresh' else k)
            assert row['seed']==TRAIN.seed_for(k,s)
            assert row['draw']==(199 if family=='fresh' else 238)+k
            expected[family,k,s] = row
    assert len(expected)==234
    return expected


def old_file(row):
    p = OLD/f"checkpoints/draw_{row['draw']:03d}_{row['encoder']}.pt"
    assert sha(p)==row['file']
    return p


def path(family,i,s):
    return OUT/f'fits/{family}_{i:02d}_{s}.pt'


def inputs():
    files = model.inputs()
    old = ['signals.json','restarts.json','matched.json','ready.json',
           *[f'{p}_{x}.parquet' for p in fixed.PHASES for x in ('signals','audit')]]
    for tag,src,extras in [('matched_loss',NEW,['choice.json']),
                           ('bce_retrain_null',OLD,old)]:
        archive = ROOT/f'docs/evidence/20261214_{tag}'
        h = read(archive/'archive.json')
        for name in ('summary.json','manifest.json','receipts.json'):
            p = archive/name
            assert sha(p)==h[name]
            files.append(p)
        for name in ('summary.json','manifest.json'):
            assert sha(src/name)==h[name]
            files.append(src/name)
        files += [archive/'archive.json',ROOT/f'docs/research_20261214_{tag}_results.md']
        files += book.locked(src/'summary.json',*(src/e for e in extras))
    assert read(NEW/'summary.json')['primary']=='ROOT'
    files.extend(old_file(row) for row in baseline().values())
    return files


def preflight():
    inputs()
    checks = model.loss.self_check(OUT)
    g = model.canonical.population()[2:]
    orders = np.stack([model.canonical.mapping(i,*g) for i in range(200)])
    assert TRAIN.signature(torch.from_numpy(orders))==read(OLD/'ready.json')['sha']
    save(OUT/'ready.json',dict(resume=checks,methods=list(SLOTS),seeds=SEEDS,fit_count=234,
         map_hash=TRAIN.signature(torch.from_numpy(orders)),paths=fixed.review.check()))


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def fit(stage):
    encoder,indices = SHARDS[stage]
    (x,y,w,vx,vy),_,_,mask = model.canonical_data(encoder)
    g = model.canonical.population()[2:]
    previous = baseline()
    (OUT/'fits').mkdir(exist_ok=True)
    fn = model.loss.Objective('ROOT')
    records = []
    for i in indices:
        initial = None
        for family in GROUPS:
            old = previous[family,i,encoder]
            p = path(family,i,encoder)
            base = load(old_file(old))
            order = model.canonical.mapping(old['shuffle'],*g)
            assert torch.equal(w[order],w)
            assert TRAIN.signature(y[order])==base['key'][1]
            cp = TRAIN.train((x,y[order],w,vx,vy),old['seed'],p,divisor=473,mask=mask,objective=fn)
            assert cp['epoch']==len(cp['trace'])==100
            assert cp['step']==1+int(np.argmin(np.asarray(cp['trace'])[:,1]))
            assert cp['best']==cp['trace'][cp['step']-1][1]
            assert cp['key'][:-1]==base['key'] and cp['key'][-1][0]=='ROOT'
            if initial is None:
                initial = cp['initial']
            for key,t in cp['initial'].items():
                assert torch.equal(t,base['initial'][key]) and torch.equal(t,initial[key])
            assert all(torch.equal(cp['early'][k],cp['model'][k]) for k in ('proj.weight','proj.bias'))
            records.append(dict(family=family,init=i,encoder=encoder,seed=old['seed'],shuffle=old['shuffle'],
                           old_step=base['step'],step=cp['step'],sha=sha(p),trace=cp['trace']))
            print('checked',encoder,i,family,base['step'],cp['step'],flush=True)
    save(OUT/f'{stage}.json',records)


def all_fits():
    fits = {}
    for name,(encoder,indices) in SHARDS.items():
        records = read(OUT/f'{name}.json')
        assert len(records)==26
        for row in records:
            assert row['encoder']==encoder and row['init'] in indices
            fits[row['family'],row['init'],encoder] = row
    assert set(fits)==set(baseline())
    return fits


def predict():
    info = all_fits()
    checks = dict()
    for phase in fixed.PHASES:
        days = book.roster(phase)[1]
        days = days.index[days]
        dates = days.strftime('%Y-%m-%d').tolist()
        other, = [a for a in read(OLD/'signals.json')['phases'] if a['phase']==phase]
        assert dates==other['dates']
        members = {}
        for s in SEEDS:
            _,mu,sd,_ = model.canonical_data(s)
            x = (model.prior.current(phase,s,days)-mu)/sd
            for i in IDS:
                for family in GROUPS:
                    p = path(family,i,s)
                    row = info[family,i,s]
                    assert sha(p)==row['sha']
                    cp = load(p)
                    assert cp['trace']==row['trace'] and cp['step']==row['step']
                    z = TRAIN.predict(cp,x)
                    assert np.isfinite(z).all()
                    if i==1:
                        np.testing.assert_allclose(z[:,:17],TRAIN.predict(cp,x[:17]),atol=1.e-6,rtol=0.)
                    members[family,i,s] = z
                np.testing.assert_array_equal(members['fresh',i,s][1],members['paired',i,s][1])
        records = []
        for family in GROUPS:
            for i in IDS:
                trace = np.stack([members[family,i,s] for s in SEEDS]).mean(0)
                for slot,z in zip(SLOTS,trace[[0,3]],strict=True):
                    records.append(dict(family=family,slot=slot,init=i,signals=','.join(map(str,z.tolist())),
                                    short=int(np.sum(z<=0.))))
        p = OUT/f'{phase}_scores.parquet'
        save(p,pd.DataFrame(records))
        checks[phase] = dict(sha=sha(p),dates=dates)
        print('locked',phase,len(records),'portfolios',flush=True)
    save(OUT/'frozen.json',checks)


def price(phase,slot):
    dest = OUT/f'{phase}_scores.parquet'
    checks = read(OUT/'frozen.json')[phase]
    assert sha(dest)==checks['sha']
    scores = pd.read_parquet(dest)
    baseline_signals = pd.read_parquet(OLD/f'{phase}_signals.parquet')
    old = pd.read_parquet(OLD/f'{phase}_audit.parquet')
    res = []
    for family in GROUPS:
        previous = baseline_signals[baseline_signals.slot.eq(slot)&baseline_signals.group.eq(family)].sort_values('init')
        details = old[old.slot.eq(slot)&old.group.eq(family)]
        data = scores[scores.family.eq(family)&scores.slot.eq(slot)].sort_values('init')
        assert previous.init.tolist()==data.init.tolist()==list(IDS)
        def parse(v):
            q = np.stack([np.fromstring(x,sep=',') for x in v])
            assert q.shape==(39,len(checks['dates'])) and np.isfinite(q).all()
            return q
        z1,z2 = parse(previous.logits),parse(data.signals)
        x = review.paired.audit(phase,z1,z2,details)
        res.append(x.assign(family=family,slot=slot))
        print('checked',phase,slot,family,len(x),flush=True)
    save(OUT/f'{phase}_{slot}.parquet',pd.concat(res,ignore_index=True))


def report():
    frames = [pd.read_parquet(OUT/f'{p}_{s}.parquet') for p in fixed.PHASES for s in SLOTS]
    tab = review.assemble(pd.concat(frames,ignore_index=True))
    save(OUT/'comparisons.parquet',tab)
    results = review.evaluate(tab)
    steps = pd.DataFrame([{k:v for k,v in r.items() if k!='trace'} for r in all_fits().values()])
    save(OUT/'selection.parquet',steps)
    selection = {k:dict(equal=int(g.step.eq(g.old_step).sum()),n=len(g),
                        abs_change=float((g.step-g.old_step).abs().mean())) for k,g in steps.groupby('family')}
    save(OUT/'summary.json',dict(results=results,selection=selection,files=fixed.stamp()))
    print('compatible',results['selected']['substitution']['stable'],
          'training',results['selected']['root']['passed'],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    schedule = {f'price_{p}_{s}':(p,s) for p in fixed.PHASES for s in SLOTS}
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for key,(s,indices) in SHARDS.items():
            steps[key] = [f'{key}.json',*[str(path(g,i,s).relative_to(OUT)) for g in GROUPS for i in indices]]
        steps.update(predict=['frozen.json',*[f'{p}_scores.parquet' for p in fixed.PHASES]])
        for task,(p,slot) in schedule.items():
            steps[task] = [f'{p}_{slot}.parquet']
        steps.update(report=['summary.json','selection.parquet','comparisons.parquet'])
        libs = [review,review.paired,model,model.canonical,TRAIN,model.loss,model.trial,model.prior,model.prior.model]
        publish(Path(__file__),sys.argv[2],inputs,steps,fixed.NEEDS+['matched_loss_a001_report','bce_retrain_null_a002_report'],
                deps=fixed.deps()+[Path(m.__file__) for m in libs],protocol=PROTOCOL)
    elif stage in SHARDS:
        fit(stage)
    elif stage in schedule:
        price(*schedule[stage])
    else:
        dict(preflight=preflight,predict=predict,report=report)[stage]()
