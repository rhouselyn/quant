"""Single pre-registered average over encoder x initialization and permutation controls."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import paired_head_audit as audit
import seed_permutations as cross
import run_matched_loss as model
import hybrid_portfolio as book
import hybrid_scenarios as fixed
from hybrid_persistent import OUT,O,ROOT,publish,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_seed_cross_protocol.md'
OLD = O/'bce_retrain_null_v1/a002'
NEW = O/'matched_loss_v1/a001'
TRAIN = model.trainer
TRIAL = model.trial
SEEDS = cross.SEEDS
ROOT_ONLY = False


def design():
    selection = read(NEW/'choice.json')
    assert all(sha(NEW/f)==h for f,h in selection['files'].items())
    names = [k for k in model.ARMS if k in selection['selected']]
    assert selection['selected']==names
    if ROOT_ONLY:
        assert 'ROOT' in names
        return dict(CROSS_ROOT='ROOT')
    arms = dict(CROSS_BCE='BCE')
    if names:
        arms['CROSS_ALT'] = names[0]
    return arms


def original(method,c):
    if method=='BCE':
        record, = [x for x in read(OLD/'original.json') if x['encoder']==c]
        p = OLD/f'checkpoints/draw_000_{c}.pt'
        expected = record['file']
    else:
        p = NEW/f'{method}_{c}.pt'
        expected = read(NEW/f'fit_{c}.json')[method]['checkpoint']
    assert sha(p)==expected
    return p


def inputs():
    paths = model.inputs()
    for tag,folder,ref in [('matched_loss',NEW,['choice.json',*read(NEW/'choice.json')['files']]),
                           ('bce_retrain_null',OLD,['original.json','identity.json'])]:
        signed = ROOT/('docs/evidence/20261214_'+tag)
        hashes = read(signed/'archive.json')
        for item in ['summary.json','manifest.json','receipts.json']:
            assert sha(signed/item)==hashes[item]
            paths.append(signed/item)
        for item in ['summary.json','manifest.json']:
            assert sha(folder/item)==hashes[item]
            paths.append(folder/item)
        paths.append(signed/'archive.json')
        paths.extend(book.locked(folder/'summary.json',*(folder/f for f in ref)))
    arms = design()
    if ROOT_ONLY:
        import continuation_account as prior
        paths += prior.signed('seed_cross',[f'{p}_{k}.parquet' for p in fixed.PHASES for k in ('permutations','detail')])
        paths += [ROOT/f'docs/research_20261214_{tag}_results.md' for tag in ('seed_cross','root_pairs','matched_loss')]
    if 'CROSS_ALT' in arms or ROOT_ONLY:
        paths.extend(book.locked(NEW/'summary.json',*(NEW/f'{p}_allocation.parquet' for p in fixed.PHASES)))
    for objective in arms.values():
        for s in SEEDS:
            paths.append(original(objective,s))
    print('crossed training',arms,flush=True)
    return paths


def preflight():
    inputs()
    x = np.eye(3)[None,:,:]
    record = cross.split(x)
    assert record[cross.KEYS[0]].item()==1. and record.score.item()==1/3
    save(OUT/'ready.json',dict(arms=design(),old=TRAIN.resume_check(OUT),
                    new=model.loss.self_check(OUT),paths=fixed.review.check()))


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def checkpoint(k,c,s):
    return OUT/f'{k}_{c}_{s}.pt'


def train(c):
    values = []
    tensors,_,_,mask = model.canonical_data(c)
    for arm,method in design().items():
        objective = None if method=='BCE' else model.loss.Objective(method)
        for s in SEEDS:
            p = checkpoint(arm,c,s)
            a = TRAIN.train(tensors,s,p,divisor=473,mask=mask,objective=objective)
            assert a['epoch']==len(a['trace'])==100
            assert a['step']==1+int(np.argmin(np.asarray(a['trace'])[:,1]))
            if s==c:
                b = load(original(method,c))
                assert a['trace']==b['trace'] and a['step']==b['step']
                for key in ('selected','initial','early','model'):
                    assert all(torch.equal(v,b[key][name]) for name,v in a[key].items())
            values.append(dict(encoder=c,init=s,arm=arm,method=method,
                               sha=sha(p),step=a['step'],trace=a['trace']))
            print(c,method,s,a['step'],flush=True)
    save(OUT/f'fit_{c}.json',values)


def inventory():
    entries = [q for c in SEEDS for q in read(OUT/f'fit_{c}.json')]
    arms = design()
    values = {(q['arm'],q['encoder'],q['init']):q for q in entries}
    assert len(entries)==len(values)==9*len(arms)
    for s in SEEDS:
        start = None
        for c in SEEDS:
            for arm,method in arms.items():
                row = values[arm,c,s]
                p = checkpoint(arm,c,s)
                assert row['method']==method and sha(p)==row['sha']
                info = load(p)
                assert info['key'][0]==s and info['trace']==row['trace'] and info['step']==row['step']
                if start is None:
                    start = info['initial']
                assert all(torch.equal(x,start[y]) for y,x in info['initial'].items())
    return entries


def infer(phase,days,arms):
    inventory()
    score = {k:np.zeros((len(days),3,3)) for k in arms}
    for i,c in enumerate(SEEDS):
        _,mu,sd,_ = model.canonical_data(c)
        x = (model.prior.current(phase,c,days)-mu)/sd
        for k in arms:
            for j,s in enumerate(SEEDS):
                p = load(checkpoint(k,c,s))
                z = TRAIN.predict(p,x)[0]
                np.testing.assert_allclose(z[:13],TRAIN.predict(p,x[:13])[0],atol=1.e-6,rtol=0.)
                score[k][:,i,j] = z
    return pd.concat([cross.split(z).assign(arm=k,date=days) for k,z in score.items()],ignore_index=True)

def contrast(phase):
    assert (OUT/'test.json').is_file()
    arms = design()
    roster,active = book.roster(phase)
    days = active.index[active]
    detail = infer(phase,days,list(arms))
    ref = fixed.controls(phase)[0]
    base = ref.loc[ref.arm.eq('BASE'),'long_target'].to_numpy()
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),active.index)
    raw = audit.marks.market(t)
    windows = [153] if phase=='validation' else [295,255]
    diag = []
    events = []
    shares = {}
    for k,method in arms.items():
        z = detail[detail.arm.eq(k)]
        assert pd.DatetimeIndex(z.date).equals(days)
        shares[k] = {str(n):cross.components(z[z.date<=active.index[n-1]]) for n in windows}
        if method!='BCE':
            alt = pd.read_parquet(NEW/f'{phase}_allocation.parquet')
            diag_long = alt.loc[alt.arm.eq(method),'long_target'].to_numpy()
        else:
            diag_long = base
        for pair in cross.KEYS:
            leg = np.zeros(len(active))
            leg[active.to_numpy()] = z[pair].gt(0.)
            if pair==cross.KEYS[0]:
                np.testing.assert_array_equal(leg,diag_long)
            alloc = book.decision('check',active,leg)
            target = t.dense(book.orders(roster,alloc))
            paths = audit.marks.paths(t,raw,target*t.fill)
            for f,annual in book.COSTS:
                w = t.replay(target,f,annual)
                events.append(w[['date','net','gross_ret','trading_cost','borrow_cost','turnover']].assign(
                        arm=k,method=method,pair=pair,fee=f,long_target=leg))
                path = audit.marks.account(t,paths,w)
                for n in windows:
                    a = audit.measure(t,path,w,w.net.to_numpy(),n)
                    gross,trade,borrow = [float(w[v].iloc[:n].mean()*1e4)
                                    for v in ('gross_ret','trading_cost','borrow_cost')]
                    assert abs(a['bp']-gross+trade+borrow)<1.e-9
                    diag.append(dict(arm=k,pair=pair,method=method,weeks=n,fee=f,
                            changes=int(np.sum(leg[:n]!=diag_long[:n])),
                            gross_bp=gross,trade_bp=trade,borrow_bp=borrow,
                            **{'actual_'+name:v for name,v in a.items()}))
    base = {(r['arm'],r['weeks'],r['fee']):r for r in diag if r['pair']==cross.KEYS[0]}
    for row in diag:
        origin = base[row['arm'],row['weeks'],row['fee']]
        for field,key,scale in [('bp','bp',1.),('annual_pp','cagr',100.),('sharpe','sharpe',1.),
                           ('week_saved_pp','dd',-100.),('mark_saved_pp','mark',-100.)]:
            row[field] = (row['actual_'+key]-origin['actual_'+key])*scale
        row['within'] = audit.within(row)
    hashes = {}
    for a,d in [('detail',detail),('permutations',pd.DataFrame(diag)),('events',pd.concat(events))]:
        p = OUT/f'{phase}_{a}.parquet'
        save(p,d)
        hashes[p.name] = sha(p)
    save(OUT/f'{phase}_diagnosis.json',dict(shares=shares,files=hashes))
    print('matrix decomposed',phase,len(diag),flush=True)


def within_pair(root):
    """Match ROOT against BCE with the very same one-to-one pairing."""
    prior = O/'seed_cross_v1/a001'
    rows = []
    keys = ['weeks','fee','pair']
    old_frames = []
    for phase in fixed.PHASES:
        base = pd.read_parquet(prior/f'{phase}_permutations.parquet',filters=[('arm','=','CROSS_BCE')])
        old_frames.append(base)
        old = pd.read_parquet(prior/f'{phase}_detail.parquet',filters=[('arm','=','CROSS_BCE')])
        new = pd.read_parquet(OUT/f'{phase}_detail.parquet')
        assert new.date.equals(old.date.reset_index(drop=True))
        for n in ([153] if phase=='validation' else [255,295]):
            for name in cross.KEYS:
                bits = (new[name].to_numpy()>0.)!=(old[name].to_numpy()>0.)
                rows.append(dict(weeks=n,pair=name,changes=int(bits[:n].sum())))
    q = root.set_index(keys,verify_integrity=True).sort_index()
    b = pd.concat(old_frames).set_index(keys,verify_integrity=True).sort_index()
    assert q.index.equals(b.index) and len(q)==36
    d = pd.DataFrame(index=q.index)
    for field,key,scale in [('bp','bp',1.),('annual_pp','cagr',100.),('sharpe','sharpe',1.),
                           ('week_saved_pp','dd',-100.),('mark_saved_pp','mark',-100.)]:
        d[field] = (q['actual_'+key]-b['actual_'+key])*scale
    d['within'] = d.apply(audit.within,axis=1)
    detail = d.reset_index().merge(pd.DataFrame(rows),on=['weeks','pair'],validate='m:1')
    assert len(detail)==36 and detail[detail.pair.eq(cross.KEYS[0])].changes.eq(0).all()
    save(OUT/'versus_bce.parquet',detail)
    return cross.verdict(detail)


def report():
    entries = inventory()
    diag,shares = [],{}
    for p in fixed.PHASES:
        rec = read(OUT/f'{p}_diagnosis.json')
        assert all(sha(OUT/k)==h for k,h in rec['files'].items())
        diag.append(pd.read_parquet(OUT/f'{p}_permutations.parquet'))
        shares[p] = rec['shares']
    results = {k:cross.verdict(g) for k,g in pd.concat(diag).groupby('arm')}
    assert set(results)==set(design())
    entries = [{k:x for k,x in r.items() if k!='trace'} for r in entries]
    info = dict(arms=design(),fits=entries,diagnosis=results,decomposition=shares)
    if ROOT_ONLY:
        info['within_pair'] = within_pair(pd.concat(diag))
    trial().report(info)
    print('sensitivity',[(k,d['stable']) for k,d in results.items()],flush=True)


def trial():
    return TRIAL.Trial(list(design()),infer,[f'fit_{s}.json' for s in SEEDS])


def execute(entry,protocol,root_only=False):
    global ROOT_ONLY
    ROOT_ONLY = root_only
    assert entry.stem==('run_root_cross' if ROOT_ONLY else 'run_seed_cross')
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for s in SEEDS:
            steps[f'fit_{s}'] = [f'fit_{s}.json',*[checkpoint(k,s,u).name for k in design() for u in SEEDS]]
        steps.update({k:v for k,v in TRIAL.STEPS.items() if k!='report'})
        for p in fixed.PHASES:
            steps['contrast_'+p] = [f'{p}_diagnosis.json',*[f'{p}_{a}.parquet' for a in ('detail','permutations','events')]]
        steps['report'] = ['summary.json']
        libs = [model,model.canonical,TRAIN,model.loss,TRIAL,model.prior,model.prior.model,audit,cross]
        needs = [*fixed.NEEDS,'bce_retrain_null_a002_report','matched_loss_a001_report']
        extra = []
        if ROOT_ONLY:
            import continuation_account as prior
            libs.append(prior)
            extra = [Path(__file__)]
            needs.extend(['seed_cross_a001_report','root_pairs_a001_report'])
            steps['report'].append('versus_bce.parquet')
        publish(entry,sys.argv[2],inputs,steps,needs,
                deps=fixed.deps()+[Path(m.__file__) for m in libs]+extra,protocol=protocol)
    elif stage.startswith('fit_'):
        train(int(stage.split('_')[1]))
    elif stage.startswith('contrast_'):
        contrast(stage.split('_')[1])
    else:
        dict(preflight=preflight,plan=lambda:trial().plan('validation'),
             validation=lambda:trial().settle('validation'),conditional=lambda:trial().plan('test'),
             history=lambda:trial().settle('test'),report=report)[stage]()


if __name__=='__main__':
    execute(Path(__file__),PROTOCOL)
