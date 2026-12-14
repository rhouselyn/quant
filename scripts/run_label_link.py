"""Intervene only on the common base-week labels. The original augmentations stay untouched."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch

import run_matched_loss as standard
import run_direct_legs as proxy
import run_path_average as control
import root_step_policy as trajectory
from hybrid_persistent import OUT,ROOT,read,save,sha,publish

audit,book,fixed,c,avg = control.audit,control.book,control.fixed,control.c,control.avg
canonical = standard.canonical
PROTOCOL = ROOT/'docs/research_20261214_label_link_protocol.md'
STEPS,SEEDS,REFS = control.PATHS,control.SEEDS,control.REFS
ARMS = ('LINK','ALIGN')
STORAGE = OUT/'heads'
GATES = (*control.GATES,'increment')
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def inputs():
    files = standard.inputs()+proxy.inputs()+control.inputs()
    files += audit.signed('direct_legs',['ready.json'])
    files += audit.signed('root_steps',[f'{p}_members.parquet' for p in fixed.PHASES])
    for tag,modules in [('direct_legs',(proxy,proxy.head,proxy.base)),('path_average',(control,avg)),
                        ('root_steps',(trajectory,trajectory.clocks,standard,canonical,standard.trainer))]:
        d = audit.run(tag)
        m = read(d/'manifest.json')
        for mod in modules:
            ref = d/'source'/Path(mod.__file__).name
            assert sha(ref)==sha(Path(mod.__file__))==m['files'][str(ref)]
            files.append(ref)
    files.extend([ROOT/f'docs/research_20261214_{k}_results.md' for k in ('direct_legs','root_steps','path_average')])
    return list(dict.fromkeys(files))


def training_dates():
    orig = pd.read_csv(canonical.BASKETS,parse_dates=['date'])
    raw = orig.loc[orig.phase.eq('train')].set_index('date',verify_integrity=True)
    assert len(raw)==473 and raw.index.equals(pd.DatetimeIndex(read(canonical.STOCK/'dates.json')['train']))
    data,days,t,proof = proxy.population()
    assert proof==read(audit.run('direct_legs')/'ready.json')['data']
    price = pd.read_parquet(proxy.PRICE,columns=book.KEY+['encoder_score','long_r','short_r','label_available_at'])
    gap = proxy.supervise(data,price)
    assert gap.index.equals(days)
    np.testing.assert_array_equal(t['SIGN20']>0,gap>0.)
    use = raw.index.intersection(days)
    assert len(use)==195 and raw.index[raw.index.year>=2011].equals(use)
    with np.load(canonical.FEATURES,allow_pickle=False) as f:
        i = pd.DatetimeIndex(f['dates']).get_indexer(raw.index)
        names = (raw.longs+'|'+raw.shorts).str.split('|',regex=False,expand=True).to_numpy().ravel()
        j = pd.Index(f['symbols']).get_indexer(names).reshape(len(raw),50)
        assert i.min()>=0 and j.min()>=0 and f['valid'][i[:,None],j].all()
        ret = np.expm1(f['y'][i[:,None],j])
        legacy = ret[:,:40].mean(1)+ret[:,40:].mean(1)+.08/52
    order,w,_,rows = canonical.population()
    np.testing.assert_array_equal(order[rows[:,0]],np.arange(473))
    aligned = gap.reindex(raw.index)
    assert aligned.notna().sum()==195
    panel = pd.DataFrame(dict(prior=legacy,direct=aligned,weight=w[rows[:,0]].numpy(),source_index=rows[:,0]),
                         index=raw.index)
    panel['available'] = panel.direct.notna()
    panel['different'] = panel.available&panel.prior.gt(0.).ne(panel.direct.gt(0.))
    panel['old_sign'] = panel.prior.gt(0.).astype(float)
    panel['ALIGN'] = panel.direct.gt(0.).astype(float).where(panel.available,panel.old_sign)
    panel['LINK'] = .5*(panel['ALIGN']+panel.old_sign)
    return panel.reset_index(),proof


def objectives(seed,table):
    tensors,mu,sd,_ = standard.canonical_data(seed)
    x,y,w = tensors[:3]
    assert x.shape==(1107,50,129)
    places = torch.tensor(table.source_index.to_numpy(),dtype=torch.long)
    np.testing.assert_array_equal(y[places].numpy(),table.old_sign.to_numpy())
    np.testing.assert_array_equal(w[places].numpy(),table.weight.to_numpy())
    targets = {}
    for name in ARMS:
        v = y.clone()
        v[places] = torch.tensor(table[name].to_numpy(),dtype=y.dtype)
        diff = torch.nonzero(v!=y).flatten()
        assert torch.equal(diff,places[table.different.to_numpy()])
        assert len(v)==1107 and torch.isfinite(v).all() and torch.all((v>=0)&(v<=1))
        targets[name] = (x,v,w)
    return targets,mu,sd


def ready():
    source = inputs()
    assert trajectory.self_check(OUT/'restart')
    df,proof = training_dates()
    dest = OUT/'supervision.parquet'
    save(dest,df)
    signature = {}
    for s in SEEDS:
        q,_,_ = objectives(s,df)
        signature[s] = {k:[trajectory.trainer.signature(t) for t in v] for k,v in q.items()}
    assert len({signature[s][k][1] for s in SEEDS for k in ARMS})==2
    save(OUT/'ready.json',dict(inputs=len(source),resume=True,arms=ARMS,prior=473,augment=634,
            reference=proof,matched=int(df.available.sum()),changed=int(df.different.sum()),
            changed_weight=float(df.weight[df.different].sum()/473),active_weight=float(df.weight[df.available].sum()/473),
            digest=sha(dest),signatures=signature))
    print('covered',int(df.available.sum()),'modified',int(df.different.sum()),flush=True)


def fit(seed):
    table = OUT/'supervision.parquet'
    cert = read(OUT/'ready.json')
    assert sha(table)==cert['digest']
    q,mu,sd = objectives(seed,pd.read_parquet(table))
    info = {}
    for name in ARMS:
        directory = STORAGE/name
        assert [trajectory.trainer.signature(t) for t in q[name]]==cert['signatures'][str(seed)][name]
        trace = trajectory.fit(directory,seed,q[name])
        assert len(trace)==100 and [row['step'] for row in trace]==list(range(1,101))
        def state(step):
            return trajectory.restore(directory/f'{seed}_{step:03d}.pt',trace[step-1])
        assert all(torch.equal(state(10)['model'][k],state(100)['model'][k]) for k in ('proj.weight','proj.bias'))
        info[name] = dict(seed=seed,center=mu.tolist(),scale=sd.tolist(),trace=trace)
        print('sealed',name,seed,len(trace),flush=True)
    save(OUT/f'fit_{seed}.json',info)


def choose(decisions):
    return [k for k in ARMS if any(decisions[k]['gates'][t] for t in control.GATES)]


def chosen():
    q = read(OUT/'choice.json')
    assert all(sha(OUT/k)==v for k,v in q['files'].items())
    assert q['selected']==choose(read(OUT/'validation.json')['verdict'])
    return q['selected']


def infer(phase,arms,panel,features):
    days = panel.index[panel.active]
    decisions = []
    for k in arms:
        results = []
        for s in SEEDS:
            spec = read(OUT/f'fit_{s}.json')[k]
            results.append(trajectory.predictions(STORAGE/k,spec,features[s]))
        values = np.hstack(results)
        df = pd.DataFrame(dict(date=days,arm=k,score=values.mean(1),
                               **{f'z{s}':z.mean(1) for s,z in zip(SEEDS,results,strict=True)}))
        df['main_long'] = df.score>0.
        assert len(df)==len(days)
        np.testing.assert_allclose(df.score,df[['z42','z43','z44']].mean(1),atol=1.e-12,rtol=0.)
        decisions.append(df)
    # Check the existing equal-weight path separately, after generating the new directions.
    old = pd.read_parquet(STEPS/f'{phase}_members.parquet',columns=['date','active','scores'])
    prior = pd.read_parquet(STEPS/f'{phase}_scenarios.parquet',filters=[('arm','=','FLAT')])
    assert pd.DatetimeIndex(old.date[old.active]).equals(days) and pd.DatetimeIndex(prior.date).equals(days)
    raw = np.stack(old.scores[old.active].map(json.loads))
    assert raw.shape==(len(days),300)
    flat = raw.mean(axis=1)
    np.testing.assert_array_equal(flat>0.,prior.main_long)
    np.testing.assert_allclose(flat,prior.score,atol=1.e-12,rtol=0.)
    return decisions


def design(phase,arms):
    assert arms and arms==(list(ARMS) if phase=='validation' else chosen())
    panel,roster,x = c.decode(phase)
    frames = infer(phase,arms,panel,x)
    plans = [c.choice(panel,name,f.set_index('date').main_long) for name,f in zip(arms,frames,strict=True)]
    a = c.assemble(phase,panel,roster,plans,frames)
    for k in ('allocation','intents'):
        flat = pd.read_parquet(STEPS/f'{phase}_{k}.parquet',filters=[('arm','=','FLAT')])
        a[k] = pd.concat([a[k],flat],ignore_index=True)
    return a


def plan(phase):
    arms = list(ARMS) if phase=='validation' else chosen()
    if arms:
        fixed.seal(phase,arms,design(phase,arms))
    else:
        save(OUT/'test_lock.json',dict(arms=[],skipped=True))


def judge(phase,res,k,w):
    idx = {(row['arm'],row['fee'],row['period']):dict(row) for row in res['metrics']}
    for row in res['paths']:
        if not row['stress']:
            idx[row['arm'],row['fee'],row['period']]['mark'] = row['dd']
    checks = {}
    for period in (('all','early') if phase=='test' else ('all',)):
        for f,_ in book.COSTS:
            def take(arm):
                return idx[arm,f,period]
            segments = [idx[k,f,p]['bp']-idx['BASE',f,p]['bp'] for p in ('early','2020')] if phase=='validation' else []
            v = avg.judge(take(k),take('BASE'),take('MATCH_'+k) if period=='all' else None,segments)
            delta = avg.difference(take(k),take('FLAT'))
            v['flat'] = delta
            v['increment'] = (min(delta['annual_pp'],delta['bp'])>1.e-10 and delta['sharpe']>=-1.e-10
                     and min(delta['week_saved_pp'],delta['mark_saved_pp'])>=-1.-1.e-10)
            checks[f'{period}_{f}'] = v
    changes = {a:c.effects(w,k,a) for a in ('FLAT','SPLIT')}
    return dict(gates={g:all(d[g] for d in checks.values()) for g in GATES},details=checks,effects=changes)


def settle(phase):
    if phase=='test' and not chosen():
        assert read(OUT/'test_lock.json')['skipped']
        save(OUT/'test.json',dict(skipped=True))
        return
    arms,data = fixed.check_lock(phase,design)
    pairs = [(k,r) for k in arms for r in (*REFS,'MATCH_'+k)]
    if len(arms)==2:
        pairs.append(('ALIGN','LINK'))
    res = fixed.replay(phase,data,REFS,pairs)
    w = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
    res['verdict'] = {k:judge(phase,res,k,w) for k in arms}
    save(OUT/f'{phase}.json',res)
    if phase=='validation':
        files = [f'fit_{s}.json' for s in SEEDS]+['ready.json','supervision.parquet','validation.json',
                 'validation_lock.json','validation_scenarios.parquet','validation_weekly.parquet']
        save(OUT/'choice.json',dict(selected=choose(res['verdict']),files={n:sha(OUT/n) for n in files}))
        print('allowed',chosen(),flush=True)


def report():
    selected = chosen()
    phases = fixed.PHASES if selected else ('validation',)
    q = fixed.gather(phases)
    q['selected'] = selected
    for p in phases:
        q[p+'_verdict'] = read(OUT/f'{p}.json')['verdict']
    for g in GATES:
        q[g] = [k for k in selected if all(q[p+'_verdict'][k]['gates'][g] for p in phases)]
    for s in SEEDS:
        for name,spec in read(OUT/f'fit_{s}.json').items():
            for row in spec['trace']:
                path = STORAGE/name/f"{s}_{row['step']:03d}.pt"
                assert sha(path)==row['sha'] and read(path.with_suffix('.json'))==row
                for f in (path,path.with_suffix('.json')):
                    q['files'][str(f.relative_to(OUT))] = sha(f)
    save(OUT/'summary.json',q)
    print('final',{k:q[k] for k in GATES},flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(preflight=['ready.json','supervision.parquet'])
        for s in SEEDS:
            stages[f'fit_{s}'] = [f'fit_{s}.json']
        stages.update(plan_validation=['validation_lock.json','validation_scenarios.parquet',
                            'validation_intents.parquet','validation_allocation.parquet'],
             settle_validation=['validation.json','choice.json','validation_weekly.parquet',
                                 'validation_intervals.parquet','validation_years.parquet'],
             plan_test=['test_lock.json'],settle_test=['test.json'],report=['summary.json'])
        needs = fixed.NEEDS+[read(audit.run(k)/'jobs.json')[-1]['id'] for k in
            ('root_steps','root_kit','plain_guard','direct_legs','path_average','matched_loss','source_replay')]
        modules = (audit,c,c.slim,avg,trajectory,trajectory.clocks,proxy,proxy.head,standard,canonical,
                   standard.trainer,standard.loss,standard.trial,standard.prior,standard.prior.model,control)
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(m.__file__) for m in modules])
    elif cmd.startswith('fit_'):
        fit(int(cmd[4:]))
    elif cmd.startswith('plan_'):
        plan(cmd[5:])
    elif cmd.startswith('settle_'):
        settle(cmd[7:])
    else:
        dict(preflight=ready,report=report)[cmd]()
