"""Repair look-ahead in the head's validation checkpoint rule, with untouched upstream encoders."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import walk_selection as stepper
import adaptive_members as timing
import canonical_training as training
import matched_objectives as objectives
import root_choices as c
from hybrid_persistent import ROOT,O,OUT,read,sha,save,publish

book,fixed = c.book,c.fixed
PROTOCOL = ROOT/'docs/research_20261214_walk_head_protocol.md'
OLD = O/'bce_retrain_null_v1/a002'
MATCH = O/'matched_loss_v1/a001'
STEPS = O/'root_steps_v1/a002'
PREVIOUS = O/'source_replay_v1/a002'
ARMS = ('WALKB','WALKR','WALKS')
SEEDS = stepper.SEEDS
NAMES = stepper.NAMES
DEFINED = {42:100,43:14,44:81}
PHASE = 'validation'
CHECKS = [('WALKR','WALKB'),('WALKB','BASE'),('WALKR','ROOT'),('WALKS','SPLIT'),('WALKS','WALKB'),('WALKS','BASE')]
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def model(name,seed):
    if name=='BCE':
        a, = [r for r in read(OLD/'original.json') if r['encoder']==seed and r['draw']==0]
        f = OLD/f'checkpoints/draw_000_{seed}.pt'
        assert sha(f)==a['file']
    else:
        f = MATCH/f'ROOT_{seed}.pt'
        assert sha(f)==read(MATCH/f'fit_{seed}.json')['ROOT']['checkpoint']
    return f


def inputs():
    files = training.inputs()+fixed.inputs()+book.sources(PHASE)
    files += book.locked(book.BENCH/'manifest.json',book.frame_path('test'))
    files += c.audit.signed('plain_guard',[f'validation_{k}.parquet' for k in ('allocation','intents','weekly','scenarios')])
    files += c.audit.signed('root_kit',['validation.npz'])
    files += c.audit.signed('source_replay',['directions.parquet'])
    files += c.audit.signed('bce_retrain_null',['original.json','ready.json'])
    for tag in ['root_steps','matched_loss']:
        files += c.audit.signed(tag,[f'fit_{s}.json' for s in SEEDS])
    files += book.locked(OLD/'manifest.json',training.STOCK/'dates.json',
        *[training.STOCK/f'old_s{s}_data.npz' for s in SEEDS],
        *[training.VECTORS/f'val_{s}.pt' for s in SEEDS])
    files += [model(k,s) for k in NAMES for s in SEEDS]
    return files+[ROOT/f'docs/research_20261214_{k}_results.md' for k in
                   ('root_steps','matched_loss','bce_retrain_null','plain_guard','source_replay')]


def valid_days():
    active = book.roster(PHASE)[1]
    return active[active].index


def vectors(seed):
    order,w,_,_ = training.population()
    with np.load(training.STOCK/f'old_s{seed}_data.npz',allow_pickle=False) as f:
        base = f['base']
        x,y = f['aug_x'][order],f['aug_y'][order]
    flat = base.reshape(-1,129)
    mu,sd = torch.from_numpy(flat.mean(0)),torch.from_numpy(flat.std(0)+1.e-6)
    tx = (torch.from_numpy(x)-mu)/sd
    ty = torch.from_numpy((y>0).astype(np.float32))
    assert tx.shape==(1107,50,129) and len(ty)==len(w)==1107
    assert [stepper.trainer.signature(v) for v in (ty,w)]==read(OLD/'ready.json')['labels'][:2]
    v = torch.load(training.VECTORS/f'val_{seed}.pt',weights_only=True,map_location='cpu')
    with np.load(c.KIT/'validation.npz',allow_pickle=False) as arrays:
        np.testing.assert_array_equal(v.numpy(),arrays[f'x{seed}'])
    assert v.shape==(140,50,129)
    check = read(MATCH/f'fit_{seed}.json')['ROOT']
    assert check['center']==mu.tolist() and check['scale']==sd.tolist()
    return (tx,ty,w),(v-mu)/sd


def preflight():
    paths = inputs()
    assert len(valid_days())==140
    for s in SEEDS:
        vectors(s)
    torch.manual_seed(309)
    a,b = torch.randn(13,50,129),torch.rand(13).round()
    data = a,b,torch.ones(13)
    for name in NAMES:
        where = OUT/'resume'/name
        q,z = stepper.train(where/'full',name,42,data,a[:3],13)
        for stop in (3,10,11,13):
            y,v = stepper.train(where/'staged',name,42,data,a[:3],stop)
        assert [r['loss'] for r in y]==[r['loss'] for r in q]
        assert torch.equal(z,v)
        for start in ('full','staged'):
            state = torch.load(where/start/'step013.pt',weights_only=True,map_location='cpu')
            assert state['epoch']==13
    save(OUT/'ready.json',dict(inputs=len(paths),resume=True,days=140,train=473,augmentations=634))


def fit(seed):
    data,val = vectors(seed)
    proof = {}
    for name in NAMES:
        folder = OUT/'steps'/f'{name}_{seed}'
        trace,z = stepper.train(folder,name,seed,data,val)
        # Check reference tensors only after all 100 columns are present.
        p = OUT/f'{name}_{seed}.npy'
        tmp = p.with_suffix('.partial')
        with tmp.open('wb') as f:
            np.save(f,z.numpy(),allow_pickle=False)
        tmp.replace(p)
        old = torch.load(model(name,seed),map_location='cpu',weights_only=True)
        assert old['step']==DEFINED[seed] and old['epoch']==100
        assert [r['loss'] for r in trace]==[r[0] for r in old['trace']]
        if name=='ROOT':
            raw = read(STEPS/f'fit_{seed}.json')['trace']
            assert [r['loss'] for r in raw]==[r['loss'] for r in trace]
        for t,k in ((10,'early'),(DEFINED[seed],'selected'),(100,'model')):
            f = folder/f'step{t:03d}.pt'
            assert sha(f)==trace[t-1]['sha']
            ref = torch.load(f,map_location='cpu',weights_only=True)['model']
            assert all(torch.equal(v,ref[key]) for key,v in old[k].items())
        proof[name] = dict(losses=100,steps=[10,DEFINED[seed],100],scores=sha(p),trace=trace)
        print(seed,name,'100 checkpoints and prediction columns',flush=True)
    save(OUT/f'fit_{seed}.json',proof)


def confirm():
    labels = pd.read_parquet(PREVIOUS/'directions.parquet',columns=['date','current']).sort_values('date').set_index('date')
    days = valid_days()
    observe = labels.loc[days].current
    with np.load(training.FEATURES,allow_pickle=False) as f:
        index = pd.DatetimeIndex(f['dates'])
        i = index.get_indexer(days)
        syms = np.array([q.split('|') for q in observe])
        ids = pd.Index(f['symbols']).get_indexer(syms.ravel()).reshape(-1,50)
        assert ids.min()>=0 and i.min()>=0 and (index[i+2]==days+pd.Timedelta(days=14)).all()
        mask = f['valid'][i[:,None],ids].all(1)
        keep = mask&(index[i+2]<=pd.Timestamp('2021-01-01'))
        returns = np.expm1(f['y'][i[keep,None],ids[keep]])
    truth = returns[:,:40].mean(1)+returns[:,40:].mean(1)+.08/52>0
    assert keep.sum()==123 and mask.sum()==124 and days[keep].equals(pd.DatetimeIndex(read(training.STOCK/'dates.json')['validation']))
    assert stepper.trainer.signature(torch.tensor(truth).float())==read(OLD/'ready.json')['labels'][-1]
    y = np.full(len(days),np.nan)
    y[keep] = truth.astype(float)
    active = book.roster(PHASE)[1]
    raw = pd.read_parquet(book.frame_path(PHASE))
    schedule = timing.clock(raw,active).loc[days].copy()
    schedule['original'] = schedule.ready
    fallback = (days+pd.Timedelta(days=14,hours=18)).tz_localize('Asia/Shanghai')
    schedule['proxy'] = fallback
    schedule['ready'] = schedule.original.combine(schedule.proxy,max)
    schedule['valid'] = keep
    schedule['target'] = y
    start = pd.Timestamp('2021-01-08')
    first = pd.read_parquet(book.frame_path('test'),columns=['date','decision_at'],filters=[('date','=',start)])
    assert not first.empty and first.decision_at.nunique()==1
    return schedule,y,first.decision_at.iloc[0].tz_convert('Asia/Shanghai')


def timetable():
    cal,y,boundary = confirm()
    mask = np.isfinite(y)
    stamps = {}
    rows = []
    for name in NAMES:
        bank = []
        for seed in SEEDS:
            p = OUT/f'{name}_{seed}.npy'
            assert sha(p)==read(OUT/f'fit_{seed}.json')[name]['scores']
            values = np.load(p,allow_pickle=False)
            assert values.shape==(140,100)
            best = stepper.choose(name,values[mask],y[mask])
            assert best==DEFINED[seed],(name,seed,best)
            selection = stepper.path(name,values,cal,y,boundary)
            for i in (37,99,139):
                prefix = stepper.path(name,values[:i],cal.iloc[:i],y[:i],cal.decision.iloc[i])
                assert prefix[:-1]==selection[:i] and prefix[-1]['step']==selection[i]['step']
            stamps[name+str(seed)] = dict(**selection[-1],full=best,changed=sum(v['step']!=best for v in selection[:-1]))
            bank.append(selection)
        for j,day in enumerate(cal.index):
            votes = [g[j] for g in bank]
            assert len(set((z['known'],z['through']) for z in votes))==1
            v = dict(date=day,method=name,known=votes[0]['known'],through=votes[0]['through'])
            v.update({f'step{s}':r['step'] for s,r in zip(SEEDS,votes,strict=True)})
            v.update({f'z{s}':r['score'] for s,r in zip(SEEDS,votes,strict=True)})
            v.update(score=float(np.mean([r['score'] for r in votes])))
            rows.append(v)
    cases = pd.DataFrame(rows)
    cases['long'] = cases.score.gt(0)
    save(OUT/'calendar.parquet',cal.rename_axis('date').reset_index())
    save(OUT/'timetable.parquet',cases)
    save(OUT/'selection.json',dict(first=boundary.isoformat(),heads=stamps,labels=int(mask.sum()),
        all_known=all(q['known']==123 and q['step']==q['full'] for q in stamps.values()),
        files={n:sha(OUT/n) for n in ['calendar.parquet','timetable.parquet']}))
    print('strictly previous labels only',len(cases),flush=True)


def design(phase,arms):
    assert phase==PHASE and tuple(arms)==ARMS
    proof = read(OUT/'selection.json')
    assert all(sha(OUT/k)==v for k,v in proof['files'].items())
    cases = pd.read_parquet(OUT/'timetable.parquet')
    roster,active = book.roster(PHASE)
    panel,legs,_ = c.decode(PHASE)
    assert active.equals(panel.active)
    schedules,orders = [],[]
    for name in ARMS:
        signed = cases[cases.method.eq('BCE' if name=='WALKB' else 'ROOT')].set_index('date')
        assert signed.index.equals(active.index[active])
        if name=='WALKS':
            alloc = c.choice(panel,name,signed.long)
        else:
            alloc = book.decision(name,active,signed.long.astype(float).reindex(active.index,fill_value=0.))
        mu = alloc.long_target.sum()/active.sum()
        matched = book.decision('MATCH_'+name,active,mu,'tail' if name=='WALKS' else 'equal')
        assert abs(matched.long_target.sum()-alloc.long_target.sum())<1.e-12
        for a in (alloc,matched):
            schedules.append(a)
            k = a.arm.iloc[0]
            orders.append(c.orders(legs,a) if name=='WALKS' else book.orders(roster,a).assign(arm=k))
    schedules.insert(0,c.reference(PHASE,'allocation'))
    orders.insert(0,c.reference(PHASE,'intents'))
    return dict(allocation=pd.concat(schedules,ignore_index=True),intents=pd.concat(orders,ignore_index=True))


def plan():
    fixed.seal(PHASE,ARMS,design(PHASE,ARMS))


def settle():
    arms,data = fixed.check_lock(PHASE,design)
    pairs = [(k,a) for k in ARMS for a in (*c.REFS,'MATCH_'+k)]
    pairs += [(k,'WALKB') for k in ('WALKR','WALKS')]
    res = fixed.replay(PHASE,data,c.REFS,pairs)
    save(OUT/'validation.json',res)
    print('frozen account comparisons',len(pairs),flush=True)


def evaluate(res,a,b):
    metric = {(r['arm'],r['fee'],r['period']):r for r in res['metrics']}
    mark = {(r['arm'],r['fee']):r['dd'] for r in res['paths'] if not r['stress'] and r['period']=='all'}
    w = pd.read_parquet(OUT/'validation_weekly.parquet')
    alloc = pd.read_parquet(OUT/'validation_allocation.parquet').pivot(index='date',columns='arm',values='long_target')
    change = ((alloc[a]>.5)!=(alloc[b]>.5)).to_numpy()
    masks = [change,(~change)&np.r_[False,change[:-1]]]
    masks.append(~(masks[0]|masks[1]))
    details = {}
    for fee,_ in book.COSTS:
        x,y = metric[a,fee,'all'],metric[b,fee,'all']
        delta = dict(annual_pp=100.*(x['cagr']-y['cagr']),bp=x['bp']-y['bp'],sharpe=x['sharpe']-y['sharpe'],
                     weekly=100.*(y['dd']-x['dd']),joint=100.*(mark[b,fee]-mark[a,fee]))
        compatible = all(r>=-v-1.e-10 for r,v in zip(delta.values(),(1.,1.,.03,1.,1.),strict=True))
        period = {s:metric[a,fee,s]['bp']-metric[b,fee,s]['bp'] for s in ('early','2020')}
        match = x['bp']-metric['MATCH_'+a,fee,'all']['bp']
        full = min(delta.values())>1.e-10 and min(period.values())>1.e-10 and match>1.e-10
        risk = (min(delta['weekly'],delta['sharpe'],match)>1.e-10 and delta['annual_pp']>=-2.-1.e-10
                and delta['joint']>=2.-1.e-10)
        columns = ['gross_ret','net','trading_cost','borrow_cost','net_missing20']
        def cash(arm):
            return w[(w.arm==arm)&(w.fee==fee)].set_index('date').loc[alloc.index,columns].to_numpy()
        d = cash(a)-cash(b)
        contribution = {key:dict(n=int(take.sum()),**dict(zip(columns,(d[take].sum(0)*1.e4/len(d)).tolist())))
                        for key,take in zip(('switch','next','other'),masks,strict=True)}
        assert abs(sum(v['net'] for v in contribution.values())-delta['bp'])<1.e-9
        details[str(fee)] = dict(**delta,segments=period,matched=match,compatible=compatible,
                                 full=full,risk=risk,decomposition=contribution)
    return dict(details=details,changes=int(change.sum()),
                dates=alloc.index[change].strftime('%Y-%m-%d').tolist(),
                **{k:all(v[k] for v in details.values()) for k in ('compatible','risk','full')})


def report():
    q = fixed.gather([PHASE])
    res = read(OUT/'validation.json')
    result = {a+'-'+b:evaluate(res,a,b) for a,b in CHECKS}
    assert res['metrics']==book.compare(pd.read_parquet(OUT/'validation_weekly.parquet'))
    sel = read(OUT/'selection.json')
    files = fixed.stamp()
    for k in NAMES:
        for s in SEEDS:
            p = OUT/f'{k}_{s}.npy'
            proof = read(OUT/f'fit_{s}.json')[k]
            assert sha(p)==proof['scores']
            files[p.name] = sha(p)
            for trace in proof['trace']:
                f = OUT/f"steps/{k}_{s}/step{trace['step']:03d}.pt"
                assert sha(f)==trace['sha'] and read(f.with_suffix('.json'))==trace
                files[str(f.relative_to(OUT))] = trace['sha']
    q.update(validation_metrics=res['metrics'],validation_bridge=res['bridge'],selection=sel,comparisons=result,
             compatible=result['WALKR-WALKB']['compatible'],files=files,
             **{k:all(result['WALKS-'+b][k] for b in ('BASE','WALKB')) for k in ['full','risk']})
    save(OUT/'summary.json',q)
    print('known before history',sel['all_known'],'compatibility',q['compatible'],'full',q['full'],'risk',q['risk'],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        jobs = dict(preflight=['ready.json'])
        jobs.update({f'fit_{s}':[f'fit_{s}.json',*[f'{k}_{s}.npy' for k in NAMES]] for s in SEEDS})
        jobs.update(timetable=['selection.json','timetable.parquet','calendar.parquet'],
                    plan=['validation_lock.json','validation_intents.parquet','validation_allocation.parquet'],
                    settle=['validation.json','validation_weekly.parquet','validation_years.parquet','validation_intervals.parquet'],
                    report=['summary.json'])
        needs = fixed.NEEDS+[read(c.audit.run(s)/'jobs.json')[-1]['id'] for s in
                             ('root_steps','matched_loss','source_replay','bce_retrain_null','plain_guard','root_kit')]
        mods = (stepper,stepper.trainer,training,objectives,timing,c,c.audit,c.slim)
        publish(Path(__file__),sys.argv[2],inputs,jobs,needs,deps=fixed.deps()+[Path(m.__file__) for m in mods],
                protocol=PROTOCOL)
    elif stage.startswith('fit_'):
        fit(int(stage.split('_')[1]))
    else:
        dict(preflight=preflight,timetable=timetable,plan=plan,settle=settle,report=report)[stage]()
