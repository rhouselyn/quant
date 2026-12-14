"""Matching native-443 direction heads, with per-step recovery and frozen selection."""
import copy

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import run_p6_head_refit as run


def atomic_torch(path, value):
    temp=path.with_suffix('.partial.pt');torch.save(value,temp);temp.replace(path)


def npz(path, **values):
    temp=path.with_suffix('.partial.npz');np.savez(temp,**values);temp.replace(path)


def rosters(arm, phase, days):
    _,n=run.backend(arm)
    byday=[dict(tuple(n.source(s,phase).groupby('date'))) for s in run.SEEDS]
    heads=[run.load_heads(arm,s,arm!='BASE') for s in run.SEEDS]
    return [n.ranked_pools([frame[d] for frame in byday],heads) for d in days]


def vectors(arm,seed,phase,days,pairs,draws=None):
    _,n=run.backend(arm)
    path=run.family_dir(arm)/'exports'/f's{seed}_{phase}.npz'
    meta=run.read(path.with_suffix('.json'))
    assert meta['identity']==n.cache_identity(seed,phase) and meta['sha256']==run.sha(path)
    with np.load(path) as a:
        positions=pd.DatetimeIndex(a['dates']).get_indexer(days)
        assert (positions>=0).all()
        zz=a['z'][positions];symbols=pd.Index(a['symbols'])
    def row(i,pair):
        ids=symbols.get_indexer(np.r_[pair[0][:40],pair[1][:10]])
        assert (ids>=0).all() and len(np.unique(ids))==50
        x=np.column_stack((zz[i,ids],np.repeat([1.,-1.],[40,10]))).astype(np.float32)
        assert np.isfinite(x).all() and (np.linalg.norm(x[:,:128],axis=1)>.9).all()
        return x
    base=np.stack([row(i,pair) for i,pair in enumerate(pairs)])
    extra=[] if draws is None else [row(i,pair) for i,variants in enumerate(draws) for pair in variants]
    return base,np.stack(extra) if extra else np.empty((0,50,129),np.float32)


def build_inputs(arm):
    _,n=run.backend(arm)
    import weekly_policy_study as study
    from run_p6_linear_native_bce443 import variants_for
    folder=run.family_dir(arm);days=run.phases()
    selected=pd.DatetimeIndex(run.read(n.DATES)['validation'])
    decision=study.calendar('validation').dropna().index
    assert len(decision)==140 and len(selected)==123 and selected.isin(decision).all()
    groups={'validation':rosters(arm,'validation',decision)}
    inventory=[];missing=[];roster_rows=[]
    if arm!='BASE':groups['train']=rosters(arm,'train',days['train'])
    d,legacy_dates,*_=n.legacy_inputs()
    symbols=pd.Index(d['symbols'])
    def gap(day,pair,phase,variant=-1):
        t=legacy_dates.get_loc(day);ids=symbols.get_indexer(np.r_[pair[0][:40],pair[1][:10]])
        assert (ids>=0).all() and len(np.unique(ids))==50
        valid=d['valid'][t,ids]&np.isfinite(d['y'][t,ids])
        ret=np.expm1(np.where(valid,d['y'][t,ids],0.))
        missing.append(dict(phase=phase,date=day,variant=variant,missing_long=int((~valid[:40]).sum()),missing_short=int((~valid[40:]).sum())))
        return np.float32(ret[:40].mean()+ret[40:].mean()+.08/52)
    choose=decision.get_indexer(selected);assert (choose>=0).all()
    vy=np.array([gap(day,groups['validation'][i],'validation') for day,i in zip(selected,choose)])
    if arm!='BASE':
        positions=legacy_dates.get_indexer(days['train']);assert (positions>=0).all()
        draws,weights=variants_for(groups['train'],positions)
        y=np.array([gap(day,pair,'train') for day,pair in zip(days['train'],groups['train'])])
        aug_y=np.r_[y,np.array([gap(day,pair,'augmentation',j) for day,parts in zip(days['train'],draws) for j,pair in enumerate(parts)],np.float32)]
    for phase,pairs in groups.items():
        dates=decision if phase=='validation' else days['train']
        for day,pair in zip(dates,pairs):
            roster_rows.append(dict(phase=phase,date=day,longs='|'.join(pair[0][:40]),shorts='|'.join(pair[1][:10]),long_pool='|'.join(pair[0]),short_pool='|'.join(pair[1])))
    for seed in run.ENCODERS:
        vx,_=vectors(arm,seed,'validation',decision,groups['validation'])
        values=dict(decision_x=vx,decision_dates=decision.values,vx=vx[choose],vy=vy,selection_dates=selected.values)
        if arm=='BASE':
            with np.load(run.NATIVE/f'native_s{seed}_data.npz') as old:
                np.testing.assert_allclose(vx[choose],old['vx'],rtol=0,atol=2e-6)
                np.testing.assert_allclose(vy,old['vy'],rtol=0,atol=1e-7)
                np.testing.assert_array_equal(vy>0,old['vy']>0)
        else:
            base,extra=vectors(arm,seed,'train',days['train'],groups['train'],draws)
            values.update(base=base,y=y,aug_x=np.concatenate([base,extra]),aug_y=aug_y,aug_w=weights)
        path=folder/f'data_s{seed}.npz';npz(path,**values)
        inventory.append(dict(seed=seed,path=str(path),sha256=run.sha(path),encoder_sha256=run.sha(run.specs(arm)[seed]['run']+'/epoch_8.pt')))
    pd.DataFrame(roster_rows).to_csv(folder/'signal_baskets.csv',index=False)
    pd.DataFrame(missing).to_csv(folder/'missing_returns.csv',index=False)
    files=[folder/'signal_baskets.csv',folder/'missing_returns.csv',*[run.Path(i['path']) for i in inventory]]
    run.write(folder/'baskets_complete.json',dict(manifest=run.sha(run.OUT/'input_manifest.json'),models=inventory,
              train=0 if arm=='BASE' else 443,validation_selection=123,validation_decisions=140,
              variants=0 if arm=='BASE' else sum(map(len,draws)),files={str(p):run.sha(p) for p in files}))


def fit_arrays(x,y,w,vx,vy,base,seed,identity,path=None,steps=100,restore=None):
    _,n=run.backend('BASE')
    flat=base.reshape(-1,129);mu,sd=flat.mean(0),flat.std(0)+1e-6
    xx=torch.from_numpy((x-mu)/sd);vv=torch.from_numpy((vx-mu)/sd)
    yy=torch.tensor(y>0,dtype=torch.float32);vt=torch.tensor(vy>0,dtype=torch.float32)
    wt=torch.tensor(w,dtype=torch.float32);assert np.isclose(w.sum(),len(base))
    torch.manual_seed(seed);head=n.LegPool(False)
    opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=.01)
    state=restore
    if state is None and path and path.exists():state=torch.load(path,map_location='cpu',weights_only=False)
    trace=[];best=float('inf');start=0;best_step=0;best_state=None
    if state is not None:
        assert state['identity']==identity
        head.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng']);trace=state['trace'];start=state['step']
        best=state['best'];best_step=state['best_step'];best_state=state['best_state']
        np.testing.assert_array_equal(mu,state['mu']);np.testing.assert_array_equal(sd,state['sd'])
    if start>=10:head.proj.requires_grad_(False)
    frozen=None
    if start>=10:frozen=[p.detach().clone() for p in head.proj.parameters()]
    for step in range(start+1,steps+1):
        if step==11:
            head.proj.requires_grad_(False);frozen=[p.detach().clone() for p in head.proj.parameters()]
        opt.zero_grad()
        loss=(F.binary_cross_entropy_with_logits(head(xx).flatten(),yy,reduction='none')*wt).sum()/len(base)
        assert torch.isfinite(loss)
        loss.backward();opt.step()
        with torch.no_grad():value=F.binary_cross_entropy_with_logits(head(vv).flatten(),vt).item()
        assert np.isfinite(value)
        trace.append(dict(step=step,train_bce=float(loss.detach()),val_bce=value))
        if value<best:best=value;best_step=step;best_state=copy.deepcopy(head.state_dict())
        if frozen is not None:assert all(torch.equal(a,b) for a,b in zip(frozen,head.proj.parameters()))
        state=dict(identity=identity,step=step,model=head.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                   trace=trace,best=best,best_step=best_step,best_state=best_state,mu=mu,sd=sd,frozen=step>=10)
        if path:atomic_torch(path,state)
    assert state['step']==steps
    return state


def train(arm):
    folder=run.family_dir(arm);prepared=run.read(folder/'baskets_complete.json')
    for path,h in prepared['files'].items():assert run.sha(path)==h
    selected=[]
    for item in prepared['models']:
        seed=item['seed'];path=folder/f'fixed5_s{seed}.pt'
        identity=dict(manifest=prepared['manifest'],data=item['sha256'],encoder=item['encoder_sha256'],seed=seed)
        with np.load(item['path']) as a:
            assert len(a['base'])==443 and len(a['vx'])==123
            state=fit_arrays(a['aug_x'],a['aug_y'],a['aug_w'],a['vx'],a['vy'],a['base'],seed,identity,folder/f'state_s{seed}.pt')
        atomic_torch(path,dict(state=state['best_state'],mu=torch.from_numpy(state['mu']),sd=torch.from_numpy(state['sd']),identity=identity))
        pd.DataFrame(state['trace']).to_csv(folder/f'trace_s{seed}.csv',index=False)
        selected.append(dict(seed=seed,step=state['best_step'],val_bce=state['best'],path=str(path),sha256=run.sha(path),identity=identity))
    run.write(folder/'bce_lock.json',dict(heads=selected,steps=100,train=443,validation=123,prepared=run.sha(folder/'baskets_complete.json')))


def predict(arm,phase):
    run.verify_locks();_,n=run.backend(arm)
    folder=run.family_dir(arm);values=[]
    prepared=run.read(folder/'baskets_complete.json')
    assert prepared['manifest']==run.sha(run.OUT/'input_manifest.json')
    for path,h in prepared['files'].items():assert run.sha(path)==h
    if phase=='test' and arm!='BASE':
        dates=run.phases()['test'];pairs=rosters(arm,'test',dates)
        rows=[dict(date=d,longs='|'.join(p[0][:40]),shorts='|'.join(p[1][:10])) for d,p in zip(dates,pairs)]
        pd.DataFrame(rows).to_csv(folder/'historical_signal_baskets.csv',index=False)
    for seed in run.ENCODERS:
        if phase=='validation':
            with np.load(folder/f'data_s{seed}.npz') as a:x=a['decision_x'];dates=pd.DatetimeIndex(a['decision_dates'])
        elif arm=='BASE':
            dates=run.phases()['test']
            with np.load(run.NATIVE/f'native_s{seed}_data.npz') as a:x=a['hx']
        else:x,_=vectors(arm,seed,'test',dates,pairs)
        path=run.NATIVE/f'native_fixed5_s{seed}.pt' if arm=='BASE' else folder/f'fixed5_s{seed}.pt'
        if arm!='BASE':
            locked=next(h for h in run.read(folder/'bce_lock.json')['heads'] if h['seed']==seed)
            assert locked['sha256']==run.sha(path)
        cp=torch.load(path,map_location='cpu',weights_only=True);head=n.LegPool(False).eval();head.load_state_dict(cp['state'])
        with torch.no_grad():values.append(head((torch.from_numpy(x)-cp['mu'])/cp['sd']).flatten().numpy())
    result=pd.Series(np.mean(values,axis=0),index=dates,name=arm)
    if arm=='BASE':
        old=pd.read_csv(run.NATIVE/'signals.csv',parse_dates=['date']).query('phase==@phase').set_index('date').native_fixed5
        np.testing.assert_allclose(result.loc[old.index],old,rtol=0,atol=3e-6)
    return result


def smoke():
    rng=np.random.default_rng(938)
    base=rng.normal(size=(8,50,129)).astype(np.float32);vx=rng.normal(size=(4,50,129)).astype(np.float32)
    y=rng.normal(size=8);vy=rng.normal(size=4);w=np.ones(8);ident={'smoke':1}
    full=fit_arrays(base,y,w,vx,vy,base,42,ident,steps=17)
    for step in (7,12):
        stopped=fit_arrays(base,y,w,vx,vy,base,42,ident,steps=step)
        resumed=fit_arrays(base,y,w,vx,vy,base,42,ident,steps=17,restore=copy.deepcopy(stopped))
        for key in ('model','best_state'):
            for name,tensor in full[key].items():torch.testing.assert_close(tensor,resumed[key][name],rtol=0,atol=0)
        assert full['trace']==resumed['trace'] and full['best_step']==resumed['best_step']
        torch.testing.assert_close(full['rng'],resumed['rng'],rtol=0,atol=0)
        for idx,item in full['optimizer']['state'].items():
            for key,value in item.items():torch.testing.assert_close(value,resumed['optimizer']['state'][idx][key],rtol=0,atol=0)
    # Match the original unresumed optimizer, weighting, selection and step-11 freeze.
    _,n=run.backend('BASE');flat=base.reshape(-1,129);mu,sd=flat.mean(0),flat.std(0)+1e-6
    torch.manual_seed(42);head=n.LegPool(False);opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=.01)
    for step in range(1,18):
        if step==11:head.proj.requires_grad_(False)
        opt.zero_grad();loss=F.binary_cross_entropy_with_logits(head(torch.from_numpy((base-mu)/sd)).flatten(),torch.tensor(y>0,dtype=torch.float32))
        loss.backward();opt.step()
    for key,value in head.state_dict().items():torch.testing.assert_close(value,full['model'][key],rtol=0,atol=0)
    from run_p6_linear_native_bce443 import variants_for
    pools=[(np.arange(50),np.arange(50,70)) for _ in range(443)]
    variants,weights=variants_for(pools,np.arange(443))
    assert sum(bool(v) for v in variants)==221 and sum(map(len,variants))==663 and np.isclose(weights.sum(),443)
    print('BCE legacy-equivalence, 7/12-step recovery, frozen projection and 443-week sampler passed',flush=True)
