"""Paired 443-week native/legacy BCE repair; keep the failed 473-week batch intact."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import run_p6_linear_native_bce as n
from directional_2018_experiment import groups_for

ROOT,q=n.ROOT,n.q
OUT=ROOT/'outputs/p6_linear_native_bce443_v1'
OLD=ROOT/'outputs/bce_old_roster_vectors_v1'
FAILED=ROOT/'outputs/p6_linear_native_bce_v1'
COVERAGE=FAILED/'training_coverage_20261123.csv'
PROTOCOL=ROOT/'docs/research_20261123_p6_linear_native_bce443_protocol.md'
FAMILIES=('native','old443')
ARMS=tuple(f'{family}_{suffix}' for family in FAMILIES for suffix in ('plain','fixed5'))
ENCODERS=n.ENCODERS
read,write,sha=n.read,n.write,n.sha
_MAKE_BATCH=n.p.make_batch


def phases():
    original={key:pd.DatetimeIndex(value) for key,value in read(n.DATES).items()}
    coverage=pd.read_csv(COVERAGE,parse_dates=['date'])
    np.testing.assert_array_equal(coverage.date,original['train'])
    assert len(coverage)==473 and int(coverage.available_stocks.eq(0).sum())==30
    original['train']=pd.DatetimeIndex(coverage.loc[coverage.available_stocks.gt(0),'date'])
    assert [len(original[k]) for k in ('train','validation','test')]==[443,123,295]
    assert coverage.loc[coverage.available_stocks.gt(0),'available_stocks'].min()==158
    return original


def checked_batch(data,dates,cfg,device):
    batch=_MAKE_BATCH(data,dates,cfg,device)
    assert batch[3].any(dim=1).all(),f'empty retained model input at {[str(data[6][t]) for t in dates]}; no further dates may be dropped'
    return batch


def bind():
    n.OUT=OUT;n.phases=phases;n.bind();n.p.make_batch=checked_batch


def verify():n.verify()


def old_models():
    rows=read(OLD/'model_inventory.json')['models']
    return {item['encoder_seed']:item for item in rows if item['family']=='old'}


def prepare():
    bind();OUT.mkdir(parents=True,exist_ok=True);assert PROTOCOL.is_file()
    previous=read(FAILED/'input_manifest.json')
    for path,digest in previous['files'].items():assert sha(path)==digest,path
    days=phases();coverage=pd.read_csv(COVERAGE,parse_dates=['date'])
    paths=[Path(path) for path in previous['files']]
    paths += [Path(__file__),ROOT/'scripts/report_p6_linear_native_bce443.py',PROTOCOL,COVERAGE,
        FAILED/'input_manifest.json',OLD/'model_inventory.json',OLD/'inputs.json',OLD/'common_baskets.csv']
    inventory=old_models();assert set(inventory)==set(ENCODERS)
    for seed in ENCODERS:
        paths.append(OLD/f'old_s{seed}_data.npz')
        model=Path(inventory[seed]['run']);paths += [model/name for name in ('config.yaml','preprocessing.json','best.pt')]
        with np.load(OLD/f'old_s{seed}_data.npz') as a:
            assert a['base'].shape==(473,50,129) and a['vx'].shape==(123,50,129) and a['hx'].shape==(295,50,129)
    for module in list(sys.modules.values()):
        file=getattr(module,'__file__',None)
        if file and Path(file).is_file() and Path(file).suffix=='.py' and Path(file).resolve().is_relative_to(ROOT):paths.append(Path(file).resolve())
    sources={}
    for path in sorted(set(paths)):
        if path.suffix!='.py':continue
        relative=path.resolve().relative_to(ROOT);target=OUT/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        payload=path.read_bytes()
        if target.exists():assert target.read_bytes()==payload,relative
        else:target.write_bytes(payload)
        sources[str(relative)]=sha(target)
    q.immutable(OUT/'input_manifest.json',dict(files={str(path):sha(path) for path in sorted(set(paths))},source=sources,
        eligibility_files=previous['eligibility_files'],original_train_weeks=473,train_weeks=443,dropped=30,
        families=list(FAMILIES),legacy_bce_insample=True,dependency=str(n.DEPENDENCY)))
    q.immutable(OUT/'dates.json',{key:values.astype(str).tolist() for key,values in days.items()})
    q.immutable(OUT/'rule_lock.json',dict(families=list(FAMILIES),train=443,validation=123,test=295,
        active_weeks=221,sampler_seed=61118,draws=3,augmentation_weight=.05,heads=12,steps=100,freeze_after=10,
        native_roster='five P6-linear ranks, Top40/Bottom10; Top50/Bottom20 augmented; common Top50 short exclusion',
        old_roster='original legacy groups, cached old encoder base/vx/hx; old all-stock z for new augmentation',
        own_labels=True,signal_roster=[40,10],execution_roster=[20,10],fees=[[10,.0835],[30,.12]],
        original473_frozen_control=True,no_further_date_drops=True))
    verify();q.state('prepared',train=443,dropped=30,heads=12)


def variants_for(groups,indices):
    count=len(groups);assert count==443 and len(indices)==count
    active=set(np.random.default_rng(61118).choice(count,count//2,replace=False));draws=[]
    for row,(pool,t) in enumerate(zip(groups,indices)):
        variants=[];seen={(tuple(pool[0][:40]),tuple(pool[1][:10]))}
        if row in active:
            rng=np.random.default_rng(np.random.SeedSequence([61118,int(t),1]))
            for _ in range(3):
                pair=tuple(part[np.sort(rng.choice(len(part),size,replace=False))] for part,size in zip(pool,(40,10)))
                key=tuple(map(tuple,pair))
                if key not in seen:seen.add(key);variants.append(pair)
        draws.append(variants)
    base=np.ones(count);extra=[]
    for row,variants in enumerate(draws):
        if variants:base[row]=.95;extra += [.05/len(variants)]*len(variants)
    weights=np.r_[base,extra];assert np.isclose(weights.sum(),443)
    return draws,weights


def build_inputs():
    verify();d,legacy_dates,baskets,*_=n.legacy_inputs();days=phases();positions={phase:legacy_dates.get_indexer(values) for phase,values in days.items()}
    assert all((ids>=0).all() for ids in positions.values())
    native={};heads=[n.load_linear(seed) for seed in n.SEEDS];rosters=[]
    for phase in days:
        byday=[dict(tuple(n.source(seed,phase).groupby('date'))) for seed in n.SEEDS];native[phase]=[]
        for day in days[phase]:
            pair=n.ranked_pools([frame[day] for frame in byday],heads);native[phase].append(pair)
    old_groups=groups_for(d,legacy_dates)
    old={phase:[tuple(np.asarray(d['symbols'])[part[:limit]] for part,limit in zip(old_groups[t],(50,20))) for t in ids]
         for phase,ids in positions.items()}
    groups_by_family={'native':native,'old443':old};all_draws={};missing=[];labels={};weights_by_family={}
    def gap(day,pair,family,phase,variant=-1):
        t=legacy_dates.get_loc(day);ids=pd.Index(d['symbols']).get_indexer(np.r_[pair[0][:40],pair[1][:10]])
        assert (ids>=0).all() and len(np.unique(ids))==50
        valid=d['valid'][t,ids]&np.isfinite(d['y'][t,ids]);returns=np.expm1(np.where(valid,d['y'][t,ids],0.))
        missing.append(dict(family=family,phase=phase,date=day,variant=variant,missing_long=int((~valid[:40]).sum()),missing_short=int((~valid[40:]).sum())))
        return np.float32(returns[:40].mean()+returns[40:].mean()+.08/52)
    for family,groups in groups_by_family.items():
        draws,weights=variants_for(groups['train'],positions['train']);all_draws[family]=draws;weights_by_family[family]=weights
        family_labels={phase:np.array([gap(day,pair,family,phase) for day,pair in zip(days[phase],groups[phase])]) for phase in days}
        family_labels['aug_y']=np.r_[family_labels['train'],np.array([gap(day,pair,family,'augmentation',j) for day,variants in zip(days['train'],draws) for j,pair in enumerate(variants)],dtype=np.float32)]
        labels[family]=family_labels
        for phase,pairs in groups.items():
            for day,pair in zip(days[phase],pairs):rosters.append(dict(family=family,phase=phase,date=day,variant=-1,
                longs='|'.join(pair[0][:40]),shorts='|'.join(pair[1][:10]),long_pool='|'.join(pair[0]),short_pool='|'.join(pair[1])))
        for day,variants in zip(days['train'],draws):
            for j,pair in enumerate(variants):rosters.append(dict(family=family,phase='augmentation',date=day,variant=j,
                longs='|'.join(pair[0]),shorts='|'.join(pair[1]),long_pool='',short_pool=''))
    old_dates=pd.DatetimeIndex(read(n.DATES)['train']);keep=old_dates.get_indexer(days['train']);assert (keep>=0).all()
    inventory=[]
    for family,groups in groups_by_family.items():
        for seed in ENCODERS:
            features={};extra=[]
            if family=='old443':
                cache=n.cache_path(seed)
                with np.load(cache) as a:
                    np.testing.assert_array_equal(pd.to_datetime(a['dates']),legacy_dates)
                    np.testing.assert_array_equal(a['symbols'],d['symbols']);z=a['z']
                vector_rows={phase:z[ids] for phase,ids in positions.items()};symbols=pd.Index(d['symbols'])
                encoder_sha=old_models()[seed]['encoder_sha256']
            for phase in days:
                if family=='native':
                    cache=OUT/'exports'/f's{seed}_{phase}.npz';meta=read(cache.with_suffix('.json'))
                    assert meta['identity']==n.cache_identity(seed,phase) and meta['sha256']==sha(cache)
                    with np.load(cache) as a:zz=a['z'];symbols=pd.Index(a['symbols'])
                else:zz=vector_rows[phase]
                assert zz.shape==(len(days[phase]),580,128)
                def xrow(row,pair):
                    ids=symbols.get_indexer(np.r_[pair[0][:40],pair[1][:10]]);assert (ids>=0).all()
                    x=np.column_stack((zz[row,ids],np.repeat([1.,-1.],[40,10]))).astype(np.float32)
                    assert np.isfinite(x).all() and (np.linalg.norm(x[:,:128],axis=1)>.9).all();return x
                features[dict(train='base',validation='vx',test='hx')[phase]]=np.stack([xrow(row,pair) for row,pair in enumerate(groups[phase])])
                if phase=='train':extra=[xrow(row,pair) for row,variants in enumerate(all_draws[family]) for pair in variants]
            if family=='old443':
                with np.load(OLD/f'old_s{seed}_data.npz') as a:
                    for key,expected in (('base',a['base'][keep]),('vx',a['vx']),('hx',a['hx'])):np.testing.assert_array_equal(features[key],expected)
                    for phase, expected in (('train', a['y'][keep]), ('validation', a['vy'])):
                        np.testing.assert_allclose(labels[family][phase], expected, rtol=0, atol=1e-7)
                        np.testing.assert_array_equal(labels[family][phase] > 0, expected > 0)
                        labels[family][phase] = expected.copy()
                    labels[family]['aug_y'][:len(keep)] = labels[family]['train']
                del z,vector_rows
            else:
                state=torch.load(Path(n.specs()[seed]['run'])/'epoch_8.pt',map_location='cpu',weights_only=True);h=hashlib.sha256()
                for key,value in sorted(state.items()):
                    if key.startswith(('encoder.','final_norm.')):h.update(key.encode());h.update(value.contiguous().numpy().tobytes())
                encoder_sha=h.hexdigest()
            ax=np.stack(extra) if extra else np.empty((0,50,129),dtype=np.float32)
            path=OUT/f'{family}_s{seed}_data.npz';temp=path.with_suffix('.partial.npz')
            np.savez(temp,**features,y=labels[family]['train'],vy=labels[family]['validation'],hy=labels[family]['test'],
                aug_x=np.concatenate([features['base'],ax]),aug_y=labels[family]['aug_y'],aug_w=weights_by_family[family]);temp.replace(path)
            inventory.append(dict(family=family,seed=seed,encoder_sha256=encoder_sha,cache=str(path)))
    for family in FAMILIES:assert len({row['encoder_sha256'] for row in inventory if row['family']==family})==3
    pd.DataFrame(rosters).to_csv(OUT/'signal_baskets.csv',index=False);pd.DataFrame(missing).to_csv(OUT/'missing_returns.csv',index=False)
    files=[OUT/'signal_baskets.csv',OUT/'missing_returns.csv',*[Path(row['cache']) for row in inventory]]
    write(OUT/'prepared_inputs.json',dict(manifest=sha(OUT/'input_manifest.json'),models=inventory,
        variants={family:sum(map(len,draws)) for family,draws in all_draws.items()},files={str(path):sha(path) for path in files}))


def fit(x,y,w,vx,vy,mu,sd,seed,arm,encoder_sha,trace,n_train=443):
    xx=torch.from_numpy((x-mu)/sd);vv=torch.from_numpy((vx-mu)/sd)
    yy=torch.tensor(y>0,dtype=torch.float32);vt=torch.tensor(vy>0,dtype=torch.float32);wt=torch.tensor(w,dtype=torch.float32)
    assert len(vy)==123 and np.isclose(w.sum(),n_train)
    torch.manual_seed(seed);head=n.LegPool(False)
    opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=.01);best=np.inf
    for step in range(1,101):
        if step==11:head.proj.requires_grad_(False);frozen=[param.detach().clone() for param in head.proj.parameters()]
        opt.zero_grad();loss=(F.binary_cross_entropy_with_logits(head(xx).flatten(),yy,reduction='none')*wt).sum()/n_train
        loss.backward();opt.step()
        with torch.no_grad():value=F.binary_cross_entropy_with_logits(head(vv).flatten(),vt).item()
        trace.append(dict(arm=arm,head_seed=seed,encoder_seed=seed,step=step,train_bce=float(loss),val_bce=value))
        if value<best:best=value;selected=step;state=copy.deepcopy(head.state_dict())
    assert all(torch.equal(a,b) for a,b in zip(frozen,head.proj.parameters()))
    path=OUT/f'{arm}_s{seed}.pt';temp=path.with_suffix('.tmp')
    torch.save(dict(state=state,mu=torch.from_numpy(mu),sd=torch.from_numpy(sd),head_seed=seed,encoder_seed=seed,encoder_sha256=encoder_sha),temp);temp.replace(path)
    return dict(arm=arm,head_seed=seed,encoder_seed=seed,encoder_sha256=encoder_sha,step=selected,val_bce=best,path=str(path))


def train_heads():
    verify();prepared=read(OUT/'prepared_inputs.json');q.verify(prepared);selections=[];traces=[]
    for item in prepared['models']:
        seed=item['seed'];family=item['family'];path=Path(item['cache'])
        with np.load(path) as a:
            flat=a['base'].reshape(-1,129);mu,sd=flat.mean(0),flat.std(0)+1e-6
            for suffix in ('plain','fixed5'):
                arm=family+'_'+suffix;checkpoint=OUT/f'{arm}_s{seed}.pt';stamp=checkpoint.with_suffix('.json')
                identity=dict(manifest=sha(OUT/'input_manifest.json'),data=sha(path),encoder=item['encoder_sha256'],seed=seed,suffix=suffix)
                if stamp.exists():
                    committed=read(stamp);assert committed['identity']==identity and committed['checkpoint_sha256']==sha(checkpoint)
                    row=committed['selection'];trace=committed['trace'];assert len(trace)==100
                else:
                    assert not checkpoint.exists(),'uncommitted paired BCE head requires inspection'
                    x,y,w=(a['base'],a['y'],np.ones(443)) if suffix=='plain' else (a['aug_x'],a['aug_y'],a['aug_w'])
                    trace=[];row=fit(x,y,w,a['vx'],a['vy'],mu,sd,seed,arm,item['encoder_sha256'],trace)
                    write(stamp,dict(identity=identity,checkpoint_sha256=sha(checkpoint),selection=row,trace=trace))
                cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
                np.testing.assert_array_equal(cp['mu'],mu);np.testing.assert_array_equal(cp['sd'],sd)
                assert cp['encoder_sha256']==item['encoder_sha256']
                selections.append(row);traces.extend(trace)
    assert len(selections)==12 and len(traces)==1200
    pd.DataFrame(traces).to_csv(OUT/'training_loss.csv',index=False)
    q.immutable(OUT/'validation_lock.json',dict(selections=selections,prepared_sha256=sha(OUT/'prepared_inputs.json'),
        heads={row['path']:sha(row['path']) for row in selections},trace_sha256=sha(OUT/'training_loss.csv')))


def predict():
    lock=read(OUT/'validation_lock.json');assert lock['prepared_sha256']==sha(OUT/'prepared_inputs.json')
    assert lock['trace_sha256']==sha(OUT/'training_loss.csv');parts={};members=[]
    for row in lock['selections']:
        assert sha(row['path'])==lock['heads'][row['path']]
        cp=torch.load(row['path'],map_location='cpu',weights_only=True);head=n.LegPool(False).eval();head.load_state_dict(cp['state'])
        family=row['arm'].rsplit('_',1)[0]
        with np.load(OUT/f"{family}_s{row['encoder_seed']}_data.npz") as a:
            for phase,key,label in (('validation','vx','vy'),('test','hx','hy')):
                with torch.no_grad():values=head((torch.from_numpy(a[key])-cp['mu'])/cp['sd']).flatten().numpy()
                parts.setdefault((phase,row['arm']),[]).append(values)
                members.extend(dict(phase=phase,date=day,arm=row['arm'],seed=row['encoder_seed'],logit=float(v),gap=float(g))
                    for day,v,g in zip(phases()[phase],values,a[label]))
    frames=[]
    for phase in ('validation','test'):
        frame=pd.DataFrame({arm:np.mean(parts[phase,arm],axis=0) for arm in ARMS},index=phases()[phase]).rename_axis('date').reset_index()
        frames.append(frame.assign(phase=phase))
    pd.concat(frames,ignore_index=True).to_csv(OUT/'signals.csv',index=False);pd.DataFrame(members).to_csv(OUT/'member_logits.csv',index=False)


def run():
    bind();verify()
    with q.exclusive(OUT/'supervisor.lock'):
        n.wait_dependency();verify()
        with q.exclusive(q.DATA/'gpu.lock',wait=True):
            for phase in phases():
                for seed in (n.SEEDS if phase=='train' else ENCODERS):
                    while shutil.disk_usage(ROOT).free<3*1024**3:q.state('waiting_disk');time.sleep(30)
                    verify();q.state('exporting',phase=phase,seed=seed);n.export_cache(seed,phase)
        if (OUT/'prepared_inputs.json').exists():q.verify(read(OUT/'prepared_inputs.json'))
        else:q.state('building_paired_rosters');build_inputs()
        q.state('training_heads',heads=12);train_heads();verify();q.state('locked_scoring');predict()
        from report_p6_linear_native_bce443 import publish
        q.state('reporting');publish();verify();q.state('complete',result=read(OUT/'complete.json'))


def self_check():
    global OUT, _MAKE_BATCH
    bind();days=phases();assert len(days['train'])==443
    groups=[(np.arange(50),np.arange(60,80)) for _ in range(443)]
    draws,w=variants_for(groups,np.arange(100,543));assert sum(bool(v) for v in draws)==221 and np.isclose(w.sum(),443)
    with tempfile.TemporaryDirectory() as directory:
        saved=OUT;OUT=Path(directory);old=runpy.run_path(str(n.TRAINER))['fit'];old.__globals__['OUT']=OUT;old.__globals__['HASHES']={}
        try:
            with np.load(OLD/'old_s42_data.npz') as a:x,y,vx,vy=(a[key].copy() for key in ('base','y','vx','vy'))
            flat=x.reshape(-1,129);mu,sd=flat.mean(0),flat.std(0)+1e-6;old_trace=[];new_trace=[]
            row=old(x,y,np.ones(473),vx,vy,mu,sd,42,'old_probe','probe',old_trace)
            reference=torch.load(row['path'],map_location='cpu',weights_only=True)
            row2=fit(x,y,np.ones(473),vx,vy,mu,sd,42,'new_probe','probe',new_trace,n_train=473)
            current=torch.load(row2['path'],map_location='cpu',weights_only=True)
            assert row['step']==row2['step'] and row['val_bce']==row2['val_bce']
            for key,value in reference['state'].items():torch.testing.assert_close(value,current['state'][key],rtol=0,atol=0)
            np.testing.assert_array_equal(pd.DataFrame(old_trace)[['train_bce','val_bce']],pd.DataFrame(new_trace)[['train_bce','val_bce']])
            keep=np.flatnonzero(pd.DatetimeIndex(read(n.DATES)['train']).isin(days['train']))
            x443,y443=x[keep],y[keep];flat443=x443.reshape(-1,129)
            mu443,sd443=flat443.mean(0),flat443.std(0)+1e-6;trace443=[]
            row443=fit(x443,y443,np.ones(443),vx,vy,mu443,sd443,42,'matched443_probe','probe',trace443)
            assert len(trace443)==100 and np.isfinite(row443['val_bce'])
            checked=torch.load(row443['path'],map_location='cpu',weights_only=True)
            np.testing.assert_array_equal(checked['mu'].numpy(),mu443)
            original_batch=_MAKE_BATCH
            try:
                _MAKE_BATCH=lambda *args:(None,None,None,torch.zeros((1,580),dtype=torch.bool))
                fake=(None,None,None,None,None,None,np.array(['2003-01-03'],dtype='datetime64[D]'))
                try:checked_batch(fake,[0],None,'cpu')
                except AssertionError as error:assert '2003-01-03' in str(error)
                else:raise AssertionError('empty available batch was accepted')
            finally:_MAKE_BATCH=original_batch
        finally:OUT=saved
    print('self-check passed: exact443 filter,221 sampler/mass,473 original fit curves/selection/weights exact,443 fit/scaler and empty-batch rejection',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);flags=parser.add_mutually_exclusive_group()
    for name in ('prepare','self-check','run'):flags.add_argument('--'+name,action='store_true')
    args=parser.parse_args();bind();torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        try:
            if args.self_check:self_check()
            elif args.run:run()
            else:prepare()
        except Exception as error:
            if args.run:q.state('failed',error=repr(error))
            raise
