"""Train the legacy BCE algorithm on new P6-linear ensemble signal rosters."""
import argparse
import hashlib
import json
import os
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
import yaml

import run_pseries_linear_seeds as p
from attention_followup import LegPool
from directional_three_seed import cache_path
from replay_equal_weight_model_books import legacy_inputs
from skipfill_short import ELIG_DIR,load_eligibility

ROOT,SRC,q=p.ROOT,p.SRC,p.q
OUT=ROOT/'outputs/p6_linear_native_bce_v1'
PARENT=ROOT/'outputs/p6_muon_linear_seeds_v1'
MODELS=ROOT/'outputs/p6_muon_seeds_v1'
DEPENDENCY=ROOT/'outputs/bce_local_updates_v1'
DATES=ROOT/'outputs/bce_old_roster_vectors_v1/dates.json'
PROTOCOL=ROOT/'docs/research_20261123_p6_linear_native_bce_protocol.md'
TRAINER=ROOT/'outputs/bce_three_encoder_v1/train_replay.py'
SEEDS=(42,43,44,45,46)
ENCODERS=(42,43,44)
FAMILY='P6_MUON_SQRELU'
read,sha=q.read,q.sha
_RAW_WRITE=q.write


def write(path,value):
    for attempt in range(20):
        try:_RAW_WRITE(path,value);return
        except PermissionError:
            if attempt==19:raise
            time.sleep(.05)


q.write=write


def bind():
    q.OUT=OUT;q.ARMS=('P6',FAMILY)


def verify():
    manifest=read(OUT/'input_manifest.json');q.verify(manifest)
    for name,digest in manifest['source'].items():assert sha(OUT/'source'/name)==digest,name
    assert sorted(str(path.resolve()) for path in ELIG_DIR.glob('*Q*.json'))==manifest['eligibility_files'],'eligibility inventory changed'


def phases():
    days={key:pd.DatetimeIndex(value) for key,value in read(DATES).items()}
    assert set(days)=={'train','validation','test'} and [len(days[k]) for k in ('train','validation','test')]==[473,123,295]
    assert all(v.is_unique and v.is_monotonic_increasing for v in days.values())
    return days


def specs():
    rows=read(PARENT/'specs.json');result={s['seed']:s for s in rows}
    assert set(result)==set(SEEDS) and all(s['arm']==FAMILY for s in result.values())
    return result


def load_linear(seed):
    folder=PARENT/FAMILY/f'seed{seed}';lock=read(folder/'validation_lock.json')
    assert lock['epochs']==12 and lock['heads_sha256']==sha(folder/'heads.pt')
    state=torch.load(folder/'heads.pt',map_location='cpu',weights_only=True);fitted={}
    for side,item in state.items():
        commit=torch.load(folder/f'{side}_training_state.pt',map_location='cpu',weights_only=True)
        assert commit['epoch']==12 and commit['history'][-1]['updates']==4896
        assert commit['input_hashes']==lock['input_hashes']
        for key in ('center','scale'):torch.testing.assert_close(item[key],commit[key],rtol=0,atol=0)
        for name,value in item['state'].items():torch.testing.assert_close(value,commit['best_state'][name],rtol=0,atol=0)
        model=p.linear.tail.model_for('linear',33).eval();model.load_state_dict(item['state'])
        fitted[side]=model,item['center'].numpy(),item['scale'].numpy()
    return fitted


def prepare():
    bind();OUT.mkdir(parents=True,exist_ok=True);assert PROTOCOL.is_file()
    done=read(PARENT/'report/complete.json');assert done['status']=='complete'
    for name,digest in done['evidence_sha256'].items():assert sha(name)==digest,name
    assert sha(ROOT/'docs/research_20261120_p6_muon_linear_seeds_results.md')==done['results_sha256']
    phases();records=specs()
    paths=[Path(__file__),ROOT/'scripts/report_p6_linear_native_bce.py',PROTOCOL,DATES,TRAINER,
        ROOT/'outputs/bce_equiv_init_v1/run.py',ROOT/'outputs/bce_basket_sizes_v1/run.py',ROOT/'outputs/bce_final_audit_v1/audit.py',
        PARENT/'input_manifest.json',PARENT/'parents_manifest.json',PARENT/'all_validation_locked.json',PARENT/'specs.json',
        PARENT/'report/complete.json',PARENT/'report/weekly.parquet',q.OLD/'frozen_manifest.json',
        ROOT/'scripts/replay_p6_linear_frozen_bce.py',ROOT/'scripts/report_anchor_judge_seeds.py',ROOT/'scripts/render_experiment_tree.py',
        ROOT/'scripts/report_rolling_anchor_seeds.py',ROOT/'outputs/p6_linear_frozen_bce_v1/weekly.parquet',
        ROOT/'outputs/p6_linear_frozen_bce_v1/complete.json',ROOT/'outputs/bce_final_audit_v1/complete_calendar_signals.csv',
        q.TAPE,q.TAPE.with_name('eligibility.parquet')]
    paths += [cache_path(seed) for seed in ENCODERS]+list(ELIG_DIR.glob('*Q*.json'))
    frozen=read(q.OLD/'frozen_manifest.json')['frozen_files']
    for name,digest in frozen.items():assert sha(SRC/name)==digest,name
    paths += [SRC/name for name in frozen]
    for module in list(sys.modules.values()):
        file=getattr(module,'__file__',None)
        if file and Path(file).is_file() and Path(file).suffix=='.py' and Path(file).resolve().is_relative_to(ROOT):paths.append(Path(file).resolve())
    for directory in (q.TRAIN,q.STANDARD/'validation',q.STANDARD/'history'):
        m=read(directory/'manifest.json');paths.append(directory/'manifest.json')
        for name,digest in m['files'].items():assert sha(directory/name)==digest;paths.append(directory/name)
    for seed,spec in records.items():
        q.verify_scores(spec,'validation');q.verify_scores(spec,'test');load_linear(seed)
        run=Path(spec['run']);cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
        assert cfg['seed']==seed and cfg['fit_cutoff']=='2018-01-01T00:00:00+08:00' and cfg['epochs']==8
        assert cfg['optimizer']=='muon' and cfg['temporal_ffn_activation']=='squared_relu'
        paths += [run/name for name in ('config.yaml','preprocessing.json','training_state.pt')]
        paths += [run/f'epoch_{e}.pt' for e in range(1,9)]
        paths += [Path(spec[k]) for k in ('validation_scores','test_scores','lock')]
        paths += [Path(spec[k]).with_suffix('.json') for k in ('validation_scores','test_scores')]
        folder=PARENT/FAMILY/f'seed{seed}'
        paths += [folder/name for name in ('heads.pt','validation_lock.json','input_manifest.json','long_training_state.pt','short_training_state.pt')]
    for book in ('L20','S10','LS50'):paths.append(PARENT/f'orders/test/{FAMILY}_linear/{book}.parquet')
    sources={}
    for path in sorted(set(paths)):
        if path.suffix!='.py':continue
        relative=path.resolve().relative_to(ROOT);target=OUT/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        payload=path.read_bytes()
        if target.exists():assert target.read_bytes()==payload,relative
        else:target.write_bytes(payload)
        sources[str(relative)]=sha(target)
    q.immutable(OUT/'input_manifest.json',dict(files={str(path):sha(path) for path in sorted(set(paths))},source=sources,
        eligibility_files=sorted(str(path.resolve()) for path in ELIG_DIR.glob('*Q*.json')),
        dependency=str(DEPENDENCY),parent=str(PARENT),vectors='final2018 e8, normalized final_norm, encoders42-44',
        ranking='five locked raw-mu epoch means then zscore and original33 residual head',legacy_bce_insample=True))
    q.immutable(OUT/'rule_lock.json',dict(train=473,validation=123,test=295,encoders=list(ENCODERS),ranking_seeds=list(SEEDS),
        signal_roster=[40,10],augmentation_pool=[50,20],short_exclusion=50,linear_boundary=[20,10],
        eligibility='SIGNAL: legacy pre2018 unrestricted/previous-quarter list plus positive-amount top40%; EXECUTION: parent modern eligibility',
        seed=61118,active_weeks=236,draws=3,augmentation_weight=.05,head_steps=100,freeze_after=10,
        fees=[[10,.0835],[30,.12]],test_policies=['plain_wide','plain_full','fixed5_wide','fixed5_full']))
    verify();q.state('prepared',new_heads=6,train=473,validation=123,test=295)


def wait_dependency():
    while True:
        note=read(DEPENDENCY/'state.json')
        if note['status'] in ('failed','halted','dependency_failed','complete_with_failures'):raise RuntimeError(f'predecessor failed: {note}')
        if note['status']=='complete':
            marker=read(DEPENDENCY/'complete.json');assert marker['status']=='complete'
            if 'result' in note:assert note['result']==marker
            assert sha(DEPENDENCY/'metrics.csv')==marker['metrics_sha256']
            assert sha(DEPENDENCY/'scan_selection_lock.json')==marker['selection_sha256']
            return
        q.state('waiting_dependency',dependency=note);time.sleep(30)


def cache_identity(seed,phase):
    return dict(manifest=sha(OUT/'input_manifest.json'),seed=seed,phase=phase,dates=phases()[phase].astype(str).tolist())


def dataset(spec,phase):
    run=Path(spec['run']);cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
    directory=q.TRAIN if phase=='train' else q.STANDARD/('validation' if phase=='validation' else 'history')
    cfg=dict(cfg,cache_path=str(directory/'weekly.parquet'),market_path=str(directory/'market_features.csv'),
        universe_path=str(directory/'universe.csv'),scores_only=True,frozen_preprocessing=read(run/'preprocessing.json'))
    data=p.arrays(cfg);indices=pd.DatetimeIndex(data[6]).get_indexer(phases()[phase])
    assert (indices>=cfg['lookback']-1).all(),'fixed BCE date cannot be silently dropped for warmup'
    return cfg,data,indices


@torch.inference_mode()
def export_cache(seed,phase):
    target=OUT/'exports'/f's{seed}_{phase}.npz';target.parent.mkdir(exist_ok=True)
    identity=cache_identity(seed,phase)
    if target.with_suffix('.json').exists():
        meta=read(target.with_suffix('.json'));assert meta['identity']==identity and meta['sha256']==sha(target);return
    spec=specs()[seed];run=Path(spec['run']);lock=read(spec['lock']);cfg,data,indices=dataset(spec,phase)
    if phase=='train':epochs=sorted(set(lock['epochs'])|({8} if seed in ENCODERS else set()))
    else:epochs=[8]
    model=p.build_model(cfg,data[8],data[9]).to('cuda').eval();mu={};vectors=None;checks=[]
    for epoch in epochs:
        model.load_state_dict(torch.load(run/f'epoch_{epoch}.pt',map_location='cuda',weights_only=True))
        pieces=[];zs=[];captured=[]
        hook=model.final_norm.register_forward_hook(lambda module,args,output:captured.append(output.detach()))
        try:
            for start in range(0,len(indices),4):
                ts=indices[start:start+4];captured.clear();batch=p.make_batch(data,ts,cfg,torch.device('cuda'))
                output=model(*batch);assert len(captured)==1
                z=F.normalize(captured[0],dim=-1).reshape(len(ts),len(data[7]),128)
                mask=torch.as_tensor(data[4][ts],device='cuda');z=z.masked_fill(~mask[...,None],0)
                pieces.append(output['mu_log'].cpu().numpy())
                if epoch==8 and seed in ENCODERS:zs.append(z.cpu().numpy())
                if start==0:
                    windows=batch[0];safe=windows.masked_fill(~mask[...,None,None],0).flatten(0,1)
                    encoded=torch.cat([model.encoder(part,normalize=False) for part in safe.split(model.chunk_size)])
                    direct=F.normalize(model.final_norm(encoded),dim=-1).reshape_as(z).masked_fill(~mask[...,None],0)
                    torch.testing.assert_close(z,direct,rtol=2e-5,atol=2e-6)
                    hook.remove();plain=model(*batch);torch.testing.assert_close(output['mu_log'],plain['mu_log'],rtol=2e-5,atol=2e-7,equal_nan=True)
                    hook=model.final_norm.register_forward_hook(lambda module,args,output:captured.append(output.detach()))
                    error=(output['mu_log']-plain['mu_log'])[mask].abs()
                    checks.append(dict(seed=seed,phase=phase,epoch=epoch,z_error=float((z-direct).abs().max()),mu_hook_error=float(error.max())))
                if start%100==0:print('export',seed,phase,epoch,start,len(indices),flush=True)
        finally:hook.remove()
        if phase=='train':mu[epoch]=np.concatenate(pieces)
        if zs:vectors=np.concatenate(zs)
    values=dict(dates=phases()[phase].values,symbols=np.asarray(data[7]),available=data[4][indices])
    if phase=='train':
        for side in ('long','short'):values[side]=np.mean([mu[e] for e in lock[side+'_epochs']],axis=0)
    if vectors is not None:values['z']=vectors
    temp=target.with_suffix('.partial.npz');np.savez(temp,**values);temp.replace(target)
    write(target.with_suffix('.json'),dict(identity=identity,sha256=sha(target),checks=checks))
    del data,model;torch.cuda.empty_cache()


def source(seed,phase):
    directory=q.TRAIN if phase=='train' else q.STANDARD/('validation' if phase=='validation' else 'history')
    days=phases()[phase];columns=list(dict.fromkeys(['date','symbol','amount',*p.linear.FEATURES]))
    frame=pd.read_parquet(directory/'weekly.parquet',columns=columns);frame.date=pd.to_datetime(frame.date)
    frame=frame.loc[frame.date.isin(days)].sort_values(['date','symbol']).reset_index(drop=True)
    if phase=='train':
        target=OUT/'exports'/f's{seed}_{phase}.npz';meta=read(target.with_suffix('.json'))
        assert meta['identity']==cache_identity(seed,phase) and meta['sha256']==sha(target)
        with np.load(target) as a:
            keys=pd.MultiIndex.from_product([pd.DatetimeIndex(a['dates']),a['symbols']],names=['date','symbol'])
            scores=pd.DataFrame(dict(score_long=a['long'].ravel(),score_short=a['short'].ravel()),index=keys).reset_index()
        frame=frame.merge(scores,on=['date','symbol'],validate='one_to_one')
    else:
        spec=specs()[seed];raw=pd.read_parquet(spec['validation_scores' if phase=='validation' else 'test_scores']);raw.date=pd.to_datetime(raw.date)
        lock=read(spec['lock']);parts=[]
        for side in ('long','short'):
            part=p.scalar_pair(raw,lock[side+'_epochs']).rename(columns={'score':'score_'+side});parts.append(part)
        frame=frame.merge(parts[0],on=['date','symbol'],validate='one_to_one').merge(parts[1],on=['date','symbol'],validate='one_to_one')
    inventory=read(OUT/'input_manifest.json')['eligibility_files'] if (OUT/'input_manifest.json').exists() else sorted(str(path.resolve()) for path in ELIG_DIR.glob('*Q*.json'))
    assert inventory==sorted(str(path.resolve()) for path in ELIG_DIR.glob('*Q*.json')),'eligibility inventory changed'
    eligible={Path(path).stem:set(read(path)['rz']) for path in inventory}
    frame['short_ok']=[True if day.year<2018 else symbol.split('.')[0] in eligible.get(str((day-pd.offsets.QuarterEnd(1)).to_period('Q')),set())
        for day,symbol in zip(frame.date,frame.symbol)]
    assert frame.date.nunique()==len(days)
    return p.normalize(frame)


def ranked_pools(rows,heads):
    for other in rows[1:]:
        pd.testing.assert_frame_equal(rows[0][['date','symbol','amount','short_ok']],other[['date','symbol','amount','short_ok']])
        np.testing.assert_array_equal(np.isfinite(rows[0].score_long),np.isfinite(other.score_long))
    long=p.linear.ranks.rank_mean([p.linear.full_order(row,'long',head) for row,head in zip(rows,heads)])
    long=long.symbol.head(50).to_numpy();assert len(long)==50
    short=p.linear.ranks.rank_mean([p.linear.full_order(row,'short',head,long) for row,head in zip(rows,heads)])
    short=short.symbol.head(20).to_numpy()
    assert len(short)==20,'signal roster needs20 eligible shorts; do not pad or delete fixed week'
    assert not set(long)&set(short)
    return long,short


def variants_for(groups,indices):
    active=set(np.random.default_rng(61118).choice(473,236,replace=False));draws=[]
    for row,(pool,t) in enumerate(zip(groups,indices)):
        variants=[];seen={(tuple(pool[0][:40]),tuple(pool[1][:10]))}
        if row in active:
            rng=np.random.default_rng(np.random.SeedSequence([61118,int(t),1]))
            for _ in range(3):
                pair=tuple(part[np.sort(rng.choice(len(part),n,replace=False))] for part,n in zip(pool,(40,10)))
                key=tuple(map(tuple,pair))
                if key not in seen:seen.add(key);variants.append(pair)
        draws.append(variants)
    weights=np.ones(473);extra=[]
    for row,variants in enumerate(draws):
        if variants:weights[row]=.95;extra += [.05/len(variants)]*len(variants)
    all_weights=np.r_[weights,extra];assert np.isclose(all_weights.sum(),473)
    return draws,all_weights


def build_inputs():
    verify();d,legacy_dates,*_=legacy_inputs();days=phases();heads=[load_linear(s) for s in SEEDS]
    groups={};rosters=[]
    for phase in days:
        frames=[source(seed,phase) for seed in SEEDS];byday=[dict(tuple(frame.groupby('date'))) for frame in frames]
        groups[phase]=[]
        for day in days[phase]:
            long,short=ranked_pools([part[day] for part in byday],heads);groups[phase].append((long,short))
            rosters.append(dict(phase=phase,date=day,longs='|'.join(long[:40]),shorts='|'.join(short[:10]),long_pool='|'.join(long),short_pool='|'.join(short)))
    pd.DataFrame(rosters).to_csv(OUT/'signal_baskets.csv',index=False)
    indices=legacy_dates.get_indexer(days['train']);assert (indices>=0).all()
    draws,weights=variants_for(groups['train'],indices);missing=[]
    def gap(day,pair,phase,variant=-1):
        t=legacy_dates.get_loc(day);ids=pd.Index(d['symbols']).get_indexer(np.r_[pair[0][:40],pair[1][:10]])
        assert (ids>=0).all() and len(np.unique(ids))==50
        valid=d['valid'][t,ids]&np.isfinite(d['y'][t,ids]);returns=np.expm1(np.where(valid,d['y'][t,ids],0.))
        missing.append(dict(phase=phase,date=day,variant=variant,missing_long=int((~valid[:40]).sum()),missing_short=int((~valid[40:]).sum())))
        return np.float32(returns[:40].mean()+returns[40:].mean()+.08/52)
    labels={phase:np.array([gap(day,pair,phase) for day,pair in zip(days[phase],groups[phase])]) for phase in days}
    augmented=np.array([gap(day,pair,'augmentation',j) for day,variants in zip(days['train'],draws) for j,pair in enumerate(variants)],dtype=np.float32)
    for seed in ENCODERS:
        features={};extra=[];encoder_sha=None
        for phase in days:
            target=OUT/'exports'/f's{seed}_{phase}.npz';assert sha(target)==read(target.with_suffix('.json'))['sha256']
            with np.load(target) as a:
                z=a['z'];symbols=pd.Index(a['symbols']);assert z.shape==(len(days[phase]),580,128)
                def xrow(row,pair):
                    ids=symbols.get_indexer(np.r_[pair[0][:40],pair[1][:10]]);assert (ids>=0).all()
                    x=np.column_stack((z[row,ids],np.repeat([1.,-1.],[40,10]))).astype(np.float32)
                    assert np.isfinite(x).all() and (np.linalg.norm(x[:,:128],axis=1)>.9).all()
                    return x
                features[dict(train='base',validation='vx',test='hx')[phase]]=np.stack([xrow(row,pair) for row,pair in enumerate(groups[phase])])
                if phase=='train':extra=[xrow(row,pair) for row,variants in enumerate(draws) for pair in variants]
        ax=np.stack(extra) if extra else np.empty((0,50,129),dtype=np.float32)
        path=OUT/f'seed{seed}_data.npz';temp=path.with_suffix('.partial.npz')
        np.savez(temp,**features,y=labels['train'],vy=labels['validation'],hy=labels['test'],
            aug_x=np.concatenate([features['base'],ax]),aug_y=np.r_[labels['train'],augmented],aug_w=weights)
        temp.replace(path)
    pd.DataFrame(missing).to_csv(OUT/'missing_returns.csv',index=False)
    inventory=[]
    for seed in ENCODERS:
        path=Path(specs()[seed]['run'])/'epoch_8.pt';state=torch.load(path,map_location='cpu',weights_only=True)
        h=hashlib.sha256()
        for key,value in sorted(state.items()):
            if key.startswith(('encoder.','final_norm.')):h.update(key.encode());h.update(value.contiguous().numpy().tobytes())
        inventory.append(dict(seed=seed,epoch=8,encoder_sha256=h.hexdigest(),checkpoint=str(path),checkpoint_sha256=sha(path)))
    assert len({r['encoder_sha256'] for r in inventory})==3
    write(OUT/'prepared_inputs.json',dict(manifest=sha(OUT/'input_manifest.json'),models=inventory,variants=sum(map(len,draws)),
        files={str(path):sha(path) for path in [OUT/'signal_baskets.csv',OUT/'missing_returns.csv',*[OUT/f'seed{s}_data.npz' for s in ENCODERS]]}))


def train_heads():
    verify();prepared=read(OUT/'prepared_inputs.json');q.verify(prepared)
    namespace=runpy.run_path(str(TRAINER));fit=namespace['fit'];fit.__globals__['OUT']=OUT;fit.__globals__['HASHES']={}
    selections=[];traces=[]
    for item in prepared['models']:
        seed=item['seed'];path=OUT/f'seed{seed}_data.npz'
        with np.load(path) as a:
            flat=a['base'].reshape(-1,129);mu,sd=flat.mean(0),flat.std(0)+1e-6
            for suffix in ('plain','fixed5'):
                arm='native_'+suffix;stamp=OUT/f'{arm}_s{seed}.json';checkpoint=OUT/f'{arm}_s{seed}.pt'
                identity=dict(manifest=sha(OUT/'input_manifest.json'),data=sha(path),encoder=item['encoder_sha256'],seed=seed,suffix=suffix)
                if stamp.exists():
                    committed=read(stamp);assert committed['identity']==identity and committed['checkpoint_sha256']==sha(checkpoint)
                    row=committed['selection'];trace=committed['trace'];assert len(trace)==100
                else:
                    assert not checkpoint.exists(),'uncommitted BCE head requires inspection, not silent overwrite'
                    x,y,w=(a['base'],a['y'],np.ones(473)) if suffix=='plain' else (a['aug_x'],a['aug_y'],a['aug_w'])
                    trace=[];row=fit(x,y,w,a['vx'],a['vy'],mu,sd,seed,arm,item['encoder_sha256'],trace)
                    assert len(trace)==100
                    write(stamp,dict(identity=identity,checkpoint_sha256=sha(checkpoint),selection=row,trace=trace))
                cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
                np.testing.assert_array_equal(cp['mu'],mu);np.testing.assert_array_equal(cp['sd'],sd)
                assert cp['encoder_sha256']==item['encoder_sha256'] and 1<=row['step']<=100
                selections.append(row);traces.extend(trace)
    assert len(selections)==6 and len(traces)==600
    pd.DataFrame(traces).to_csv(OUT/'training_loss.csv',index=False)
    q.immutable(OUT/'validation_lock.json',dict(selections=selections,prepared_sha256=sha(OUT/'prepared_inputs.json'),
        heads={row['path']:sha(row['path']) for row in selections},trace_sha256=sha(OUT/'training_loss.csv')))


def predict():
    lock=read(OUT/'validation_lock.json');assert lock['prepared_sha256']==sha(OUT/'prepared_inputs.json')
    assert lock['trace_sha256']==sha(OUT/'training_loss.csv');parts={};members=[]
    for row in lock['selections']:
        assert sha(row['path'])==lock['heads'][row['path']]
        cp=torch.load(row['path'],map_location='cpu',weights_only=True);head=LegPool(False).eval();head.load_state_dict(cp['state'])
        with np.load(OUT/f"seed{row['encoder_seed']}_data.npz") as a:
            for phase,key,label in (('validation','vx','vy'),('test','hx','hy')):
                with torch.no_grad():logit=head((torch.from_numpy(a[key])-cp['mu'])/cp['sd']).flatten().numpy()
                parts.setdefault((phase,row['arm']),[]).append(logit)
                members.extend(dict(phase=phase,date=day,arm=row['arm'],seed=row['encoder_seed'],logit=float(v),gap=float(g))
                    for day,v,g in zip(phases()[phase],logit,a[label]))
    frames=[]
    for phase in ('validation','test'):
        frame=pd.DataFrame({arm:np.mean(parts[phase,arm],axis=0) for arm in ('native_plain','native_fixed5')},index=phases()[phase]).rename_axis('date').reset_index()
        frames.append(frame.assign(phase=phase))
    pd.concat(frames,ignore_index=True).to_csv(OUT/'signals.csv',index=False)
    pd.DataFrame(members).to_csv(OUT/'member_logits.csv',index=False)


def run():
    bind();verify()
    with q.exclusive(OUT/'supervisor.lock'):
        wait_dependency();verify()
        with q.exclusive(q.DATA/'gpu.lock',wait=True):
            for phase in phases():
                for seed in (SEEDS if phase=='train' else ENCODERS):
                    while shutil.disk_usage(ROOT).free<3*1024**3:q.state('waiting_disk');time.sleep(30)
                    verify();q.state('exporting',phase=phase,seed=seed);export_cache(seed,phase)
        if (OUT/'prepared_inputs.json').exists():q.verify(read(OUT/'prepared_inputs.json'))
        else:q.state('building_rosters');build_inputs()
        q.state('training_heads');train_heads();verify();q.state('locked_scoring');predict()
        from report_p6_linear_native_bce import publish
        q.state('reporting');publish();verify();q.state('complete',result=read(OUT/'complete.json'))


def self_check():
    bind();rng=np.random.default_rng(42)
    groups=[(np.array([f'l{i}' for i in range(50)]),np.array([f's{i}' for i in range(20)])) for _ in range(473)]
    draws,w=variants_for(groups,np.arange(473));assert len(draws)==473 and sum(bool(x) for x in draws)==236
    assert sum(map(len,draws))==708 and np.isclose(w.sum(),473)
    orders=[pd.DataFrame(dict(symbol=order)) for order in (['a','b','c'],['c','b','a'],['a','c','b'],['b','a','c'],['c','a','b'])]
    pd.testing.assert_frame_equal(p.linear.ranks.rank_mean(orders),p.linear.ranks.rank_mean(orders[::-1],SEEDS[::-1]))
    x=rng.normal(size=(4,50,128)).astype(np.float32);x/=np.linalg.norm(x,axis=-1,keepdims=True)
    x=np.concatenate([x,np.tile(np.repeat([1.,-1.],[40,10]),(4,1))[...,None]],axis=-1).astype(np.float32)
    mu=x.reshape(-1,129).mean(0);sd=x.reshape(-1,129).std(0)+1e-6;head=LegPool(False)
    z=head(torch.from_numpy((x-mu)/sd)).flatten();y=torch.tensor([0.,1.,0.,1.]);loss=F.binary_cross_entropy_with_logits(z,y)
    gradient=torch.autograd.grad(loss,z)[0];torch.testing.assert_close(gradient,(torch.sigmoid(z)-y)/4)
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'input';path.write_text('before');identity=dict(files={str(path):sha(path)});q.verify(identity);path.write_text('after')
        try:q.verify(identity)
        except AssertionError:pass
        else:raise AssertionError('source drift accepted')
    print('self-check passed: legacy augmentation mass, rank invariance, train normalization/BCE gradient and source drift',flush=True)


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
