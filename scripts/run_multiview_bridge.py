"""Frozen multimodal-style time-series adapters, dispatched by the durable worker."""
import argparse
import ast
import copy
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time

os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.dont_write_bytecode = True
ROOT = Path(os.environ.get('QUANT_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT/'outputs/multiview_bridge_v1'
ATTEMPT_ID = 'a003'
ATTEMPT = OUT/'attempts'/ATTEMPT_ID
SOURCE = ATTEMPT/'source'
PARENT = ROOT/'outputs/pretrained_old_bce128_v1'
PRIOR = ROOT/'outputs/pretrained_longshort_v1'
OLD = ROOT/'outputs/bce_old_roster_vectors_v1'
QUEUE = ROOT/'outputs/research_worker_v1'
SEEDS = (42, 43, 44)
ARMS = ('FREE_K', 'FREE_C', 'STATE', 'FUSION', 'NO_STATE', 'MEAN', 'BASE_STATE', 'BASE_FUSION')
PROTOCOL = ROOT/'docs/research_20261201_multiview_bridge_protocol.md'


class FrozenImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if '.' in fullname and fullname.split('.')[0] != 'quant_mvp':
            return None
        stem = SOURCE/'src'/Path(*fullname.split('.')) if fullname.split('.')[0] == 'quant_mvp' else SOURCE/'scripts'/fullname
        if stem.with_suffix('.py').is_file():
            return importlib.util.spec_from_file_location(fullname, stem.with_suffix('.py'))
        if (stem/'__init__.py').is_file():
            return importlib.util.spec_from_file_location(fullname, stem/'__init__.py', submodule_search_locations=[str(stem)])
        return None


if SOURCE.is_dir():
    sys.meta_path.insert(0, FrozenImports())
    _original_run_path = runpy.run_path
    def frozen_run_path(path, *args, **kwargs):
        target=Path(path)
        target=target if target.is_absolute() else ROOT/target
        relative=target.resolve().relative_to(ROOT)
        if relative.parts[0]=='outputs':
            frozen=SOURCE/relative
            if not frozen.is_file():raise RuntimeError(f'Unfrozen output-code dependency: {target}')
            target=frozen
        return _original_run_path(str(target),*args,**kwargs)
    runpy.run_path=frozen_run_path
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from quant_mvp.multiview_bridge import MultiViewBridge
import run_pretrained_old_bce128 as legacy
from run_pretrained_longshort import sha, read, write, immutable, stock_summaries


def stamp(stage, **fields):
    value = dict(stage=stage, pid=os.getpid(), updated_at=pd.Timestamp.now(tz='Asia/Shanghai').isoformat(), **fields)
    write(OUT/'progress'/f'{stage}.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def committed(path, files, **fields):
    write(path, dict(status='complete', attempt=ATTEMPT_ID, **fields,
        files={str(Path(p).resolve()):sha(p) for p in files}))


def check_complete(path):
    if not Path(path).exists():
        return False
    value = read(path)
    assert value['status'] == 'complete'
    for name, digest in value['files'].items():
        assert sha(name) == digest, name
    return True


def prepare():
    assert not (ATTEMPT/'jobs.json').exists(), 'Existing attempt: use queued jobs, do not rebuild its manifest'
    SOURCE.mkdir(parents=True, exist_ok=True)
    substitutions = []
    source_files=[file for folder in ('scripts','src/quant_mvp') for file in (ROOT/folder).glob('*.py')]
    source_files += [ROOT/'outputs'/name for name in ('bce_equiv_init_v1/run.py','bce_basket_sizes_v1/run.py','bce_final_audit_v1/audit.py')]
    for file in source_files:
            target = SOURCE/file.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            text = file.read_text(encoding='utf8')
            class BindRoot(ast.NodeTransformer):
                changed=False
                def visit_Subscript(self,node):
                    self.generic_visit(node)
                    if (isinstance(node.value,ast.Attribute) and node.value.attr=='parents'
                            and isinstance(node.slice,ast.Constant) and node.slice.value==1
                            and ast.unparse(node.value.value)=='Path(__file__).resolve()'):
                        self.changed=True
                        return ast.copy_location(ast.parse(f'Path({str(ROOT)!r})',mode='eval').body,node)
                    return node
                def visit_Call(self,node):
                    self.generic_visit(node)
                    if (isinstance(node.func,ast.Name) and node.func.id=='Path' and node.args
                            and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str)
                            and node.args[0].value.replace('\\','/').split('/')[0] in ('data','outputs','configs','docs')):
                        self.changed=True
                        node.args[0]=ast.Constant(str(ROOT/node.args[0].value))
                    return node
            binder=BindRoot();tree=binder.visit(ast.parse(text.lstrip('\ufeff')));ast.fix_missing_locations(tree)
            patched=ast.unparse(tree)+'\n';compile(patched,str(target),'exec')
            if binder.changed:
                substitutions.append(str(file.relative_to(ROOT)))
            target.write_bytes(patched.encode('utf8'))
    (SOURCE/'docs').mkdir(exist_ok=True)
    shutil.copy2(PROTOCOL, SOURCE/'docs'/PROTOCOL.name)
    shutil.copy2(ROOT/'docs/research_20261201_multiview_bridge_recovery02.md',SOURCE/'docs/research_20261201_multiview_bridge_recovery02.md')
    shutil.copy2(ROOT/'docs/research_20261201_multiview_bridge_recovery03.md',SOURCE/'docs/research_20261201_multiview_bridge_recovery03.md')
    paths = list(SOURCE.rglob('*.py'))+list((SOURCE/'docs').glob('*.md'))
    paths += [OLD/name for name in ('dates.json','common_baskets.csv','model_inventory.json','training_loss.csv','signals.csv','weekly.parquet')]
    paths += [OLD/f'old_s{s}_data.npz' for s in SEEDS]
    paths += [legacy.cache_path(s) for s in SEEDS]
    paths += [PARENT/name for name in ('complete.json','windows.json','window_reuse.json','window_keys.csv','prior_index.npy',
                                     'history_gap.npy','signals.csv','quality.csv','training_loss.csv','weekly.parquet','validation_lock.json')]
    for meta in (PARENT/'windows.json', PRIOR/'windows.json'):
        for name, digest in read(meta)['files'].items():
            assert sha(name) == digest
            if Path(name).name in ('windows.npy','observed.npy','stamps.npy','window_keys.csv'):
                paths.append(Path(name))
    for family in ('kronos','chronos'):
        folder = PARENT/'embeddings'/family
        assert sha(folder/'vectors.npy') == read(folder/'complete.json')['vectors_sha256']
        paths += [folder/'vectors.npy',folder/'complete.json']
    for seed in SEEDS:
        paths += [ROOT/f'outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt']
    paths += list((PRIOR/'models').glob('*/*'))
    paths += list((PRIOR/'vendor/Kronos/model').glob('*.py'))
    paths += [ROOT/'outputs/bce_equiv_init_v1/run.py', ROOT/'outputs/bce_final_audit_v1/audit.py',
              ROOT/'outputs/bce_final_audit_v1/complete_calendar_signals.csv',
              ROOT/'outputs/p6_linear_frozen_bce_v1/weekly.parquet']
    baseline = ROOT/'docs/evidence/20261123_combination_baseline/manifest.json'
    for name, digest in read(baseline)['files'].items():
        assert sha(ROOT/name) == digest
        paths.append(ROOT/name)
    snapshot = ROOT/'outputs/dataset_v2/standard_v1/snapshots/history/manifest.json'
    for name, digest in read(snapshot)['sources'].items():
        assert sha(name) == digest
        paths.append(Path(name))
    paths += [snapshot, legacy.frozen.TAPE, legacy.frozen.TAPE.with_name('eligibility.parquet')]
    paths += list((ROOT/'data/margin_eligibility').glob('*Q*.json'))
    for module in list(sys.modules.values()):
        name=getattr(module,'__file__',None)
        if name and Path(name).is_file() and Path(name).suffix=='.py' and Path(name).resolve().is_relative_to(ROOT/'outputs'):
            paths.append(Path(name).resolve())
    book = legacy.frozen.cases()['P6_MUON_SQRELU_linear']['folder']
    paths += [book/f'{tag}.parquet' for tag in ('L20','S10','LS50')]
    import importlib.metadata
    subprocess.run([sys.executable,'-B',str(SOURCE/'scripts/run_multiview_bridge.py'),'--help'],cwd=SOURCE,
        env=dict(os.environ,QUANT_PROJECT_ROOT=str(ROOT)),check=True,stdout=subprocess.DEVNULL,timeout=90)
    manifest = dict(files={str(p.resolve()):sha(p) for p in sorted(set(paths)) if p.is_file()},
        python=sys.version, versions={n:importlib.metadata.version(n) for n in ('torch','numpy','pandas','chronos-forecasting','transformers')},
        root_rewrites=substitutions, source=str(SOURCE), original_protocol_sha256=sha(PROTOCOL))
    immutable(ATTEMPT/'input_manifest.json', manifest)
    immutable(ATTEMPT/'rule_lock.json', dict(arms=ARMS,seeds=SEEDS,steps=100,train=473,validation=123,history=295,
        augmentation=708,loss='BCE plus 0.1 delta squared for residual arms',threshold=0,parameters=112177,
        new_adapter_free=True,projection=128,pca=False,history_days=256,microbatch=64))
    jobs = []
    python = str(PRIOR/'venv/Scripts/python.exe')
    script = str(SOURCE/'scripts/run_multiview_bridge.py')
    def add(name, args, deps=(), gpu=False, outputs=(), priority=100):
        jobid=f'multiview_{ATTEMPT_ID}_'+name
        jobs.append(dict(id=jobid,attempt=f'multiview-{ATTEMPT_ID}',priority=priority,resource='gpu' if gpu else 'cpu',
            cwd=str(SOURCE),hash_manifest=str(ATTEMPT/'input_manifest.json'),resume_safe=True,
            commands=[[python,'-B','-u',script,*args]],outputs=[str(OUT/p) for p in outputs],
            needs_states=[f'multiview_{ATTEMPT_ID}_'+dep for dep in deps],
            order_after_paths=[str(ROOT/'outputs/dyt_cs_soft_industry_v1/state.json')] if gpu else [],
            env=dict(QUANT_PROJECT_ROOT=str(ROOT),USE_TF='0',USE_FLAX='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1')))
    add('preflight',['preflight'],outputs=['preflight_cpu.json'],priority=10)
    add('data',['data'],['preflight'],outputs=['data_complete.json'],priority=20)
    for arm in ('FREE_K','FREE_C','STATE','BASE_STATE'):
        for seed in SEEDS:
            add(f'{arm}_{seed}',['train','--arm',arm,'--seed',str(seed)],['data'],
                outputs=[f'heads/{arm}_s{seed}.json'],priority=30)
    add('extract',['extract'],['data'],gpu=True,outputs=['tokens_complete.json'],priority=60)
    add('cuda',['cuda'],['extract'],gpu=True,outputs=['preflight_cuda.json'],priority=70)
    for arm in ('FUSION','NO_STATE','MEAN','BASE_FUSION'):
        for seed in SEEDS:
            add(f'{arm}_{seed}',['train','--arm',arm,'--seed',str(seed),'--device','cuda'],['cuda'],gpu=True,
                outputs=[f'heads/{arm}_s{seed}.json'],priority=80)
    add('lock',['lock'],[f'{arm}_{seed}' for arm in ARMS for seed in SEEDS],outputs=['validation_lock.json'],priority=90)
    add('predict',['predict'],['lock'],outputs=['predictions_complete.json'],priority=100)
    add('report',['report'],['predict'],outputs=['complete.json'],priority=110)
    import durable_research_worker as queue
    queue.validate_jobs(jobs)
    immutable(ATTEMPT/'jobs.json', dict(attempt=ATTEMPT_ID,jobs=jobs,supersedes=['a001','a002']))
    for j in jobs:
        queue.publish_job(QUEUE,j)
    write(OUT/'current_attempt.json',dict(attempt=ATTEMPT_ID,jobs=str(ATTEMPT/'jobs.json'),supersedes=['a001','a002']))
    stamp('registered',jobs=len(jobs),heads=24,input_manifest=sha(ATTEMPT/'input_manifest.json'))


def window_batch(positions):
    index = np.load(PARENT/'prior_index.npy')
    missing = np.flatnonzero(index < 0)
    inverse = np.full(len(index),-1,dtype=int);inverse[missing]=np.arange(len(missing))
    result=[]
    for name in ('windows.npy','observed.npy','stamps.npy'):
        a,b=[np.load(folder/name,mmap_mode='r') for folder in (PRIOR,PARENT)]
        value=np.empty((len(positions),*a.shape[1:]),dtype=a.dtype)
        known=index[positions]>=0
        value[known]=a[index[positions][known]]
        value[~known]=b[inverse[positions][~known]]
        result.append(value)
    return result


def state_features(x, mask):
    k_loc=x.mean(1);k_scale=x.std(1)+1e-5
    count=mask.sum(1)[:,None]
    c_loc=(x*mask[...,None]).sum(1)/count
    c_scale=np.sqrt((((x-c_loc[:,None])**2)*mask[...,None]).sum(1)/count)
    c_scale=np.where(c_scale>0,c_scale,1e-5)
    summary,_=stock_summaries(x,mask)
    value=np.column_stack([np.log(np.maximum(k_loc,1e-6)),np.log(np.maximum(k_scale,1e-6)),
                           np.log(np.maximum(c_loc,1e-6)),np.log(np.maximum(c_scale,1e-6)),summary])
    assert value.shape==(len(x),30) and np.isfinite(value).all()
    return value.astype(np.float32),c_loc,c_scale


def data():
    if check_complete(OUT/'data_complete.json'):
        return
    r=legacy.rosters();keys=pd.read_csv(PARENT/'window_keys.csv',parse_dates=['date'])
    lookup=pd.MultiIndex.from_frame(keys)
    index={p:np.array([lookup.get_indexer([(row.date,s) for s in (row.longs+'|'+row.shorts).split('|')])
             for row in r.loc[r.phase.eq(p)].itertuples()]) for p in ('train','validation','test','augmentation')}
    assert all((i>=0).all() for i in index.values())
    index['augmentation']=np.concatenate([index['train'],index['augmentation']])
    np.savez(OUT/'indices.npz',**index)
    z=np.lib.format.open_memmap(OUT/'raw_state.npy',mode='w+',dtype=np.float32,shape=(len(keys),30))
    for start in range(0,len(keys),256):
        end=min(start+256,len(keys));x,mask,_=window_batch(np.arange(start,end));z[start:end]=state_features(x,mask)[0]
        if start%4096==0:stamp('state_features',completed=end,total=len(keys))
    z.flush();flat=z[index['train']].reshape(-1,30);mu,sd=flat.mean(0),flat.std(0)+1e-6
    np.savez(OUT/'state_norm.npz',mu=mu,sd=sd)
    np.save(OUT/'state.npy',np.clip((z-mu)/sd,-5,5).astype(np.float32))
    with np.load(OLD/'old_s42_data.npz') as a:
        np.savez(OUT/'labels.npz',y=a['y'],vy=a['vy'],aug_y=a['aug_y'],aug_w=a['aug_w'],hy=np.load(PARENT/'history_gap.npy'))
    for seed in SEEDS:
        cp=torch.load(ROOT/f'outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt',weights_only=True,map_location='cpu')
        model=legacy.LegPool(False).eval();model.load_state_dict(cp['state']);values={}
        with np.load(OLD/f'old_s{seed}_data.npz') as a,torch.inference_mode():
            for key in ('base','vx','hx','aug_x'):
                values[key]=np.concatenate([model((torch.from_numpy(a[key][i:i+32])-cp['mu'])/cp['sd']).flatten().numpy()
                                           for i in range(0,len(a[key]),32)])
        np.savez(OUT/f'baseline_s{seed}.npz',**values)
    baseline=np.mean([np.load(OUT/f'baseline_s{s}.npz')['hx'] for s in SEEDS],axis=0)
    ref=pd.read_csv(legacy.frozen.SIGNAL,parse_dates=['date']).set_index('date').fixed_5
    days=pd.DatetimeIndex(read(OLD/'dates.json')['test'])
    np.testing.assert_allclose(baseline,ref.reindex(days),atol=2e-6,rtol=0)
    np.testing.assert_array_equal(baseline>0,ref.reindex(days)>0)
    files=[OUT/name for name in ('indices.npz','raw_state.npy','state_norm.npz','state.npy','labels.npz')]
    files += [OUT/f'baseline_s{s}.npz' for s in SEEDS]
    committed(OUT/'data_complete.json',files,stock_weeks=len(keys),train=473,validation=123,test=295,variants=708)


def extract():
    if check_complete(OUT/'tokens_complete.json'):
        return
    total=len(pd.read_csv(PARENT/'window_keys.csv'))
    meta=[]
    for family in ('kronos','chronos'):
        folder=OUT/'tokens'/family;folder.mkdir(parents=True,exist_ok=True)
        if check_complete(folder/'complete.json'):
            meta.append(folder/'complete.json');continue
        encoder=legacy.previous.Extractor(family)
        assert encoder.identity==read(PARENT/'embeddings'/family/'complete.json')['model_identity']
        def encode(pos):
            x,mask,stamp=window_batch(pos)
            with torch.inference_mode():
                if family=='kronos':
                    norm=np.clip((x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-5),-5,5)
                    ids=encoder.tokenizer.encode(torch.from_numpy(norm).to('cuda'),half=True)
                    _,h=encoder.model.decode_s1(*ids,stamp=torch.from_numpy(stamp).to('cuda'))
                    h=h.cpu().numpy();mean=(h*mask[...,None]).sum(1)/mask.sum(1)[:,None]
                    result=np.stack([h[:,-1],mean],axis=1)
                    old=np.load(PARENT/'embeddings/kronos/vectors.npy',mmap_mode='r')[pos]
                    np.testing.assert_allclose(h[:,-1],old,atol=3e-3,rtol=3e-3)
                else:
                    context=np.where(mask[:,None,:],np.swapaxes(x,1,2),np.nan)
                    hidden,ls=encoder.model.embed(context,context_length=256,batch_size=6*len(x))
                    h=np.stack([v.numpy() for v in hidden]);assert h.shape[1:]==(6,18,768)
                    weights=mask.reshape(len(mask),16,16).sum(-1)[:,None,:,None]
                    mean=(h[:,:,:16]*weights).sum(2)/weights.sum(2)
                    result=np.stack([mean,h[:,:,-1]],axis=2)
                    old=np.load(PARENT/'embeddings/chronos/vectors.npy',mmap_mode='r')[pos].reshape(-1,6,768)
                    np.testing.assert_allclose(h[:,:,-3],old,atol=3e-3,rtol=3e-3)
                    _,loc,scale=state_features(x,mask)
                    np.testing.assert_allclose(np.stack([v[0].numpy().reshape(-1) for v in ls]),loc,atol=1e-3,rtol=1e-4)
                    np.testing.assert_allclose(np.stack([v[1].numpy().reshape(-1) for v in ls]),scale,atol=1e-3,rtol=1e-4)
                assert np.isfinite(result).all()
                return result.astype(np.float32)
        probe=np.array([0,total//2,total-1]);batch=encode(probe)
        singles=np.concatenate([encode(probe[i:i+1]) for i in range(3)])
        reverse=encode(probe[::-1])[::-1]
        np.testing.assert_allclose(batch,singles,atol=5e-4,rtol=5e-4)
        np.testing.assert_allclose(batch,reverse,atol=5e-4,rtol=5e-4)
        write(folder/'preflight.json',dict(status='passed',batch_max_error=float(np.abs(batch-singles).max()),
            permutation_max_error=float(np.abs(batch-reverse).max()),shape=list(batch.shape[1:]),identity=encoder.identity))
        started=time.monotonic()
        for left in range(0,total,256):
            target=folder/f'chunk_{left:06d}.npz';marker=target.with_suffix('.json')
            if marker.exists():
                assert sha(target)==read(marker)['sha256'];continue
            right=min(left+256,total)
            value=np.concatenate([encode(np.arange(i,min(i+16,right))) for i in range(left,right,16)])
            temporary=target.with_suffix('.partial.npz');np.savez(temporary,tokens=value);temporary.replace(target)
            write(marker,dict(sha256=sha(target),rows=len(value),attempt=ATTEMPT_ID))
            stamp('extract_'+family,completed=right,total=total,elapsed_s=time.monotonic()-started)
        target=np.lib.format.open_memmap(folder/'tokens.npy',mode='w+',dtype=np.float32,shape=(total,*batch.shape[1:]))
        for left in range(0,total,256):
            with np.load(folder/f'chunk_{left:06d}.npz') as a:target[left:left+len(a['tokens'])]=a['tokens']
        target.flush();committed(folder/'complete.json',[folder/'tokens.npy',folder/'preflight.json'],rows=total,chunks=192)
        del target,encoder;torch.cuda.empty_cache();meta.append(folder/'complete.json')
    committed(OUT/'tokens_complete.json',meta,rows=total,chunks=384)


def model_for(arm):
    return MultiViewBridge(pool='mean' if arm=='MEAN' else 'query',
        use_embeddings=arm not in ('STATE','BASE_STATE'),use_state=arm!='NO_STATE',
        residual=arm.startswith('BASE_'))


def save_checkpoint(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.partial.pt');torch.save(value,temporary);temporary.replace(path)


def rng_state(device):
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if device=='cuda' else [])


def restore_rng(value, device):
    torch.set_rng_state(value['cpu'].cpu())
    if device=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in value['cuda']])


def fit_batches(model,opt,fetch,targets,weights,val_fetch,val_target,identity,path,arm,seed,device,
                steps=100,microbatch=64,legacy_mode=False,stop_after=None):
    """One full weighted objective/update, with an atomic complete state each step."""
    start,best,best_state,trace,selected=0,float('inf'),None,[],0
    initial_val,frozen_core=None,None
    if path.exists():
        cp=torch.load(path,weights_only=True,map_location='cpu');assert cp['identity']==identity
        model.load_state_dict(cp['state']);opt.load_state_dict(cp['optimizer'])
        start,best,best_state,trace,selected=cp['completed_steps'],cp['best'],cp['best_state'],cp['trace'],cp['selected']
        initial_val,frozen_core=cp.get('initial_val_bce'),cp.get('frozen_core')
        if legacy_mode and start>=10:model.core.proj.requires_grad_(False)
        restore_rng(cp['rng'],device)
    target=torch.tensor(targets>0,dtype=torch.float32,device=device)
    weight=torch.tensor(weights,dtype=torch.float32,device=device)
    vy=torch.tensor(val_target>0,dtype=torch.float32,device=device)
    if start==0 and not legacy_mode and model.residual:
        model.eval()
        with torch.no_grad():
            initial_val=float(F.binary_cross_entropy_with_logits(torch.cat([model(*val_fetch(i,min(i+microbatch,len(vy)))).flatten()
                for i in range(0,len(vy),microbatch)]),vy))
        best=initial_val;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    for step in range(start+1,steps+1):
        if legacy_mode and step==11:
            model.core.proj.requires_grad_(False)
            frozen_core={k:v.detach().cpu().clone() for k,v in model.core.proj.state_dict().items()}
        if not legacy_mode:
            for group in opt.param_groups:group['lr']=3e-4*min(step/5,1.)
        model.train();opt.zero_grad();train_loss=0.
        for left in range(0,len(target),microbatch):
            right=min(left+microbatch,len(target))
            args=fetch(left,right)
            logits=model(*args).flatten()
            loss=F.binary_cross_entropy_with_logits(logits,target[left:right],reduction='none')
            if not legacy_mode and model.residual:
                loss=loss+.1*(logits-args[-1]).square()
            objective=(loss*weight[left:right]).sum()/473
            objective.backward();train_loss+=float(objective.detach())
        if not legacy_mode:torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step();model.eval();pred=[]
        if frozen_core is not None:
            for k,v in model.core.proj.state_dict().items():torch.testing.assert_close(v.detach().cpu(),frozen_core[k],atol=0,rtol=0)
        with torch.no_grad():
            for left in range(0,len(vy),microbatch):pred.append(model(*val_fetch(left,min(left+microbatch,len(vy)))).flatten())
            value=float(F.binary_cross_entropy_with_logits(torch.cat(pred),vy))
        trace.append(dict(arm=arm,seed=seed,step=step,train_objective=train_loss,val_bce=value))
        if value<best:
            best,selected=value,step;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        save_checkpoint(path,dict(identity=identity,completed_steps=step,state=model.state_dict(),optimizer=opt.state_dict(),
            rng=rng_state(device),best=best,best_state=best_state,selected=selected,trace=trace,
            initial_val_bce=initial_val,frozen_core=frozen_core))
        if step%10==0:stamp(f'train_{arm}_{seed}',completed=step,total=steps,train_objective=train_loss,val_bce=value)
        if stop_after==step:break
    return torch.load(path,weights_only=True,map_location='cpu')


def token_fetch(arm,seed,phase,device):
    with np.load(OUT/'indices.npz') as a:index=a[phase].copy()
    state=np.load(OUT/'state.npy',mmap_mode='r')
    with np.load(OUT/f'baseline_s{seed}.npz') as a:baseline=a[dict(train='base',validation='vx',test='hx',augmentation='aug_x')[phase]].copy()
    k,c=None,None
    if arm not in ('STATE','BASE_STATE'):
        k=np.load(OUT/'tokens/kronos/tokens.npy',mmap_mode='r')
        c=np.load(OUT/'tokens/chronos/tokens.npy',mmap_mode='r')
    def fetch(left,right):
        pos=index[left:right]
        return (torch.from_numpy(k[pos]).to(device) if k is not None else None,
                torch.from_numpy(c[pos]).to(device) if c is not None else None,
                torch.from_numpy(state[pos]).to(device),torch.from_numpy(baseline[left:right]).to(device))
    return fetch


def train(arm,seed,device='cpu'):
    folder=OUT/'heads';folder.mkdir(exist_ok=True)
    marker=folder/f'{arm}_s{seed}.json'
    if marker.exists():
        cp=read(marker);assert sha(cp['path'])==cp['sha256'];return
    assert check_complete(OUT/'data_complete.json')
    if arm not in ('FREE_K','FREE_C','STATE','BASE_STATE'):
        assert check_complete(OUT/'tokens_complete.json')
        for family in ('kronos','chronos'):assert check_complete(OUT/'tokens'/family/'complete.json')
    torch.manual_seed(seed)
    if arm.startswith('FREE_'):
        family={'FREE_K':'kronos','FREE_C':'chronos'}[arm]
        a=legacy.dataset(family,seed)
        flat=a['base'].reshape(-1,a['base'].shape[-1]);mu,sd=flat.mean(0),flat.std(0)+1e-6
        x=torch.from_numpy((a['aug_x']-mu)/sd);vx=torch.from_numpy((a['vx']-mu)/sd)
        model=legacy.model(family,seed,len(mu)-1)
        opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01)
        fetch=lambda l,r:(x[l:r],);vf=lambda l,r:(vx[l:r],)
        y,w,vy=a['aug_y'],a['aug_w'],a['vy']
        identity=dict(input_manifest=sha(ATTEMPT/'input_manifest.json'),arm=arm,seed=seed,steps=100,adapter_free=True,original_proj_f10=True)
        cp=fit_batches(model,opt,fetch,y,w,vf,vy,identity,folder/f'{arm}_s{seed}_training_state.pt',arm,seed,'cpu',microbatch=len(y),legacy_mode=True)
        ref=pd.read_csv(PARENT/'training_loss.csv');ref=ref.loc[ref.arm.eq(family+'_fixed5')&ref.seed.eq(seed)&ref.step.le(10)].sort_values('step')
        np.testing.assert_allclose(pd.DataFrame(cp['trace']).head(10)[['train_objective','val_bce']],ref[['train_bce','val_bce']],atol=3e-5,rtol=0)
        extra=dict(mu=torch.from_numpy(mu),sd=torch.from_numpy(sd),family=family)
    else:
        model=model_for(arm).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
        with np.load(OUT/'labels.npz') as a:y,w,vy=a['aug_y'],a['aug_w'],a['vy']
        fetch=token_fetch(arm,seed,'augmentation',device);vf=token_fetch(arm,seed,'validation',device)
        identity=dict(input_manifest=sha(ATTEMPT/'input_manifest.json'),arm=arm,seed=seed,steps=100,
            state=sha(OUT/'data_complete.json'),tokens=sha(OUT/'tokens_complete.json') if model.use_embeddings else None)
        cp=fit_batches(model,opt,fetch,y,w,vf,vy,identity,folder/f'{arm}_s{seed}_training_state.pt',arm,seed,device)
        extra={}
    assert cp['completed_steps']==100
    target=folder/f'{arm}_s{seed}.pt';save_checkpoint(target,dict(state=cp['best_state'],arm=arm,seed=seed,**extra))
    trace=folder/f'{arm}_s{seed}.csv';pd.DataFrame(cp['trace']).to_csv(trace,index=False)
    write(marker,dict(arm=arm,seed=seed,path=str(target),sha256=sha(target),trace=str(trace),trace_sha256=sha(trace),
        selected_step=cp['selected'],val_bce=cp['best'],initial_val_bce=cp.get('initial_val_bce'),steps=100,device=device,identity=identity))
    stamp(f'train_{arm}_{seed}',status='complete',selected_step=cp['selected'],val_bce=cp['best'])


def preflight():
    assert legacy.ROOT.resolve()==ROOT.resolve() and legacy.frozen.ROOT.resolve()==ROOT.resolve()
    assert len(legacy.rosters())==1599
    for family in ('kronos','chronos'):
        assert sha(PARENT/'embeddings'/family/'vectors.npy')==read(PARENT/'embeddings'/family/'complete.json')['vectors_sha256']
    torch.manual_seed(701)
    x=torch.randn(473,50,30);y=np.arange(473)%2;w=np.ones(473);v=x[:123];vy=y[:123]
    folder=OUT/'resume_smoke';folder.mkdir(exist_ok=True)
    def fit_one(name,stop=None):
        torch.manual_seed(701);m=MultiViewBridge(use_embeddings=False,dropout=.1)
        o=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
        return fit_batches(m,o,lambda l,r:(None,None,x[l:r],None),y,w,
            lambda l,r:(None,None,v[l:r],None),vy,dict(test='resume-v1'),folder/f'{name}.pt',name,701,'cpu',steps=4,microbatch=64,stop_after=stop)
    continuous=fit_one('continuous');fit_one('resumed',2);resumed=fit_one('resumed')
    for key in continuous['state']:torch.testing.assert_close(continuous['state'][key],resumed['state'][key],atol=0,rtol=0)
    strip=lambda rows:[{k:v for k,v in r.items() if k!='arm'} for r in rows]
    assert strip(continuous['trace'])==strip(resumed['trace']) and continuous['selected']==resumed['selected']
    committed(OUT/'preflight_cpu.json',[],resumable_training_exact=True,heads=24,parameters=112177,
        frozen_import_path=str(Path(sys.modules['quant_mvp.multiview_bridge'].__file__).resolve()))


def cuda_preflight():
    assert check_complete(OUT/'tokens_complete.json')
    for arm in ('FUSION','NO_STATE','MEAN','BASE_FUSION'):
        torch.manual_seed(702);model=model_for(arm).to('cuda')
        fetch=token_fetch(arm,42,'train','cuda');args=fetch(0,3)
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
        for _ in range(2):
            opt.zero_grad();z=model(*args);assert torch.isfinite(z).all();F.binary_cross_entropy_with_logits(z,torch.tensor([0.,1.,0.],device='cuda')).backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters());opt.step()
        assert model.chronos_adapter[1].weight.grad.abs().sum()>0
        model.eval()
        with torch.no_grad():
            expected=model(*args).cpu()
            order=torch.cat([torch.randperm(40,device='cuda'),40+torch.randperm(10,device='cuda')])
            perm=[v[:,order] if v.ndim>1 else v for v in args]
            torch.testing.assert_close(model(*perm).cpu(),expected,atol=3e-5,rtol=3e-5)
            model.cpu();cpu=model(*[a.cpu() for a in args]);torch.testing.assert_close(cpu,expected,atol=3e-5,rtol=3e-5)
        del model,args;torch.cuda.empty_cache()
    committed(OUT/'preflight_cuda.json',[],arms=['FUSION','NO_STATE','MEAN','BASE_FUSION'],finite_forward_backward=True,
        cpu_cuda_tolerance=3e-5,permutation_tolerance=3e-5)


def lock():
    rows=[]
    for arm in ARMS:
        for seed in SEEDS:
            row=read(OUT/'heads'/f'{arm}_s{seed}.json')
            assert sha(row['path'])==row['sha256'] and sha(row['trace'])==row['trace_sha256'] and row['steps']==100
            trace=pd.read_csv(row['trace']);assert len(trace)==100
            best=int(trace.loc[trace.val_bce.idxmin(),'step'])
            if row.get('initial_val_bce') is not None and row['initial_val_bce']<=trace.val_bce.min():best=0
            assert best==row['selected_step']
            rows.append(row)
    immutable(OUT/'validation_lock.json',dict(selections=rows,heads={r['path']:r['sha256'] for r in rows},
        input_manifest=sha(ATTEMPT/'input_manifest.json'),rule_lock=sha(ATTEMPT/'rule_lock.json'),dates=read(OLD/'dates.json')))
    pd.concat([pd.read_csv(r['trace']) for r in rows]).to_csv(OUT/'training_loss.csv',index=False)


def predict():
    if check_complete(OUT/'predictions_complete.json'):return
    rows=read(OUT/'validation_lock.json')['selections'];assert len(rows)==24
    dates=read(OLD/'dates.json');signals,members,quality,parts=[],[],[],{}
    with np.load(OUT/'labels.npz') as a:labels={p:a[k].copy() for p,k in [('train','y'),('validation','vy'),('test','hy')]}
    for row in rows:
        assert sha(row['path'])==row['sha256']
        saved=torch.load(row['path'],weights_only=True,map_location='cpu');arm,seed=row['arm'],row['seed']
        if arm.startswith('FREE_'):
            a=legacy.dataset(saved['family'],seed,include_history=True)
            model=legacy.model(saved['family'],seed,len(saved['mu'])-1).eval();model.load_state_dict(saved['state'])
        else:
            model=model_for(arm).eval();model.load_state_dict(saved['state'])
        for phase,key in [('train','base'),('validation','vx'),('test','hx')]:
            if arm.startswith('FREE_'):
                fetch=lambda l,r:((torch.from_numpy(a[key][l:r])-saved['mu'])/saved['sd'],)
            else:fetch=token_fetch(arm,seed,phase,'cpu')
            with torch.inference_mode():z=np.concatenate([model(*fetch(i,min(i+16,len(dates[phase])))).flatten().numpy() for i in range(0,len(dates[phase]),16)])
            parts.setdefault((arm,phase),[]).append(z)
            members.extend(dict(arm=arm,seed=seed,phase=phase,date=d,logit=float(v)) for d,v in zip(dates[phase],z))
            quality.append(dict(arm=arm,seed=seed,phase=phase,**legacy.quality(z,labels[phase])))
        stamp('predict',completed_arm=arm,seed=seed)
    for (arm,phase),zs in parts.items():
        z=np.mean(zs,axis=0);signals.extend(dict(arm=arm,phase=phase,date=d,logit=float(v)) for d,v in zip(dates[phase],z))
        quality.append(dict(arm=arm,seed=-1,phase=phase,**legacy.quality(z,labels[phase])))
    for name,value in [('signals',signals),('member_logits',members),('quality',quality)]:pd.DataFrame(value).to_csv(OUT/f'{name}.csv',index=False)
    committed(OUT/'predictions_complete.json',[OUT/f'{n}.csv' for n in ('signals','member_logits','quality')],heads=24)


def report():
    if check_complete(OUT/'complete.json'):return
    _,frame,schedule=legacy.frozen.evaluation_frame('test')
    days=pd.DatetimeIndex(read(OLD/'dates.json')['test']);np.testing.assert_array_equal(days,schedule.date)
    sig=pd.read_csv(OUT/'signals.csv',parse_dates=['date']).query('phase=="test"').pivot(index='date',columns='arm',values='logit').reindex(days)
    parent=pd.read_csv(PARENT/'signals.csv',parse_dates=['date']).query('phase=="test"').pivot(index='date',columns='arm',values='logit').reindex(days)
    refs={'OLD_708':'old_fixed5','K_F10':'kronos_fixed5','C_F10':'chronos_fixed5'}
    for tag,old in refs.items():sig[tag]=parent[old]
    d,dates,*_=legacy.legacy_inputs()
    scores=pd.concat([pd.DataFrame(dict(date=day,symbol=d['symbols'],score_long=d['score'][dates.get_loc(day)])) for day in days])
    source=frame.merge(scores,on=['date','symbol'],validate='one_to_one');source['score_short']=source.score_long
    _,old=legacy.ENGINE(source,schedule,sig)
    old=old.query('rule=="full"').drop(columns=['rule','long_slots']).rename(columns={'fee':'trade_bps'})
    old=old.merge(schedule,on='date',validate='many_to_one').assign(book='old20_10')
    books=legacy.frozen.baskets(legacy.frozen.cases()['P6_MUON_SQRELU_linear'],schedule)
    def picker(rows,ln,sn,lw,sw):
        day=rows.date.iloc[0]
        return {(side,s):weight/count for side,count,names,weight in
            ((1,20,books['L20'][day][0],lw),(-1,10,books['S10'][day][1],sw)) if weight>0 for s in names}
    sig['REGISTERED']=pd.read_csv(legacy.frozen.SIGNAL,parse_dates=['date']).set_index('date').fixed_5.reindex(days)
    pieces=[old]
    for arm in sig:
        for fee,borrow in ((10,.0835),(30,.12)):
            w,events=legacy.replay(frame,days,(20,10,.5,.5),fee,borrow,long_share_by_date=dict(zip(days,sig[arm].gt(0).astype(float))),target_picker=picker)
            w=legacy.append_leg_returns(w,events,fee)
            pieces.append(w.rename(columns={'close_fallback':'exit_blocked_or_absent'}).merge(schedule,on='date',validate='one_to_one')
                .assign(book='current_baseline',arm=arm,trade_bps=fee))
        stamp('replay',completed_arm=arm)
    weekly=pd.concat(pieces,ignore_index=True)
    assert len(weekly)==13570 and not weekly.duplicated(['book','arm','trade_bps','date']).any()
    np.testing.assert_allclose(weekly.net,weekly.long_net+weekly.short_net,atol=1e-12,rtol=0)
    np.testing.assert_allclose(weekly.net,weekly.gross_ret-weekly.trading_cost-weekly.borrow_cost,atol=1e-12,rtol=0)
    reference=pd.read_parquet(PARENT/'weekly.parquet');reproduced=0
    for now,prior in dict(refs,REGISTERED='registered_baseline').items():
        a=weekly.loc[weekly.arm.eq(now)];b=reference.loc[reference.arm.eq(prior)]
        both=a.merge(b,on=['book','date','trade_bps'],validate='one_to_one');assert len(both)==len(a)
        for c in ('net','gross_ret','turnover','trading_cost','borrow_cost'):np.testing.assert_allclose(both[c+'_x'],both[c+'_y'],atol=1e-12,rtol=0)
        reproduced+=len(both)
    metrics,yearly,pairs,cuts=[],[],[],[]
    for (book,arm,fee),g in weekly.groupby(['book','arm','trade_bps']):
        case=dict(book=book,arm=arm,trade_bps=fee)
        for period,p in [('full',g),('through2025',g.loc[g.date.dt.year<2026]),('post202406',g.loc[g.date>='2024-07-01'])]:
            metrics.append(dict(**case,period=period,**legacy.checked_stats(p),mean_gross_bps=p.gross_ret.mean()*1e4,
                mean_trading_bps=p.trading_cost.mean()*1e4,mean_borrow_bps=p.borrow_cost.mean()*1e4))
        for year,p in g.groupby(g.date.dt.year):yearly.append(dict(**case,year=int(year),**legacy.checked_stats(p)))
    comparisons={'FREE_K':['K_F10'],'FREE_C':['C_F10'],'STATE':['OLD_708'],'FUSION':['STATE','NO_STATE','MEAN','OLD_708'],
                 'NO_STATE':['OLD_708'],'MEAN':['OLD_708'],'BASE_STATE':['OLD_708'],'BASE_FUSION':['BASE_STATE','FUSION','OLD_708']}
    for (book,fee),g in weekly.groupby(['book','trade_bps']):
        panel=g.pivot(index='date',columns='arm',values='net').sort_index()
        for arm,controls in comparisons.items():
            for control in controls+(['REGISTERED'] if book=='current_baseline' else []):
                for period,p in [('full',panel),('post202406',panel.loc[panel.index>='2024-07-01'])]:
                    pairs.append(dict(book=book,trade_bps=fee,arm=arm,control=control,period=period,
                        **legacy.paired(p[arm].to_numpy(),p[control].to_numpy())))
                    ranked=(np.log1p(p[arm])-np.log1p(p[control])).sort_values(ascending=False)
                    for n in (0,1,3,5):
                        left=p.drop(index=ranked.index[:n]);aa,bb=[float(np.expm1(np.log1p(left[c]).sum())) for c in (arm,control)]
                        cuts.append(dict(book=book,trade_bps=fee,arm=arm,control=control,period=period,removed=n,candidate_cumulative=aa,control_cumulative=bb,delta=aa-bb))
    weekly.to_parquet(OUT/'weekly.parquet',index=False)
    for name,value in [('metrics',metrics),('yearly',yearly),('paired',pairs),('cuts',cuts)]:pd.DataFrame(value).to_csv(OUT/f'{name}.csv',index=False)
    assert len(metrics)==138
    # Separate formula and stored-curve checks before publication.
    for row in pd.DataFrame(metrics).query('period=="full"').itertuples():
        g=weekly.loc[weekly.book.eq(row.book)&weekly.arm.eq(row.arm)&weekly.trade_bps.eq(row.trade_bps)].sort_values('date')
        r=g.net.to_numpy(float);levels=np.r_[1.,np.cumprod(1+r)]
        elapsed=(pd.to_datetime(g.exit_at,utc=True).max()-pd.to_datetime(g.entry_at,utc=True).min()).total_seconds()/86400
        for expected,actual in [(np.expm1(np.log1p(r).sum()*365.2425/elapsed),row.cagr),
            ((1-levels/np.maximum.accumulate(levels)).max(),row.max_drawdown),(r.mean()/r.std(ddof=1)*np.sqrt(52),row.sharpe)]:
            np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-10)
    committed(OUT/'audit.json',[],heads=24,updates=2400,weekly_rows=13570,metrics=138,reference_rows_reproduced=reproduced)
    display=pd.DataFrame(metrics).query('period=="full"').copy()
    for name in ('cagr','max_drawdown','mean_turnover'):display[name]*=100
    result=ROOT/'docs/research_20261201_multiview_bridge_results.md'
    text=['# 多视图适配与周度方向桥接结果','2026-12-01 Asia/Shanghai。complete。[冻结协议](research_20261201_multiview_bridge_protocol.md)。',
        '24头2400逻辑更新、473/123/295与708固定增强，双book13570周及原参考4130周复现。Kronos2个token、Chronos六通道各2个token；非线性共享128适配、30维尺度旁路与分腿查询汇聚。FREE两臂只解除新增adapter冻结，残差两臂有step0原函数验证回退。',
        '## 同期结果','CAGR/MDD/周换手单位%，两费档10/30bp及年券费8.35/12%；2026为部分年。',
        display[['book','arm','trade_bps','cagr','max_drawdown','sharpe','mean_turnover']].to_markdown(index=False,floatfmt='.4f'),
        '## 概率质量',pd.read_csv(OUT/'quality.csv').query('seed==-1').to_markdown(index=False,floatfmt='.6f'),
        '## 验证选择',pd.DataFrame(read(OUT/'validation_lock.json')['selections'])[['arm','seed','selected_step','val_bce','initial_val_bce']].to_markdown(index=False,floatfmt='.6f'),
        '## 限制与证据','所有历史与验证已读，外部预训练重叠未消除。新配方整体对照不等于每个因素的纯因果效应；FREE、状态消融、均值消融与残差状态对照分开解读。原冻结baseline残差训练logit不是OOF。三seed不等于独立市场证据，没有自动改baseline/部署。',
        '[机器证据](evidence/20261201_multiview_bridge/README.md)。逐年/分期、8周块5000次配对与删周见CSV。大权重/行情/embedding仅本机，未核异地备份。']
    result.write_bytes(('\n\n'.join(text)+'\n').encode('utf8'))
    evidence=ROOT/'docs/evidence/20261201_multiview_bridge';evidence.mkdir(parents=True,exist_ok=True)
    files=[OUT/n for n in ('validation_lock.json','training_loss.csv','signals.csv','member_logits.csv','quality.csv','weekly.parquet','metrics.csv','yearly.csv','paired.csv','cuts.csv','audit.json','current_attempt.json','preflight_cpu.json','preflight_cuda.json')]
    files += [ATTEMPT/'input_manifest.json',ATTEMPT/'rule_lock.json',ATTEMPT/'jobs.json']
    for path in files:shutil.copy2(path,evidence/path.name)
    write(evidence/'manifest.json',dict(files={p.name:sha(evidence/p.name) for p in files}))
    (evidence/'README.md').write_bytes('# 多视图桥接机器证据\n\n24头2400更新、138指标、13570周账；manifest给出同目录文件SHA。权重与token大缓存仅本机。全部历史已读，无独立未来确认，未自动替换baseline。\n'.encode('utf8'))
    brief='多视图时序桥接（2026-12-01完成）：[协议](research_20261201_multiview_bridge_protocol.md) · [完整对照](research_20261201_multiview_bridge_results.md)。24头2400步、13570周账及138指标完成，FREE/尺度/查询/原baseline残差配对齐备；历史已读，不自动改baseline。'
    (ROOT/'docs/research_20261201_multiview_bridge_status.md').write_bytes(('# 运行状态\n\n'+brief+'\n\n本批训练/测试/报告已完成，最终作业状态仍须同集中worker done/真实退出码交叉核对。\n').encode('utf8'))
    p=ROOT/'docs/INDEX.md';lines=p.read_text(encoding='utf8').splitlines();p.write_bytes(('\n'.join(brief if line.startswith('多视图时序桥接（') else line for line in lines)+'\n').encode('utf8'))
    p=ROOT/'docs/experiment_ledger.md';p.write_bytes((p.read_text(encoding='utf8')+'\n\n2026-12-01｜multiview-bridge-v1｜complete：'+brief+'\n').encode('utf8'))
    p=ROOT/'docs/experiment_tree.json';tree=read(p);node=next(n for n in tree['nodes'] if n['id']=='multiview-bridge-v1');node.update(status='complete',status_as_of=pd.Timestamp.now(tz='Asia/Shanghai').isoformat());node['notes']['状态']='24头2400更新、13570周账/138指标完成，原参考4130周复现；集中worker完成门还核真实退出码。'
    node['sources'].append(dict(kind='report',path=str(result.relative_to(ROOT)).replace('\\','/')))
    p.write_bytes((json.dumps(tree,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
    for args in ([],['--check']):subprocess.run([sys.executable,str(SOURCE/'scripts/render_experiment_tree.py'),*args],cwd=SOURCE,check=True)
    committed(OUT/'complete.json',[OUT/'audit.json',OUT/'weekly.parquet',OUT/'metrics.csv',result,evidence/'manifest.json'],
        heads=24,updates=2400,weekly_rows=13570,reference_rows_reproduced=reproduced)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','preflight','data','extract','cuda','train','lock','predict','report'])
    parser.add_argument('--arm',choices=ARMS);parser.add_argument('--seed',type=int,choices=SEEDS);parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.command=='train':
            assert args.arm is not None and args.seed is not None
            train(args.arm,args.seed,args.device)
        else:globals()[{'cuda':'cuda_preflight','lock':'lock'}.get(args.command,args.command)]()


if __name__=='__main__':
    main()
