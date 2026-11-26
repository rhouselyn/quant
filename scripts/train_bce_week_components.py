"""Commit common-gradient trajectories at native and update-matched endpoints."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
import yaml

from quant_mvp import hierarchy_engine as engine
from quant_mvp.factor_week_schedule import plan_for
from legacy_data import data_for,read,write,tensor_sha


def forced_dates(cfg,valid,available):
    with np.load(cfg['factor_shared_inputs']) as a:dates=pd.DatetimeIndex(a['dates'])
    values=read(cfg['factor_dates_path'])[cfg['factor_week_recipe']];indices=dates.get_indexer(pd.DatetimeIndex(values))
    assert (indices>=40).all() and (indices<cfg['train_end']-5).all()
    return indices.astype(np.int64)


def cpu_checks(batch):
    torch.set_num_threads(1);counts=dict(BASE=763,DROP=733,ADD=809,BOTH=779);rows=[]
    for seed in (42,43,44):
        for kind,n in counts.items():
            p=plan_for(np.arange(n),seed)
            assert p['native_end_steps'][2]==3*((n+15)//16) and p['matched_end_steps'][2]==144
            assert len(p['batches'])==max(8*((n+15)//16),384)
            for j in range(8):
                start=j*p['batches_per_native_pass'];end=(j+1)*p['batches_per_native_pass']
                if end<=len(p['batches']):np.testing.assert_array_equal(np.concatenate(p['batches'][start:end]),np.random.default_rng(seed+j).permutation(np.arange(n)))
            assert set(np.concatenate(p['batches'][:p['batches_per_native_pass']]))==set(range(n))
            rows.append(dict(kind=kind,seed=seed,native_updates=p['native_end_steps'][-1],matched_updates=384,e3_native_steps=p['native_end_steps'][2],third_matched_stage=144))
    pd.DataFrame(rows).to_csv(batch/'schedule_selfcheck.csv',index=False)
    spec=importlib.util.spec_from_file_location('quant_mvp._week_native_reference',batch/'source/native_engine.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    template=yaml.safe_load((batch/'configs/DROP_s42.yaml').read_text(encoding='utf8'))
    rng=np.random.default_rng(87);T,N=70,20;X=rng.normal(size=(T,N,30)).astype(np.float32);y=rng.normal(0,.02,size=(T,N)).astype(np.float32);mask=np.ones((T,N),bool);dates=pd.date_range('2000-01-07',periods=T,freq='W-FRI').to_numpy();ids=np.repeat(np.arange(2),10)
    pre=read(template['factor_preprocessing']);pre=dict(pre,symbols=[f'toy{i}' for i in range(N)],industry_ids=ids.tolist(),calendar=pd.DatetimeIndex(dates).astype(str).tolist())
    data=(X,y,mask,rng.normal(size=(T,6)).astype(np.float32),mask,mask,dates,pre['symbols'],ids,pre,None,None,mask)
    anchors=np.arange(40,57,dtype=np.int64);toy=plan_for(anchors,42,native_epochs=2,matched_blocks=2,block_updates=4,batch_size=4)
    with tempfile.TemporaryDirectory(prefix='cpu_prefix_',dir=batch) as name:
        temp=Path(name).resolve();assert temp.is_relative_to(batch.resolve());write(temp/'plan.json',toy)
        cfg=dict(template,n_stocks=N,n_days=T,train_end=63,valid_end=68,epochs=2,batch_size=4,d_model=16,embedding_dim=16,n_layers=1,global_layers=1,long_top_n=5,torch_num_threads=1,encoder_chunk_size=20,activation_checkpointing=False)
        for module in (native,engine):module.arrays=lambda options:data;module.training_anchors=lambda options,valid,available:anchors
        native.train(cfg,temp/'native',defer_test=True,device='cpu')
        probe_cfg=dict(cfg,epochs=len(toy['segments']),factor_schedule_path=str(temp/'plan.json'))
        engine.train(probe_cfg,temp/'probe',defer_test=True,device='cpu')
        for epoch,step in enumerate(toy['native_end_steps'],1):
            segment=next(s['probe'] for s in toy['segments'] if s['end_step']==step)
            a=torch.load(temp/f'native/epoch_{epoch}.pt',weights_only=True);b=torch.load(temp/f'probe/epoch_{segment}.pt',weights_only=True)
            assert tensor_sha(a)==tensor_sha(b),'validation partition changed CPU training prefix'
        a=torch.load(temp/'native/training_state.pt',weights_only=True);b=torch.load(temp/'probe/training_state.pt',weights_only=True)
        for k in ('model','teacher'):assert tensor_sha(a[k])==tensor_sha(b[k])
        for k,v in a['optimizer']['state'].items():
            for field,value in v.items():torch.testing.assert_close(value,b['optimizer']['state'][k][field],atol=0,rtol=0)
        torch.testing.assert_close(a['torch_rng'],b['torch_rng'],atol=0,rtol=0)
    write(batch/'cpu_selfcheck.json',dict(status='passed',registered_set_sizes=counts,schedule_checks=12,native_vs_probe_model_teacher_optimizer_and_rng_exact=True,cpu_integration_uses_real_engine_and_losses=True,no_gpu_used=True))


def train_one(batch,kind,seed):
    cfg=yaml.safe_load((batch/f'configs/{kind}_s{seed}.yaml').read_text(encoding='utf8'));plan=read(cfg['factor_schedule_path']);run=batch/f'trajectories/{kind}_s{seed}'
    parent=Path(cfg['factor_shared_inputs']).parent;runtime=torch.load(parent/'runs/OO_s42/training_state.pt',weights_only=True,map_location='cpu')['identity']['runtime']
    torch.backends.cuda.matmul.allow_tf32=runtime['matmul_tf32'];torch.backends.cudnn.allow_tf32=runtime['cudnn_tf32'];torch.backends.cudnn.deterministic=runtime['cudnn_deterministic'];torch.backends.cudnn.benchmark=runtime['cudnn_benchmark'];torch.use_deterministic_algorithms(runtime['deterministic'])
    engine.arrays=data_for;engine.training_anchors=forced_dates
    original=engine.build_model
    def checked_build(options,ids,pre):
        model=original(options,ids,pre);expected=next(x['state_sha256'] for x in read(Path(cfg['factor_initial_path']).with_name('initial_models.json')) if x['seed']==seed)
        assert tensor_sha(model.state_dict())==expected
        write(batch/f'initialization_checks/{kind}_s{seed}.json',dict(kind=kind,seed=seed,initial_state_sha256=expected))
        return model
    engine.build_model=checked_build
    original_predict=engine.predict;purity=run/'validation_purity.json';inference_checks=read(purity) if purity.exists() else []
    def checked_predict(model,*args,**kwargs):
        rng=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all();before=tensor_sha(model.state_dict())
        answer=original_predict(model,*args,**kwargs)
        assert torch.equal(rng,torch.get_rng_state()) and all(torch.equal(a,b) for a,b in zip(cuda,torch.cuda.get_rng_state_all()))
        assert before==tensor_sha(model.state_dict())
        inference_checks.append(dict(call=len(inference_checks)+1,rng_and_model_unchanged=True))
        write(purity,inference_checks)
        return answer
    engine.predict=checked_predict
    state=run/'training_state.pt';done=torch.load(state,map_location='cpu',weights_only=True)['completed_epochs'] if state.exists() else 0
    if done<cfg['epochs']:engine.train(cfg,run,defer_test=True,resume=run if state.exists() else None,device='cuda')
    cp=torch.load(state,map_location='cpu',weights_only=True);assert cp['completed_epochs']==len(plan['segments'])
    assert read(run/'training_protocol.json')['training_dates']==read(cfg['factor_dates_path'])[kind]
    metrics=pd.read_csv(run/'training_metrics.csv');assert len(metrics)==len(plan['segments'])
    metrics['global_step']=[s['end_step'] for s in plan['segments']];metrics['native_epoch']=[s['native_epoch'] for s in plan['segments']];metrics['matched_stage']=[s['matched_stage'] for s in plan['segments']]
    metrics.to_csv(run/'trajectory_metrics.csv',index=False)
    checks=[]
    if kind=='BOTH':
        parent=Path(cfg['factor_shared_inputs']).parent
        for s in plan['segments']:
            if s['native_epoch'] is not None:
                a=torch.load(run/f"epoch_{s['probe']}.pt",weights_only=True,map_location='cpu');b=torch.load(parent/f"runs/NO_s{seed}/epoch_{s['native_epoch']}.pt",weights_only=True,map_location='cpu')
                error=max(float((a[k]-b[k]).abs().max()) for k in a if a[k].dtype.is_floating_point)
                assert all(torch.equal(a[k],b[k]) for k in a),('BOTH native path no longer reproduces parent',seed,s['native_epoch'],error)
                checks.append(dict(seed=seed,native_epoch=s['native_epoch'],max_parameter_error=error))
        pd.DataFrame(checks).to_csv(run/'parent_native_reproduction.csv',index=False)
    pd.DataFrame(inference_checks,columns=['call','rng_and_model_unchanged']).to_csv(run/'validation_purity.csv',index=False)
    write(run/'trajectory_complete.json',dict(status='complete',kind=kind,seed=seed,registered_weeks=len(plan['registered_indices']),native_steps=plan['native_end_steps'][-1],matched_steps=384,actual_updates=plan['total_updates'],saved_validation_segments=len(plan['segments']),parent_native_checkpoints_reproduced=len(checks)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--check',action='store_true');p.add_argument('--kind',choices=['DROP','ADD','BOTH']);p.add_argument('--seed',type=int,choices=[42,43,44]);a=p.parse_args()
    if a.check:cpu_checks(a.batch)
    else:assert a.kind and a.seed;train_one(a.batch,a.kind,a.seed)


if __name__=='__main__':main()
