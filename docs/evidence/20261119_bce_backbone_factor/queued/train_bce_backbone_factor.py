"""Inject only registered labels and date lists into the unchanged frozen engine."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import yaml

from quant_mvp import hierarchy_engine as engine
from quant_mvp.financial_return import build_model


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2),encoding='utf8');t.replace(p)


def tensor_sha(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def data_for(cfg):
    with np.load(cfg['factor_shared_inputs']) as z:
        n=cfg['valid_end'];kind=cfg['factor_label_recipe']
        p=read(cfg['factor_preprocessing']);p.update(calendar=z['dates'][:n].tolist(),train_end=cfg['train_end'])
        values=[z['X'][:n].copy(),z[kind+'_y'][:n].copy(),z[kind+'_valid'][:n].copy(),z['M'][:n].copy(),z['available'][:n].copy(),z['observed'][:n].copy(),z['dates'][:n].astype('datetime64[ns]'),z['symbols'].tolist(),z['industry_ids'].copy(),p,None,None,z['tradable'][:n].copy()]
    return tuple(values)


def anchors(cfg,valid,available):
    with np.load(cfg['factor_shared_inputs']) as a:dates=pd.DatetimeIndex(a['dates'])
    wanted=read(cfg['factor_dates_path'])[cfg['factor_week_recipe']]
    ix=dates.get_indexer(pd.DatetimeIndex(wanted));assert (ix>=40).all() and (ix<cfg['train_end']-5).all()
    assert len(ix)==(763 if cfg['factor_week_recipe']=='old' else 779)
    return ix.astype(np.int64)


def checks(batch):
    torch.set_num_threads(2);configs={arm:yaml.safe_load((batch/f'configs/{arm}_s42.yaml').read_text()) for arm in ('OO','NO','ON','NN')}
    data={arm:data_for(cfg) for arm,cfg in configs.items()}
    for arm in ('NO','ON','NN'):
        for k in (0,3,4,5,6,8):np.testing.assert_array_equal(data['OO'][k],data[arm][k])
    for a,b in [('OO','NO'),('ON','NN')]:
        for k in (1,2):np.testing.assert_array_equal(data[a][k],data[b][k])
    for a,b in [('OO','ON'),('NO','NN')]:
        np.testing.assert_array_equal(anchors(configs[a],None,None),anchors(configs[b],None,None))
    cut=configs['OO']['train_end']
    for arm in data:
        for k in (1,2):np.testing.assert_array_equal(data['OO'][k][cut:],data[arm][k][cut:])
    initial=read(batch/'initial_models.json');actual=[]
    for seed in (42,43,44):
        states=[]
        for arm in configs:
            cfg=dict(configs[arm],seed=seed);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
            model=build_model(cfg,data[arm][8],data[arm][9]);h=tensor_sha(model.state_dict());states.append(h)
            assert h==next(x['state_sha256'] for x in initial if x['seed']==seed)
            gate=[p for n,p in model.named_parameters() if n.endswith(('attn_gate','ffn_gate'))];assert gate and all(torch.count_nonzero(p)==0 for p in gate)
        assert len(set(states))==1;actual.append(dict(seed=seed,initial_state_sha256=states[0],four_arms_identical=True))
    # Exercise the actual temporal/scoring path and compare identical inputs/labels across date treatments.
    cfg=configs['OO'];torch.manual_seed(42);model=build_model(cfg,data['OO'][8],data['OO'][9]).eval();t=int(anchors(cfg,None,None)[100]);keep=np.flatnonzero(data['OO'][2][t]&data['OO'][4][t])[:12]
    assert len(keep)==12
    window=torch.from_numpy(data['OO'][0][t-39:t+1,keep].transpose(1,0,2)[None])
    h=model.encode(window);z=torch.nn.functional.normalize(model.final_norm(h),dim=-1);score=model.score(z).squeeze(-1)
    target=torch.from_numpy(data['OO'][1][t,keep][None]);valid=torch.ones_like(target,dtype=torch.bool)
    labels=engine.extreme_tail_labels(target.clamp(-.25,.25),valid,.2)
    loss=engine.extreme_score_loss(score,labels,temperature=1.)+.5*engine.rank_ic_loss(score,target.clamp(-.25,.25),mask=valid,temperature=.05)
    loss.backward();assert torch.isfinite(loss) and model.temporal.encoder.input_proj[0].weight.grad is not None
    with torch.no_grad():full=model(*engine.make_batch(data['OO'],[t],cfg,'cpu'))[1][0,keep]
    torch.testing.assert_close(z[0],full,atol=2e-6,rtol=2e-5)
    write(batch/'cpu_selfcheck.json',dict(status='passed',data_fixed_except_registered_labels=True,explicit_week_lists=True,validation_labels_fixed=True,initializations=actual,actual_temporal_score_backward_finite=True,full_580_forward_matches_selected_path=True,cpu_loss=float(loss)))


def train_one(batch,arm,seed):
    cfg=yaml.safe_load((batch/f'configs/{arm}_s{seed}.yaml').read_text());run=batch/f'runs/{arm}_s{seed}'
    engine.arrays=data_for;engine.training_anchors=anchors
    original=engine.build_model
    def checked_model(options,ids,pre):
        model=original(options,ids,pre);h=tensor_sha(model.state_dict());expected=next(x['state_sha256'] for x in read(batch/'initial_models.json') if x['seed']==seed)
        assert h==expected,'actual engine initialization differs from paired saved initialization'
        write(batch/f'initialization_checks/{arm}_s{seed}.json',dict(seed=seed,arm=arm,initial_state_sha256=h))
        return model
    engine.build_model=checked_model
    state=run/'training_state.pt'
    completed=torch.load(state,map_location='cpu',weights_only=True)['completed_epochs'] if state.exists() else 0
    if completed<8:engine.train(cfg,run,defer_test=True,resume=run if state.exists() else None,device='cuda')
    cp=torch.load(state,map_location='cpu',weights_only=True);assert cp['completed_epochs']==8
    recorded=read(run/'training_protocol.json')['training_dates'];wanted=read(batch/'backbone_dates.json')[cfg['factor_week_recipe']];assert recorded==wanted
    metrics=pd.read_csv(run/'training_metrics.csv');assert len(metrics)==8
    best=read(run/'metrics.json')['best_epoch'];column='val_long_net_sharpe_selection';assert int(metrics.loc[metrics[column].idxmax(),'epoch'])==best
    a=torch.load(run/'best.pt',map_location='cpu',weights_only=True);b=torch.load(run/f'epoch_{best}.pt',map_location='cpu',weights_only=True);assert tensor_sha(a)==tensor_sha(b)
    write(run/'factor_complete.json',dict(status='complete',arm=arm,seed=seed,epochs=8,train_weeks=len(wanted),best_epoch=best,optimizer_steps=8*((len(wanted)+15)//16),initial_state_sha256=read(batch/f'initialization_checks/{arm}_s{seed}.json')['initial_state_sha256']))


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--check',action='store_true');p.add_argument('--arm',choices=['OO','NO','ON','NN']);p.add_argument('--seed',type=int,choices=[42,43,44]);a=p.parse_args()
    if a.check:checks(a.batch)
    else:
        assert a.arm and a.seed;train_one(a.batch,a.arm,a.seed)


if __name__=='__main__':main()
