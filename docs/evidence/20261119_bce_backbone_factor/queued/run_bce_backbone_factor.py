"""Prepare and queue a paired 2x2 backbone refit without modifying shared trainers."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/bce_backbone_factor_v1'
SRC=OUT/'source'
PARENT=ROOT/'outputs/bce_old_roster_vectors_v1'
BEST=ROOT/'outputs/bce_b0_best_v1'
PROTOCOL=ROOT/'docs/research_20261119_bce_backbone_factor_protocol.md'
SEEDS=(42,43,44)
ARMS={'OO':('old','old'),'NO':('new','old'),'ON':('old','new'),'NN':('new','new')}
DEPENDENCIES=('p4_muon_seeds_v1','backbone_short_ranknet_v1','anchor_linear_seeds_v1')


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def tensor_sha(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)


def immutable(p,payload):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert p.read_bytes()==payload,('frozen file changed',p)
    else:p.write_bytes(payload)


def state(status,**kw):
    note=dict(status=status,pid=os.getpid(),updated_at=datetime.now(timezone.utc).isoformat(),**kw)
    write(OUT/'state.json',note);print(note,flush=True)


def prepare():
    if (OUT/'input_manifest.json').exists():
        verify();return
    from quant_mvp.hierarchy_data import arrays
    from quant_mvp.financial_return import build_model
    OUT.mkdir(parents=True,exist_ok=True)
    oldrun=ROOT/'outputs/abl2000_base';newrun=ROOT/'outputs/dataset_v2/exploratory_F0/runs/research_B0_F0_s42_a1'
    cfg=yaml.safe_load((oldrun/'config.yaml').read_text(encoding='utf8'))
    pre=read(oldrun/'preprocessing.json');pre.setdefault('normalization','legacy_z')
    cfg=dict(cfg,frozen_preprocessing=pre)
    data=arrays(cfg);days=pd.DatetimeIndex(data[6]);symbols=data[7];shape=data[1].shape
    labelpath=ROOT/'outputs/dataset_v2/snapshots/BQ_F0_r2/labels.parquet'
    labels=pd.read_parquet(labelpath);labels['date']=pd.to_datetime(labels.date)
    assert not labels.duplicated(['date','symbol']).any()
    q=labels.set_index(['date','symbol']).reindex(pd.MultiIndex.from_product([days,symbols],names=['date','symbol']))
    ret=q.ret.to_numpy().reshape(shape);known=pd.to_datetime(q.label_available_at,utc=True).lt(pd.Timestamp('2018-01-01',tz='Asia/Shanghai')).to_numpy().reshape(shape)
    valid=q.valid.fillna(False).to_numpy(dtype=bool).reshape(shape)&np.isfinite(ret)&known
    new_y=data[1].copy();new_valid=data[2].copy();cut=cfg['train_end']
    new_y[:cut]=np.nan_to_num(ret[:cut]).astype(np.float32);new_valid[:cut]=valid[:cut]
    dates={};sources=[]
    for name,run in [('old',oldrun),('new',newrun)]:
        values=read(run/'training_protocol.json')['training_dates'];ix=days.get_indexer(pd.DatetimeIndex(values))
        assert (ix>=40).all() and len(set(ix))==len(ix) and (ix<cut-5).all()
        dates[name]=values
        for seed in SEEDS:
            path=ROOT/'outputs'/('abl2000_base' if seed==42 else f'abl2000_base_s{seed}') if name=='old' else next(Path(x['run']) for x in read(PARENT/'model_inventory.json')['models'] if x['family']=='B0' and x['encoder_seed']==seed)
            assert read(path/'training_protocol.json')['training_dates']==values
            sources.append(path/'training_protocol.json')
    assert len(dates['old'])==763 and len(dates['new'])==779 and len(set(dates['old'])&set(dates['new']))==733
    write(OUT/'backbone_dates.json',dates)
    shared=OUT/'shared_inputs.npz'
    np.savez(shared,X=data[0],old_y=data[1],old_valid=data[2],new_y=new_y,new_valid=new_valid,M=data[3],available=data[4],observed=data[5],dates=days.astype(str).to_numpy(dtype='U10'),symbols=np.asarray(symbols,dtype='U16'),industry_ids=data[8],tradable=data[12])
    write(OUT/'preprocessing.json',pre)
    rows=[]
    for arm,(weekkind,labelkind) in ARMS.items():
        y=data[1] if labelkind=='old' else new_y;v=data[2] if labelkind=='old' else new_valid
        for day in dates[weekkind]:
            t=days.get_loc(day);keep=v[t]&data[4][t];aux=data[4][t]&data[4][t+1:t+6].all(0)
            both=data[2][t]&new_valid[t]&data[4][t]
            rows.append(dict(arm=arm,date=day,input_names=int(data[4][t].sum()),main_labels=int(keep.sum()),infonce_names=int(aux.sum()),both_labels=int(both.sum()),label_delta_gt1e6=int((both&(np.abs(data[1][t]-new_y[t])>1e-6)).sum()),max_label_delta=float(np.abs(data[1][t,both]-new_y[t,both]).max()) if both.any() else 0.))
    counts=pd.DataFrame(rows);counts.to_csv(OUT/'training_support.csv',index=False)
    assert counts.groupby('arm').size().to_dict()=={'NN':779,'NO':779,'ON':763,'OO':763}
    assert int((counts.loc[counts.arm.eq('NO'),'main_labels']==0).sum())==46
    base=dict(cfg,n_days=cfg['valid_end'],save_epoch_checkpoints=True,save_epoch_scores=False,selection_label_lag_weeks=2)
    base.pop('frozen_preprocessing',None)
    initial=[];torch.set_num_threads(2)
    for seed in SEEDS:
        torch.manual_seed(seed);model=build_model(dict(base,seed=seed),data[8],pre)
        p=OUT/f'initial_s{seed}.pt';torch.save(model.state_dict(),p)
        initial.append(dict(seed=seed,state_sha256=tensor_sha(model.state_dict()),file_sha256=sha(p)))
        for arm,(w,l) in ARMS.items():
            options=dict(base,seed=seed,factor_week_recipe=w,factor_label_recipe=l,factor_shared_inputs=str(shared),factor_preprocessing=str(OUT/'preprocessing.json'),factor_dates_path=str(OUT/'backbone_dates.json'),factor_initial_path=str(p))
            immutable(OUT/f'configs/{arm}_s{seed}.yaml',yaml.safe_dump(options,sort_keys=False).encode('utf8'))
    write(OUT/'initial_models.json',initial)
    for p in (ROOT/'src/quant_mvp').glob('*.py'):immutable(SRC/'src/quant_mvp'/p.name,p.read_bytes())
    for name in ['run_bce_backbone_factor.py','train_bce_backbone_factor.py','finish_bce_backbone_factor.py']:
        p=ROOT/'scripts'/name;immutable(SRC/'scripts'/name,p.read_bytes())
    inputs=[PROTOCOL,oldrun/'config.yaml',oldrun/'preprocessing.json',labelpath,*sources,
        PARENT/'model_inventory.json',PARENT/'dates.json',PARENT/'common_baskets.csv',PARENT/'old_s42_data.npz',
        BEST/'signals.csv',BEST/'weekly.parquet',BEST/'validation_lock.json',
        ROOT/'outputs/bce_freeze_steps_v1/run.py',ROOT/'outputs/bce_equiv_init_v1/run.py',ROOT/'outputs/bce_final_audit_v1/audit.py',ROOT/'outputs/bce_b0_best_v1/report.py']
    inputs += [Path(cfg[k]) for k in ('cache_path','market_path','universe_path')]
    helpers=['attention_followup.py','directional_2018_experiment.py','directional_three_seed.py','replay_equal_weight_model_books.py','replay_old_longshort_bce_loss.py','replay_longshort_prediction.py','replay_kit_risk.py','eval_weekly_architecture.py','evaluate_dataset_three_year.py']
    inputs += [ROOT/'scripts'/n for n in helpers]
    from replay_longshort_prediction import CATALOG,TAPE
    inputs += [CATALOG,TAPE,TAPE.with_name('eligibility.parquet')]
    inputs += [shared,OUT/'preprocessing.json',OUT/'backbone_dates.json',OUT/'initial_models.json',OUT/'training_support.csv',*OUT.glob('configs/*.yaml'),*OUT.glob('initial_s*.pt')]
    source={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*.py')}
    write(OUT/'input_manifest.json',dict(files={str(p.resolve()):sha(p) for p in inputs},source=source,seeds=list(SEEDS),arms=ARMS,epochs=8,dependencies=list(DEPENDENCIES)))
    verify();state('prepared',backbones=12,heads=48)


def verify():
    manifest=read(OUT/'input_manifest.json')
    for p,h in manifest['files'].items():assert sha(p)==h,('input changed',p)
    for p,h in manifest['source'].items():assert sha(SRC/p)==h,('frozen source changed',p)
    configs={(a,s):yaml.safe_load((OUT/f'configs/{a}_s{s}.yaml').read_text(encoding='utf8')) for a in ARMS for s in SEEDS}
    for seed in SEEDS:
        values=[]
        for arm in ARMS:
            c=configs[arm,seed];values.append({k:v for k,v in c.items() if k not in ('factor_week_recipe','factor_label_recipe')})
        assert all(v==values[0] for v in values)
    support=pd.read_csv(OUT/'training_support.csv')
    for arm,(w,l) in ARMS.items():
        assert support.loc[support.arm.eq(arm),'date'].tolist()==read(OUT/'backbone_dates.json')[w]
    return manifest


@contextmanager
def exclusive(path,wait=False):
    token=dict(pid=os.getpid(),task=OUT.name,started_at=datetime.now(timezone.utc).isoformat())
    while True:
        try:
            with path.open('x',encoding='utf8') as f:json.dump(token,f)
            break
        except FileExistsError:
            if not wait:raise RuntimeError(f'existing supervisor lock requires inspection: {path}')
            state('waiting_gpu',owner=read(path));time.sleep(20)
    try:yield
    finally:
        if path.exists() and read(path)==token:path.unlink()


def worker(name,*args,log=None):
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[SRC/'src',ROOT/'scripts',ROOT/'src'])))
    command=[sys.executable,'-u',str(SRC/'scripts'/name),*map(str,args)]
    if log is None:subprocess.run(command,cwd=ROOT,env=env,check=True)
    else:
        with Path(log).open('a',encoding='utf8') as f:subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def wait_predecessors():
    done={'complete','complete_with_failures','failed','halted','dependency_failed'}
    while True:
        notes={name:read(ROOT/'outputs'/name/'state.json') for name in DEPENDENCIES}
        pending=[name for name,n in notes.items() if n.get('status') not in done]
        if not pending:
            write(OUT/'predecessors_finished.json',notes);return
        state('waiting_dependencies',pending=pending,dependencies={k:dict(status=v.get('status'),pid=v.get('pid'),updated_at=v.get('updated_at')) for k,v in notes.items()});time.sleep(30)


def run():
    with exclusive(OUT/'supervisor.lock'):
        assert read(OUT/'cpu_selfcheck.json')['status']=='passed'
        wait_predecessors();verify()
        with exclusive(ROOT/'outputs/dataset_v2/gpu.lock',wait=True):
            assert torch.cuda.is_available()
            for seed in SEEDS:
                for arm in ARMS:
                    verify()
                    if shutil.disk_usage(ROOT).free < 2*1024**3:raise RuntimeError('less than 2 GiB free; preserve queued inputs and existing results')
                    state('training_backbone',arm=arm,seed=seed,backbones_total=12)
                    worker('train_bce_backbone_factor.py','--batch',OUT,'--arm',arm,'--seed',seed,log=OUT/f'{arm}_s{seed}.log')
            verify();state('encoding_vectors',backbones=12)
            worker('finish_bce_backbone_factor.py','--batch',OUT,'--encode',log=OUT/'finish.log')
        state('training_heads_and_reporting',heads=48)
        worker('finish_bce_backbone_factor.py','--batch',OUT,'--finish',log=OUT/'finish.log')
        verify();result=read(OUT/'complete.json');assert result['status']=='complete'
        state('complete',**{k:v for k,v in result.items() if k!='status'})


def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare','check','run'):g.add_argument('--'+name,action='store_true')
    a=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.prepare:prepare();return
    verify()
    if a.check:
        worker('train_bce_backbone_factor.py','--batch',OUT,'--check');print('Frozen data/config/source and CPU self-check passed.',flush=True);return
    try:run()
    except BaseException as exc:state('failed',error=repr(exc));raise


if __name__=='__main__':main()
