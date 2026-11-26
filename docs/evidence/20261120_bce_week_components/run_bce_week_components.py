"""Queue delete/add date interventions and update-matched checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

import run_bce_backbone_factor as queue
from factor_week_schedule import plan_for

ROOT=queue.ROOT
OUT=ROOT/'outputs/bce_week_components_v1'
SRC=OUT/'source'
PARENT=ROOT/'outputs/bce_backbone_factor_v1'
PROTOCOL=ROOT/'docs/research_20261120_bce_week_components_protocol.md'
SEEDS=(42,43,44)
KINDS=('DROP','ADD','BOTH')
DEPENDENCIES=('p6_muon_seeds_v1','pseries_linear_seeds_v1','p4_p6_short_ranknet_v1','anchor_judge_seeds_v1')
read,sha,write,immutable=queue.read,queue.sha,queue.write,queue.immutable
queue.OUT,queue.SRC,queue.DEPENDENCIES=OUT,SRC,DEPENDENCIES


def prepare():
    if (OUT/'input_manifest.json').exists():verify();return
    OUT.mkdir(parents=True,exist_ok=True)
    previous=read(PARENT/'input_manifest.json')
    for p,h in read(PARENT/'complete.json')['artifacts'].items():assert sha(p)==h,p
    for name,h in previous['source'].items():assert sha(PARENT/'source'/name)==h,name
    dates=read(PARENT/'backbone_dates.json');old=set(dates['old']);new=set(dates['new'])
    choices=dict(BASE=sorted(old),DROP=sorted(old&new),ADD=sorted(old|new),BOTH=sorted(new))
    assert {k:len(v) for k,v in choices.items()}==dict(BASE=763,DROP=733,ADD=809,BOTH=779)
    write(OUT/'backbone_dates.json',choices);write(OUT/'date_differences.json',dict(removed=sorted(old-new),added=sorted(new-old)))
    with np.load(PARENT/'shared_inputs.npz') as a:
        days=pd.DatetimeIndex(a['dates']);support=[]
        for kind,values in choices.items():
            for day in values:
                t=days.get_loc(day);main=a['old_valid'][t]&a['available'][t];aux=a['available'][t]&a['available'][t+1:t+6].all(0)
                support.append(dict(kind=kind,date=day,main_labels=int(main.sum()),infonce_names=int(aux.sum())))
    pd.DataFrame(support).to_csv(OUT/'training_support.csv',index=False)
    plans=[];inputs=[PROTOCOL,PARENT/'input_manifest.json',PARENT/'complete.json',PARENT/'shared_inputs.npz',PARENT/'preprocessing.json',PARENT/'initial_models.json',PARENT/'backbone_dates.json',ROOT/'scripts/run_bce_backbone_factor.py']
    for seed in SEEDS:
        base=yaml.safe_load((PARENT/f'configs/OO_s{seed}.yaml').read_text(encoding='utf8'))
        assert not any(base.get(k) for k in ['research_stage','freeze_input_after_epoch','random_pair_weight','next_latent_width','next_latent_lambda','group_weight','portfolio_auxiliary','week2_aux_weight','nextweek_head_weight','time_half_life_years'])
        for kind in KINDS:
            ix=days.get_indexer(pd.DatetimeIndex(choices[kind]));assert (ix>=40).all() and (ix<base['train_end']-5).all()
            plan=plan_for(ix,seed);path=OUT/f'plans/{kind}_s{seed}.json';write(path,plan)
            cfg=dict(base,epochs=len(plan['segments']),factor_week_recipe=kind,factor_label_recipe='old',factor_dates_path=str(OUT/'backbone_dates.json'),factor_schedule_path=str(path),factor_native_epochs=8,factor_matched_updates=384)
            immutable(OUT/f'configs/{kind}_s{seed}.yaml',yaml.safe_dump(cfg,sort_keys=False).encode('utf8'))
            plans.append(dict(kind=kind,seed=seed,weeks=len(ix),native_batches_per_epoch=plan['batches_per_native_pass'],native_steps=plan['native_end_steps'][-1],matched_steps=384,total_updates=plan['total_updates'],validation_segments=len(plan['segments'])))
        inputs += [PARENT/f'initial_s{seed}.pt',PARENT/f'configs/OO_s{seed}.yaml']
        for family in ('OO','NO'):
            run=PARENT/f'runs/{family}_s{seed}'
            inputs += [run/'factor_complete.json',run/'training_metrics.csv',run/'config.yaml',*[run/f'epoch_{k}.pt' for k in range(1,9)]]
            inputs += [PARENT/f'{family}{policy}_s{seed}_data.npz' for policy in ('e3','best')]
    pd.DataFrame(plans).to_csv(OUT/'planned_trajectories.csv',index=False)
    patches=[('from .training_state import (','from .factor_week_schedule import segment_batches, scheduled_offsets\nfrom .training_state import ('),
        ("        indices=np.random.default_rng(cfg['seed']+epoch).permutation(train_dates)","        batches=segment_batches(cfg,train_dates,epoch)\n        indices=np.concatenate([np.asarray(ts,dtype=np.int64) for ts in batches])"),
        ("        for offset in range(0,len(indices),cfg['batch_size']):\n            ts=indices[offset:offset+cfg['batch_size']].tolist()","        for offset,ts in scheduled_offsets(batches):"),
        ("int(np.ceil(len(indices)/cfg[\"batch_size\"]))","len(batches)")]
    provenance=[]
    for p in (PARENT/'source/src/quant_mvp').glob('*.py'):
        payload=p.read_bytes()
        if p.name=='hierarchy_engine.py':
            immutable(SRC/'native_engine.py',payload);text=payload.decode('utf8').replace('\r\n','\n')
            for before,after in patches:assert text.count(before)==1,before;text=text.replace(before,after)
            payload=text.encode('utf8');provenance.append(dict(path=p.name,original_sha256=sha(p),patched_sha256=hashlib.sha256(payload).hexdigest(),patches=patches))
        immutable(SRC/'src/quant_mvp'/p.name,payload)
    immutable(SRC/'src/quant_mvp/factor_week_schedule.py',(ROOT/'scripts/factor_week_schedule.py').read_bytes())
    immutable(SRC/'scripts/legacy_data.py',(PARENT/'source/scripts/train_bce_backbone_factor.py').read_bytes())
    for name in ['run_bce_week_components.py','train_bce_week_components.py','finish_bce_week_components.py']:
        immutable(SRC/'scripts'/name,(ROOT/'scripts'/name).read_bytes())
    write(OUT/'source_patch.json',provenance)
    parent_inputs=read(PARENT/'input_manifest.json')['files']
    for p,h in parent_inputs.items():
        if any(token in p for token in ['bce_old_roster_vectors_v1','bce_b0_best_v1','bce_freeze_steps_v1','bce_equiv_init_v1','bce_final_audit_v1','scripts','replay_inputs_full']):
            assert sha(p)==h,p;inputs.append(Path(p))
    inputs += [ROOT/'outputs/bce_b0_best_v1'/f'{phase}_logits.csv' for phase in ('train','validation','test')]
    inputs += [OUT/'backbone_dates.json',OUT/'date_differences.json',OUT/'training_support.csv',OUT/'planned_trajectories.csv',OUT/'source_patch.json',*OUT.glob('configs/*.yaml'),*OUT.glob('plans/*.json')]
    manifest=dict(files={str(p.resolve()):sha(p) for p in inputs},source={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*.py')},seeds=list(SEEDS),kinds=list(KINDS),dates={k:len(v) for k,v in choices.items()},dependencies=list(DEPENDENCIES),new_trajectories=9,head_fits=96)
    write(OUT/'input_manifest.json',manifest);verify();queue.state('prepared',new_trajectories=9,policy_slots=24,heads=96)


def verify():
    m=read(OUT/'input_manifest.json')
    for p,h in m['files'].items():assert sha(p)==h,('input changed',p)
    for p,h in m['source'].items():assert sha(SRC/p)==h,('frozen source changed',p)
    return m


def free_space():
    while shutil.disk_usage(ROOT).free<3*1024**3:
        queue.state('waiting_disk',free_bytes=shutil.disk_usage(ROOT).free);time.sleep(30)


def run():
    with queue.exclusive(OUT/'supervisor.lock'):
        assert read(OUT/'cpu_selfcheck.json')['status']=='passed'
        queue.wait_predecessors();verify()
        with queue.exclusive(ROOT/'outputs/dataset_v2/gpu.lock',wait=True):
            assert torch.cuda.is_available()
            for seed in SEEDS:
                for kind in KINDS:
                    free_space();verify();queue.state('training_trajectory',kind=kind,seed=seed,trajectories=9)
                    queue.worker('train_bce_week_components.py','--batch',OUT,'--kind',kind,'--seed',seed,log=OUT/f'{kind}_s{seed}.log')
            verify();queue.state('encoding',policy_slots=24)
            queue.worker('finish_bce_week_components.py','--batch',OUT,'--encode',log=OUT/'finish.log')
        queue.state('training_heads_and_reporting',heads=96)
        queue.worker('finish_bce_week_components.py','--batch',OUT,'--finish',log=OUT/'finish.log')
        verify();done=read(OUT/'complete.json');assert done['status']=='complete';queue.state('complete',**{k:v for k,v in done.items() if k!='status'})


def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for name in ('prepare','check','run'):g.add_argument('--'+name,action='store_true')
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.prepare:prepare();return
    verify()
    if a.check:queue.worker('train_bce_week_components.py','--batch',OUT,'--check');return
    try:run()
    except BaseException as exc:queue.state('failed',error=repr(exc));raise


if __name__=='__main__':main()
