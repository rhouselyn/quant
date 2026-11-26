"""Per-leg selected-checkpoint anchor features, never average raw latent coordinates."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
_visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
import replay_linear_seed_ensemble as old
if _visibility is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES',None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _visibility
from quant_mvp.financial_return import build_model
from quant_mvp.hierarchy_engine import make_batch

OUT = ROOT/'outputs/anchor_linear_seeds_v1'
Z = [f'z{i}' for i in range(128)]


def write(path,value):
    old.write(path,value)


def representation_path(seed,phase):
    return OUT/f'seed{seed}'/'features'/f'{phase}.parquet'


def expected_identity(seed,phase):
    old.bind(seed)
    score_path,lock_path=old.ranks.direct_paths(seed,'B0',phase)
    lock=old.read(lock_path)
    run=old.seeds.run_path(seed,'B0',2018)
    directory=old.tail.STANDARD/'snapshots'/('validation' if phase=='validation' else 'history')
    return dict(seed=seed,phase=phase,source_sha256=old.tail.sha256(Path(__file__)),
        lock_sha256=old.tail.sha256(lock_path),scores_sha256=old.tail.sha256(score_path),
        config_sha256=old.tail.sha256(run/'config.yaml'),preprocessing_sha256=old.tail.sha256(run/'preprocessing.json'),
        anchor_sha256=old.tail.sha256(old.seeds.prep.OUT/'anchor_keys.csv'),
        snapshot_sha256=old.tail.sha256(directory/'manifest.json'),epochs=lock['epochs'],
        long_epochs=lock['long_epochs'],short_epochs=lock['short_epochs'],
        checkpoints={str(e):old.tail.sha256(run/f'epoch_{e}.pt') for e in lock['epochs']})


def training_source(seed):
    old.bind(seed)
    folder = old.OUT/f'seed{seed}'
    source = folder/'oof_source.parquet'
    assert old.read(folder/'input_manifest.json')['oof_source_sha256'] == old.tail.sha256(source)
    frame = pd.read_parquet(source)
    vectors = old.seeds.rr.read_vectors('B0','train')
    frame = frame.merge(vectors[['date','symbol',*Z]],on=['date','symbol'],how='left',validate='one_to_one')
    assert len(frame)==237800 and frame.date.nunique()==410
    known = np.isfinite(frame.score_long)
    assert known.sum()==147358
    assert np.isfinite(frame.loc[known,Z]).all().all() and frame.loc[~known,Z].isna().all().all()
    return frame


@torch.inference_mode()
def project_epoch(model,data,cfg,days,anchors,device):
    dates,symbols = pd.DatetimeIndex(data[6]),pd.Index(data[7])
    normalized = np.empty((128,128),dtype=np.float32)
    for day,selection in anchors.assign(position=np.arange(128)).groupby('date',sort=True):
        t = dates.get_loc(day)
        indices = symbols.get_indexer(selection.symbol)
        assert (indices>=0).all() and data[4][t,indices].all()
        _,z,score,_ = model(*make_batch(data,[t],cfg,device))
        torch.testing.assert_close(model.score(z).squeeze(-1),score)
        normalized[selection.position] = torch.nn.functional.normalize(z[0,indices],dim=-1).cpu().numpy()
    anchor_tensor = torch.tensor(normalized,device=device)
    pieces=[]
    for start in range(0,len(days),4):
        ts = dates.get_indexer(days[start:start+4])
        assert (ts>=0).all()
        _,z,score,_ = model(*make_batch(data,ts,cfg,device))
        torch.testing.assert_close(model.score(z).squeeze(-1),score)
        features = (torch.nn.functional.normalize(z,dim=-1)@anchor_tensor.T).cpu().numpy()
        score = score.cpu().numpy()
        for j,t in enumerate(ts):
            available = data[4][t]
            frame = pd.DataFrame(features[j,available],columns=Z)
            frame['date'],frame['symbol'],frame['encoder_score'] = dates[t],symbols[available],score[j,available]
            pieces.append(frame)
        if start%100==0:
            print('selected epoch anchor export',start,len(days),flush=True)
    result = pd.concat(pieces,ignore_index=True).sort_values(['date','symbol']).reset_index(drop=True)
    assert np.isfinite(result[Z].to_numpy()).all() and not result.duplicated(['date','symbol']).any()
    return result


def export(seed,phase,device):
    if phase=='test':
        assert len(old.read(OUT/'all_validation_locked.json'))==12
    old.bind(seed)
    score_path,lock_path = old.ranks.direct_paths(seed,'B0',phase)
    lock = old.read(lock_path)
    run = old.seeds.run_path(seed,'B0',2018)
    directory = old.tail.STANDARD/'snapshots'/('validation' if phase=='validation' else 'history')
    anchor_path = old.seeds.prep.OUT/'anchor_keys.csv'
    anchors = pd.read_csv(anchor_path,parse_dates=['date'])
    assert len(anchors)==128 and anchors.date.lt('2010-01-01').all()
    _,schedule,_ = old.tail.phase_proxy(directory,old.tail.snapshot(directory),old.tail.TAPE,
                                        old.tail.TAPE.with_name('eligibility.parquet'),phase=phase)
    target = representation_path(seed,phase)
    identity = expected_identity(seed,phase)
    if target.exists() and target.with_suffix('.json').exists():
        meta=old.read(target.with_suffix('.json'))
        assert meta['identity']==identity and meta['sha256']==old.tail.sha256(target)
        for name,digest in meta['epoch_files'].items():
            assert old.tail.sha256(Path(name))==digest,name
        return
    cfg,data = old.seeds.prep.inference_data(run,directory)
    model = build_model(cfg,data[8],data[9]).to(device).eval().requires_grad_(False)
    original = pd.read_parquet(score_path)
    original.date = pd.to_datetime(original.date)
    original = original.loc[original.date.isin(schedule.date)]
    epoch_frames={}
    target.parent.mkdir(parents=True,exist_ok=True)
    for epoch in lock['epochs']:
        path = target.parent/f'{phase}_epoch{epoch}.parquet'
        model_identity=dict(identity,epoch=epoch)
        if path.exists() and path.with_suffix('.json').exists():
            meta=old.read(path.with_suffix('.json'))
            assert meta['identity']==model_identity and meta['sha256']==old.tail.sha256(path)
            frame=pd.read_parquet(path)
        else:
            print('exporting',seed,phase,epoch,flush=True)
            model.load_state_dict(torch.load(run/f'epoch_{epoch}.pt',map_location=device,weights_only=True))
            frame=project_epoch(model,data,cfg,pd.DatetimeIndex(schedule.date),anchors,device)
            reference=original.loc[original.epoch.eq(epoch)&np.isfinite(original.score)].sort_values(['date','symbol'])
            pd.testing.assert_frame_equal(frame[['date','symbol']],reference[['date','symbol']].reset_index(drop=True))
            np.testing.assert_allclose(frame.encoder_score,reference.score,rtol=2e-5,atol=2e-6)
            temp=path.with_suffix('.partial.parquet');frame.to_parquet(temp,index=False);temp.replace(path)
            write(path.with_suffix('.json'),dict(identity=model_identity,sha256=old.tail.sha256(path)))
        epoch_frames[epoch]=frame
    result=epoch_frames[lock['epochs'][0]][['date','symbol']].copy()
    for side in ('long','short'):
        frames=[epoch_frames[e] for e in lock[side+'_epochs']]
        for frame in frames:
            pd.testing.assert_frame_equal(result[['date','symbol']],frame[['date','symbol']])
        mean=np.mean([f[Z].to_numpy(dtype=np.float64) for f in frames],axis=0).astype(np.float32)
        result=pd.concat([result,pd.DataFrame(mean,index=result.index,
            columns=[f'{side}_z{i}' for i in range(128)])],axis=1)
    temp=target.with_suffix('.partial.parquet');result.to_parquet(temp,index=False);temp.replace(target)
    write(target.with_suffix('.json'),dict(identity=identity,sha256=old.tail.sha256(target),
        rows=len(result),weeks=result.date.nunique(),representation='mean per-checkpoint anchor cosine by locked leg',
        epoch_files={str(path):old.tail.sha256(path) for e in lock['epochs']
                     for path in (target.parent/f'{phase}_epoch{e}.parquet',target.parent/f'{phase}_epoch{e}.json')}))


def source(seed,phase):
    frame,schedule = old.source(seed,phase)
    path=representation_path(seed,phase)
    meta=old.read(path.with_suffix('.json'))
    assert meta['identity']==expected_identity(seed,phase) and meta['sha256']==old.tail.sha256(path)
    for name,digest in meta['epoch_files'].items():
        assert old.tail.sha256(Path(name))==digest,name
    frame=frame.merge(pd.read_parquet(path),on=['date','symbol'],how='left',validate='one_to_one')
    known=np.isfinite(frame.score_long)&np.isfinite(frame.score_short)
    columns=[f'{side}_z{i}' for side in ('long','short') for i in range(128)]
    assert np.isfinite(frame.loc[known,columns]).all().all() and frame.loc[~known,columns].isna().all().all()
    return frame,schedule
