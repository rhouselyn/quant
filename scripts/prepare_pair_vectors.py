"""Export fixed 2010 encoder coordinates; test vectors require a selected head lock."""
import argparse,json,os
from pathlib import Path
import numpy as np,pandas as pd,torch,yaml
from quant_mvp.financial_return import build_model
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch
_cuda_visibility=os.environ.get("CUDA_VISIBLE_DEVICES")
from replay_tail_rerank import ROOT,STANDARD,TAPE,snapshot,phase_proxy
if _cuda_visibility is None: os.environ.pop("CUDA_VISIBLE_DEVICES",None)
else: os.environ["CUDA_VISIBLE_DEVICES"]=_cuda_visibility
from r1111_common import sha256

OUT=ROOT/'outputs/vector_pair_full_v1'
RUN=ROOT/'outputs/tail_rerank_v1/oof_2010'

@torch.no_grad()
def export(phase,device):
    OUT.mkdir(exist_ok=True)
    target=OUT/(phase+'_vectors.parquet')
    if phase=='test': assert (OUT/'report/validation_lock.json').exists()
    cfg=yaml.safe_load((RUN/'config.yaml').read_text())
    directory=Path(cfg['cache_path']).parent if phase=='train' else STANDARD/'snapshots'/('validation' if phase=='validation' else 'history')
    if target.exists():
        cached=json.loads((OUT/(phase+'_manifest.json')).read_text())
        for key,path in [('encoder_sha256',RUN/'epoch_8.pt'),('preprocessing_sha256',RUN/'preprocessing.json'),('snapshot_sha256',directory/'manifest.json'),('output_sha256',target)]:
            assert cached[key]==sha256(path),(phase,key)
        return
    if phase=='train':
        source=pd.read_parquet(ROOT/'outputs/tail_rerank_v1/oof_source.parquet')
        days=pd.DatetimeIndex(sorted(source.date.unique()))
    else:
        source,schedule,_=phase_proxy(directory,snapshot(directory),TAPE,TAPE.with_name('eligibility.parquet'),phase=phase)
        days=pd.DatetimeIndex(schedule.date)
    pre=json.loads((RUN/'preprocessing.json').read_text())
    cfg.update(cache_path=str(directory/'weekly.parquet'),market_path=str(directory/'market_features.csv'),universe_path=str(directory/'universe.csv'),scores_only=True,frozen_preprocessing=pre)
    data=arrays(cfg); dates=pd.DatetimeIndex(data[6]); symbols=np.array(data[7]); model=build_model(cfg,data[8],data[9]).to(device).eval()
    model.load_state_dict(torch.load(RUN/'epoch_8.pt',map_location=device,weights_only=True)); model.requires_grad_(False)
    rows=[]
    for start in range(0,len(days),4):
        batchdays=days[start:start+4]; ts=dates.get_indexer(batchdays); assert (ts>=0).all()
        _,z,score,_=model(*make_batch(data,ts,cfg,device))
        torch.testing.assert_close(model.score(z).squeeze(-1),score)
        z=z.cpu().numpy(); score=score.cpu().numpy()
        for j,t in enumerate(ts):
            keep=data[4][t]; f=pd.DataFrame(z[j,keep],columns=[f'z{k}' for k in range(128)])
            f['date']=dates[t]; f['symbol']=symbols[keep]; f['encoder_score']=score[j,keep]; rows.append(f)
        if start%100==0: print('vectors',phase,start,len(days),flush=True)
    frame=pd.concat(rows,ignore_index=True); assert not frame.duplicated(['date','symbol']).any()
    assert np.isfinite(frame.filter(regex='^z[0-9]').to_numpy()).all()
    temp=target.with_suffix('.partial.parquet');frame.to_parquet(temp,index=False);temp.replace(target)
    (OUT/(phase+'_manifest.json')).write_text(json.dumps(dict(rows=len(frame),weeks=frame.date.nunique(),encoder_sha256=sha256(RUN/'epoch_8.pt'),preprocessing_sha256=sha256(RUN/'preprocessing.json'),snapshot_sha256=sha256(directory/'manifest.json'),output_sha256=sha256(target),source_sha256=sha256(Path(__file__))),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['train','validation','test'],required=True);p.add_argument('--device',default='cpu');a=p.parse_args();torch.set_num_threads(4)
    lock=None
    if a.device=='cuda':
        lock=ROOT/'outputs/dataset_v2/gpu.lock';fd=lock.open('x');fd.write(json.dumps(dict(pid=os.getpid(),task='vector_pair_full')));fd.close()
    try: export(a.phase,torch.device(a.device))
    finally:
        if lock is not None:lock.unlink()
