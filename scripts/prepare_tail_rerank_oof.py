"""Fixed-epoch Q1 prefix models; no validation selection for OOF generation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from quant_mvp.financial_return import build_model, training_anchors
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import predict
from r1111_common import sha256


def main():
    out = ROOT/'outputs/tail_rerank_v1'
    out.mkdir(exist_ok=True)
    final = out/'oof_source.parquet'
    if final.exists():
        raise FileExistsError(final)
    base = yaml.safe_load((ROOT/'outputs/dataset_v2/exploratory_F0/runs/research_B0_F0_s42_a1/config.yaml').read_text(encoding='utf-8'))
    snapshot = Path(base['cache_path']).parent
    dates = pd.DatetimeIndex(pd.read_parquet(snapshot/'sessions.parquet').date)
    raw = pd.read_parquet(snapshot/'weekly.parquet')
    labels = pd.read_parquet(snapshot/'labels.parquet')
    output, evidence = [], []
    (out/'base_dev.yaml').write_text(yaml.safe_dump(base), encoding='utf-8')
    lock_path = ROOT/'outputs/dataset_v2/gpu.lock'
    lock = lock_path.open('x', encoding='utf-8')
    lock.write(json.dumps({'pid':os.getpid(), 'task':'tail_rerank_oof'})); lock.flush()
    try:
        for start,end in [('2010-01-01','2014-01-01'),('2014-01-01','2018-01-01')]:
            cutoff = pd.Timestamp(start,tz='Asia/Shanghai')
            cut = int(dates.searchsorted(pd.Timestamp(start)))
            run = out/('oof_'+start[:4])
            cfg = dict(base,fit_cutoff=cutoff.isoformat(),train_end=cut,valid_end=cut+1,
                       epochs=8,seed=42,save_epoch_checkpoints=True,save_epoch_scores=False)
            cfg_path = out/('config_'+start[:4]+'.yaml')
            cfg_path.write_text(yaml.safe_dump(cfg),encoding='utf-8')
            if not (run/'epoch_8.pt').exists():
                command=[sys.executable,'-u',str(ROOT/'scripts/run_weekly_architecture.py'),'train',
                         '--cfg',str(cfg_path),'--run',str(run),'--root',str(out),'--dev-data',str(snapshot),'--device','cuda']
                if (run/'training_state.pt').exists():command.append('--resume')
                subprocess.run(command,check=True,cwd=ROOT)
            assert yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8')) == cfg
            pre=json.loads((run/'preprocessing.json').read_text(encoding='utf-8'))
            train_data=arrays(cfg)
            anchors=training_anchors(cfg,train_data[2],train_data[4])
            assert anchors.max()+5<cut and dates[anchors.max()+5]<pd.Timestamp(start)
            inference_cfg=dict(cfg,scores_only=True,frozen_preprocessing=pre)
            data=arrays(inference_cfg)
            model=build_model(inference_cfg,data[8],data[9]).cuda().eval()
            model.load_state_dict(torch.load(run/'epoch_8.pt',map_location='cuda',weights_only=True))
            model.requires_grad_(False)
            scored=predict(model,data,inference_cfg,cut,int(dates.searchsorted(pd.Timestamp(end))),torch.device('cuda'))
            scored['date']=pd.to_datetime(scored.date)
            scored=scored[['date','symbol','score']].merge(raw[['date','symbol','amount']+base['feature_names']],on=['date','symbol'],validate='one_to_one')
            scored=scored.merge(labels[['date','symbol','decision_at','label_available_at','ret','valid']],on=['date','symbol'],validate='one_to_one')
            excluded=scored.loc[~scored.decision_at.ge(cutoff),['date','decision_at']].drop_duplicates()
            excluded.to_csv(out/('excluded_'+start[:4]+'.csv'),index=False)
            scored=scored.loc[scored.decision_at.ge(cutoff)].copy()
            mature=scored.valid & scored.label_available_at.lt(pd.Timestamp('2018-01-01',tz='Asia/Shanghai'))
            scored['long_r']=np.expm1(scored.ret.where(mature))
            scored['short_r']=scored.long_r
            scored['score_long']=scored.score
            scored['score_short']=scored.score
            scored['short_ok']=True
            scored['short_eligibility_source']='training_only_liquidity_proxy_no_borrow_evidence'
            scored['fold_cutoff']=cutoff
            assert (scored.decision_at>=cutoff).all() and np.isfinite(scored.score).any()
            output.append(scored.drop(columns=['ret','valid']))
            evidence.append(dict(cutoff=cutoff.isoformat(),end=end,checkpoint_sha256=sha256(run/'epoch_8.pt'),
                                 preprocessing_sha256=sha256(run/'preprocessing.json'),config_sha256=sha256(cfg_path),
                                 train_anchors=len(anchors),last_auxiliary_anchor=str(dates[anchors.max()+5]),weeks=scored.date.nunique(),
                                 excluded_pre_cutoff_decisions=excluded.astype(str).to_dict('records')))
            del model,data,train_data
            torch.cuda.empty_cache()
        frame=pd.concat(output,ignore_index=True)
        assert not frame.duplicated(['date','symbol']).any()
        temp=final.with_suffix('.partial.parquet'); frame.to_parquet(temp,index=False); temp.replace(final)
        (out/'oof_manifest.json').write_text(json.dumps(dict(folds=evidence,source_sha256=sha256(Path(__file__)),
            snapshot_sha256=sha256(snapshot/'manifest.json'),output_sha256=sha256(final),rows=len(frame),weeks=frame.date.nunique(),
            return_unit='arithmetic; labels mature before 2018 only',short_eligibility='training liquidity proxy; not historical borrow evidence'),indent=2),encoding='utf-8')
        print('OOF complete',len(frame),frame.date.nunique(),flush=True)
    finally:
        lock.close(); lock_path.unlink()


if __name__=='__main__':
    torch.set_num_threads(4)
    main()
