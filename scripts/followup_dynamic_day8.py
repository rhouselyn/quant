"""Train a fixed-rule dynamic daily chunk residual on the frozen weekly backbone."""
import argparse,json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from followup_day8 import DailyPatchResidual
from quant_mvp.hierarchy import HierarchicalRanker,industry_exposure_loss
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import extreme_tail_labels,make_batch
from quant_mvp.model import extreme_score_loss,rank_ic_loss


def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--dynamic',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=42);args=p.parse_args()
 if args.out.exists():raise FileExistsError(args.out)
 cfg=yaml.safe_load((args.run/'config.yaml').read_text(encoding='utf-8'));data=arrays(cfg);X,y,valid_y,market,available,observed,dates,symbols=data[:8]
 cache=np.load(args.dynamic);train=np.arange(cfg['train_end']-5-104,cfg['train_end']-5);val=np.arange(cfg['train_end'],cfg['valid_end']);indices=np.concatenate((train,val))
 if not np.array_equal(cache['indices'],indices) or not pd.DatetimeIndex(cache['dates']).equals(pd.DatetimeIndex(dates)) or not np.array_equal(cache['symbols'],symbols):raise ValueError('dynamic cache does not match backbone inputs')
 x,mask=cache['x'],cache['mask'];device=torch.device('cuda');torch.set_num_threads(2)
 model=HierarchicalRanker(cfg,data[8]).to(device).eval();model.load_state_dict(torch.load(args.run/'epoch_3.pt',map_location=device,weights_only=True),strict=True)
 for param in model.parameters():param.requires_grad_(False)
 temporal=[]
 with torch.no_grad():
  for off in range(0,len(indices),4):
   ts=indices[off:off+4];windows,_,m,keep=make_batch(data,ts,cfg,device);h=model.encode(windows);_,reference,_=model.relate(h,m,keep)
   direct=model.score(F.normalize(model.final_norm(h),dim=-1)).squeeze(-1);torch.testing.assert_close(direct[keep],reference[keep],rtol=1e-5,atol=2e-6);temporal.append(h.cpu())
 temporal=torch.cat(temporal);torch.manual_seed(args.seed);branch=DailyPatchResidual().to(device);optimizer=torch.optim.AdamW(branch.parameters(),lr=1e-3,weight_decay=1e-3)
 for epoch in range(12):
  branch.train();order=np.random.default_rng(args.seed+epoch).permutation(len(train))
  for off in range(0,len(order),4):
   pos=order[off:off+4];ts=indices[pos];xb=torch.from_numpy(x[pos]).to(device);mb=torch.from_numpy(mask[pos]).to(device)
   h=temporal[pos].to(device)+branch(xb,mb);pred=model.score(F.normalize(model.final_norm(h),dim=-1)).squeeze(-1)
   target=torch.from_numpy(y[ts]).to(device).clamp(-.25,.25);valid=torch.from_numpy(valid_y[ts]&available[ts]).to(device)
   labels=extreme_tail_labels(target,valid,float(cfg['extreme_frac']));loss=extreme_score_loss(pred,labels,temperature=cfg.get('score_temperature',1.))
   loss=loss+cfg['rankic_weight']*rank_ic_loss(pred,target,mask=valid,temperature=cfg['rankic_temperature'])
   loss=loss+cfg.get('industry_exposure_weight',0.)*industry_exposure_loss(pred,model.industry_ids[None].expand(len(ts),-1),torch.from_numpy(available[ts]).to(device),industries=model.n_industries)
   optimizer.zero_grad();loss.backward();optimizer.step()
  print(f'DYN8 epoch {epoch+1}/12 loss={loss.item():.4f}',flush=True)
 rows=[];branch.eval()
 with torch.no_grad():
  for off in range(0,len(val),4):
   ts=val[off:off+4];pos=np.arange(len(train)+off,len(train)+off+len(ts));xb=torch.from_numpy(x[pos]).to(device);mb=torch.from_numpy(mask[pos]).to(device)
   h=temporal[pos].to(device)+branch(xb,mb);pred=model.score(F.normalize(model.final_norm(h),dim=-1)).squeeze(-1).cpu().numpy()
   for j,t in enumerate(ts):
    pred[j,~available[t]]=np.nan;rows.append(pd.DataFrame(dict(date=pd.Timestamp(dates[t]),symbol=symbols,score=pred[j])))
 scores=pd.concat(rows,ignore_index=True);args.out.mkdir(parents=True);folder=args.out/'DYN8';folder.mkdir();pd.concat([scores.assign(epoch=e) for e in (2,3,4)],ignore_index=True).to_parquet(folder/'dev_scores.parquet',index=False)
 torch.save(branch.state_dict(),args.out/'DYN8.pt');(args.out/'meta.json').write_text(json.dumps(dict(train_weeks=len(train),validation_weeks=len(val),epochs=12,seed=args.seed,backbone_epoch=3),indent=2),encoding='utf-8')


if __name__=='__main__':main()
