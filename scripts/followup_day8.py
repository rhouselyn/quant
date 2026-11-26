"""Frozen weekly backbone with matched-capacity daily and weekly residuals."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from quant_mvp.hierarchy import HierarchicalRanker, industry_exposure_loss
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import extreme_tail_labels, make_batch
from quant_mvp.model import extreme_score_loss, rank_ic_loss


class DailyPatchResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(6, 32)
        self.week_pos = nn.Embedding(8, 32)
        self.attn = nn.MultiheadAttention(32, 2, batch_first=True)
        self.proj = nn.Linear(32, 128)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, valid):
        batch, stocks, weeks, days, features = x.shape
        day_values = x.masked_fill(~valid[..., None], 0).reshape(-1, days, features)
        day_mask = valid.reshape(-1, days)
        state = x.new_zeros(day_values.shape[0], 32)
        for day in range(days):
            proposed = self.cell(day_values[:,day], state)
            state = torch.where(day_mask[:,day,None], proposed, state)
        tokens = state.reshape(-1, weeks, 32)
        week_mask = valid.any(dim=-1).reshape(-1, weeks)
        positions = torch.arange(weeks, device=x.device)
        last = positions.expand_as(week_mask).masked_fill(~week_mask, -1).amax(dim=1)
        safe = week_mask | ((last < 0)[:,None] & (positions == 0)[None,:])
        keys = tokens + self.week_pos(positions)[None,:]
        rows = torch.arange(keys.shape[0], device=x.device)
        query = keys[rows,last.clamp_min(0)].unsqueeze(1)
        pooled, _ = self.attn(query, keys, keys, key_padding_mask=~safe, need_weights=False)
        result = self.proj(pooled.squeeze(1)).masked_fill((last < 0)[:,None], 0)
        return result.reshape(batch, stocks, -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--daily', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cfg = yaml.safe_load((args.run/'config.yaml').read_text(encoding='utf-8'))
    data = arrays(cfg)
    X, y, valid_y, market, available, observed, dates, symbols = data[:8]
    cache = np.load(args.daily)
    if not pd.DatetimeIndex(cache['dates']).equals(pd.DatetimeIndex(dates)) or not np.array_equal(cache['symbols'], symbols):
        raise ValueError('daily cache dates/symbols differ from weekly data')
    daily, daily_mask = cache['x'], cache['mask']
    train_dates = np.arange(cfg['train_end']-5-104, cfg['train_end']-5)
    val_dates = np.arange(cfg['train_end'], cfg['valid_end'])
    indices = np.concatenate((train_dates,val_dates))
    device = torch.device('cuda')
    torch.set_num_threads(2)
    model = HierarchicalRanker(cfg, data[8]).to(device).eval()
    model.load_state_dict(torch.load(args.run/'epoch_3.pt', map_location=device, weights_only=True),strict=True)
    for param in model.parameters():
        param.requires_grad_(False)
    temporal = []
    with torch.no_grad():
        for off in range(0, len(indices), 4):
            ts = indices[off:off+4]
            windows, _, m, keep = make_batch(data, ts, cfg, device)
            h = model.encode(windows)
            _, reference, _ = model.relate(h,m,keep)
            direct = model.score(F.normalize(model.final_norm(h),dim=-1)).squeeze(-1)
            torch.testing.assert_close(direct[keep], reference[keep], rtol=1e-5, atol=2e-6)
            temporal.append(h.cpu())
    temporal = torch.cat(temporal)
    weekly = np.zeros_like(daily)
    weekly[:,:,4,:] = X[:,:,[-6,-5,-4,-3,-2,-1]]
    weekly_mask = np.zeros_like(daily_mask)
    weekly_mask[:,:,4] = observed
    args.out.mkdir(parents=True)
    results = {}
    base_scores = None
    for name, x, mask in [('DAY8',daily,daily_mask),('WRES8',weekly,weekly_mask)]:
        torch.manual_seed(args.seed)
        branch = DailyPatchResidual().to(device)
        optimizer = torch.optim.AdamW(branch.parameters(),lr=1e-3,weight_decay=1e-3)
        def batch(ts):
            v = np.stack([x[t-7:t+1].transpose(1,0,2,3) for t in ts])
            m = np.stack([mask[t-7:t+1].transpose(1,0,2) for t in ts])
            return torch.from_numpy(v).to(device),torch.from_numpy(m).to(device)
        for epoch in range(12):
            branch.train()
            order=np.random.default_rng(args.seed+epoch).permutation(len(train_dates))
            for off in range(0,len(order),4):
                positions=order[off:off+4]
                ts=indices[positions]
                xbatch,mbatch=batch(ts)
                h=temporal[positions].to(device)+branch(xbatch,mbatch)
                pred=model.score(F.normalize(model.final_norm(h),dim=-1)).squeeze(-1)
                target=torch.from_numpy(y[ts]).to(device).clamp(-.25,.25)
                valid=torch.from_numpy(valid_y[ts]&available[ts]).to(device)
                labels=extreme_tail_labels(target,valid,float(cfg['extreme_frac']))
                loss=extreme_score_loss(pred,labels,temperature=cfg.get('score_temperature',1.))
                loss=loss+cfg['rankic_weight']*rank_ic_loss(pred,target,mask=valid,
                                                          temperature=cfg['rankic_temperature'])
                loss=loss+cfg.get('industry_exposure_weight',0.)*industry_exposure_loss(
                    pred,model.industry_ids[None].expand(len(ts),-1),
                    torch.from_numpy(available[ts]).to(device),industries=model.n_industries)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            print(f'{name} epoch {epoch+1}/12 loss={loss.item():.4f}',flush=True)
        rows=[]
        branch.eval()
        with torch.no_grad():
            for off in range(0,len(val_dates),4):
                ts=val_dates[off:off+4]
                pos=np.arange(len(train_dates)+off,len(train_dates)+off+len(ts))
                xbatch,mbatch=batch(ts)
                h=temporal[pos].to(device)+branch(xbatch,mbatch)
                pred=model.score(F.normalize(model.final_norm(h),dim=-1)).squeeze(-1).cpu().numpy()
                base=model.score(F.normalize(model.final_norm(temporal[pos].to(device)),dim=-1)).squeeze(-1).cpu().numpy()
                for j,t in enumerate(ts):
                    pred[j,~available[t]]=np.nan
                    base[j,~available[t]]=np.nan
                    rows.append(pd.DataFrame(dict(date=pd.Timestamp(dates[t]),symbol=symbols,
                                                  score=pred[j],base_score=base[j])))
        score_frame = pd.concat(rows,ignore_index=True)
        score_frame.to_parquet(args.out/f'{name}_scores.parquet',index=False)
        scores = score_frame[['date','symbol','score']]
        folder = args.out/name
        folder.mkdir()
        pd.concat([scores.assign(epoch=e) for e in (2,3,4)],ignore_index=True).to_parquet(
            folder/'dev_scores.parquet',index=False)
        if base_scores is None:
            base_scores = score_frame[['date','symbol','base_score']].rename(columns={'base_score':'score'})
        torch.save(branch.state_dict(),args.out/f'{name}.pt')
        results[name]=dict(train_weeks=len(train_dates),validation_weeks=len(val_dates),
                           epochs=12, seed=args.seed, score_export='fixed epoch-3 backbone, repeated for comparator')
    (args.out/'meta.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    base_dir = args.out/'BASE'
    base_dir.mkdir()
    pd.concat([base_scores.assign(epoch=e) for e in (2,3,4)],ignore_index=True).to_parquet(
        base_dir/'dev_scores.parquet',index=False)


if __name__ == '__main__':
    main()
