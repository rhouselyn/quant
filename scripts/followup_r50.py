"""Time-forward frozen-candidate ranker and matched Top-50 replay."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from eval_weekly_architecture import build_proxy_panel, replay, evaluation_dates, replay_dates
from r1111_common import paired_stats, perf_summary


class Ranker(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.delta = (nn.Sequential(nn.Linear(129, 32), nn.GELU(), nn.Linear(32, 1))
                      if mlp else nn.Sequential(nn.Linear(129, 1)))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, features):
        return features[:, -1] + self.delta(features).squeeze(-1)


def loss_for_week(score, target, valid):
    ids = torch.where(valid & torch.isfinite(target))[0]
    if len(ids) < 80:
        return None
    ids = ids[torch.argsort(target[ids], descending=True, stable=True)]
    boundary = round(len(ids) / 2)
    a, b = ids[max(0, boundary - 10):boundary], ids[boundary:boundary + 10]
    weight = ((target[a, None] - target[b][None, :]) / .005).clamp(0, 1)
    if weight.sum() == 0:
        return None
    return (F.softplus(-(score[a, None] - score[b][None, :])) * weight).sum() / weight.sum()


def fit_model(groups, mlp):
    torch.manual_seed(42)
    model = Ranker(mlp)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    for epoch in range(20):
        order = np.random.default_rng(42 + epoch).permutation(len(groups))
        for offset in range(0, len(order), 8):
            losses = []
            for i in order[offset:offset+8]:
                values, target, valid = groups[i]
                loss = loss_for_week(model(values), target, valid)
                if loss is not None:
                    losses.append(loss)
            if losses:
                optimizer.zero_grad()
                torch.stack(losses).mean().backward()
                optimizer.step()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--embeddings', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sessions', type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    frame = pd.read_parquet(args.embeddings)
    frame['date'] = pd.to_datetime(frame.date)
    frame['label_available_at'] = pd.to_datetime(frame.label_available_at)
    frame = frame.sort_values(['date', 'score', 'symbol'], ascending=[True, False, True])
    frame['base_z'] = frame.groupby('date').score.transform(lambda x: (x-x.mean())/(x.std(ddof=0)+1e-12))
    candidates = frame.groupby('date', sort=False).head(100).copy()
    candidates['features'] = list(np.column_stack((np.stack(candidates.embedding), candidates.base_z)))
    dates = replay_dates(evaluation_dates(args.data))
    starts = pd.to_datetime(['2018-07-01','2019-01-01','2019-07-01','2020-01-01','2020-07-01','2021-01-01'])
    all_scores, folds = [], []
    torch.set_num_threads(2)
    for fold, (start, end) in enumerate(zip(starts[:-1], starts[1:])):
        fit = candidates[(candidates.date < start) & (candidates.label_available_at < start)]
        fit_dates = sorted(fit.date.unique())
        if len(fit_dates) < 20:
            raise ValueError(f'fold {fold} has only {len(fit_dates)} training weeks')
        matrix = np.stack(fit.features)
        mu, sd = matrix[:, :-1].mean(0), matrix[:, :-1].std(0) + 1e-6
        def tensors(group):
            values = np.stack(group.features).astype(np.float32)
            values[:, :-1] = (values[:, :-1] - mu) / sd
            return (torch.from_numpy(values), torch.from_numpy(group.target.to_numpy(dtype=np.float32)),
                    torch.from_numpy(group.valid.to_numpy(dtype=bool)))
        fit_groups = [tensors(group) for _, group in fit.groupby('date', sort=True)]
        evaluate = candidates[(candidates.date >= start) & (candidates.date < end)]
        for name, mlp in [('linear', False), ('mlp', True)]:
            model = fit_model(fit_groups, mlp)
            with torch.no_grad():
                for day, group in evaluate.groupby('date', sort=True):
                    values, _, _ = tensors(group)
                    scores = model(values).numpy()
                    ranked = group[['date','symbol']].copy()
                    ranked['new_score'] = scores
                    ranked['method'] = name
                    ranked['fold'] = fold
                    all_scores.append(ranked)
            folds.append(dict(fold=fold, method=name, fit_weeks=len(fit_dates),
                last_label=str(fit.label_available_at.max()), start=str(start), end=str(end),
                score_weeks=evaluate.date.nunique()))
        print(f'fold {fold} fit={len(fit_dates)} score={evaluate.date.nunique()}', flush=True)
    scores = pd.concat(all_scores, ignore_index=True)
    panel = pd.read_parquet(args.data / 'weekly.parquet')
    sessions = pd.read_parquet(args.sessions) if args.sessions else None
    proxy = build_proxy_panel(panel, session_data=sessions)
    proxy['date'] = pd.to_datetime(proxy.date)
    proxy['short_ok'] = False
    base = frame[['date','symbol','score']].rename(columns={'score':'score_long'})
    base['score_short'] = base.score_long
    common = proxy.merge(base, on=['date','symbol'], how='left', validate='one_to_one')
    days = dates[dates >= starts[0]]
    book = (50, 0, 1., 0.)
    args.out.mkdir(parents=True)
    results = {}
    weekly = []
    for cost in (10,30):
        parent, _ = replay(common, days, book, cost_bps=cost)
        for method in ('linear','mlp'):
            chosen = scores[scores.method.eq(method)][['date','symbol','new_score']]
            merged = common.merge(chosen, on=['date','symbol'], how='left', validate='one_to_one')
            candidate_rank = merged.groupby('date').new_score.rank(method='first',pct=True)
            merged['score_long'] = np.where(merged.new_score.notna(), candidate_rank, 0.)
            candidate, _ = replay(merged, days, book, cost_bps=cost)
            diff = candidate.net.to_numpy() - parent.net.to_numpy()
            results[f'{method}@{cost}'] = dict(
                paired=paired_stats(candidate.net, parent.net, dates=days),
                candidate=perf_summary(candidate.net), parent=perf_summary(parent.net),
                yearly={str(y):float(diff[days.year == y].mean()*1e4) for y in sorted(set(days.year))})
            weekly.append(pd.DataFrame(dict(date=days, method=method, cost_bps=cost,
                candidate=candidate.net, parent=parent.net, diff=diff)))
    scores.to_parquet(args.out/'scores.parquet', index=False)
    pd.concat(weekly, ignore_index=True).to_parquet(args.out/'weekly.parquet', index=False)
    pd.DataFrame(folds).to_csv(args.out/'folds.csv', index=False)
    fit = candidates[candidates.label_available_at < pd.Timestamp('2021-01-08')]
    matrix = np.stack(fit.features)
    mu, sd = matrix[:, :-1].mean(0), matrix[:, :-1].std(0) + 1e-6
    fit_groups = [tensors(group) for _, group in fit.groupby('date', sort=True)]
    for name, mlp in [('linear', False), ('mlp', True)]:
        torch.save(fit_model(fit_groups,mlp).state_dict(),args.out/f'{name}_final.pt')
    np.savez(args.out/'final_scaler.npz',mean=mu,std=sd)
    (args.out/'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
