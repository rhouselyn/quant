"""Candidate-set allocation diagnostic registered in score_mlp_prereg.md."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from score_mlp_experiment import OUT, candidates
from r1111_common import perf_summary, newey_west_t


class Allocator(torch.nn.Module):
    def __init__(self, dim, attention):
        super().__init__()
        self.encode = torch.nn.Sequential(torch.nn.Linear(dim, 32), torch.nn.GELU())
        self.attention = attention
        if attention:
            self.query = torch.nn.Parameter(torch.randn(32) * .02)
        self.output = torch.nn.Linear(32, 1)

    def forward(self, x, mask):
        h = self.encode(x)
        if self.attention:
            logits = (h * self.query).sum(-1).masked_fill(~mask, -1e9)
            weights = torch.softmax(logits, dim=1)
        else:
            weights = mask / mask.sum(dim=1, keepdim=True)
        return self.output((h * weights.unsqueeze(-1)).sum(1)).squeeze(-1)


def fit(x, mask, target, train, attention):
    active = x[train][mask[train]]
    mean, std = active.mean(0), active.std(0) + 1e-6
    features = torch.tensor((x[train] - mean) / std)
    valid = torch.tensor(mask[train])
    y = torch.tensor(target[train], dtype=torch.float32)
    torch.manual_seed(42)
    model = Allocator(x.shape[-1], attention)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
    for _ in range(40):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(features, valid), y)
        loss.backward()
        optimizer.step()
    return model.eval(), mean, std


def book(d, groups, dates, decisions, name):
    previous = [{}, {}]
    rows = []
    for t, long_fraction in decisions:
        turnover, gross, missing = 0., 0., 0
        current = []
        for side, budget in ((0, long_fraction), (1, 1 - long_fraction)):
            ix = groups[t][side]
            w = np.full(len(ix), budget / len(ix))
            target = dict(zip(ix.tolist(), w.tolist()))
            prev = previous[side]
            turnover += sum(abs(target.get(k, 0) - prev.get(k, 0)) for k in set(target) | set(prev))
            missing_mask = ~(d['valid'][t, ix] & np.isfinite(d['y'][t, ix]))
            raw = np.where(missing_mask, 0, np.expm1(d['y'][t, ix]))
            gross += (1 if side == 0 else -1) * np.dot(w, raw)
            missing += int(missing_mask.sum())
            current.append((ix, w, raw))
        net = float(gross - turnover * .001 - (1 - long_fraction) * .08 / 52)
        for side, (ix, w, raw) in enumerate(current):
            previous[side] = dict(zip(ix.tolist(), (w * (1 + raw) / (1 + net)).tolist()))
        rows.append(dict(date=dates[t], arm=name, long_fraction=long_fraction,
                         net=net, turnover=turnover, missing=missing))
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(4)
    with np.load(OUT / 'frozen_features.npz') as cache:
        d = {name: cache[name] for name in cache.files}
    groups = candidates(d)
    dates = pd.to_datetime(d['dates'])
    n = len(dates)
    spread = np.full(n, np.nan)
    previous = [{}, {}]
    for t in range(n):
        if not all(len(ix) for ix in groups[t]) or not d['valid'][t].any():
            continue
        leg_returns = []
        for side in range(2):
            ix = groups[t][side]
            w = np.full(len(ix), 1 / len(ix))
            target = dict(zip(ix.tolist(), w.tolist()))
            prev = previous[side]
            turnover = sum(abs(target.get(k, 0) - prev.get(k, 0)) for k in set(target) | set(prev))
            valid = d['valid'][t, ix] & np.isfinite(d['y'][t, ix])
            raw = np.where(valid, np.expm1(d['y'][t, ix]), 0)
            gross = (1 if side == 0 else -1) * np.dot(w, raw)
            leg_returns.append(gross - .001 * turnover - (0 if side == 0 else .08 / 52))
            previous[side] = dict(zip(ix.tolist(), (w * (1 + raw) / (1 + gross)).tolist()))
        spread[t] = 100 * (leg_returns[0] - leg_returns[1])
    x = np.zeros((n, 50, d['z'].shape[-1] + 2), dtype=np.float32)
    mask = np.zeros((n, 50), dtype=bool)
    for t, (long, short) in enumerate(groups):
        ix = np.r_[long, short]
        count = len(ix)
        x[t, :count, :-2] = d['z'][t, ix]
        x[t, :count, -2] = d['score'][t, ix]
        x[t, :count, -1] = np.r_[np.ones(len(long)), -np.ones(len(short))]
        mask[t, :count] = True
    decisions = {'equal': [], 'mean': [], 'attention': []}
    for year in (2024, 2025, 2026):
        indexes = np.flatnonzero(dates.year == year)
        train = np.arange(2, max(2, indexes[0] - 2))
        train = train[np.isfinite(spread[train]) & mask[train].any(axis=1)]
        models = {arm: fit(x, mask, spread, train, arm == 'attention')
                  for arm in ('mean', 'attention')}
        for t in indexes:
            if not np.isfinite(spread[t]) or not all(len(ix) for ix in groups[t]):
                continue
            decisions['equal'].append((t, .5))
            for arm, (model, mean, std) in models.items():
                with torch.no_grad():
                    p = model(torch.tensor(((x[t:t+1] - mean) / std)),
                              torch.tensor(mask[t:t+1])).item()
                fraction = .4 + .2 / (1 + np.exp(-np.clip(p / 2, -30, 30)))
                decisions[arm].append((t, fraction))
        print(f'allocated {year}, train weeks {len(train)}', flush=True)
    books = {name: book(d, groups, dates, values, name) for name, values in decisions.items()}
    for arm in ('mean', 'attention'):
        avg = np.mean([v for _, v in decisions[arm]])
        books[arm + '_matched'] = book(d, groups, dates,
                                       [(t, avg) for t, _ in decisions[arm]], arm + '_matched')
    results = pd.concat(books.values(), ignore_index=True)
    results.to_csv(OUT / 'allocation_weekly.csv', index=False)
    baseline = books['equal'].set_index('date').net
    report = {}
    for name, frame in books.items():
        delta = frame.set_index('date').net - baseline
        report[name] = dict(**perf_summary(frame.net), delta_bps=float(delta.mean() * 1e4),
                            nw_t=newey_west_t(delta), avg_long=float(frame.long_fraction.mean()),
                            sd_long=float(frame.long_fraction.std()), turnover=float(frame.turnover.mean()),
                            yearly_bps={str(y): float(v.mean() * 1e4) for y, v in delta.groupby(delta.index.year)})
    (OUT / 'allocation_report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    assert abs(.4 + .2 / (1 + np.exp(0)) - .5) < 1e-12
    torch.manual_seed(1)
    test_model = Allocator(4, True).eval()
    test_x = torch.randn(2, 5, 4)
    test_mask = torch.ones(2, 5, dtype=torch.bool)
    permutation = torch.tensor([3, 0, 4, 1, 2])
    assert torch.allclose(test_model(test_x, test_mask),
                          test_model(test_x[:, permutation], test_mask[:, permutation]), atol=1e-6)
    main()
