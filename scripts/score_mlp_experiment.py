"""Fixed-vintage candidate-weighting diagnostic; see docs/score_mlp_prereg.md."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch
from r1111_common import perf_summary, newey_west_t
from skipfill_short import load_eligibility

OUT = ROOT / 'outputs/score_mlp_experiment'
RUN = ROOT / 'outputs/abl2000_base_r2021'


def extract():
    cfg = yaml.safe_load((RUN / 'config.yaml').read_text(encoding='utf8'))
    data = arrays(cfg)
    model = HierarchicalRanker(cfg, data[8]).cuda().eval()
    model.load_state_dict(torch.load(RUN / 'epoch_3.pt', map_location='cuda', weights_only=True))
    start = cfg['train_end']
    embeddings, scores = [], []
    with torch.inference_mode():
        for i in range(start, len(data[6]), 4):
            ts = list(range(i, min(i + 4, len(data[6]))))
            _, z, s, _ = model(*make_batch(data, ts, cfg, 'cuda'))
            embeddings.append(z.cpu().numpy())
            scores.append(s.cpu().numpy())
            if (i - start) % 40 == 0:
                print(f'extract {i - start}/{len(data[6]) - start}', flush=True)
    np.savez_compressed(OUT / 'frozen_features.npz', z=np.concatenate(embeddings),
                        score=np.concatenate(scores), dates=data[6][start:].astype('datetime64[D]'),
                        symbols=np.asarray(data[7]), available=data[4][start:],
                        y=data[1][start:], valid=data[2][start:])


def candidates(d):
    eligible = load_eligibility()
    dates = pd.to_datetime(d['dates'])
    symbols = d['symbols']
    groups = []
    for t, date in enumerate(dates):
        available = d['available'][t] & np.isfinite(d['score'][t])
        order = np.argsort(-d['score'][t], kind='stable')
        long = [i for i in order if available[i]][:40]
        quarter = str((date - pd.offsets.QuarterEnd(1)).to_period('Q'))
        allowed = eligible.get(quarter, set())
        short = [i for i in order[::-1] if available[i] and symbols[i].split('.')[0] in allowed][:10]
        groups.append((np.asarray(long, dtype=int), np.asarray(short, dtype=int)))
    return groups


def fit(d, groups, train, side, relative):
    xs, ys = [], []
    sign = 1 if side == 0 else -1
    for t in train:
        ix = groups[t][side]
        valid = d['valid'][t, ix] & np.isfinite(d['y'][t, ix])
        ix = ix[valid]
        if len(ix) < 2:
            continue
        y = sign * np.expm1(d['y'][t, ix]) * 100
        if relative:
            y = y - y.mean()
        xs.append(np.column_stack((d['z'][t, ix], sign * d['score'][t, ix])))
        ys.append(y)
    x = np.concatenate(xs).astype('float32')
    y = np.concatenate(ys).astype('float32')
    mean, std = x.mean(0), x.std(0) + 1e-6
    x = torch.from_numpy((x - mean) / std)
    y = torch.from_numpy(y[:, None])
    torch.manual_seed(42)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 32), torch.nn.GELU(),
                                torch.nn.Linear(32, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
    for _ in range(40):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
    return model.eval(), mean, std


def weights(logits):
    logits = logits - np.max(logits)
    p = np.exp(logits)
    p /= p.sum()
    return .8 / len(p) + .2 * p


def run():
    with np.load(OUT / 'frozen_features.npz') as cache:
        d = {name: cache[name] for name in cache.files}
    groups = candidates(d)
    dates = pd.to_datetime(d['dates'])
    torch.set_num_threads(4)
    states = {(leg, arm): {} for leg in range(2) for arm in ('equal', 'old', 'abs', 'rel')}
    rows = []
    for year in sorted(set(dates.year) & {2024, 2025, 2026}):
        year_ix = np.flatnonzero(dates.year == year)
        train = np.arange(2, max(2, year_ix[0] - 2))
        models = {(side, relative): fit(d, groups, train, side, relative)
                  for side in range(2) for relative in (False, True)}
        print(f'fit {year} on {len(train)} weeks', flush=True)
        for t in year_ix:
            if not any(d['valid'][t]):
                continue
            for side in range(2):
                ix = groups[t][side]
                if not len(ix):
                    continue
                sign = 1 if side == 0 else -1
                score = sign * d['score'][t, ix]
                old = weights((score - score.mean()) / max(score.std(), 1e-6))
                all_weights = {'equal': np.full(len(ix), 1 / len(ix)), 'old': old}
                for relative, name in ((False, 'abs'), (True, 'rel')):
                    model, mean, std = models[side, relative]
                    x = np.column_stack((d['z'][t, ix], score)).astype('float32')
                    with torch.no_grad():
                        logits = model(torch.from_numpy((x - mean) / std)).numpy().ravel()
                    all_weights[name] = weights(logits)
                missing = ~(d['valid'][t, ix] & np.isfinite(d['y'][t, ix]))
                raw = np.where(missing, 0, np.expm1(d['y'][t, ix]))
                for arm, w in all_weights.items():
                    prev = states[side, arm]
                    target = dict(zip(ix.tolist(), w.tolist()))
                    turnover = sum(abs(target.get(k, 0) - prev.get(k, 0)) for k in set(target) | set(prev))
                    gross = float(sign * np.dot(w, raw))
                    fee = .08 / 52 if side else 0.
                    net = gross - .001 * turnover - fee
                    states[side, arm] = dict(zip(ix.tolist(), (w * (1 + raw) / (1 + gross)).tolist()))
                    rows.append(dict(date=dates[t], leg=('long', 'short')[side], arm=arm,
                                     net=net, gross=gross, turnover=turnover,
                                     effective_n=1 / np.square(w).sum(), missing=int(missing.sum()), n=len(ix)))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'weekly.csv', index=False)
    report = {}
    for leg in ('long', 'short'):
        part = result[result.leg == leg]
        baseline = part[part.arm == 'equal'].set_index('date').net
        for arm, g in part.groupby('arm'):
            delta = g.set_index('date').net - baseline
            report[f'{leg}_{arm}'] = dict(**perf_summary(g.net), delta_bps=float(delta.mean() * 1e4),
                nw_t=newey_west_t(delta), turnover=float(g.turnover.mean()),
                effective_n=float(g.effective_n.mean()), missing=int(g.missing.sum()),
                yearly_bps={str(y): float(v.mean() * 1e4) for y, v in delta.groupby(delta.index.year)})
    (OUT / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=True), encoding='utf8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    assert np.allclose(weights(np.array([0., 0.])), [.5, .5])
    assert np.allclose(weights(np.array([1., 2.])), weights(np.array([4., 5.])))
    if not (OUT / 'frozen_features.npz').exists():
        extract()
    run()
