"""§3.2 low-complexity linear sequence controls (research_20261111).

Two ridge regressions on the canonical feature pipeline, deterministic:

  ridge_lastrow : the current week's visible 30 features only;
  ridge_path    : last row + masked means and valid shares of the 2nd-5th,
                  6th-20th and 21st-40th most recent weeks (210 features).

Target: y = 2*(avg_rank - .5)/n - 1 from within-week average ranks of the
canonical +-0.25 clipped training returns; per-week equal-weighted squared
loss; lambda = 0.1 on beta (intercept unpenalised); train-window standardization.
Books: Top-20 net, same tradable rule as canonical; compared on the same weeks
against the four-layer s42 book and the zero-layer L0 book (x110_m2_l0).

    python scripts/r1111_ridge.py --stage all
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r1111_common as RC
from quant_mvp.hierarchy_data import arrays
from quant_mvp.long_only import long_only_backtest

OUT = RC.OUT / 'ridge'
LAMBDA = 0.1
LAG_WINDOWS = {  # offsets relative to the anchor week (0 = current row)
    'w2_5': range(1, 5), 'w6_20': range(5, 20), 'w21_40': range(20, 40)}
DEV_YEAR = 2020


def cfg_of():
    return yaml.safe_load((RC.ROOT / 'outputs/abl2000_base/config.yaml').read_text(encoding='utf-8'))


def build_features(cfg):
    """[T, N, 210] design matrix + masks, all causal (lags only)."""
    data = arrays(cfg)
    X, y, valid_y, M, available, observed, dates, symbols = data[:8]
    T, N, F = X.shape
    av = available.astype(np.float32)
    Xa = X * av[..., None]
    cum_X = np.concatenate([np.zeros((1, N, F), np.float32),
                            np.cumsum(Xa, axis=0)], axis=0)
    cum_c = np.concatenate([np.zeros((1, N, 1), np.float32),
                            np.cumsum(av[..., None], axis=0)], axis=0)
    feats = [X]                                            # last row, T x N x F
    for name, offsets in LAG_WINDOWS.items():
        hi = min(max(offsets) + 1, T)
        lo = min(offsets)
        win = hi - lo
        sum_X = cum_X[1:hi + 1] - cum_X[:T + 1][:T] if False else \
            (cum_X[min(hi, T):T + win][:T] if False else None)
        # sum of X*avail over weeks (t-hi+1 .. t-lo): cum[t+1-lo] - cum[t+1-hi]
        a = cum_X[np.clip(np.arange(1, T + 1) - lo, 0, T)]
        b = cum_X[np.clip(np.arange(1, T + 1) - hi, 0, T)]
        sum_X = a - b
        ca = cum_c[np.clip(np.arange(1, T + 1) - lo, 0, N * 0 + T)]
        cb = cum_c[np.clip(np.arange(1, T + 1) - hi, 0, T)]
        count = (ca - cb)[..., 0]
        mean = sum_X / np.maximum(count[..., None], 1.0)
        share = (count / win).astype(np.float32)
        feats.append(np.broadcast_to(mean, (T, N, F)).copy())
        feats.append(np.broadcast_to(share[..., None], (T, N, F)).copy())
    design = np.concatenate(feats, axis=-1).astype(np.float32)
    meta = dict(n_features=int(design.shape[-1]), n_weeks=T, n_stocks=N,
                windows={k: [int(min(v)), int(max(v))] for k, v in LAG_WINDOWS.items()},
                note='means divide by the count of AVAILABLE weeks in the window; '
                     'share = available fraction; carries from closed weeks never enter '
                     'the mean because X*avail zeroes them')
    return data, design, meta


def make_target(y, valid, available):
    """Within-week average rank of clipped returns -> y in [-1, 1]."""
    T, N = y.shape
    target = np.full((T, N), np.nan, dtype=np.float64)
    counts = np.zeros(T, dtype=np.int64)
    for t in range(T):
        mask = valid[t] & available[t]
        k = int(mask.sum())
        if k < 2:
            continue
        clipped = np.clip(y[t, mask].astype(np.float64), -.25, .25)
        order = clipped.argsort(kind='stable')
        ranks = np.empty(k)
        ranks[order] = np.arange(k, dtype=np.float64)
        # average ranks for ties
        series = pd.Series(clipped)
        avg = series.rank(method='average').to_numpy()
        norm = 2.0 * (avg - .5) / k - 1.0
        target[t, mask] = norm
        counts[t] = k
    return target, counts


def fit_ridge(design, target, counts, train_dates, lam=LAMBDA):
    """Per-week equal-weighted ridge; intercept unpenalised."""
    rows, ys, weights = [], [], []
    n_weeks = 0
    for t in train_dates:
        mask = np.isfinite(target[t]) & np.isfinite(design[t]).all(axis=1)
        k = int(mask.sum())
        if k < 2:
            continue
        n_weeks += 1
    for t in train_dates:
        mask = np.isfinite(target[t]) & np.isfinite(design[t]).all(axis=1)
        k = int(mask.sum())
        if k < 2:
            continue
        rows.append(design[t, mask])
        ys.append(target[t, mask])
        weights.append(np.full(k, 1.0 / (n_weeks * k), dtype=np.float64))
    Xw = np.concatenate(rows).astype(np.float64)
    yw = np.concatenate(ys)
    w = np.concatenate(weights)
    mu, sd = Xw.mean(0), Xw.std(0) + 1e-8
    Z = (Xw - mu) / sd
    # Augmented design with an unpenalised intercept column.
    Z_aug = np.column_stack([Z, np.ones(len(Z))])
    pen = np.concatenate([np.full(Z.shape[1], lam), [0.0]])
    A = Z_aug.T @ (Z_aug * w[:, None]) + np.diag(pen)
    b = Z_aug.T @ (w * yw)
    theta = np.linalg.solve(A, b)
    beta, intercept = theta[:-1], theta[-1]
    train_sse = float(np.sum(w * (Z @ beta + intercept - yw) ** 2))
    return dict(beta=beta, intercept=float(intercept), mu=mu, sd=sd,
                n_weeks=n_weeks, n_samples=int(len(yw)), train_sse=train_sse)


def score(design, model):
    Z = (design.astype(np.float64) - model['mu']) / model['sd']
    return Z @ model['beta'] + model['intercept']


def books_from_scores(score_matrix, data, anchors, cfg, reference):
    """Top-20 net book over the given anchors, same tradable rule."""
    dates, symbols = data[6], data[7]
    frames = []
    for row, t in enumerate(anchors):
        frames.append(pd.DataFrame(dict(
            date=str(pd.Timestamp(dates[t]).date()), symbol=symbols,
            score=score_matrix[row])))
    pred = pd.concat(frames, ignore_index=True)
    pred['date'] = pd.to_datetime(pred.date)
    merged = pred.merge(reference[['date', 'symbol', 'realized_return', 'tradable']],
                        on=['date', 'symbol'], how='left')
    merged['tradable'] = merged.tradable.fillna(False).astype(bool)
    curve, metrics = long_only_backtest(merged[merged.tradable], cfg['long_top_n'],
                                        cfg['transaction_cost_bps'], 52)
    return RC.legacy_weekly(curve), metrics, merged


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', default='all', choices=['all'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = cfg_of()
    t0 = time.perf_counter()
    data, design, meta = build_features(cfg)
    print(json.dumps(meta, indent=1), flush=True)
    X, y, valid_y, M, available, observed, dates, symbols = data[:8]
    target, counts = make_target(y, valid_y, available)
    reserve = max(int(cfg['temporal_horizon']), int(cfg.get('common_training_horizon', 5)))
    train_dates = [t for t in range(cfg['lookback'], cfg['train_end'] - reserve)
                   if (valid_y[t] & available[t]).sum() >= 10]
    print(f'train weeks {len(train_dates)}, fit...', flush=True)

    t1 = time.perf_counter()
    model_lastrow = fit_ridge(design[..., :30], target, counts, train_dates)
    model_path = fit_ridge(design, target, counts, train_dates)
    fit_seconds = time.perf_counter() - t1
    print(f'fit {fit_seconds:.1f}s lastrow sse={model_lastrow["train_sse"]:.4f} '
          f'path sse={model_path["train_sse"]:.4f}', flush=True)

    anchors = list(range(cfg['lookback'], len(dates)))
    reference = pd.concat([pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/predictions.parquet'),
                           pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/validation_predictions.parquet')],
                          ignore_index=True).drop_duplicates(['date', 'symbol'])
    reference['date'] = pd.to_datetime(reference.date)

    books, metrics_all = {}, {}
    for name, model, n_feat in (('lastrow', model_lastrow, 30), ('path', model_path, design.shape[-1])):
        scores = score(design[..., :n_feat], model)[anchors]
        week, metrics, merged = books_from_scores(scores, data, anchors, cfg, reference)
        books[name] = week
        metrics_all[name] = metrics
        merged.to_parquet(OUT / f'scores_{name}.parquet', index=False)

    # 4-layer s42 book: frozen [2,3,4] val section, same reference.
    frozen_val = pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/val_scores.parquet')
    frozen_val['date'] = pd.to_datetime(frozen_val.date)
    frame = frozen_val[frozen_val.epoch.isin([2, 3, 4])].copy()
    frame['z'] = frame.groupby(['epoch', 'date']).score.transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    ens = frame.groupby(['date', 'symbol'], as_index=False).z.mean()
    ens['z'] = ens.groupby('date').z.transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    ens = ens.rename(columns={'z': 'score'}).drop(
        columns=['realized_return', 'tradable'], errors='ignore')
    merged = ens.merge(reference[['date', 'symbol', 'realized_return', 'tradable']],
                       on=['date', 'symbol'], how='left')
    merged['tradable'] = merged.tradable.fillna(False).astype(bool)
    curve4, metrics4 = long_only_backtest(merged[merged.tradable], cfg['long_top_n'],
                                          cfg['transaction_cost_bps'], 52)
    books['fourlayer'] = RC.legacy_weekly(curve4)
    metrics_all['fourlayer'] = metrics4

    # L0 book (x110_m2_l0 val scores), same weeks.
    l0 = pd.read_parquet(RC.ROOT / 'outputs/x110_m2_l0/val_scores.parquet')
    l0['date'] = pd.to_datetime(l0.date)
    per_epoch = {}
    for e, g in l0.groupby('epoch'):
        _, book_m = long_only_backtest(g, cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
        per_epoch[e] = book_m['net']['sharpe']
    best_l0 = int(max(per_epoch, key=per_epoch.get))
    l0b = l0[l0.epoch == best_l0].drop(columns=['tradable', 'realized_return', 'rank_ic'],
                                       errors='ignore').merge(
        reference[['date', 'symbol', 'realized_return', 'tradable']],
        on=['date', 'symbol'], how='left')
    l0b['tradable'] = l0b.tradable.fillna(False).astype(bool)
    curve0, metrics0 = long_only_backtest(l0b[l0b.tradable], cfg['long_top_n'],
                                          cfg['transaction_cost_bps'], 52)
    books['l0'] = RC.legacy_weekly(curve0)
    metrics_all['l0'] = metrics0

    # Pairwise comparisons on dev / full val.
    comparisons = {}
    for tag, lo, hi in (('dev', f'{DEV_YEAR}-01-01', f'{DEV_YEAR}-12-31'),
                        ('fullval', '2018-01-01', None)):
        for name in ('path', 'lastrow', 'l0'):
            left, right = books[name], books['fourlayer']
            m = left.merge(right, on='date', suffixes=('_c', '_k'))
            m = m[(m.date >= pd.Timestamp(lo)) & (m.date <= pd.Timestamp(hi) if hi else True)]
            comparisons[f'{name}_vs_fourlayer_{tag}'] = RC.paired_stats(
                m.net_c, m.net_k, m.date, f'{name}-4layer ({tag})')
    path_vs_lastrow = books['path'].merge(books['lastrow'], on='date', suffixes=('_p', '_l'))
    comparisons['path_vs_lastrow_dev'] = RC.paired_stats(
        path_vs_lastrow[path_vs_lastrow.date.dt.year == DEV_YEAR].net_p,
        path_vs_lastrow[path_vs_lastrow.date.dt.year == DEV_YEAR].net_l,
        None, 'path-lastrow (dev)')

    # Return gradients by score rank bucket (val section, all anchors).
    merged_all = []
    for name in ('lastrow', 'path'):
        frame = pd.read_parquet(OUT / f'scores_{name}.parquet')
        if 'realized_return' not in frame:
            frame = frame.merge(reference[['date', 'symbol', 'realized_return']],
                                on=['date', 'symbol'], how='left')
        frame['arm'] = name
        merged_all.append(frame)
    grad = pd.concat(merged_all, ignore_index=True)
    grad = grad[grad.tradable.fillna(True)] if 'tradable' in grad else grad
    rows = []
    for name, group in grad.groupby('arm'):
        for date, week in group.groupby('date'):
            week = week[np.isfinite(week.realized_return)]
            if len(week) < 40:
                continue
            week = week.sort_values('score', ascending=False).reset_index(drop=True)
            rows.append(dict(arm=name, date=date,
                             top20=float(np.expm1(week.realized_return[:20]).mean()),
                             r21_40=float(np.expm1(week.realized_return[20:40]).mean()),
                             bottom10=float(np.expm1(week.realized_return[-10:]).mean()),
                             r11_30=float(np.expm1(week.realized_return[-30:-10]).mean())))
    grad_df = pd.DataFrame(rows)
    grad_df.to_csv(OUT / 'rank_gradients.csv', index=False)
    gradients = {name: dict(top20_vs_21_40_bps=float((g.top20 - g.r21_40).mean() * 1e4),
                            bottom10_vs_11_30_bps=float((g.bottom10 - g.r11_30).mean() * 1e4))
                 for name, g in grad_df.groupby('arm')}

    summary = dict(
        meta=meta, fit_seconds=fit_seconds, total_seconds=time.perf_counter() - t0,
        params=dict(lastrow=31, path=int(model_path['beta'].shape[0] + 1)),
        train=dict(n_weeks=model_path['n_weeks'], n_samples=model_path['n_samples'],
                   lambda_=LAMBDA, target='weekly average rank of +-0.25 clipped returns'),
        books={k: dict(ann=v['net']['annualized_return'], sharpe=v['net']['sharpe'],
                       turnover=v['mean_turnover'], weeks=v['periods'])
               for k, v in metrics_all.items()},
        comparisons=comparisons, gradients=gradients,
        l0_best_epoch=best_l0)
    RC.write_json(OUT / 'ridge_summary.json', summary)
    for name, week in books.items():
        week.to_csv(OUT / f'weekly_{name}.csv', index=False)
    print(json.dumps({k: v for k, v in summary.items() if k in
                      ('books', 'comparisons', 'gradients', 'params')}, indent=1, default=str)[:2600],
          flush=True)
    RC.log_trial('r1111_s32_ridge', experiment_id='s32_linear_sequence', family='ridge',
                 arm='ridge_lastrow + ridge_path (deterministic)', control='fourlayer s42 [2,3,4] + L0',
                 change_only='scoring function only', seed='none (closed-form)',
                 epochs='n/a', window='val (dev=2020)', selection_rule='n/a',
                 cost_scenario='main', read_permission='dev + full val',
                 status='DONE', notes='recheck only if dev gate passes')


if __name__ == '__main__':
    main()
