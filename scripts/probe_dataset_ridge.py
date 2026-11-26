"""CPU ranking diagnostics on the frozen 580-share bridge."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from r1111_ridge import LAMBDA, fit_ridge, make_target, score
from run_weekly_architecture import arrays, verified_snapshot
from r1111_common import sha256


def rank_diagnostic(predictions, target, dates):
    rows = []
    for day, p, y in zip(dates, predictions, target):
        keep = np.isfinite(y) & np.isfinite(p)
        if keep.sum() < 10:
            continue
        p, y = pd.Series(p[keep]), pd.Series(y[keep])
        if p.nunique() > 1 and y.nunique() > 1:
            rows.append({'date': day, 'rank_ic': p.corr(y, method='spearman'),
                         'rank_mse': float(((p.rank(pct=True) - y.rank(pct=True))**2).mean()),
                         'labels': len(y)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', required=True, type=Path)
    parser.add_argument('--outer', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base = yaml.safe_load(args.cfg.read_text(encoding='utf-8'))
    verified_snapshot(base['snapshot_manifest'])
    verified_snapshot(args.outer/'manifest.json')
    arms = {'legacy_z': 'legacy_z', 'robust_mad': 'robust_mad'}
    parameters, predictions = {}, {}
    for name, normalization in arms.items():
        cfg = dict(base, normalization=normalization)
        X, y, valid, _, available, _, dates, symbols, _, frozen, *_ = arrays(cfg)
        target, counts = make_target(y, valid, available)
        train = np.flatnonzero((counts >= 10) & (np.arange(len(dates)) < cfg['train_end']))
        model = fit_ridge(X, target, counts, train, lam=LAMBDA)
        parameters[name] = {k: v.tolist() if isinstance(v, np.ndarray) else v
                            for k, v in model.items()}
        outer_cfg = dict(cfg, scores_only=True, frozen_preprocessing=frozen,
                         cache_path=str(args.outer/'weekly.parquet'),
                         market_path=str(args.outer/'market_features.csv'),
                         universe_path=str(args.outer/'universe.csv'))
        data = arrays(outer_cfg)
        outer_dates = pd.DatetimeIndex(data[6])
        start = outer_dates.searchsorted(pd.Timestamp(cfg['outer_start']).tz_localize(None))
        if not np.array_equal(X, data[0][:len(dates)]) or symbols != data[7]:
            raise AssertionError('outer scoring changed the frozen feature prefix')
        pred = score(data[0][start:], model)
        predictions[name] = np.where(data[4][start:], pred, np.nan)
        if name == 'legacy_z':
            for feature, direction in [('ret20', 1), ('ret1', -1)]:
                predictions[feature] = np.where(
                    data[4][start:], direction * data[0][start:, :, cfg['feature_names'].index(feature)], np.nan)
    stage = args.out.with_name(args.out.name+'.partial')
    stage.mkdir(parents=True)
    # Lock predictions and weights before opening the outer outcomes.
    index = pd.MultiIndex.from_product([outer_dates[start:], symbols], names=['date','symbol'])
    frame = pd.DataFrame({k: v.ravel() for k, v in predictions.items()}, index=index)
    frame.reset_index().to_parquet(stage/'scores.parquet', index=False)
    lock = dict(models=parameters, config_sha256=sha256(args.cfg),
                outer_manifest_sha256=sha256(args.outer/'manifest.json'),
                scores_sha256=sha256(stage/'scores.parquet'),
                fit_cutoff=base['fit_cutoff'], penalty=LAMBDA)
    (stage/'lock.json').write_text(json.dumps(lock, indent=2), encoding='utf-8')
    labels = pd.read_parquet(args.outer/'labels.parquet').set_index(['date','symbol']).reindex(index)
    truth = labels.ret.where(labels.valid.fillna(False)).to_numpy().reshape(-1, len(symbols))
    common = np.isfinite(truth)
    for pred in predictions.values():
        common &= np.isfinite(pred)
    ranked, _ = make_target(np.nan_to_num(truth), common, common)
    rows = pd.concat([rank_diagnostic(v, ranked, outer_dates[start:]).assign(arm=k)
                      for k, v in predictions.items()], ignore_index=True)
    rows.to_csv(stage/'weekly_ranking.csv', index=False)
    summary = rows.groupby('arm').agg(weeks=('date','size'), mean_rank_ic=('rank_ic','mean'),
                                      mean_rank_mse=('rank_mse','mean'))
    summary.to_csv(stage/'summary.csv')
    (stage/'manifest.json').write_text(json.dumps({
        'scope': 'exposed_2020_price_ranking_diagnostic', 'quality': 'Q1',
        'limitations': ['fixed survivor pool', 'vendor-adjusted target', 'no executable P&L'],
        'lock_sha256': sha256(stage/'lock.json'),
    }, indent=2), encoding='utf-8')
    stage.rename(args.out)
    print(summary.to_string(), flush=True)


if __name__ == '__main__':
    main()
