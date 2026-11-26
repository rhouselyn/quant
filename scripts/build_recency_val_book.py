"""Build the validation-window fused book for the recency 5-seed runs.

The recency runs' test section is only the final 8 weeks (kept populated for
the engine); the window the user cares about -- 2023-11 to the cache end minus
those 8 weeks -- lives in each run's val_scores.parquet.  This script:

  1. reads each seed's ens3 epoch window from its outputs/<run>_ens3/metrics.json,
  2. per seed: z-scores the selected epochs' validation scores per (epoch,
     date) and averages -> seed validation book,
  3. cross-seed: z-scores each seed's book per date and averages -> the fused
     validation book (same two-layer rule as merge_seed_runs.py),
  4. runs the long-only backtest on the fused book and prints a comparison
     against the canonical reference book restricted to the same dates.

Usage:  python scripts/build_recency_val_book.py <merge_name> <run1> <run2> ...
Writes: outputs/<merge_name>_val/  (predictions, long_only_curve, metrics)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from quant_mvp.long_only import long_only_backtest  # noqa: E402
from run_monopen_baseline import load_curve, summarise, tstat  # noqa: E402

REF_RUN = 'merge_monopen_attnenc_d128h4_3seed'


def seed_val_book(run: str) -> pd.DataFrame:
    run_dir = ROOT / 'outputs' / run
    ens = json.loads((ROOT / 'outputs' / f'{run}_ens3' / 'metrics.json')
                     .read_text(encoding='utf-8'))
    epochs = ens['ensemble']['window']
    val = pd.read_parquet(run_dir / 'val_scores.parquet')
    val = val[val.epoch.isin(epochs)].copy()
    val['score'] = val.groupby(['epoch', 'date']).score.transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    book = val.groupby(['date', 'symbol'], as_index=False).score.mean()
    print(f'{run}: epochs {epochs}, val book {book.date.min()}..{book.date.max()}',
          flush=True)
    return book


def main() -> None:
    merge_name, runs = sys.argv[1], sys.argv[2:]
    cfg = yaml.safe_load((ROOT / 'outputs' / runs[0] / 'config.yaml')
                         .read_text(encoding='utf-8'))

    seed_books = []
    for run in runs:
        b = seed_val_book(run)
        seed_books.append(b)

    # cross-seed z fusion
    frames = []
    for b in seed_books:
        b = b.copy()
        b['score'] = b.groupby('date').score.transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
        frames.append(b[['date', 'symbol', 'score']])
    merged = frames[0].rename(columns={'score': 'z0'})
    for i, f in enumerate(frames[1:], start=1):
        merged = merged.merge(f.rename(columns={'score': f'z{i}'}),
                              on=['date', 'symbol'], how='inner')
    zs = [c for c in merged.columns if c.startswith('z')]
    merged['score'] = merged[zs].mean(axis=1)

    # attach realized returns from the first seed's val book
    key = seed_books[0][['date', 'symbol']].drop_duplicates()
    val0 = pd.read_parquet(ROOT / 'outputs' / runs[0] / 'val_scores.parquet')
    rets = val0[val0.epoch == ens_window(runs[0])][['date', 'symbol', 'realized_return']]
    merged = merged.merge(rets.drop_duplicates(['date', 'symbol']),
                          on=['date', 'symbol'], how='left')
    merged = merged.sort_values(['date', 'symbol']).reset_index(drop=True)

    out = ROOT / 'outputs' / f'{merge_name}_val'
    out.mkdir(exist_ok=True)
    merged[['date', 'symbol', 'score', 'realized_return']].to_parquet(
        out / 'predictions.parquet', index=False)
    curve, long = long_only_backtest(merged, cfg['long_top_n'],
                                     cfg['transaction_cost_bps'], 52)
    curve.to_csv(out / 'long_only_curve.csv', index=False)
    ic = merged.groupby('date').apply(
        lambda g: g.score.corr(g.realized_return, method='spearman'))
    metrics = dict(rank_ic_mean=float(ic.mean()), long_only=long,
                   status='complete',
                   val_window=[str(merged.date.min()), str(merged.date.max())],
                   cross_seed=dict(parents=runs, rule='val-window two-layer z fusion'))
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, default=str),
                                      encoding='utf-8')
    print(f'wrote {out}  RankIC={ic.mean():.4f}  '
          f'net_ann={long["net"]["annualized_return"]:.4f}  '
          f'sharpe={long["net"]["sharpe"]:.3f}', flush=True)

    # paired comparison vs canonical reference on common dates
    ref_curve = load_curve(REF_RUN).set_index('date')
    cv = curve.copy()
    cv['date'] = pd.to_datetime(cv['date'])
    cv = cv.set_index('date')
    cv['excess'] = cv.long_net_return - cv.benchmark_net_return
    m = cv.join(ref_curve, rsuffix='_ref', how='inner')
    d = (m.excess - m.excess_ref).to_numpy()
    print(f'\nvs canonical reference on {len(d)} common weeks: '
          f'{d.mean()*1e4:+.1f} bps/week, paired t={tstat(d):+.2f}, '
          f'win {np.mean(d > 0):.0%}', flush=True)


def ens_window(run: str) -> int:
    ens = json.loads((ROOT / 'outputs' / f'{run}_ens3' / 'metrics.json')
                     .read_text(encoding='utf-8'))
    return ens['ensemble']['window'][0]


if __name__ == '__main__':
    main()
