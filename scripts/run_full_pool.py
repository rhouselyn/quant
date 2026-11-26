"""Train the full-pool arm (unequal industry groups, custom split) and build ens3.

Different universe, different calendar split and different industry composition
from the canonical monopen baseline, so this runner reports the arm on its own
terms instead of printing a paired check against the 580 ledger (which would
not be a like-for-like comparison).

Usage: python scripts/run_full_pool.py [--config ...] [--run ...] [--skip-train]
                                       [--dry-run] [--no-browser]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def tstat(x):
    x = np.asarray(x, dtype='float64')
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', default='configs/hierarchical_1893_full_attn_2021split.yaml')
    ap.add_argument('--run', default='real_hierarchical_1893_full_attn')
    ap.add_argument('--seed', type=int, default=None,
                    help='override cfg seed; the run dir gets an _s<seed> suffix when != 42')
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    if args.seed is not None:
        cfg['seed'] = args.seed
    run_name = args.run if args.seed in (None, 42) else f'{args.run}_s{args.seed}'
    out = ROOT / 'outputs' / run_name
    ens_run = f'{run_name}_ens3'
    ens_out = ROOT / 'outputs' / ens_run
    print(f'  train : {run_name} (seed {cfg["seed"]}) | {cfg["n_stocks"]} stocks, '
          f'{cfg["n_features"]} features, train_end={cfg["train_end"]} '
          f'valid_end={cfg["valid_end"]} epochs={cfg["epochs"]} '
          f'batch={cfg["batch_size"]} encoder={cfg.get("temporal_encoder")}')
    print(f'  ens3  : {ens_run} (best +/-1 by val long_net_sharpe)')
    if args.dry_run:
        return

    if not args.skip_train:
        from quant_mvp.hierarchy_engine import train
        done = out / 'metrics.json'
        if done.exists() and json.loads(done.read_text(encoding='utf-8')).get('status') == 'complete':
            print('training already complete')
        else:
            result = train(cfg, out)
            print(json.dumps({k: result.get(k) for k in
                              ['status', 'best_epoch', 'selection_value', 'backend']}))

    if (ens_out / 'metrics.json').exists():
        print('ens3 already complete')
    else:
        if ens_out.exists():
            import shutil
            shutil.rmtree(ens_out)
        r = subprocess.run([sys.executable, 'scripts/ensemble_best_window.py',
                            run_name, '--rule', 'window'], cwd=ROOT)
        assert r.returncode == 0 and (ens_out / 'metrics.json').exists(), 'ens3 build failed'

    hist = pd.read_csv(out / 'training_metrics.csv')
    print('\n=== per-epoch validation ===')
    print(hist[['epoch', 'val_rank_ic', 'val_icir', 'val_long_net_sharpe',
                'val_long_turnover', 'seconds']].round(4).to_string(index=False))

    m = json.loads((ens_out / 'metrics.json').read_text(encoding='utf-8'))
    lo = m['long_only']['net']
    curve = pd.read_csv(ens_out / 'long_only_curve.csv', parse_dates=['date'])
    curve['excess'] = curve.long_net_return - curve.benchmark_net_return
    print(f'\n=== test window (Monday-open, Top-20 EW, 10bps) ===')
    print(f'  window {m.get("ensemble", {}).get("window")} | RankIC {m["rank_ic_mean"]:.4f} | '
          f'net ann {lo["annualized_return"]:.2%} | Sharpe {lo["sharpe"]:.3f} | '
          f'maxDD {lo["max_drawdown"]:.1%} | turnover {curve.long_turnover.mean():.3f} | '
          f'excess {curve.excess.mean()*1e4:+.1f} bps/wk (t={tstat(curve.excess):+.2f})')
    print(f'  {len(curve)} test weeks, {curve.date.min().date()} .. {curve.date.max().date()}')


if __name__ == '__main__':
    main()
