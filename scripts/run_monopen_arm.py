"""Generic single-arm runner for monopen-derived experiments.

Mirrors scripts/run_monopen_baseline.py (train 8ep -> ens3 best+/-1 -> report)
but takes the config path and run name explicitly, so a derived arm needs only
a config that changes one thing relative to the canonical baseline.

Usage:
  python scripts/run_monopen_arm.py --config configs/...yaml --run <name> [--seed 43]
                                      [--skip-train] [--no-browser] [--dry-run]
"""
import argparse
import json
import subprocess
import sys
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from run_monopen_baseline import (REFERENCE, REFERENCE_RUN, ensure_dashboard,
                                  load_curve, summarise, tstat)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--ens-rule', default='window', choices=['window', 'window3'],
                    help="epoch-window rule for the ens3 book; window3 = E1 guard "
                         "(best epoch 1 -> [1,2,3]), matching live_score.epoch_window")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    cfg['seed'] = args.seed
    suffix = '' if args.seed == 42 else f'_s{args.seed}'
    run = f'{args.run}{suffix}'
    out = ROOT / 'outputs' / run
    ens_run = f'{run}_ens3'
    ens_out = ROOT / 'outputs' / ens_run

    plan = [f'train  : {run} (seed {args.seed}, {cfg["epochs"]} epochs, '
            f'd_model={cfg.get("d_model")}, encoder={cfg.get("temporal_encoder", "mamba2")})',
            f'ens3   : {ens_run} (best +/-1 by val long_net_sharpe)',
            'report : test summary vs frozen reference + paired weekly check',
            f'web    : http://127.0.0.1:8501/?experiment={ens_run}']
    print('\n'.join('  ' + p for p in plan))
    if args.dry_run:
        return

    if not args.skip_train:
        from quant_mvp.hierarchy_engine import train
        done = out / 'metrics.json'
        if done.exists() and json.loads(done.read_text(encoding='utf-8')).get('status') == 'complete':
            print(f'training already complete: {out}')
        else:
            print('training ...')
            result = train(cfg, out)
            print(json.dumps({k: result.get(k) for k in
                              ['status', 'best_epoch', 'selection_value']}))
    else:
        assert (out / 'epoch_scores.parquet').exists(), \
            f'{out} has no epoch_scores (train first, or drop --skip-train)'

    if (ens_out / 'metrics.json').exists():
        print(f'ens3 already complete: {ens_out}')
    else:
        if ens_out.exists():
            import shutil
            shutil.rmtree(ens_out)
        r = subprocess.run([sys.executable, 'scripts/ensemble_best_window.py',
                            run, '--rule', args.ens_rule], cwd=ROOT)
        assert r.returncode == 0 and (ens_out / 'metrics.json').exists(), 'ens3 build failed'

    new, c_new = summarise(ens_run)
    print('\n=== test window (Monday-open, Top-20 EW, 10bps) ===')
    tbl = pd.DataFrame([dict(arm=ens_run, **new),
                        dict(arm='reference 2026-10-24', **REFERENCE)])
    print(tbl.to_string(index=False))

    c_ref = load_curve(REFERENCE_RUN)
    common = c_new.date.isin(c_ref.date)
    d = (c_new.loc[common, 'excess'].to_numpy() -
         c_ref.loc[c_ref.date.isin(c_new.date), 'excess'].to_numpy())
    print(f'\npaired check vs reference ledger: {d.mean() * 1e4:+.1f} bps/week, '
          f'paired t={tstat(d):+.2f}, win {np.mean(d > 0):.0%} over {len(d)} weeks')

    if ensure_dashboard():
        print(f'\ndashboard: http://127.0.0.1:8501/?experiment={ens_run}')
        if not args.no_browser:
            webbrowser.open(f'http://127.0.0.1:8501/?experiment={ens_run}')


if __name__ == '__main__':
    main()
