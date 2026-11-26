"""Long hold-buffer sweep: target_n=20, exit circle = universe Top-K.

Zero training.  Runs the official hold_target_backtest on the validation
3-seed ensemble (select K here) and the test 3-seed book (read once), for
K in {20(rebalance-equivalent ref),30,50,70,100,150,200,300}.  Reports
ann/Sharpe/MDD/turnover plus each K combined 50/50 with the executable
skip-fill short (K=30) since that is the deployment stack.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from quant_mvp.long_only import (hold_target_backtest,  # noqa: E402
                                 long_only_backtest, performance, prepare_groups)
from skipfill_short import load_predictions_with_liquidity, skipfill_short_curve  # noqa: E402

KS = [20, 30, 50, 70, 100, 150, 200, 300]


def tstat(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def sweep(run, execution):
    pred = pd.read_parquet(ROOT / 'outputs' / run / 'predictions.parquet')
    groups = prepare_groups(pred)
    rows = []
    for K in KS:
        if K == 20:
            curve, met = long_only_backtest(pred, 20, 10.0, 52, execution=execution)
            kind = 'weekly rebalance (ref)'
        else:
            curve, met = hold_target_backtest(pred, 20, K, 10.0, groups=groups)
            kind = f'hold Top-{K}'
        curve = curve.set_index('date')
        p = met['net']
        rows.append(dict(K=K, kind=kind,
                         ann=round(p['annualized_return'], 4),
                         sharpe=round(p['sharpe'], 3),
                         mdd=round(p['max_drawdown'], 4),
                         to=round(float(curve.long_turnover.mean()), 3),
                         exc_bps=round(float(met['excess_mean'] * 1e4), 1),
                         weeks=met['periods'],
                         curve_long=curve.long_net_return))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val-run', default='abl2000_base_3seed_val')
    ap.add_argument('--test-run', default='merge_abl2000_base_3seed')
    args = ap.parse_args()
    out = {}
    for tag, run in [('val', args.val_run), ('test', args.test_run)]:
        cfg_p = ROOT / 'outputs' / run / 'config.yaml'
        execution = (yaml.safe_load(cfg_p.read_text(encoding='utf-8')).get('execution')
                     if cfg_p.exists() else None)
        m = load_predictions_with_liquidity(run)
        short_r, _ = skipfill_short_curve(m, hold_k=30)
        rows = sweep(run, execution)
        for r in rows:
            cl = pd.Series(r.pop('curve_long'))
            cl.index = pd.to_datetime(cl.index)
            cl = pd.to_numeric(cl, errors='coerce')
            j = pd.concat([cl.rename('L'), short_r.rename('S')], axis=1).dropna()
            pc = performance((j.L + j.S) / 2)
            r['combo_sharpe'] = round(pc['sharpe'], 3)
            r['combo_ann'] = round(pc['annualized_return'], 4)
            r['combo_mdd'] = round(pc['max_drawdown'], 4)
        tbl = pd.DataFrame(rows)
        print(f'\n=== {tag}: {run} ===')
        print(tbl[['K', 'kind', 'ann', 'sharpe', 'mdd', 'to', 'exc_bps',
                   'combo_sharpe', 'combo_ann', 'combo_mdd']].to_string(index=False))
        out[tag] = [{k: v for k, v in r.items()} for r in rows]
    (ROOT / 'outputs/long_buffer_sweep.json').write_text(json.dumps(out, indent=1),
                                                         encoding='utf-8')
    print('\nwrote outputs/long_buffer_sweep.json')


if __name__ == '__main__':
    main()
