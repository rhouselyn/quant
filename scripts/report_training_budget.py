"""Summarize best-single-epoch inner proxy results; never an outer estimate."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.long_only import long_only_backtest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for name in args.runs:
        run = args.batch / 'runs' / name
        cfg = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
        meta = json.loads((run / 'metrics.json').read_text())
        if meta['status'] != 'validation_complete':
            raise ValueError(f'incomplete run: {name}')
        pred = pd.read_parquet(run / 'validation_predictions.parquet')
        if pd.to_datetime(pred.date).max() >= pd.Timestamp('2020-01-01'):
            raise ValueError('outer dates in validation')
        curve, metrics = long_only_backtest(pred, cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
        assert np.isclose(metrics['net']['sharpe'], meta['selection_value'], atol=1e-7)
        rows.append(dict(run=name, epochs=cfg['epochs'], best_epoch=meta['best_epoch'],
                         weeks=metrics['periods'], annualized=metrics['net']['annualized_return'],
                         total_return=metrics['net']['total_return'], sharpe=metrics['net']['sharpe'],
                         max_drawdown=metrics['net']['max_drawdown'],
                         missing_held_returns=metrics['missing_held_returns']))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
