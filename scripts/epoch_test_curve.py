"""Per-epoch TEST-window performance curve from epoch_scores.parquet.

The validation-Sharpe model selection can pick an early under-trained epoch
(the 2020-21 bull-window failure mode), while later epochs may carry more
signal.  This script scores every dumped epoch on the test window so the
question "does the branch carry more information later" is answered without
retraining.

Usage:  python scripts/epoch_test_curve.py <run_name>
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.long_only import long_only_backtest  # noqa: E402


def main():
    run = sys.argv[1]
    scores = pd.read_parquet(Path('outputs') / run / 'epoch_scores.parquet')
    rows = []
    for ep, group in scores.groupby('epoch'):
        pred = group[['date', 'symbol', 'score', 'realized_return', 'rank_ic']]
        ic = group.drop_duplicates('date').rank_ic.mean()
        _, lo = long_only_backtest(pred, 20, 10, 52)
        rows.append(dict(ep=ep, test_ic=round(float(ic), 4),
                         net_ann=f"{lo['net']['annualized_return']:.1%}",
                         sharpe=round(lo['net']['sharpe'], 2),
                         maxdd=f"{lo['net']['max_drawdown']:.0%}",
                         turnover=round(lo['mean_turnover'], 2)))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
