"""Compare the historical directional experiment with the frozen baseline proxy."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from skipfill_short import load_predictions_with_liquidity, skipfill_short_curve
from r1111_common import perf_summary, newey_west_t

long = pd.read_csv(ROOT / 'outputs/baseline_v2_research/long_only_curve_trim2.csv', parse_dates=['date'])
pred = load_predictions_with_liquidity('merge_abl2000_base_3seed')
_, short = skipfill_short_curve(pred, hold_k=30)
short = short.reset_index()
short['date'] = pd.to_datetime(short['date'])
print('short columns', short.columns.tolist())
short_col = 'net_return' if 'net_return' in short else 'short_net_return'
base = long[['date', 'long_net_return']].merge(short[['date', short_col]], on='date')
base['baseline'] = (base.long_net_return + base[short_col] - .08 / 52) / 2
new = pd.read_csv(ROOT / 'outputs/directional_2018/weekly.csv', parse_dates=['date'])
aligned = new.pivot(index='date', columns='arm', values='net').reset_index().merge(base, on='date')
aligned.to_csv(ROOT / 'outputs/directional_2018/baseline_comparison.csv', index=False)
for name in ('baseline', 'global', 'fixed60', 'attention'):
    x = aligned[name]
    delta = x - aligned.baseline
    print(name, perf_summary(x), 'delta_bps', float(delta.mean()*1e4), 't', newey_west_t(delta))
