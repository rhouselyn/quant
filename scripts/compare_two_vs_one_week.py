"""Compare hold∩top150(t+1) vs hold∩top150(t)∩top150(t+1) under the same timing,
and test whether two-period agreement really predicts persistence.

Run: python scripts/compare_two_vs_one_week.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_mvp.long_only import performance
from two_week_rule_quickcheck import simulate, summarize

RUN = Path('outputs/real_hierarchical_580_path30_2004_train0418_val1821_ens3')
CACHE = Path('data/sw_580_observed_features_2004_fri_path30/weekly.parquet')
W = 150

pred = pd.read_parquet(RUN / 'predictions.parquet')
s = pred.pivot(index='date', columns='symbol', values='score').sort_index()
s = s.reindex(sorted(s.columns), axis=1)
r1 = pred.pivot(index='date', columns='symbol', values='realized_return').reindex(
    index=s.index, columns=s.columns)

one = simulate(s, s, r1, width=W, offset=1, use_week2=False)
two = simulate(s.shift(1), s, r1, width=W, offset=1, use_week2=True)

rows = [summarize(one, f'hold∩top{W}(t+1)  [1-week]'),
        summarize(two, f'hold∩top{W}(t)∩top{W}(t+1)  [2-week]')]
df = pd.DataFrame(rows)
print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

m = one.merge(two, on='date', suffixes=('_1w', '_2w'))
diff = m.long_net_return_2w - m.long_net_return_1w
t_stat = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
print(f'\n周净收益差 (2w - 1w): mean={diff.mean():.4%}  std={diff.std():.4%}  '
      f't={t_stat:.2f}  n={len(diff)}  win={(diff > 0).mean():.1%}')
print(f'年化差 (几何): {((1 + m.long_net_return_2w).prod() ** (52 / len(m)) - 1) - ((1 + m.long_net_return_1w).prod() ** (52 / len(m)) - 1):.4f}')

# How much do the two top150 sets overlap, and how often does the extra filter eject a holding?
in_top = s.rank(axis=1, ascending=False, method='first') <= W
overlap = [(in_top.loc[d] & in_top.shift(-1).loc[d]).sum() / W for d in s.index[:-1]]
print(f'\ntop150(t) 与 top150(t+1) 平均重叠: {np.mean(overlap):.2%}  (min {np.min(overlap):.1%})')

# persistence: do names in both top150(t) and top150(t+1) stay in top150(t+2) more often?
dates = list(s.index)
p_both, p_new, ret_both, ret_new = [], [], [], []
simple = np.expm1(r1)
for i in range(len(dates) - 2):
    d0, d1, d2 = dates[i], dates[i + 1], dates[i + 2]
    a, b, c = in_top.loc[d0], in_top.loc[d1], in_top.loc[d2]
    both, new = a & b, (~a) & b
    p_both.append((both & c).sum() / max(both.sum(), 1))
    p_new.append((new & c).sum() / max(new.sum(), 1))
    ret_both.append(simple.loc[d2][both].mean())
    ret_new.append(simple.loc[d2][new].mean())
print(f'\n两期都在 top150 的股票，下一期仍在 top150 的比例: {np.mean(p_both):.2%}  (n≈{np.mean([ (in_top.loc[d] & in_top.shift(-1).loc[d]).sum() for d in dates[:-2]]):.0f} 只/期)')
print(f'仅新进 top150 的股票，下一期仍在 top150 的比例:   {np.mean(p_new):.2%}')
print(f'两组在 t+3 周的平均收益 (both): {np.nanmean(ret_both):.4%}  (new): {np.nanmean(ret_new):.4%}')
