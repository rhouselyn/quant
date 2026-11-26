"""Fetch per-stock margin ratios (保证金比例) from akshare and cache them.

Source: ak.stock_margin_ratio_pa — 平安证券标的名单及保证金比例 (a proxy:
every broker sets its own ratios within the exchange floor).  Coverage is SZSE
only; SH names are not in the table and fall back to FLOOR_SHORT.

Current floors (沪深交易所): 融资保证金比例 >= 80% (2023-08 下调), 融券保证金
比例 >= 100% (2024-07 上调); 券商对风险个股上浮 (平安表实测 1.0/1.5/1.8).
"""
import argparse
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/margin_ratio'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--asof', default=None, help='snapshot date label YYYY-MM-DD')
    a = ap.parse_args()
    df = ak.stock_margin_ratio_pa()
    df = df.rename(columns={'证券代码': 'code', '证券简称': 'name',
                            '融资比例': 'fin_ratio', '融券比例': 'short_ratio'})
    df['code'] = df['code'].astype(str).str.zfill(6)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = a.asof or pd.Timestamp.today().normalize().strftime('%Y-%m-%d')
    f = OUT / f'ratio_{tag}.csv'
    df[['code', 'name', 'fin_ratio', 'short_ratio']].to_csv(
        f, index=False, encoding='utf-8-sig')
    ratios = df['short_ratio']
    print(f'{f.name}: {len(df)} rows | 融券比例 {ratios.value_counts().to_dict()} '
          f'| 融资比例 {df["fin_ratio"].value_counts().to_dict()} '
          f'| SH coverage 0 (SZSE only)')


if __name__ == '__main__':
    main()
