"""Import your broker's per-security 保证金比例 table so sizing uses real ratios.

akshare only carries 平安证券's table and only for SZSE (scripts/
fetch_margin_ratios.py).  Every broker publishes its own ratios within the
exchange floors (融资 >= 80%, 融券 >= 100%) and they vary by SECURITY, not just
by broker — so the honest input is your broker's own list.

Export the broker's 标的证券/保证金比例 page to CSV or XLSX and run:

    python scripts/import_broker_ratios.py --path ~/Downloads/margin.csv

Writes data/margin_ratio/broker.csv, which takes precedence over the akshare
proxy in quant_mvp/sizing.py.  Column names are auto-detected (证券代码/代码/
code; 融券保证金比例/融券比例/融券; optional 融资比例).  Values may be 1.5,
150, or "150%" — normalised to 1.5.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/margin_ratio/broker.csv'

CODE_COLS = ['证券代码', '股票代码', '标的证券代码', '代码', 'code', 'symbol']
SHORT_COLS = ['融券保证金比例', '融券比例', '融券保证金', '融券', 'short_ratio',
              '保证金比例']
FIN_COLS = ['融资保证金比例', '融资比例', '融资', 'fin_ratio']


def norm_code(v) -> str | None:
    s = str(v).strip().upper()
    s = re.sub(r'\.(SZ|SS|SH|BJ|XSHG|XSHE)$', '', s)
    digits = re.sub(r'\D', '', s)
    return digits.zfill(6) if len(digits) == 6 else None


def norm_ratio(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip().replace('%', '').replace('倍', '')
    try:
        x = float(s)
    except ValueError:
        return None
    if x > 5:          # 150 -> 1.5, 100 -> 1.0
        x /= 100.0
    if x <= 0 or x > 3:
        return None
    return round(x, 2)


def detect(cols, cands):
    for c in cands:
        for col in cols:
            if str(col).strip() == c:
                return col
    for c in cands:
        for col in cols:
            if c in str(col):
                return col
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--path', required=True, help='券商导出的 CSV/XLSX')
    ap.add_argument('--short-col', default=None, help='手动指定融券比例列名')
    ap.add_argument('--code-col', default=None, help='手动指定代码列名')
    a = ap.parse_args()

    p = Path(a.path).expanduser()
    if not p.exists():
        raise SystemExit(f'file not found: {p}')
    df = pd.read_csv(p) if p.suffix.lower() in ('.csv', '.txt') else pd.read_excel(p)
    df.columns = [str(c).strip() for c in df.columns]
    code_col = a.code_col or detect(df.columns, CODE_COLS)
    short_col = a.short_col or detect(df.columns, SHORT_COLS)
    if not code_col or not short_col:
        raise SystemExit(f'找不到列：code={code_col} short={short_col}；'
                         f'现有列 {list(df.columns)}，用 --code-col/--short-col 指定')
    fin_col = detect(df.columns, FIN_COLS)

    out = pd.DataFrame({
        'code': [norm_code(v) for v in df[code_col]],
        'short_ratio': [norm_ratio(v) for v in df[short_col]],
        'fin_ratio': [norm_ratio(v) for v in df[fin_col]] if fin_col else None,
    })
    out = out.dropna(subset=['code', 'short_ratio']).drop_duplicates('code')
    if len(out) < 5:
        raise SystemExit(f'只解析出 {len(out)} 行，检查列名/格式')
    if len(out) < 50:
        print(f'注意: 只有 {len(out)} 行，正常券商表应有上千只；确认没漏行')

    out['name'] = df.loc[out.index].get('证券简称', df.loc[out.index].get('name', ''))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out[['code', 'name', 'short_ratio', 'fin_ratio'] if fin_col else
        ['code', 'name', 'short_ratio']].to_csv(OUT, index=False,
                                                encoding='utf-8-sig')
    tiers = out.short_ratio.value_counts().sort_index().to_dict()
    sh = sum(c.startswith('6') for c in out.code)
    print(f'导入 {len(out)} 只 -> {OUT}')
    print(f'  融券比例分档: {tiers}   (沪市 {sh} 只 / 深市 {len(out) - sh} 只)')
    if sh == 0:
        print('  注意: 没有沪市代码：你的券商表可能只覆盖深市，沪市仍按监管下限 100% 计。')
    print('  下一步：python scripts/set_sizing.py show  （会显示比例来源与重算后的手数）')


if __name__ == '__main__':
    main()
