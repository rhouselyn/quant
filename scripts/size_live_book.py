"""Size the baseline stack live book into an executable order plan (lots + 融券).

Input: the live book written by scripts/live_pipeline.py
(outputs/live/live_book_<anchor>.json), or any live_book CSV.

Sizing and cash model live in quant_mvp/sizing.py (shared with the weekly
pipeline): dollar-neutral legs, per-stock 融券保证金比例, full-capital
placement with a 3% reserve, 100-share lots (200 for 688xxx).

融券注意（§21.8/§21.9 已知缺口）：
  * 交易所季度融券标的名单（data/margin_eligibility/<Q>.json）逐票核对，
    但"可融 != 券商当日有券"，实际券源只能问券商；
  * 融券保证金比例取 data/margin_ratio/（akshare 平安证券口径，仅深市），
    沪市回落监管下限 100%；你的券商可能要求 150%，用 --margin-rate 覆盖；
  * 借券费未计入回测（~8%/年），脚本按 --borrow-fee 报每周拖累；
  * 融券卖出申报 100 股整数倍（科创板 200 股）、价格不低于最新成交价。

Usage:
  python scripts/size_live_book.py                     # 最新书 + 账户参数
  python scripts/size_live_book.py --capital 300000
  python scripts/size_live_book.py --margin-rate 1.5   # 强制统一融券比例
  python scripts/size_live_book.py --live-prices       # akshare 实时价重算
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.sizing import apply_sizing, load_config  # noqa: E402

ELIG_DIR = ROOT / 'data/margin_eligibility'
BOOK_DIRS = [ROOT / 'outputs/live_base30', ROOT / 'outputs/live']


def latest_book():
    books = [p for d in BOOK_DIRS for p in d.glob('live_book_*.json')]
    if not books:
        raise SystemExit('no live_book_*.json under outputs/live_base30|live — '
                         'run scripts/live_pipeline.py first or pass --book')
    return max(books, key=lambda p: p.name)


def live_prices():
    import akshare as ak
    spot = ak.stock_zh_a_spot_em()
    return {str(c).zfill(6): v for c, v in
            zip(spot['代码'], spot['最新价'])}


def fresh_eligibility(anchor: pd.Timestamp) -> dict:
    """code -> source label from the latest exchange snapshot (SZSE underlying
    flags = authoritative; SSE credit-detail presence = proxy)."""
    import time
    import akshare as ak
    snap = {}
    for i in range(1, 8):
        ds = (anchor - pd.Timedelta(days=i)).strftime('%Y%m%d')
        try:
            df = ak.stock_margin_underlying_info_szse(date=ds)
            code = df['证券代码'].astype(str).str.zfill(6)
            ok = df['融券标的'].astype(str).str.upper().eq('Y') \
                if '融券标的' in df else pd.Series(True, index=df.index)
            rz = set(code[ok & code.str.startswith(('00', '30'))])
            if len(rz) > 100:
                snap.update({c: 'szse标的' for c in rz})
                print(f'[elig] szse {ds}: {len(rz)} stocks')
                break
        except Exception:
            time.sleep(1)
    for i in range(1, 8):
        ds = (anchor - pd.Timedelta(days=i)).strftime('%Y%m%d')
        try:
            df = ak.stock_margin_detail_sse(date=ds)
            code = df['标的证券代码'].astype(str).str.zfill(6)
            st = set(code[code.str.startswith(('6', '0', '3'))])
            if len(st) > 300:
                snap.update({c: 'sse明细代理' for c in st})
                print(f'[elig] sse {ds}: {len(st)} names (proxy)')
                break
        except Exception:
            time.sleep(1)
    return snap


def fmt_table(rows, cols):
    widths = {c: max(len(str(c)), *(len(str(r.get(c, ''))) for r in rows))
              for c in cols}
    line = '  '.join(str(c).ljust(widths[c]) for c in cols)
    body = ['  '.join(str(r.get(c, '')).ljust(widths[c]) for c in cols)
            for r in rows]
    return '\n'.join([line, '-' * len(line)] + body)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--book', default=None, help='live_book JSON (default: newest)')
    ap.add_argument('--capital', type=float, default=None, help='账户金额（元）')
    ap.add_argument('--margin-rate', type=float, default=None,
                    help='强制统一融券保证金比例（默认按个股表）')
    ap.add_argument('--reserve', type=float, default=None,
                    help='现金预留比例，默认 0.03')
    ap.add_argument('--borrow-fee', type=float, default=None, help='借券费率年化')
    ap.add_argument('--live-prices', action='store_true', help='akshare 实时价')
    a = ap.parse_args()

    # ad-hoc overrides go through the same config the pipeline reads
    cfg = load_config(ROOT)
    changes = {k: v for k, v in
               [('capital', a.capital), ('margin_rate', a.margin_rate),
                ('reserve', a.reserve), ('borrow_fee', a.borrow_fee)] if v is not None}
    if changes:
        cfg.update(changes)
        Path(ROOT / 'outputs/live_sizing.json').write_text(
            json.dumps(cfg, indent=2), encoding='utf-8')
        print(f'[config] overrides written: {changes}')

    path = Path(a.book) if a.book else latest_book()
    book = json.loads(path.read_text(encoding='utf-8'))
    override = live_prices() if a.live_prices else None
    s = apply_sizing(book, ROOT, prices_override=override)

    anchor = pd.Timestamp(book.get('anchor') or book.get('signal_date'))
    codes = {str(r['code']).zfill(6) for r in book['book'] if r['side'] == 'SHORT'}
    snap = fresh_eligibility(anchor)
    for r in book['book']:
        if r['side'] != 'SHORT':
            continue
        c = str(r['code']).zfill(6)
        r['borrowable'] = bool(snap.get(c)) if snap else None
        r['elig_src'] = snap.get(c, '非融券标的')
    bad = [r['code'] for r in book['book']
           if r['side'] == 'SHORT' and snap and not snap.get(str(r['code']).zfill(6))]
    if bad:
        print(f'[elig] 不可融券（下单前必须替换）: {bad}')
    print(f'[elig] 空头可融券 {len(codes) - len(bad)}/{len(codes)}')

    cols_l = ['code', 'name', 'price', 'lots', 'shares', 'notional',
              'dev_bps', 'price_date']
    cols_s = cols_l + ['margin_ratio', 'borrowable', 'elig_src']
    for side, cols in (('LONG (Top-20)', cols_l), ('SHORT (融券, Bottom-10)', cols_s)):
        rows = [{k: (round(v, 2) if k == 'price' and isinstance(v, float) else
                     (int(v) if k in ('notional', 'dev_bps') and v is not None else v))
                 for k, v in r.items() if k in cols}
                for r in book['book'] if r['side'] == side.split()[0]]
        print(f'\n=== {side} ===')
        print(fmt_table(sorted(rows, key=lambda r: r['code']), cols))

    mr = '按个股表' if s['margin_rate'] is None else f'{s["margin_rate"]:.0%}(强制)'
    print('\n=== 资金与融券 ===')
    print(f'账户            {s["capital"]:>12,.0f}  (预留 {s["reserve"]:.0%})')
    print(f'多头买入        {s["long_cost"]:>12,.0f}  (单腿名义≈{s["leg_notional"]:,.0f})')
    print(f'融券市值        {s["short_notional"]:>12,.0f}')
    print(f'融券保证金      {s["margin_req"]:>12,.0f}  (比例 {mr}，均值 '
          f'{s["mean_margin_ratio"]:.2f})')
    print(f'占用合计        {s["cash_used"]:>12,.0f}  (余现金 {s["leftover"]:,.0f})')
    print(f'维持担保比例    {(s["maint_ratio"] or 0):>12.1%}  (预警150%/平仓130%)')
    print(f'借券费估计      {s["borrow_fee_week"]:>12,.0f} /周 '
          f'({s["borrow_fee"]:.0%}/年, 回测未计)')
    if s['missing_prices']:
        print(f'缺价未算手数: {s["missing_prices"]}')

    out_dir = ROOT / 'outputs/live'
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f'{anchor.date()}_c{int(s["capital"])}'
    keep = ['side', 'symbol', 'code', 'name', 'price', 'lots', 'shares',
            'notional', 'dev_bps', 'price_date', 'margin_ratio', 'borrowable',
            'elig_src', 'score', 'rank', 'action']
    frame = pd.DataFrame([{k: r.get(k) for k in keep} for r in book['book']])
    csv = out_dir / f'sized_orders_{tag}.csv'
    frame.to_csv(csv, index=False, encoding='utf-8-sig')
    js = out_dir / f'sized_orders_{tag}.json'
    js.write_text(json.dumps({**s, 'anchor': str(anchor.date()),
                              'book': book['book']},
                             ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nwrote {csv}\nwrote {js}')


if __name__ == '__main__':
    main()
