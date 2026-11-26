"""Show / update the live sizing state (账户金额, 融券保证金比例 ...) used by
the weekly pipeline's lot sizing, and preview or resend the re-sized book.

The chat-facing entry point for 老仙女 (openclaw): the skill quant-book calls
this script with shell commands, e.g.
  python3 scripts/set_sizing.py set --capital 600000          # 金额改成60万
  python3 scripts/set_sizing.py set --capital 600000 --send   # 改完重发QQ
  python3 scripts/set_sizing.py show

Usage:
  set --capital F [--margin-rate F] [--long-frac F] [--borrow-fee F] [--send]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.sizing import DEFAULTS, apply_sizing, load_config  # noqa: E402

BOOK_DIRS = ['outputs/live_base30', 'outputs/live']


def latest_book() -> Path:
    books = [p for d in BOOK_DIRS for p in (ROOT / d).glob('live_book_*.json')]
    if not books:
        raise SystemExit('no live_book_*.json under outputs/live_base30|live — '
                         'run the weekly pipeline first')
    return max(books, key=lambda p: p.name)


def resize_and_print() -> dict:
    path = latest_book()
    book = json.loads(path.read_text(encoding='utf-8'))
    s = apply_sizing(book, ROOT)
    path.write_text(json.dumps(book, ensure_ascii=False, indent=2),
                    encoding='utf-8')
    cfg = load_config(ROOT)
    mr = ('按个股表(均值%.2f)' % s['mean_margin_ratio']
          if cfg.get('margin_rate') is None else f'{cfg["margin_rate"]:.0%}(强制)')
    lf = ('自动=1/(1+融券比例)' if cfg.get('long_frac') is None
          else f'腿预算 {cfg["long_frac"]:.0%}')
    src = s.get('ratio_sources') or {}
    src_txt = ' / '.join(f'{k}×{v}' for k, v in src.items())
    print(f'配置: 账户 ￥{cfg["capital"]:,.0f} | 融券保证金 {mr} | 腿预算 {lf} '
          f'| 现金预留 {cfg["reserve"]:.0%} | 借券费 {cfg["borrow_fee"]:.0%}/年')
    if src_txt:
        print(f'比例来源: {src_txt}')
    print(f'最新书 {book["anchor"]}: 多头 ￥{s["long_cost"]:,.0f} | 融券市值 '
          f'￥{s["short_notional"]:,.0f} | 保证金 ￥{s["margin_req"]:,.0f} | '
          f'占用 ￥{s["cash_used"]:,.0f} | 余现金 ￥{s["leftover"]:,.0f} | '
          f'维持担保 {(s["maint_ratio"] or 0):.0%}')
    if s['missing_prices']:
        print(f'缺价未算手数: {s["missing_prices"]}')
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('cmd', choices=['show', 'set'])
    ap.add_argument('--capital', type=float, default=None)
    ap.add_argument('--margin-rate', type=float, default=None,
                    help='强制统一融券保证金比例；不传=按个股表')
    ap.add_argument('--long-frac', type=float, default=None,
                    help='腿名义/账户；不传=自动 1/(1+融券比例)')
    ap.add_argument('--reserve', type=float, default=None, help='现金预留比例')
    ap.add_argument('--borrow-fee', type=float, default=None)
    ap.add_argument('--send', action='store_true',
                    help='after set, resend the re-sized book via QQ')
    a = ap.parse_args()
    if a.cmd == 'show':
        resize_and_print()
        return
    cfg = dict(DEFAULTS)
    cfg.update(load_config(ROOT))
    for k in ('capital', 'margin_rate', 'long_frac', 'reserve', 'borrow_fee'):
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    if cfg['capital'] < 10_000:
        raise SystemExit('金额太小（<1 万），检查单位（脚本按元）')
    if cfg.get('margin_rate') is not None and not 0 < cfg['margin_rate'] <= 2:
        raise SystemExit('margin_rate 应在 (0, 2]，或省略表示按个股表')
    if not 0 <= cfg['borrow_fee'] <= 0.5:
        raise SystemExit('borrow_fee 应在 [0, 0.5]')
    if not 0 <= cfg['reserve'] < 0.5:
        raise SystemExit('reserve 应在 [0, 0.5)')
    clamped = ''
    lf = cfg.get('long_frac')
    if lf is not None:
        mr = float(cfg['margin_rate'] or 1.0)
        cap = 1.0 / (1.0 + mr) * (1.0 - cfg['reserve'])
        if lf > cap:
            cfg['long_frac'] = round(cap, 4)
            clamped = (f'（腿预算已夹到 {cfg["long_frac"]:.1%}：'
                       f'占款 ≤ 账户×(1-预留)）')
    f = ROOT / 'outputs/live_sizing.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    print(f'已更新 {f}: ' + clamped)
    resize_and_print()
    if a.send:
        r = subprocess.run([sys.executable, str(ROOT / 'scripts/qq_send_book.py'),
                            str(latest_book())], capture_output=True, text=True)
        print(r.stdout.strip()[-500:] or r.stderr.strip()[-500:])


if __name__ == '__main__':
    main()
