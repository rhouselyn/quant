"""Format the weekly long/short book (with lot sizing) and send it via the
QQ bot (老仙女).  Usage:
    python3 scripts/qq_send_book.py <live_book.json> [--target qqbot:c2c:<openid>]
                                    [--dry]
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path


def lots_str(r: dict) -> str:
    if r.get('price') is None:
        return '手数待算(缺价)'
    if r.get('lots') is None:
        return '手数待算'
    return f"{r['lots']}手 ≈￥{r['notional']:,.0f}"


def _lots_map(book, side=None):
    """symbol -> lots, optionally restricted to one side (LONG/SHORT)."""
    rows = (book or {}).get('book', [])
    if side:
        rows = [r for r in rows if r['side'] == side]
    return {r['symbol']: (r.get('lots') or 0) for r in rows}


def _delta(cur, prev, had_prev_row):
    """(label) describing the change in lots versus last week."""
    if not had_prev_row:
        return f'(+{cur})' if cur else None
    d = cur - prev
    return f'({d:+d})'


def fmt(book: dict, prev: dict | None = None) -> str:
    """Long/short lists with per-name week-over-week lot changes + funding line."""
    anchor = str(book.get('anchor') or book.get('signal_date'))[:10]
    rows = book.get('book') or book.get('rows') or []
    out = [anchor]
    for side, tag, exit_tag in (('LONG', '多', '卖出'), ('SHORT', '空', '平空')):
        prev_lots = _lots_map(prev, side)          # same side only
        cur_syms = {r['symbol'] for r in rows if r['side'] == side}
        picks = [r for r in rows if r['side'] == side and (r.get('lots') or 0) > 0]
        zero = [r for r in rows if r['side'] == side and not (r.get('lots') or 0)]
        out += ['', f'{tag} {len(picks)}']
        for i, r in enumerate(picks, 1):
            cur = r.get('lots') or 0
            had = r['symbol'] in prev_lots
            d = _delta(cur, prev_lots.get(r['symbol'], 0), had)
            line = f"{i}. {r['name']} {r['code']} {cur}手"
            if d:
                line += f' {d}'
            out.append(line)
        if zero:
            out.append(f"（{len(zero)} 只资金不足未计入："
                       + '、'.join(r['name'] for r in zero) + '）')
        exits = [(s, n) for s, n in prev_lots.items() if s not in cur_syms and n]
        if exits:
            prev_rows = [r for r in (prev or {}).get('book', []) if r['side'] == side]
            names = {r['symbol']: r['name'] for r in prev_rows}
            codes = {r['symbol']: r['code'] for r in prev_rows}
            out += ['', f'{exit_tag} {len(exits)}']
            for s, n in exits:
                out.append(f"  {names.get(s, s)} {codes.get(s, '')} (-{n}手)")

    s = book.get('sizing') or {}
    if s.get('capital'):
        mr = ('按个股表均值%.2f' % s['mean_margin_ratio']
              if s.get('margin_rate') is None else f"{s['margin_rate']:.0%}")
        out += ['', f"账户￥{s['capital']:,.0f} · 多头￥{s['long_cost']:,.0f} · "
                    f"融券￥{s['short_notional']:,.0f} · 保证金({mr})￥{s['margin_req']:,.0f} · "
                    f"余现金￥{s['leftover']:,.0f} · 维持担保{(s['maint_ratio'] or 0):.0%}"]
    return chr(10).join(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('book', help='path to live_book_<anchor>.json')
    ap.add_argument('--target', default='qqbot:c2c:35C2C6F27D21E5DAD77BA679E9C2EA23')
    ap.add_argument('--dry', action='store_true', help='print only, do not send')
    ap.add_argument('--prev-book', default=None,
                    help='last week book json, used to show lot changes')
    a = ap.parse_args()
    prev = (json.load(open(a.prev_book, encoding='utf-8'))
            if a.prev_book and Path(a.prev_book).exists() else None)
    text = fmt(json.load(open(a.book, encoding='utf-8')), prev)
    if a.dry:
        print(text)
        raise SystemExit(0)
    # qqbot:c2c targets: the openclaw CLI cannot see plugin channels and dies
    # with "no configured channels detected" — qq_media documents the same and
    # qq_broadcast.send_one already routes around it.  2026-11-13 the weekly
    # book was generated on time but never reached QQ because this script still
    # called openclaw directly.  Official API first; openclaw (absolute path —
    # cron PATH misses /usr/local/bin) only as fallback.
    ok, err = False, ''
    try:
        from qq_media import send_text
        ok, err = send_text(a.target, text)
    except Exception as e:
        err = str(e)[:200]
    if not ok:
        oc = shutil.which('openclaw') or '/usr/local/bin/openclaw'
        r = subprocess.run([oc, 'message', 'send', '-t', a.target, '-m', text,
                            '--json'], capture_output=True, text=True, timeout=120)
        out = r.stdout.strip().splitlines()
        ok = any('"deliveryStatus": "sent"' in line for line in out)
        err = (r.stdout[-400:] + r.stderr[-200:]) if not ok else ''
    print(f'qq send {"OK" if ok else "FAILED"} -> {a.target} ({len(text)} chars)')
    if not ok:
        print(err)
    # Read-only subscribers get a book sized for THEIR OWN capital.  Inbound
    # /NNNNN commands are handled by the openclaw before_dispatch hook, never
    # by an agent; this side is broadcast-only.
    try:
        from qq_broadcast import load as load_subs, send_one
        from qq_subscriber_commands import capital_for, personalised_text
        for s in load_subs().get('read_only', []):
            t = s['target']
            cap = capital_for(t.upper())
            if cap:
                msg = personalised_text(t.upper(), cap, Path(a.book))
            else:
                msg = (text + '\n（你还没设置金额，以上按公共账户换算；'
                       '直接发 /500000 即设为五十万并收到自己的手数方案）')
            ok2, err = send_one(t, msg, account=s.get('account') or 'primary')
            print(('sub OK  ' if ok2 else 'sub FAIL'), t, err)
    except Exception as e:
        print('sub broadcast skipped:', e)
    if not ok:
        raise SystemExit(1)
