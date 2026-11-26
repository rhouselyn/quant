"""Render the daily dashboard as an HTML page -> PNG (playwright/chromium).

Design target: a clean mobile-width card (760px, 2x DPI) that a phone shows
without horizontal scrolling:
  header   date + portfolio headline (day / week / inception)
  equity   weekly equity curve: strategy vs CSI1000 vs SSE, rebased at entry
  bars     per-stock day/week contribution, top half = longs, bottom = shorts
  cards    three index excesses (day / week / inception)

Usage:
  python3 scripts/render_dashboard.py --payload outputs/dashboard_payload.json \
      --out outputs/dashboard.png [--html outputs/dashboard.html]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CSS = """
*{margin:0;padding:0;box-sizing:border-box}
body{width:760px;background:#0e1116;font-family:'Noto Sans CJK SC','Microsoft YaHei',sans-serif;
     color:#e6edf3;padding:18px 16px 20px}
.hd{display:flex;justify-content:space-between;align-items:flex-end;margin-bottom:14px}
.hd .t{font-size:26px;font-weight:700;letter-spacing:.5px}
.hd .d{font-size:14px;color:#8b949e}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;margin-bottom:12px}
.kpi{background:#161b22;border:1px solid #21262d;border-radius:12px;padding:12px 14px}
.kpi .l{font-size:13px;color:#8b949e;margin-bottom:6px}
.kpi .v{font-size:27px;font-weight:700;line-height:1.1}
.kpi .c{font-size:13px;color:#8b949e;margin-top:4px}
.up{color:#3fb950}.dn{color:#f85149}.flat{color:#8b949e}
.panel{background:#161b22;border:1px solid #21262d;border-radius:14px;padding:12px 14px 8px;margin-bottom:11px}
.pt{font-size:15px;font-weight:600;margin-bottom:2px}
.ps{font-size:12px;color:#6e7681;margin-bottom:8px}
.idx{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;margin-bottom:12px}
.ix{background:#161b22;border:1px solid #21262d;border-radius:12px;padding:10px 12px}
.ix .n{font-size:13px;color:#c9d1d9;margin-bottom:6px}
.ix .r{display:flex;justify-content:space-between;font-size:13px;margin:2px 0;color:#8b949e}
.ix .r b{font-weight:600}
.leg{display:flex;gap:9px;margin-bottom:12px}
.chip{flex:1;background:#161b22;border:1px solid #21262d;border-radius:12px;padding:10px 12px;
      display:flex;justify-content:space-between;align-items:center;font-size:14px}
.chip .k{color:#8b949e;font-size:13px}
.ft{margin-top:6px;font-size:12px;color:#484f58;text-align:center;line-height:1.6}
"""


def pct(x, digits=2):
    if x is None:
        return '—'
    return f'{x * 100:+.{digits}f}%'


def cls(x):
    if x is None:
        return 'flat'
    return 'up' if x > 0 else ('dn' if x < 0 else 'flat')


def equity_svg(curve, width=720, height=260, pad=(14, 18, 26, 52), daily_from=None):
    """curve: {'dates':[...], 'series':{name:{values:[...], color:str}}}"""
    left, right, top, bottom = pad[3], pad[1], pad[0], pad[2]
    w, h = width - left - right, height - top - bottom
    series = curve['series']
    allv = [v for s in series.values() for v in s['values'] if v is not None]
    if not allv:
        return '<svg></svg>'
    lo, hi = min(allv), max(allv)
    span = max(hi - lo, 1e-6)
    lo -= span * 0.08
    hi += span * 0.08
    span = hi - lo
    n = max(len(curve['dates']), 2)
    xs = [left + w * i / (n - 1) for i in range(n)]

    def y(v):
        return top + h * (1 - (v - lo) / span)

    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}">']
    # grid + y labels on rounded steps
    import math
    raw = span / 6
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    t0 = math.floor(lo / step) * step
    ticks = []
    t = t0
    while t <= hi + 1e-9:
        if t >= lo - 1e-9:
            ticks.append(t)
        t += step
    for v in ticks:
        yy = y(v)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left + w}" y2="{yy:.1f}" '
                     f'stroke="#21262d" stroke-width="1"/>')
        lab = f'{v * 100:+.0f}%' if abs(v) >= 0.005 else '0'
        parts.append(f'<text x="{left - 8}" y="{yy + 4:.1f}" fill="#6e7681" font-size="12" '
                     f'text-anchor="end">{lab}</text>')
    # zero line
    if lo < 0 < hi:
        parts.append(f'<line x1="{left}" y1="{y(0):.1f}" x2="{left + w}" y2="{y(0):.1f}" '
                     f'stroke="#484f58" stroke-width="1" stroke-dasharray="4 3"/>')
    # current-week band + divider (the part plotted at daily granularity)
    if daily_from is not None and 0 < daily_from < n:
        x_div = xs[daily_from]
        parts.append(f'<rect x="{x_div:.1f}" y="{top}" width="{left + w - x_div:.1f}" '
                     f'height="{h}" fill="#1f6feb" opacity="0.07"/>')
        parts.append(f'<line x1="{x_div:.1f}" y1="{top}" x2="{x_div:.1f}" y2="{top + h}" '
                     f'stroke="#1f6feb" stroke-width="1" stroke-dasharray="3 3" opacity="0.6"/>')
        parts.append(f'<text x="{x_div + 6:.1f}" y="{top + 14}" fill="#58a6ff" '
                     f'font-size="11.5">本周（日级）</text>')
    # series
    for name, s in series.items():
        pts, seg = [], []
        for i, v in enumerate(s['values']):
            if v is None or i >= len(xs):
                continue
            seg.append(f'{xs[i]:.1f},{y(v):.1f}')
        if seg:
            parts.append(f'<polyline points="{" ".join(seg)}" fill="none" '
                         f'stroke="{s["color"]}" stroke-width="{s.get("w", 2.4)}" '
                         f'stroke-linejoin="round" stroke-linecap="round"/>')
            lx, ly = seg[-1].split(',')
            parts.append(f'<circle cx="{lx}" cy="{ly}" r="3.5" fill="{s["color"]}"/>')
            if daily_from is not None:
                for i in range(max(daily_from, 1), len(xs)):
                    if i < len(s['values']) and s['values'][i] is not None:
                        parts.append(f'<circle cx="{xs[i]:.1f}" cy="{y(s["values"][i]):.1f}" '
                                     f'r="2.6" fill="{s["color"]}" opacity="0.9"/>')
    # x labels (first, mid, last)
    for idx, lab in ((0, curve['dates'][0]), (n - 1, curve['dates'][-1])):
        anchor = 'start' if idx == 0 else 'end'
        xx = left if idx == 0 else left + w
        parts.append(f'<text x="{xx}" y="{height - 8}" fill="#6e7681" font-size="12" '
                     f'text-anchor="{anchor}">{lab}</text>')
    parts.append('</svg>')
    return ''.join(parts)


def bars_svg(items, width=720, row_h=23, label_w=96, color_pos='#3fb950',
             color_neg='#f85149'):
    """items: [(name, value)] horizontally drawn bars, value in fraction."""
    if not items:
        return '<svg></svg>'
    n = len(items)
    height = n * row_h + 8
    left = label_w
    area = width - left - 66
    vmax = max(abs(v) for _n, v in items) or 1e-6
    zero = left + area / 2
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}">']
    parts.append(f'<line x1="{zero:.1f}" y1="0" x2="{zero:.1f}" y2="{height}" '
                 f'stroke="#30363d" stroke-width="1"/>')
    for i, (name, v) in enumerate(items):
        yy = i * row_h + row_h / 2 + 2
        bw = abs(v) / vmax * (area / 2 - 4)
        col = color_pos if v >= 0 else color_neg
        x0 = zero if v >= 0 else zero - bw
        parts.append(f'<text x="{left - 8}" y="{yy + 4:.1f}" fill="#c9d1d9" font-size="13" '
                     f'text-anchor="end">{name}</text>')
        parts.append(f'<rect x="{x0:.1f}" y="{yy - 7:.1f}" width="{max(bw, 1):.1f}" height="14" '
                     f'rx="3" fill="{col}" opacity="0.85"/>')
        if v >= 0:
            tx, anchor = zero + bw + 8, 'start'
        else:
            tx, anchor = zero + 8, 'start'
        parts.append(f'<text x="{tx:.1f}" y="{yy + 4:.1f}" fill="{col}" font-size="12.5" '
                     f'font-weight="600" text-anchor="{anchor}">{v * 100:+.1f}</text>')
    parts.append('</svg>')
    return ''.join(parts)


def build(p):
    port = p['portfolio']
    warn = ''
    if p.get('warn'):
        warn = (f'<div style="background:#4d1f1f;border:1px solid #f85149;color:#ffb3ae;'
                f'border-radius:10px;padding:8px 12px;margin-bottom:10px;font-size:13.5px">'
                f'⚠ {p["warn"]}</div>')
    head = f"""
    {warn}
    <div class="hd"><div class="t">每日复盘</div>
      <div class="d">{p['date']} 收盘</div></div>
    <div class="kpis">
      <div class="kpi"><div class="l">今日</div>
        <div class="v {cls(port['day'])}">{pct(port['day'])}</div>
        <div class="c">{port['day_cny']:+,.0f} 元</div></div>
      <div class="kpi"><div class="l">本周</div>
        <div class="v {cls(port['week'])}">{pct(port['week'])}</div>
        <div class="c">{port['week_cny']:+,.0f} 元</div></div>
      <div class="kpi"><div class="l">建仓以来</div>
        <div class="v {cls(port['since'])}">{pct(port['since'])}</div>
        <div class="c">{port['since_cny']:+,.0f} 元</div></div>
    </div>
    """
    # index cards (excess vs each)
    def c(v):
        return f'<b class="{cls(v)}">{v * 100:+.1f}</b>'

    ix = ''
    for row in p['indices']:
        ix += f"""
        <div class="ix"><div class="n">{row['name']}</div>
          <div class="r"><span>指数 日/周/建仓</span>
            <span>{c(row['dr'])} / {c(row['wk'])} / {c(row['w'])}</span></div>
          <div class="r"><span>超额 日/周/建仓</span>
            <span>{c(row['ex_day'])} / {c(row['ex_week'])} / {c(row['ex_since'])}</span></div>
        </div>"""

    gran = p.get('granularity', '日级')
    eq = f"""
    <div class="panel">
      <div class="pt">净值走势（建仓以来 · {gran}）</div>
      <div class="ps">组合 vs 中证1000 · 上证 · 沪深300 · 建仓日归一 · 上周以前按周、本周按日</div>
      {equity_svg(p['curve'], daily_from=p['curve'].get('daily_from'))}
      <div style="display:flex;gap:18px;font-size:12.5px;color:#8b949e;margin:2px 0 6px 52px">
        {''.join(f'<span><b style="color:{s2["color"]}">■</b> {n} <b class="{cls(s2["values"][-1])}">{s2["values"][-1]*100:+.1f}%</b></span>' for n, s2 in p['curve']['series'].items())}
      </div>
    </div>
    """
    legs = f"""
    <div class="leg">
      <div class="chip"><span class="k">多头 {port['n_long']} 只</span>
        <b class="{cls(port['long'])}">{pct(port['long'])}</b></div>
      <div class="chip"><span class="k">空头 {port['n_short']} 只（贡献）</span>
        <b class="{cls(port['short'])}">{pct(port['short'])}</b></div>
    </div>
    """
    long_bars = bars_svg(p['long_bars'])
    short_bars = bars_svg(p['short_bars'])
    week_panel = ''
    if p.get('legs_curve'):
        week_panel = f"""
    <div class="panel">
      <div class="pt">两腿走势（建仓以来 · {gran}）</div>
      <div class="ps">多头腿与空头腿各自的表现，建仓日归一</div>
      {equity_svg(p['legs_curve'], height=200, daily_from=p['legs_curve'].get('daily_from'))}
      <div style="display:flex;gap:18px;font-size:12.5px;color:#8b949e;margin:2px 0 6px 52px">
        {''.join(f'<span><b style="color:{s2["color"]}">■</b> {n} <b class="{cls(s2["values"][-1])}">{s2["values"][-1]*100:+.1f}%</b></span>' for n, s2 in p['legs_curve']['series'].items())}
      </div>
    </div>
    """
    bars = f"""
    {week_panel}
    <div class="panel">
      <div class="pt">多头个股 · 今日</div>
      <div class="ps">按今日涨跌降序（腿内等权 5%）</div>
      {long_bars}
    </div>
    <div class="panel">
      <div class="pt">空头个股 · 今日</div>
      <div class="ps">红色 = 空单今日亏损（个股上涨），绿色 = 空单今日盈利</div>
      {short_bars}
    </div>
    """
    foot = f"""
    <div class="ft">权益 ￥{port['equity']:,.0f} · 本金 ￥{port['capital']:,.0f} ·
      余现金 ￥{port.get('leftover', port['cash']):,.0f} · 保证金 ￥{port.get('margin', 0):,.0f} ·
      维持担保 {(port.get('maint') or 0):.0%} · 建仓 {p['entry_date']} 第 {p['days']} 天<br>
      双年双版融合（r2023+r2021 各 5 seed）· 缓冲多头100 · 顺延空头 · 净 10bps ·
      借券费未计 · 仅供研究</div>
    """
    return (f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head>'
            f'<body>{head}<div class="idx">{ix}</div>{eq}{legs}{bars}{foot}</body></html>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--payload', default='outputs/dashboard_payload.json')
    ap.add_argument('--out', default='outputs/dashboard.png')
    ap.add_argument('--html', default=None)
    ap.add_argument('--no-shot', action='store_true')
    a = ap.parse_args()
    payload = json.loads(Path(a.payload).read_text(encoding='utf-8'))
    html = build(payload)
    hp = Path(a.html or str(a.out).replace('.png', '.html'))
    hp.write_text(html, encoding='utf-8')
    print('html ->', hp)
    if a.no_shot:
        return
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        pg = b.new_page(viewport={'width': 760, 'height': 900}, device_scale_factor=2)
        pg.goto(hp.resolve().as_uri())
        pg.wait_for_timeout(350)
        pg.screenshot(path=a.out, full_page=True)
        b.close()
    print('png  ->', a.out)


if __name__ == '__main__':
    main()
