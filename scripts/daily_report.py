"""Daily QQ report: portfolio P&L, indices, relative performance, balance.

Cron (server):  0 12 * * *  --slot noon     (data as of yesterday's close)
                0 19 * * *  --slot evening  (only if today's bar is out; else 1-liner)

Reads:
  outputs/live_state_base30.json   holdings weights + per-leg cash + signal_date
  outputs/live_base30/live_book_<latest>.json   entry prices + sizing payload
  outputs/live_sizing.json         capital / reserve / borrow_fee
  data/sw_file_20/raw_ak2000/<symbol>.parquet   daily bars (close) for holdings
  data/indices/<code>.parquet      cached index bars (refreshed via akshare)

Sends via scripts/qq_broadcast.py (owner + read-only subscribers).

Usage:
  python3 scripts/daily_report.py --slot noon [--dry] [--state ...] [--out-dir ...]
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

STATE = ROOT / 'outputs' / 'live_state_base30.json'
SIZING = ROOT / 'outputs' / 'live_sizing.json'
BOOK_GLOB = 'outputs/live_base30/live_book_*.json'
RAW = ROOT / 'data' / 'sw_file_20' / 'raw_ak2000'
IDX_DIR = ROOT / 'data' / 'indices'
INDICES = [('sh000001', '上证指数'), ('sh000300', '沪深300'), ('sh000852', '中证1000')]


def last_trading_day(today):
    """Most recent expected trading day (Mon-Fri), no holiday calendar."""
    d = pd.Timestamp(today)
    while d.dayofweek > 4:
        d -= pd.Timedelta(days=1)
    return d


def hist_returns(sym, since):
    """[(date, cum_return_since_entry)] from the hfq store."""
    f = RAW / f'{sym}.parquet'
    if not f.exists():
        return []
    try:
        df = pd.read_parquet(f, columns=['date', 'close']).dropna()
        df['date'] = pd.to_datetime(df['date'])
        df = df[df['date'] >= pd.Timestamp(since)]
        if len(df) < 2:
            return []
        base = float(df.iloc[0]['close'])
        return [(pd.Timestamp(r.date), float(r.close) / base - 1.0) for r in df.itertuples()]
    except Exception:
        return []


def symbol_bar_on(sym, on, col='close'):
    """Last close on/before ``on`` from the hfq store."""
    f = RAW / f'{sym}.parquet'
    if not f.exists():
        return None, None
    try:
        df = pd.read_parquet(f, columns=['date', col])
        df['date'] = pd.to_datetime(df['date'])
        df = df[df['date'] <= pd.Timestamp(on)]
        if df.empty:
            return None, None
        row = df.iloc[-1]
        return float(row[col]), pd.Timestamp(row['date'])
    except Exception:
        return None, None


def symbol_bar(sym, col='close'):
    """(last close, its date, previous close) from the hfq store."""
    f = RAW / f'{sym}.parquet'
    if not f.exists():
        return None, None, None
    try:
        df = pd.read_parquet(f, columns=['date', col]).dropna()
        df['date'] = pd.to_datetime(df['date'])
        if df.empty:
            return None, None, None
        row = df.iloc[-1]
        prev = float(df.iloc[-2][col]) if len(df) > 1 else None
        return float(row[col]), pd.Timestamp(row['date']), prev
    except Exception:
        return None, None, None


def index_frame(code):
    IDX_DIR.mkdir(parents=True, exist_ok=True)
    f = IDX_DIR / f'{code}.parquet'
    df = None
    if f.exists():
        try:
            df = pd.read_parquet(f)
            df['date'] = pd.to_datetime(df['date'])
        except Exception:
            df = None
    need = df is None or (pd.Timestamp.today() - df['date'].max()).days >= 1
    if need:
        try:
            import akshare as ak
            fresh = ak.stock_zh_index_daily(symbol=code)
            fresh['date'] = pd.to_datetime(fresh['date'])
            fresh = fresh[['date', 'close']].dropna()
            if df is not None:
                cut = df['date'].max()
                fresh = pd.concat([df[df['date'] <= cut], fresh[fresh['date'] > cut]])
            fresh = fresh.drop_duplicates('date').sort_values('date')
            fresh.to_parquet(f, index=False)
            df = fresh
        except Exception:
            pass
    return df


def fmt_pct(x):
    return ('+' if x >= 0 else '') + f'{x * 100:.2f}%'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slot', choices=['noon', 'evening', 'manual'], default='manual')
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--state', default=str(STATE))
    ap.add_argument('--out-dir', default='outputs/live_base30')
    a = ap.parse_args()

    today = pd.Timestamp.today().normalize()
    expected = last_trading_day(today)

    # daily refresh of the akshare store (the weekly job only runs Sundays);
    # noon wants bars through the previous trading day, evening through today.
    refresh_target = expected if a.slot == 'evening' else last_trading_day(today - pd.Timedelta(days=1))
    if a.slot in ('noon', 'evening'):
        import subprocess
        try:
            subprocess.run([sys.executable, 'scripts/update_akshare_data.py',
                            '--now', str(refresh_target.date()), '--skip-fin'],
                           cwd=str(ROOT), timeout=1500, check=False)
        except Exception as e:
            print('refresh failed (non-fatal):', e)

    if not Path(a.state).exists():
        msg = f'[老仙女日报] {time.strftime("%F %H:%M")}：暂无持仓状态（首个周末建仓后开始日报）。'
        print(msg)
        if not a.dry:
            from qq_broadcast import broadcast
            broadcast(msg)
        return

    st = json.loads(Path(a.state).read_text(encoding='utf-8'))
    signal_date = pd.Timestamp(st.get('signal_date'))

    # ---- paper track (post-selection weeks) is treated as a normal position ----
    paper_path = ROOT / 'outputs' / 'paper_track' / 'paper_curve.csv'
    paper_dates, paper_combo, paper_long, paper_short = [], {}, {}, {}
    if paper_path.exists():
        try:
            pt = pd.read_csv(paper_path, parse_dates=['date']).sort_values('date')
            pt = pt[pt.date < signal_date]
            if len(pt):
                c = l = sh = 1.0
                for r in pt.itertuples():
                    d0 = pd.Timestamp(r.date)
                    paper_dates.append(d0)
                    paper_combo[d0] = c
                    paper_long[d0] = l
                    paper_short[d0] = sh
                    c *= 1 + r.ls_deploy
                    l *= 1 + r.long_buf100
                    sh *= 1 + r.short_sf
                c_end, l_end, sh_end = c, l, sh
        except Exception as e:
            print('paper track skipped:', e)

    entry_date = paper_dates[0] if paper_dates else signal_date
    base_combo = c_end if paper_dates else 1.0
    base_long = l_end if paper_dates else 1.0
    base_short = sh_end if paper_dates else 1.0

    longs = {k: float(v) for k, v in (st.get('long_weights') or {}).items() if float(v) > 0}
    shorts = {k: float(v) for k, v in (st.get('short_weights') or {}).items() if float(v) > 0}

    # entry returns come from the SAME hfq store (raw closes are back-adjusted;
    # book 'price' fields are real prices and must never be mixed with them)
    books = sorted(glob.glob(str(ROOT / a.out_dir / 'live_book_*.json')))
    anchor_date, sizing, names = signal_date, {}, {}
    if books:
        bk = json.loads(Path(books[-1]).read_text(encoding='utf-8'))
        if bk.get('anchor'):
            anchor_date = pd.Timestamp(bk['anchor'])
        sizing = bk.get('sizing') or {}
        for r in bk.get('book', []):
            if r.get('name'):
                names[r['symbol']] = r['name']

    lots_map, book_px = {}, {}
    if books:
        _bk = json.loads(Path(books[-1]).read_text(encoding='utf-8'))
        for _r in _bk.get('book', []):
            if _r.get('lots'):
                lots_map[_r['symbol']] = float(_r['lots'])
            if _r.get('price'):
                book_px[_r['symbol']] = float(_r['price'])
    sz = json.loads(SIZING.read_text(encoding='utf-8')) if SIZING.exists() else {}
    # 'sizing.capital' is the live equity used for lot sizing; the account's
    # base principal comes from live_sizing.json and never changes.
    equity_sizing = float(sizing.get('capital') or sz.get('capital') or 500000.0)
    capital = float(sz.get('capital') or 500000.0)

    # holdings mark-to-market
    rows, stale = [], []
    leg_ret = {'long': 0.0, 'short': 0.0}
    leg_week = {'long': 0.0, 'short': 0.0}
    leg_day = {'long': 0.0, 'short': 0.0}
    long_daily, short_daily = {}, {}
    last_bar = None
    prev_bar_date = expected - pd.Timedelta(days=1)
    while prev_bar_date.dayofweek > 4:
        prev_bar_date -= pd.Timedelta(days=1)
    mon = expected - pd.Timedelta(days=expected.weekday())
    week0 = mon - pd.Timedelta(days=3)   # last Friday's close = this week's baseline
    for side, wmap in (('long', longs), ('short', shorts)):
        for sym, w in wmap.items():
            p1, d1, pprev = symbol_bar(sym)
            if p1 is None:
                rows.append((side, sym, w, None, None, None, None, None))
                stale.append(sym)
                continue
            last_bar = d1 if last_bar is None else max(last_bar, d1)
            p0, _d0 = symbol_bar_on(sym, anchor_date)
            ret = (p1 / p0 - 1.0) if p0 else None
            pw, _dw = symbol_bar_on(sym, week0)
            wret = (p1 / pw - 1.0) if pw else None
            dret = (p1 / pprev - 1.0) if pprev else None
            if ret is not None:
                leg_ret[side] += w * (-ret if side == 'short' else ret)
            if wret is not None:
                leg_week[side] += w * (-wret if side == 'short' else wret)
            if dret is not None:
                leg_day[side] += w * (-dret if side == 'short' else dret)
            for dt, rr in hist_returns(sym, anchor_date):
                tgt = long_daily if side == 'long' else short_daily
                tgt.setdefault(dt, {})[sym] = rr
            rows.append((side, sym, w, p0, p1, ret, wret, dret))

    data_date = last_bar
    if data_date is None:
        print('no holdings data; skip')
        return

    # indices
    idx_rows, idx_ok = [], True
    for code, name in INDICES:
        df = index_frame(code)
        if df is None or df.empty:
            idx_ok = False
            continue
        base = df[df['date'] <= entry_date]
        i0 = float(base.iloc[-1]['close']) if len(base) else float('nan')
        i1 = float(df.iloc[-1]['close'])
        day0 = df[df['date'] < df['date'].max()]
        day_ret = (i1 / float(day0.iloc[-1]['close']) - 1.0) if len(day0) else float('nan')
        wb = df[df['date'] <= week0]
        iw = float(wb.iloc[-1]['close']) if len(wb) else float('nan')
        idx_rows.append((name, i0, i1, i1 / i0 - 1.0 if np.isfinite(i0) else np.nan,
                         day_ret, df['date'].max(), i1 / iw - 1.0 if np.isfinite(iw) else np.nan))

    port_ret = leg_ret['long'] + leg_ret['short']
    port_week = leg_week['long'] + leg_week['short']
    since_ret = base_combo * (1 + port_ret) - 1
    since_long = base_long * (1 + leg_ret['long']) - 1
    since_short = base_short * (1 + leg_ret['short']) - 1
    leg_ret_all = dict(long=since_long, short=since_short)
    leg_notional = float(sizing.get('leg_notional') or capital * 0.5)

    # maintenance ratio moved with prices -> recompute from today's holdings
    def _mv(sides):
        """market value in CNY: book's real price scaled by the hfq move since entry"""
        tot = 0.0
        for r in rows:
            if r[0] not in sides:
                continue
            lots = lots_map.get(r[1]) or 0
            p_book = book_px.get(r[1])
            if not lots or not p_book or not r[3] or not r[4]:
                continue
            real_now = p_book * (r[4] / r[3])          # hfq ratio = true return
            lot_sz = 200 if str(r[1]).startswith('688') else 100
            tot += lots * lot_sz * real_now
        return tot

    long_mv = _mv(('long',))
    short_mv = _mv(('short',))
    leftover_now = float(sizing.get('leftover') or 0.0)
    maint_now = ((leftover_now + long_mv + short_mv) / short_mv) if short_mv else None

    pnl = since_ret * capital
    equity = capital + pnl
    # display follows the mark-to-market of the held book (state.equity only
    # refreshes at weekly rebalance, so it lags the current week's move)
    reserve = capital * float(sz.get('reserve') or 0.03)
    hold_days = int((data_date - entry_date).days)

    # ---------- weekly equity series (strategy vs indices), entry = 100 ----------
    def weekly_series(vals_by_date):
        keys = sorted(vals_by_date)
        if not keys:
            return [], []
        base = vals_by_date[keys[0]]
        out_d, out_v = [], []
        for i, d in enumerate(keys):
            out_d.append(d.strftime('%m-%d'))
            out_v.append(vals_by_date[d] / base - 1.0)
        return out_d, out_v

    def hold_weekly():
        dates = sorted({d for series in (long_daily, short_daily) for d in series})
        vals, vlong, vshort = {}, {}, {}
        for d in dates:
            vl = vs = 0.0
            for series, side_w, acc in ((long_daily, longs, 'l'), (short_daily, shorts, 's')):
                if d not in series:
                    continue
                for sym, w in side_w.items():
                    r0 = series[d].get(sym)
                    if r0 is None:
                        continue
                    if acc == 'l':
                        vl += w * r0
                    else:
                        vs += w * (-r0)
            vals[d] = 1.0 + vl + vs
            vlong[d] = 1.0 + vl
            vshort[d] = 1.0 + vs
        return vals, vlong, vshort

    real_combo, real_long, real_short = hold_weekly()
    strat_vals, longleg_vals, shortleg_vals = {}, {}, {}
    for d, v in paper_combo.items():
        strat_vals[d] = v
        longleg_vals[d] = paper_long[d]
        shortleg_vals[d] = paper_short[d]
    for d, v in real_combo.items():
        strat_vals[d] = base_combo * v
    for d, v in real_long.items():
        longleg_vals[d] = base_long * v
    for d, v in real_short.items():
        shortleg_vals[d] = base_short * v

    def to_weekly(vals):
        """Keep the last observation of each ISO week -> weekly granularity."""
        out = {}
        for d in sorted(vals):
            out[d.isocalendar()[:2]] = (d, vals[d])
        return {d: v for _k, (d, v) in sorted(out.items())}

    # sampling: weekly up to last Friday, daily within the current week
    hist = {d: v for d, v in strat_vals.items() if d < mon}
    curw = {d: v for d, v in strat_vals.items() if d >= mon}
    wk_last = {}
    for d in sorted(hist):
        wk_last[d.isocalendar()[:2]] = d
    picks = [wk_last[k] for k in sorted(wk_last)] + sorted(curw)
    strat_w = {d: strat_vals[d] for d in picks}
    GRAN = '周级→本周日级' if curw else '周级'
    sdates, svals = weekly_series(strat_w)
    series = {}
    if sdates:
        series['组合'] = dict(values=svals, color='#58a6ff', w=3.0)
        for code, nm in INDICES:
            df_i = index_frame(code)
            if df_i is None:
                continue
            m = df_i.set_index('date')['close']
            m = m[m.index >= pd.Timestamp(entry_date)]
            if len(m) < 2:
                continue
            iv = {pd.Timestamp(k): float(v) for k, v in m.items()}
            base_i = iv[min(iv)]
            picked = []
            for d in strat_w:
                cand = [k for k in iv if k <= d]
                picked.append(iv[max(cand)] / base_i - 1.0 if cand else None)
            if any(v is None for v in picked):
                continue
            vv = picked
            colour = {'sh000001': '#8b949e', 'sh000300': '#d29922',
                      'sh000852': '#3fb950'}.get(code, '#8b949e')
            series[nm.replace('指数', '')] = dict(values=vv, color=colour, w=1.9)
    daily_from = next((i for i, d in enumerate(sdates)
                       if d >= mon.strftime('%m-%d')), None)
    equity_payload = dict(dates=sdates, series=series, daily_from=daily_from)

    # legs curve: long leg / short leg / combo, rebased at entry
    legs_payload = None
    if sdates:
        longleg_w = {d: longleg_vals[d] for d in strat_w if d in longleg_vals}
        shortleg_w = {d: shortleg_vals[d] for d in strat_w if d in shortleg_vals}
        _ld, lv = weekly_series(longleg_w)
        _sd, sv = weekly_series(shortleg_w)
        legs_payload = dict(dates=sdates, daily_from=daily_from, series={
            '组合': dict(values=svals, color='#58a6ff', w=3.0),
            '多头腿': dict(values=lv, color='#3fb950', w=2.0),
            '空头腿': dict(values=sv, color='#f85149', w=2.0)})

    # ---------- narrow-screen layout: one fact per short line ----------
    arrow = lambda x: '+' if x > 0 else ('-' if x < 0 else '=')
    L = []
    L.append(f'{data_date.strftime("%m-%d")}')
    L.append('')

    def money(x):
        return f'{x:+,.0f}'

    # portfolio: day / week / inception, both % and CNY
    L.append('【组合】')
    for tag, v in (('今日  ', leg_day['long'] + leg_day['short']),
                   ('本周  ', leg_week['long'] + leg_week['short']),
                   ('建仓来', since_ret)):
        L.append(f'{tag} {fmt_pct(v):>8} {money(v * leg_notional):>9}')

    L.append('')
    L.append('【账户】')
    L.append(f'权益 ￥{equity:,.0f}')
    L.append(f'本金 ￥{capital:,.0f}')
    L.append(f'现金 ￥{reserve:,.0f}')

    # indices: raw returns, then excess of the portfolio vs each index
    L.append('')
    L.append('【指数 日/周/建仓 %】')
    pday = leg_day['long'] + leg_day['short']
    for n, _i0, _i1, w, dr, _d, wk in idx_rows:
        if not (np.isfinite(w) and np.isfinite(wk)):
            continue
        nm = n.replace('指数', '')
        L.append(f'{nm} {dr*100:+.1f} {wk*100:+.1f} {w*100:+.1f}')
    L.append('')
    L.append('【组合超额 日/周/建仓 %】')
    for n, _i0, _i1, w, dr, _d, wk in idx_rows:
        if not (np.isfinite(w) and np.isfinite(wk)):
            continue
        nm = n.replace('指数', '')
        L.append(f'{nm} {(pday-dr)*100:+.1f} {(port_week-wk)*100:+.1f} {(port_ret-w)*100:+.1f}')

    # legs
    L.append('')
    L.append('【两腿 建仓来】')
    L.append(f'多 {fmt_pct(since_long)} 周{fmt_pct(leg_week["long"])}')
    L.append(f'空 {fmt_pct(since_short)} 周{fmt_pct(leg_week["short"])}')

    # rankings: 3 per line keeps the message narrow
    def ranked(side):
        rs = sorted([r for r in rows if r[0] == side and r[5] is not None],
                    key=lambda r: -(r[5] if side == 'long' else -r[5]))
        out = []
        for r in rs:
            nm = (names.get(r[1]) or r[1])[:4]
            v = r[5] if side == 'long' else -r[5]
            out.append(f'{nm}{v * 100:+.0f}')
        return out

    L.append('')
    L.append('【多头 贡献%】')
    rl = ranked('long')
    for i in range(0, len(rl), 3):
        L.append(' '.join(rl[i:i + 3]))
    L.append('')
    L.append('【空头 贡献%(正=赚)】')
    rs_ = ranked('short')
    for i in range(0, len(rs_), 3):
        L.append(' '.join(rs_[i:i + 3]))
    if stale:
        lines.append(f'【缺价】{len(stale)} 只无最新价：{", ".join(stale[:5])}'
                     + ('…' if len(stale) > 5 else ''))

    if a.slot == 'evening' and data_date < expected:
        short = (f'[老仙女] {time.strftime("%F %H:%M")}：今晚日报跳过——个股日线尚无 '
                 f'{expected.date()} 数据（最新 {data_date.date()}）。')
        print(short)
        if not a.dry:
            from qq_broadcast import broadcast
            broadcast(short)
        return

    text = chr(10).join(L)
    print(text)

    # ---- dashboard payload (chart image is the primary deliverable) ----
    csi_wk = next((r[6] for r in idx_rows if r[0] == '中证1000' and np.isfinite(r[6])), None)
    payload = dict(
        date=data_date.strftime('%m-%d'), entry_date=entry_date.strftime('%m-%d'),
        paper_weeks=len(paper_dates),
        days=hold_days,
        portfolio=dict(
            day=leg_day['long'] + leg_day['short'],
            week=port_week, since=since_ret,
            day_cny=(leg_day['long'] + leg_day['short']) * leg_notional,
            week_cny=port_week * leg_notional, since_cny=pnl,
            long=since_long, short=since_short,
            n_long=len(longs), n_short=len(shorts),
            equity=equity, capital=capital, cash=reserve,
            leftover=(sizing.get('leftover') or reserve),
            margin=(short_mv * float(sizing.get('mean_margin_ratio') or
                                      sizing.get('margin_rate') or 1.0)),
            maint=maint_now, long_mv=long_mv, short_mv=short_mv),
        indices=[dict(name=r[0], dr=r[4], wk=r[6], w=r[3],
                      ex_day=(leg_day['long'] + leg_day['short']) - r[4],
                      ex_week=port_week - r[6], ex_since=port_ret - r[3])
                 for r in idx_rows if np.isfinite(r[3]) and np.isfinite(r[6])],
        granularity=GRAN,
        curve=equity_payload, legs_curve=legs_payload,
        warn=('维持担保 %.0f%% 低于 180%%，注意补保证金或减空头' % (maint_now * 100)
              if maint_now and maint_now < 1.80 else None),
        long_bars=[(names.get(r[1], r[1])[:6], r[7]) for r in
                   sorted([x for x in rows if x[0] == 'long' and x[7] is not None],
                          key=lambda x: -x[7])],
        short_bars=[(names.get(r[1], r[1])[:6], -r[7]) for r in
                    sorted([x for x in rows if x[0] == 'short' and x[7] is not None],
                           key=lambda x: -(-x[7]))],
        long_bars_since=[(names.get(r[1], r[1])[:6], r[5]) for r in
                         sorted([x for x in rows if x[0] == 'long' and x[5] is not None],
                                key=lambda x: -x[5])],
    )
    pay_path = Path(a.out_dir) / 'dashboard_payload.json'
    pay_path.parent.mkdir(parents=True, exist_ok=True)
    pay_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')

    for stale in Path(a.out_dir).glob('dashboard_*.png'):
        try:
            if stale.name != f'dashboard_{data_date.date()}.png':
                stale.unlink()
        except Exception:
            pass
    png = None
    try:
        import subprocess
        png = str(Path(a.out_dir) / f'dashboard_{data_date.date()}.png')
        r = subprocess.run([sys.executable, 'scripts/render_dashboard.py',
                            '--payload', str(pay_path), '--out', png],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            print('render failed:', r.stdout[-400:], r.stderr[-400:])
            png = None
    except Exception as e:
        print('render error:', e)
        png = None

    caption = (f"{data_date.strftime('%m-%d')}  "
               f"今日 {fmt_pct(payload['portfolio']['day'])} "
               f"({payload['portfolio']['day_cny']:+,.0f} 元)")

    if not a.dry:
        from qq_broadcast import broadcast, send_media
        if png and Path(png).exists():
            res = send_media(png, caption)
        else:
            res = broadcast(text)
        bad = [t for t, ok, _e in res if not ok]
        print('sent:', 'all OK' if not bad else f'FAILED {bad}')
        sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
