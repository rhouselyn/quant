"""Equal-weight lot sizing for the baseline stack book.

Shared by scripts/live_pipeline.py (weekly push), scripts/size_live_book.py
(offline sizer) and scripts/set_sizing.py (chat-facing CLI).

Capital model (ledger §21.8/§21.9), conservative and broker-independent:
  * dollar-neutral legs: equal NOTIONAL on both sides (the 50/50 combo);
  * own cash needed = long cost (1:1) + Σ (融券比例_i × 融券市值_i); the frozen
    short-sale proceeds are NOT available to buy longs, and they are not
    counted as capital either;
  * 融券保证金比例 comes per stock (data/margin_ratio/ratio_<date>.csv, akshare
    / 平安证券 proxy).  Floors: 融资 >= 80%, 融券 >= 100% (2024-07); a broker
    may require 150% on a name, and SH names are absent from the table, so
    they fall back to FLOOR_SHORT (=1.0) unless --margin-rate forces a value;
  * leg notional X is solved so the whole account fits: X*(1+mean(ratio)) =
    capital*(1-reserve), reserve default 3% for Monday-open execution drift;
  * lots are 100 shares (200 for SSE STAR 688xxx), rounded by a largest-
    deficit greedy that only adds a lot when it moves the name closer to its
    equal-weight target.

Note on the "leverage" question: equal legs under a margin ratio m < 1 would
give X = C/(1+m) > C/2, i.e. gross > capital.  That cannot happen for 融券
today because m >= 1; the 80% ratio applies to 融资 (long borrowing), which
this book does not use.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW_STORE = Path('data/akshare_580_daily/daily_raw/daily.parquet')
RATIO_DIR = Path('data/margin_ratio')
STATE = Path('outputs/live_sizing.json')
DEFAULTS = dict(capital=500_000.0, margin_rate=None, reserve=0.03,
                long_frac=None, borrow_fee=0.08)
FLOOR_SHORT = 1.0


def lot_size(code: str) -> int:
    return 200 if str(code).startswith('688') else 100


def load_ratio_table(root: Path) -> tuple[dict, dict]:
    """(code -> 融券比例, code -> source).  Precedence: your broker's imported
    table (data/margin_ratio/broker.csv) > akshare/平安证券 snapshot
    (ratio_<date>.csv) > exchange floor (applied later in short_ratios)."""
    ratios, src = {}, {}
    files = sorted((root / RATIO_DIR).glob('ratio_*.csv'))
    if files:
        df = pd.read_csv(files[-1], dtype={'code': str})
        df['code'] = df['code'].str.zfill(6)
        ratios.update({c: float(r) for c, r in
                       zip(df.code, df.short_ratio.astype(float))})
        src.update({c: files[-1].name for c in df.code})
    broker = root / RATIO_DIR / 'broker.csv'
    if broker.exists():
        b = pd.read_csv(broker, dtype={'code': str})
        b['code'] = b['code'].str.zfill(6)
        ratios.update({c: float(r) for c, r in
                       zip(b.code, b.short_ratio.astype(float))})
        src.update({c: '券商表' for c in b.code})
    return ratios, src


def short_ratios(root: Path, codes, flat: float | None = None):
    """(code -> 融券保证金比例, code -> source); flat overrides everything."""
    if flat is not None:
        return {c: float(flat) for c in codes}, {c: '强制统一' for c in codes}
    table, src = load_ratio_table(root)
    out, out_src = {}, {}
    for c in codes:
        if c in table:
            out[c], out_src[c] = table[c], src[c]
        else:
            out[c], out_src[c] = FLOOR_SHORT, '监管下限'
    return out, out_src


def allocate_lots(prices, lotsz, budget_cash, target_notional=None,
                  mult=None):
    """Largest-deficit greedy on NOTIONAL, spending a CASH budget where one
    lot costs ``mult[i] * lotsz[i] * price[i]`` (mult=1 for cash longs,
    融券比例 for short margin).  Returns (lots, cash_spent, notionals)."""
    n = len(prices)
    if n == 0:
        return [], 0.0, []
    mult = mult or [1.0] * n
    target = target_notional or budget_cash / n
    lots = [0] * n
    cash = 0.0
    while True:
        best, best_ratio = None, 0.0
        for i in range(n):
            unit = lotsz[i] * prices[i]
            if unit <= 0:
                continue
            deficit = target - lots[i] * unit
            if deficit >= 0.5 * unit and cash + mult[i] * unit <= budget_cash + 1e-6:
                ratio = deficit / unit
                if ratio > best_ratio:
                    best, best_ratio = i, ratio
        if best is None:
            break
        lots[best] += 1
        cash += mult[best] * lotsz[best] * prices[best]
    notionals = [l * s * p for l, s, p in zip(lots, lotsz, prices)]
    return lots, cash, notionals


def load_config(root: Path) -> dict:
    """Sizing state from outputs/live_sizing.json, else defaults."""
    cfg = dict(DEFAULTS)
    f = root / STATE
    if f.exists():
        cfg.update(json.loads(f.read_text(encoding='utf-8')))
    cfg['capital'] = max(float(cfg['capital']), 0.0)
    cfg['reserve'] = min(max(float(cfg['reserve'] or 0.0), 0.0), 0.5)
    return cfg


def raw_prices(root: Path, price_date) -> pd.DataFrame:
    """Last raw close per symbol on/before price_date + suspended flag."""
    df = pd.read_parquet(root / RAW_STORE, columns=['date', 'symbol', 'close'])
    df['date'] = pd.to_datetime(df['date'])
    df = df[df.date <= pd.Timestamp(price_date)]
    last = df.sort_values('date').groupby('symbol').tail(1)
    on_date = set(df.loc[df.date == pd.Timestamp(price_date), 'symbol'])
    last['suspended'] = ~last.symbol.isin(on_date)
    return last.set_index('symbol')[['close', 'date', 'suspended']].rename(
        columns={'date': 'price_date'})


def apply_sizing(payload: dict, root: Path, price_date=None,
                 prices_override=None, prev_lots=None, capital=None) -> dict:
    """Attach per-name lots (and 融券比例) and a 'sizing' summary to a live_book
    payload.  Rows without a cached raw close get lots=None.
    ``prices_override`` maps code -> price for intraday/live re-pricing.
    ``prev_lots`` maps symbol -> lots held last week: the buffered books keep a
    held name's SHARE COUNT unchanged (weights drift, no re-equal-weighting), so
    only genuinely new names are sized from the free cash."""
    cfg = load_config(root)
    if capital:                      # live equity grows with P&L
        cfg = dict(cfg, capital=float(capital))
    anchor = payload.get('anchor') or payload.get('signal_date')
    px = raw_prices(root, price_date or anchor)
    rows = payload.get('book') or []
    missing = []
    for r in rows:
        sym, code = r.get('symbol'), str(r.get('code')).zfill(6)
        if prices_override and float(prices_override.get(code) or 0) > 0:
            r['price'] = round(float(prices_override[code]), 3)
            r['price_date'] = 'live-snapshot'
            r['suspended'] = False
        elif sym in px.index and px.loc[sym, 'close'] > 0:
            r['price'] = round(float(px.loc[sym, 'close']), 3)
            r['price_date'] = str(px.loc[sym, 'price_date'].date())
            r['suspended'] = bool(px.loc[sym, 'suspended'])
        else:
            missing.append(sym)

    long_rows = [r for r in rows if r['side'] == 'LONG' and 'price' in r]
    short_rows = [r for r in rows if r['side'] == 'SHORT' and 'price' in r]
    ratios, ratio_src = short_ratios(root, [r['code'] for r in short_rows],
                                     cfg.get('margin_rate'))
    for r in short_rows:
        r['margin_ratio'] = ratios[r['code']]
        r['margin_src'] = ratio_src[r['code']]
    mean_m = float(np.mean(list(ratios.values()))) if ratios else 0.0
    tier_counts = {}
    for s in ratio_src.values():
        tier_counts[s] = tier_counts.get(s, 0) + 1

    available = cfg['capital'] * (1 - cfg['reserve'])
    if cfg.get('long_frac'):
        # explicit leg-notional cap as a fraction of capital
        leg = min(cfg['capital'] * float(cfg['long_frac']),
                  available / (1 + mean_m))
    else:
        leg = available / (1 + mean_m)
    summary = dict(capital=cfg['capital'], reserve=cfg['reserve'],
                   margin_rate=cfg.get('margin_rate'),
                   mean_margin_ratio=round(mean_m, 4),
                   ratio_sources=tier_counts,
                   long_frac=round(leg / cfg['capital'], 4) if cfg['capital'] else None,
                   leg_notional=round(leg, 2),
                   borrow_fee=cfg['borrow_fee'], missing_prices=missing)

    # ---- long leg: cash 1:1, held names keep their share count ----
    prev_lots = prev_lots or {}
    for r in long_rows:
        r['lots'] = r['shares'] = r['notional'] = None
    held_l, new_l = [], []
    for r in long_rows:
        (held_l if (prev_lots.get(r['symbol']) or 0) > 0 else new_l).append(r)
    held_cost = 0.0
    for r in held_l:
        n = int(prev_lots[r['symbol']])
        sz = lot_size(r['code'])
        r['lots'], r['shares'] = n, n * sz
        r['notional'] = round(n * sz * r['price'], 2)
        r['target_notional'] = r['notional']
        r['held_from_prev'] = True
        held_cost += r['notional']
    if new_l:
        budget = max(leg - held_cost, 0.0)
        lots, cost, _ = allocate_lots(
            [r['price'] for r in new_l],
            [lot_size(r['code']) for r in new_l], budget,
            target_notional=budget / len(new_l))
        _fill(new_l, lots, cost, budget / len(new_l))
        held_cost += cost
    summary['long_cost'] = round(held_cost, 2) if long_rows else 0.0
    summary['held_names'] = dict(long=len(held_l), short=0)

    # ---- short leg: per-name margin, remaining cash ----
    for r in short_rows:
        r['lots'] = r['shares'] = r['notional'] = None
    short_budget = max(available - summary['long_cost'], 0.0)
    if short_rows:
        held_s, new_s = [], []
        for r in short_rows:
            (held_s if (prev_lots.get(r['symbol']) or 0) > 0 else new_s).append(r)
        held_margin = 0.0
        for r in held_s:
            n = int(prev_lots[r['symbol']])
            sz = lot_size(r['code'])
            r['lots'], r['shares'] = n, n * sz
            r['notional'] = round(n * sz * r['price'], 2)
            r['target_notional'] = r['notional']
            r['held_from_prev'] = True
            held_margin += ratios[r['code']] * r['notional']
        margin = held_margin
        if new_s:
            budget = max(short_budget - held_margin, 0.0)
            mult = [ratios[r['code']] for r in new_s]
            lots, add_margin, _ = allocate_lots(
                [r['price'] for r in new_s],
                [lot_size(r['code']) for r in new_s], budget,
                target_notional=leg / max(len(short_rows), 1), mult=mult)
            _fill(new_s, lots, add_margin, leg / max(len(short_rows), 1))
            margin += add_margin
        summary['short_notional'] = round(sum(r['notional'] for r in short_rows), 2)
        summary['margin_req'] = round(margin, 2)
    else:
        summary['short_notional'] = 0.0
        summary['margin_req'] = 0.0

    cash_used = summary['long_cost'] + summary['margin_req']
    leftover = cfg['capital'] - cash_used
    sn = summary['short_notional']
    summary.update(
        cash_used=round(cash_used, 2), leftover=round(leftover, 2),
        maint_ratio=round((leftover + summary['long_cost'] + sn) / sn, 3)
        if sn > 0 else None,
        borrow_fee_week=round(sn * cfg['borrow_fee'] / 52, 2))
    payload['sizing'] = summary
    return summary


def _fill(rows, lots, cash, target):
    for r, l in zip(rows, lots):
        lt = lot_size(r['code'])
        notion = l * lt * r['price']
        r['lots'] = l
        r['shares'] = l * lt
        r['notional'] = round(notion, 2)
        r['target_notional'] = round(target, 2)
        r['dev_bps'] = round((notion - target) / target * 1e4) if l else None
