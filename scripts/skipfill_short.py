"""Skip-and-fill liquid short book (margin-eligible only), reusable module.

Selection: inside the two most-liquid amount quintiles, rank by score ascending,
skip names not on the quarter's margin-eligibility list, fill up to
``target_n``.  Holdings exit when the name leaves the FULL liquid pool's
bottom-``hold_k`` (the exit circle is drawn on the whole liquid pool, not the
eligible subset) or loses margin eligibility.  Costs are turnover-based
(multiplicative).

ACCOUNTING FIX 2026-11-08 (ledger §26.10 / §26.11).  The original version had
one real bug and two implicit assumptions; all three are now explicit:

* ``realized_return`` is a LOG return.  P&L and weight drift must use the
  simple return ``np.expm1(r)``; using the log directly inflated short-only
  annualised return from 13.7% to 37.5% (K=30, 10bps, 3seed ledger).
* A short notional drifts as ``w*(1+r)/(1+gross)``.  The old ``w*(1-r)/scale``
  cancelled against ``scale=1+gross`` and *silently* re-levered the book back
  to equal weight every week.  We now re-lever **explicitly** and use the
  correct drift to measure how much trading that re-lever requires.
* Turnover is the full L1 distance between the equal-weight target and the
  drifted previous weights, so the re-lever is charged.  It is no longer just
  the name-set difference.

Before this fix the leg was overstated by ~24pp annualised at 10bps; every
long-short figure derived from ``skipfill_short_curve`` (ledger §21.8/§23/§25,
``build_baseline_stack.py``, ``build_paper_track.py``) needs rereading.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet'
ELIG_DIR = ROOT / 'data/margin_eligibility'


def load_eligibility(elig_dir=ELIG_DIR):
    el = {}
    for f in Path(elig_dir).glob('*Q*.json'):
        el[f.stem] = set(json.loads(f.read_text(encoding='utf-8'))['rz'])
    return el


def load_predictions_with_liquidity(run, data_path=DATA, pit=True):
    """Attach liquidity quintiles and margin eligibility to a prediction frame.

    ``pit=True`` (default since 2026-11-10, ledger §26.12.1) makes the
    eligibility point-in-time: a decision inside quarter Q may only use the
    Q-1 quarter-end snapshot.  The old same-quarter match was a look-ahead —
    the snapshot is dated at quarter end but was applied to the whole quarter
    (e.g. all of 2021Q1 used the 2021-03-31 list).  PIT is a conservative
    proxy: it misses intra-quarter additions but never uses future lists.
    Pass ``pit=False`` only to reproduce the frozen 2026-11-05 numbers.
    """
    pred = pd.read_parquet(ROOT / 'outputs' / run / 'predictions.parquet')
    pred['date'] = pd.to_datetime(pred['date'])
    weekly = pd.read_parquet(data_path)
    weekly['date'] = pd.to_datetime(weekly['date'])
    m = pred.merge(weekly[['date', 'symbol', 'amount']], on=['date', 'symbol'],
                   how='left').dropna(subset=['amount'])
    m['apct'] = m.groupby('date').amount.rank(pct=True)
    m['q'] = np.ceil(m.apct * 5).clip(1, 5).astype(int)
    m['code'] = m.symbol.str.split('.').str[0]
    el = load_eligibility()
    if pit:
        keys = [(pd.Timestamp(d) - pd.offsets.QuarterEnd(1)).to_period('Q')
                for d in m.date]
    else:
        keys = [pd.Timestamp(d).to_period('Q') for d in m.date]
    m['elig_q'] = [str(k) for k in keys]
    m['elig'] = [c in el.get(k, set()) for c, k in zip(m.code, m['elig_q'])]
    return m


def skipfill_short_curve(m, hold_k=30, target_n=10, cost_bps=10.0):
    """Return (weekly net short return series, stats dict).

    Standard short book: log returns -> simple returns, explicit weekly
    re-lever to equal weight, full L1 turnover cost.  See module docstring.
    """
    hold, cash, rows = {}, 1.0, []
    prev_w = {}
    for d, g in m.groupby('date'):
        pool = g[g.q.isin([4, 5])]
        # FIX 1: realized_return is ln(P1/P0); P&L and drift need P1/P0 - 1.
        rets = {s: float(np.expm1(v))
                for s, v in zip(g.symbol, g.realized_return.fillna(0.))}
        eligmap = dict(zip(g.symbol, g.elig))
        bottom = set(pool.nsmallest(hold_k, 'score').symbol)
        exits = [s for s in hold
                 if s not in bottom or not eligmap.get(s, False)]
        sold = sum(hold.pop(s) for s in exits)
        cash += sold
        slots = target_n - len(hold)
        if slots > 0:
            cands = pool[pool.elig & ~pool.symbol.isin(hold)].nsmallest(slots, 'score')
            if len(cands):
                alloc = cash / len(cands)
                for s in cands.symbol:
                    hold[s] = alloc
                cash = 0.0
        # FIX 2: re-lever explicitly instead of relying on (1-r)/scale cancelling.
        hold = {s: 1.0 / target_n for s in hold}
        gross = -sum(w * rets.get(s, 0.) for s, w in hold.items())
        # FIX 3: charge the full L1 distance, including the re-lever trades.
        turn = sum(abs(hold.get(s, 0.) - prev_w.get(s, 0.))
                   for s in set(hold) | set(prev_w))
        net = (1 - turn * cost_bps / 1e4) * (1 + gross) - 1
        rows.append(dict(date=d, short_net_return=net, turnover=turn, n=len(hold)))
        scale = 1 + gross
        # Correct short-notional drift.  Copy BOTH dicts: mutating next week's
        # ``hold`` must not alias ``prev_w`` (that would erase name turnover).
        drift = {s: w * (1 + rets.get(s, 0.)) / scale for s, w in hold.items()}
        prev_w = dict(drift)
        hold = dict(drift)
        cash /= scale
    curve = pd.DataFrame(rows).set_index('date')
    return curve['short_net_return'], curve
