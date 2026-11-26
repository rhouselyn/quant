"""Rebuild the weekly books for the paper weeks (Sep-Oct) with carried state.

The paper track only stored the return curve, so no book existed to diff against.
This replays the same rules as live (buffered long 20 within Top-100, skipfill
short 10) week by week with holdings carried forward, sizes them into lots, and
writes live_book_<date>.json files + a state json for the last paper week, so
the following real book (10-30) can be diffed against it.

Usage: python3 scripts/build_paper_books.py [--capital 500000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from live_pipeline import decide, decide_short  # noqa: E402

CACHE = ROOT / 'data' / 'live_580_fri_ak2000' / 'weekly.parquet'
UNIV = ROOT / 'data' / 'live_580_fri_ak2000' / 'universe.csv'
OUT = ROOT / 'outputs' / 'paper_books'
TOP_N, POOL_K, SHORT_N, EXIT_K = 20, 100, 10, 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capital', type=float, default=500000.)
    ap.add_argument('--reserve', type=float, default=0.03)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pred = pd.read_parquet(ROOT / 'outputs' / 'paper_track' / 'paper_predictions.parquet')
    pred['date'] = pd.to_datetime(pred['date'])
    wk = pd.read_parquet(CACHE, columns=['date', 'symbol', 'close', 'amount'])
    wk['date'] = pd.to_datetime(wk['date'])
    univ = pd.read_csv(UNIV)
    meta = univ.drop_duplicates('symbol').set_index('symbol')[['name', 'industry_l1']].to_dict('index')

    elig = {}
    for fp in (ROOT / 'data' / 'margin_eligibility').glob('*Q*.json'):
        elig[fp.stem] = set(json.loads(fp.read_text(encoding='utf-8'))['rz'])

    equity = float(a.capital)
    hold_l, hold_s = {}, {}
    cash_l, cash_s = 1.0, 1.0

    dates = sorted(pred.date.unique())
    curve_rows = []
    for d in dates:
        g = pred[pred.date == d].dropna(subset=['score']).sort_values('score', ascending=False)
        prices = wk[wk.date == d].dropna(subset=['close']).set_index('symbol')['close']
        liq = g.merge(wk[wk.date == d][['symbol', 'amount']], on='symbol', how='left')
        liq['q'] = np.ceil(liq.amount.rank(pct=True) * 5).clip(1, 5)
        liquid = liq[liq.q.isin([4, 5])]
        qkey = str(pd.Timestamp(d).to_period('Q'))
        rz = elig.get(qkey, set())
        elig_map = {sym: sym.split('.')[0] in rz for sym in liquid.symbol}
        circle = set(liquid.nsmallest(EXIT_K, 'score').symbol)
        short_rank = liquid.sort_values('score').symbol.tolist()
        best_first = g.symbol.tolist()

        # decide + size, skipping names whose 1 lot exceeds the per-name budget
        # (they are excluded and the ranking back-fills the slot)
        ex_l, ex_s = set(), set()
        for _attempt in range(8):
            acts = {'long': {}, 'short': {}}
            hold_l, cash_l = decide(best_first, dict(hold_l), cash_l, acts['long'],
                                    TOP_N, POOL_K, None, 'long',
                                    exclude=set(hold_s) | ex_l)
            hold_s, cash_s = decide_short(circle, short_rank, dict(hold_s), cash_s,
                                          acts['short'], SHORT_N, elig_map, None,
                                          exclude=set(hold_l) | ex_s)
            rows = []
            for side, hold, tag in (('LONG', hold_l, 'long'), ('SHORT', hold_s, 'short')):
                for sym, w in hold.items():
                    px = float(prices.get(sym, np.nan))
                    m = meta.get(sym, {})
                    rows.append(dict(side=side, action=acts[tag].get(sym, 'HOLD'),
                                     symbol=sym, code=sym.split('.')[0],
                                     name=(m.get('name') or sym).strip(),
                                     industry_l1=m.get('industry_l1'),
                                     weight_side=round(w, 4),
                                     price=round(px, 3) if np.isfinite(px) else None))
            payload = dict(signal_date=str(pd.Timestamp(d).date()),
                           anchor=str(pd.Timestamp(d).date()), book=rows)
            from quant_mvp.sizing import apply_sizing
            apply_sizing(payload, ROOT, price_date=pd.Timestamp(d).date(), capital=equity)
            zero = [r for r in payload['book'] if not (r.get('lots') or 0)]
            if not zero:
                break
            for r in zero:
                hold_l.pop(r['symbol'], None)
                hold_s.pop(r['symbol'], None)
            ex_l |= {r['symbol'] for r in zero}
            ex_s |= {r['symbol'] for r in zero}
            print(f'  {pd.Timestamp(d).date()} skip unaffordable: '
                  + ', '.join(r['name'] for r in zero), flush=True)

        (OUT / f'live_book_{pd.Timestamp(d).date()}.json').write_text(
            json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding='utf-8')

        # that week's realised return = equal-weight leg returns on held names
        rr = dict(zip(g.symbol, g.realized_return))
        lw = [rr.get(sym) for sym in hold_l if np.isfinite(rr.get(sym, np.nan))]
        sw = [rr.get(sym) for sym in hold_s if np.isfinite(rr.get(sym, np.nan))]
        lret = float(np.mean(lw)) if lw else 0.0
        sret = -float(np.mean(sw)) if sw else 0.0
        growth = 0.5 * (1 + lret) + 0.5 * (1 + sret)
        equity *= growth
        curve_rows.append(dict(date=pd.Timestamp(d).date(), long_buf100=lret,
                               short_sf=sret,
                               ls_deploy=0.5 * lret + 0.5 * sret))
        print(f'{pd.Timestamp(d).date()} long {len(hold_l)} short {len(hold_s)} '
              f'long {lret*100:+.2f}% short {sret*100:+.2f}% equity {equity:,.0f}', flush=True)

    pd.DataFrame(curve_rows).to_csv(OUT / 'paper_curve.csv', index=False)
    state = dict(signal_date=str(pd.Timestamp(dates[-1]).date()),
                 long_weights={k: round(v, 6) for k, v in hold_l.items()},
                 short_weights={k: round(v, 6) for k, v in hold_s.items()},
                 long_cash=round(cash_l, 6), short_cash=round(cash_s, 6),
                 equity=round(equity, 2))
    (OUT / 'state_last_paper.json').write_text(json.dumps(state, ensure_ascii=False, indent=1),
                                               encoding='utf-8')
    print('state ->', OUT / 'state_last_paper.json')


if __name__ == '__main__':
    main()
