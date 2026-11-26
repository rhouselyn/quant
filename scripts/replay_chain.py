"""Deterministic replay of the whole book chain (inception -> now).

One implementation of the rules is applied to every week's fused scores:
  papers: outputs/paper_track/paper_predictions.parquet (Sep-Oct weeks)
  live  : outputs/live_base30/scores_<date>.parquet   (saved each pipeline run)
Books, weekly returns and equity are produced in order with carried state, so
the result is reproducible and auditable: re-running it must reproduce the live
book byte-for-byte (up to float formatting).

Usage: python3 scripts/replay_chain.py [--verify]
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
from quant_mvp.sizing import apply_sizing, load_config  # noqa: E402

CACHE = ROOT / 'data' / 'live_580_fri_ak2000' / 'weekly.parquet'
UNIV = ROOT / 'data' / 'live_580_fri_ak2000' / 'universe.csv'
OUT = ROOT / 'outputs' / 'replay'
TOP_N, POOL_K, SHORT_N, EXIT_K = 20, 100, 10, 30


def weekly_scores():
    frames = []
    p = ROOT / 'outputs' / 'paper_track' / 'paper_predictions.parquet'
    if p.exists():
        f = pd.read_parquet(p)
        f['date'] = pd.to_datetime(f['date'])
        frames.append(f)
    for f in sorted((ROOT / 'outputs' / 'live_base30').glob('scores_*.parquet')):
        g = pd.read_parquet(f)
        g['date'] = pd.to_datetime(g['date'])
        frames.append(g)
    if not frames:
        raise SystemExit('no score files')
    allf = pd.concat(frames, ignore_index=True)
    allf = allf.drop_duplicates(['date', 'symbol'], keep='last')
    return allf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true',
                    help='compare the final week book with the live one')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pred = weekly_scores()
    wk = pd.read_parquet(CACHE, columns=['date', 'symbol', 'close', 'amount'])
    wk['date'] = pd.to_datetime(wk['date'])
    uni = pd.read_csv(UNIV).drop_duplicates('symbol').set_index('symbol')
    meta = uni[['name', 'industry_l1', 'code']].to_dict('index')
    elig = {}
    for fp in (ROOT / 'data' / 'margin_eligibility').glob('*Q*.json'):
        elig[fp.stem] = set(json.loads(fp.read_text(encoding='utf-8'))['rz'])

    capital = float(load_config(ROOT)['capital'])
    equity = capital
    hold = {'long': {}, 'short': {}}
    cash = {'long': 1.0, 'short': 1.0}
    curve = []
    last_payload = None

    for d in sorted(pred.date.unique()):
        g = pred[pred.date == d].dropna(subset=['score']).sort_values(
            'score', ascending=False)
        px = wk[wk.date == d].dropna(subset=['close']).set_index('symbol')['close']
        liq = g.merge(wk[wk.date == d][['symbol', 'amount']], on='symbol', how='left')
        liq['q'] = np.ceil(liq.amount.rank(pct=True) * 5).clip(1, 5)
        liquid = liq[liq.q.isin([4, 5])]
        rz = elig.get(str(pd.Timestamp(d).to_period('Q')), set())
        elig_map = {s: s.split('.')[0] in rz for s in liquid.symbol}
        circle = set(liquid.nsmallest(EXIT_K, 'score').symbol)
        short_rank = liquid.sort_values('score').symbol.tolist()

        ex_l, ex_s = set(), set()
        for _ in range(8):
            acts = {'long': {}, 'short': {}}
            hold['long'], cash['long'] = decide(
                g.symbol.tolist(), dict(hold['long']), cash['long'], acts['long'],
                TOP_N, POOL_K, None, 'long', exclude=set(hold['short']) | ex_l)
            hold['short'], cash['short'] = decide_short(
                circle, short_rank, dict(hold['short']), cash['short'], acts['short'],
                SHORT_N, elig_map, None, exclude=set(hold['long']) | ex_s)
            rows = []
            for side, tag in (('LONG', 'long'), ('SHORT', 'short')):
                for sym, w in hold[tag].items():
                    m = meta.get(sym, {})
                    rows.append(dict(side=side, action=acts[tag].get(sym, 'HOLD'),
                                     symbol=sym, code=str(m.get('code', '')).zfill(6),
                                     name=str(m.get('name') or sym).strip(),
                                     industry_l1=m.get('industry_l1'),
                                     weight_side=round(w, 4),
                                     price=round(float(px[sym]), 3) if sym in px.index else None))
            payload = dict(signal_date=str(pd.Timestamp(d).date()),
                           anchor=str(pd.Timestamp(d).date()), book=rows)
            apply_sizing(payload, ROOT, price_date=pd.Timestamp(d).date(), capital=equity)
            zero = [r for r in payload['book'] if not (r.get('lots') or 0)]
            if not zero:
                break
            for r in zero:
                hold['long'].pop(r['symbol'], None)
                hold['short'].pop(r['symbol'], None)
            ex_l |= {r['symbol'] for r in zero}
            ex_s |= {r['symbol'] for r in zero}

        (OUT / f'live_book_{pd.Timestamp(d).date()}.json').write_text(
            json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        last_payload = payload

        rr = dict(zip(g.symbol, g.realized_return))
        lw = [rr[s] for s in hold['long'] if np.isfinite(rr.get(s, np.nan))]
        sw = [rr[s] for s in hold['short'] if np.isfinite(rr.get(s, np.nan))]
        lret = float(np.mean(lw)) if lw else 0.0
        sret = -float(np.mean(sw)) if sw else 0.0
        if lw or sw:                      # only score weeks with labels
            equity *= 0.5 * (1 + lret) + 0.5 * (1 + sret)
            curve.append(dict(date=pd.Timestamp(d).date(), long_buf100=lret,
                              short_sf=sret, ls_deploy=0.5 * lret + 0.5 * sret))
        print(f'{pd.Timestamp(d).date()} L{len(hold["long"])} S{len(hold["short"])} '
              f'long {lret*100:+.2f}% short {sret*100:+.2f}% equity {equity:,.0f}', flush=True)

    pd.DataFrame(curve).to_csv(OUT / 'replay_curve.csv', index=False)
    state = dict(signal_date=last_payload['signal_date'],
                 long_weights={k: round(v, 6) for k, v in hold['long'].items()},
                 short_weights={k: round(v, 6) for k, v in hold['short'].items()},
                 long_cash=round(cash['long'], 6), short_cash=round(cash['short'], 6),
                 equity=round(equity, 2))
    (OUT / 'state.json').write_text(json.dumps(state, ensure_ascii=False, indent=1),
                                    encoding='utf-8')
    if a.verify:
        live = json.loads((ROOT / 'outputs' / 'live_base30' /
                           f"live_book_{last_payload['signal_date']}.json").read_text(encoding='utf-8'))
        a1 = {(r['side'], r['symbol']): r.get('lots') for r in live['book']}
        a2 = {(r['side'], r['symbol']): r.get('lots') for r in last_payload['book']}
        same = a1 == a2
        print(f'\nVERIFY {last_payload["signal_date"]}: '
              f'{"identical book (sides+symbols+lots)" if same else "MISMATCH"}')
        if not same:
            only_live = sorted(set(a1) - set(a2))
            only_replay = sorted(set(a2) - set(a1))
            diff = sorted(k for k in set(a1) & set(a2) if a1[k] != a2[k])
            print('  only live:', only_live, '\n  only replay:', only_replay)
            print('  lot diffs:', [(k, a1[k], a2[k]) for k in diff][:8])
    print('\nout ->', OUT)


if __name__ == '__main__':
    main()
