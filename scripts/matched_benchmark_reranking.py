"""Re-rank every trained arm on a benchmark the book could actually have held.

`metrics.json` reports Top-20 net excess against the equal-weight 580 universe.  That
benchmark ignores where the head sits in the liquidity distribution, and the head sits
far into the thin tail, so the raw figure mixes selection skill with a factor any rule
reading this week's amount could capture.

The matched benchmark is a portfolio formed at the decision date: take the head's own
amount-decile mix for that week and hold each decile equal-weighted.  Its weights use
only information already realised at entry, so the comparison has no look-ahead.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOP_N, COST, NDEC = 20, 10.0, 10
ROOT = Path('outputs')
ARMS = {
    'lambda1_s42': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1',
    'lambda1_s43': 'real_hierarchical_580_h5_15ep_lambda1_s43',
    'lambda1_s44': 'real_hierarchical_580_h5_15ep_lambda1_s44',
    'lambda0p3_frozen': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda0p3',
    'lambda1_trainable': 'real_hierarchical_580_h5_15ep_lambda1',
    'stick0p3': 'real_hierarchical_580_h5_15ep_lambda1_stick0p3',
    'stick1': 'real_hierarchical_580_h5_15ep_lambda1_stick1',
    'stick1_cap': 'real_hierarchical_580_h5_15ep_lambda1_stick1_cap',
    'stick3_cap_zone': 'real_hierarchical_580_h5_15ep_lambda1_stick3_cap_zone',
    'head20': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_head20',
    'head50': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_head50',
    'lambda0_frozen': 'real_hierarchical_580_h5_15ep_gatefrozen0',
    'baseline': 'real_hierarchical_580_h5_15ep',
    'indhead': 'real_hierarchical_580_h5_15ep_indhead',
    'gatelr20': 'real_hierarchical_580_h5_15ep_gatelr20',
    'indneg': 'real_hierarchical_580_h5_15ep_indneg',
}


def weeks_of(pred, universe):
    """Per-week head/bottom excess, the matched benchmark, and turnover."""
    pred = pred.dropna(subset=['score', 'realized_return']).copy()
    pred['date'] = pd.to_datetime(pred['date'])
    universe = universe.copy()
    universe['date'] = pd.to_datetime(universe['date'])
    uni = universe[universe.observed == 1][['date', 'symbol', 'amount', 'target']]
    pred = pred.merge(uni, on=['date', 'symbol'], how='left')
    pred['pct'] = pred.groupby('date').amount.rank(pct=True)
    pred['dec'] = np.ceil(pred.pct * NDEC).clip(1, NDEC)
    pred['rank'] = pred.groupby('date').score.rank(ascending=False, method='first')
    pred['rankb'] = pred.groupby('date').score.rank(ascending=True, method='first')
    # Match long_only_backtest: aggregate SIMPLE returns, cost applied multiplicatively.
    # Averaging logs instead leaves a Jensen term of ~0.5*(var_universe - var_head),
    # which is 1-13bps per week depending on how dispersed the head is.
    pred['r'] = np.expm1(pred.realized_return)
    rows, prev_h, prev_b = [], set(), set()
    for d, g in pred.groupby('date'):
        head, bot = g[g['rank'] <= TOP_N], g[g['rankb'] <= TOP_N]
        mix = head.dec.value_counts(normalize=True).reindex(range(1, NDEC + 1)).fillna(0)
        bmean = g.groupby('dec').r.mean().reindex(range(1, NDEC + 1))
        if bmean.isna().any():
            continue
        nh = (len(set(head.symbol) - prev_h) + len(prev_h - set(head.symbol))) / TOP_N if prev_h else 1.0
        nb = (len(set(bot.symbol) - prev_b) + len(prev_b - set(bot.symbol))) / TOP_N if prev_b else 1.0
        hg, bg, mg = head.r.mean(), g.r.mean(), (bmean * mix).sum()
        # Charge the head its own rebalancing cost; the reference portfolio is held at
        # its decision-date weights, so l_all must reproduce metrics.json excess_mean.
        net = lambda w, c: ((1 - c * COST / 1e4) * (1 + w) - 1) * 1e4
        rows.append(dict(
            date=d,
            l_all=net(hg, nh) - bg * 1e4,
            l_match=net(hg, nh) - mg * 1e4,
            s_short=mg * 1e4 - net(bot.r.mean(), nb),
            thin_half=100 * (head.pct < .5).mean(), thin_decile=100 * (head.pct < .1).mean(),
            turnover=nh, n_head=len(head)))
        prev_h, prev_b = set(head.symbol), set(bot.symbol)
    return pd.DataFrame(rows).set_index('date')


def main():
    uni = pd.read_parquet(Path('data/sw_580_observed_features/weekly.parquet'))
    out, series = [], {}
    for arm, run in ARMS.items():
        f = ROOT / run / 'predictions.parquet'
        if not f.exists():
            out.append(dict(arm=arm, note='no test predictions'))
            continue
        w = weeks_of(pd.read_parquet(f), uni)
        j = json.loads((ROOT / run / 'metrics.json').read_text(encoding='utf-8'))
        e = j['long_only']
        r = dict(arm=arm, split='test', weeks=len(w), best_epoch=j['best_epoch'],
                 engine_excess=round(e['excess_mean'] * 1e4, 1),
                 book_gross=None)
        for col in ['l_all', 'l_match', 's_short']:
            x = w[col]
            r[col] = round(x.mean(), 1)
            r[col + '_t'] = round(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), 2)
        r.update(thin_half=round(w.thin_half.mean(), 1), thin_decile=round(w.thin_decile.mean(), 1),
                 turnover=round(w.turnover.mean(), 3),
                 retained=round(100 * w.l_match.mean() / w.l_all.mean(), 0) if w.l_all.mean() > 0 else np.nan)
        out.append(r)
        series[arm] = w.l_match
        (ROOT / 'attribution').mkdir(exist_ok=True)
    pd.set_option('display.width', 260)
    df = pd.DataFrame(out)
    cols = [c for c in ['arm', 'best_epoch', 'engine_excess', 'l_all', 'l_all_t',
                        'l_match', 'l_match_t', 'retained', 'thin_half', 'turnover', 's_short', 's_short_t', 'note'] if c in df.columns]
    print(df.sort_values('l_match', ascending=False)[cols].to_string(index=False))
    pd.DataFrame(series).to_csv(ROOT / 'attribution' / 'matched_excess_test.csv')
    print('\nwrote', ROOT / 'attribution' / 'matched_excess_test.csv')

    print('\n=== paired weekly, lambda1_s42 vs every other arm (matched basis) ===')
    ref = series.get('lambda1_s42')
    if ref is not None:
        for other in [k for k in series if k != 'lambda1_s42']:
            d = (ref - series[other]).dropna()
            if len(d) < 10:
                continue
            print('%-18s %+6.1f bps  t=%+5.2f  n=%d' % (other, d.mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), len(d)))


if __name__ == '__main__':
    main()
