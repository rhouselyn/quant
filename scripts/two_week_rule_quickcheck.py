"""Quick, training-free checks of the two-week intersection rule.

Variants (all equal-weight 20 names, 10bps, 1-week realised returns):
  1. baseline        : top20 of score(t)
  2. shifted_2pred   : holdings ∩ topK(score(t)) ∩ topK(score(t+1)), hold t+1 -> t+2.
                       Both scores are known at t+1, so there is no look-ahead.
  3. oracle_2week    : holdings ∩ topK(r1(t)) ∩ topK(r2(t)), hold t -> t+1.
                       Perfect foresight of next 1w and next 2w returns = upper bound.
  4. oracle_1week    : top20 of r1(t), perfect 1-week foresight, reference ceiling.

Run: python scripts/two_week_rule_quickcheck.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.long_only import long_only_backtest, performance

RUN = Path('outputs/real_hierarchical_580_path30_2004_train0418_val1821_ens3')
CACHE = Path('data/sw_580_observed_features_2004_fri_path30/weekly.parquet')
OUT = Path('outputs/two_week_rule_quickcheck')
TOP_N = 20
COST_BPS = 10.0
PPY = 52


def simulate(sig1, sig2, ret, top_n=TOP_N, width=100, cost_bps=COST_BPS,
             use_holdings=True, use_week2=True, offset=0):
    dates = list(sig1.index)[offset:]
    in1 = sig1.rank(axis=1, ascending=False, method='first') <= width
    in2 = sig2.rank(axis=1, ascending=False, method='first') <= width
    holdings, prev_w, prev_bench, rows = set(), {}, {}, []
    for d in dates:
        if not np.isfinite(ret.loc[d].to_numpy(dtype=float)).any():
            continue
        cand = set(holdings) if use_holdings else set(sig1.columns)
        cand &= set(sig1.columns[in1.loc[d].to_numpy()])
        if use_week2:
            cand &= set(sig1.columns[in2.loc[d].to_numpy()])
        retain = len(cand)
        order = sig1.loc[d].sort_values(ascending=False)
        picked = sorted(cand, key=lambda s: (-sig1.at[d, s], s))[:top_n]
        if len(picked) < top_n:
            picked += [s for s in order.index if s not in picked][:top_n - len(picked)]
        simple = np.expm1(ret.loc[d].to_numpy(dtype=float))
        returns = {s: (float(v) if np.isfinite(v) else 0.) for s, v in zip(ret.columns, simple)}
        target = {s: 1.0 / len(picked) for s in picked}

        def step(tgt, prev):
            names = set(tgt) | set(prev)
            turn = sum(abs(tgt.get(s, 0.) - prev.get(s, 0.)) for s in names)
            gross = sum(w * returns.get(s, 0.) for s, w in tgt.items())
            net = (1 - turn * cost_bps / 1e4) * (1 + gross) - 1
            drift = {s: w * (1 + returns.get(s, 0.)) / (1 + gross) for s, w in tgt.items()}
            return gross, net, turn, drift

        gross, net, turnover, prev_w = step(target, prev_w)
        _, bench, _, prev_bench = step({s: 1.0 / len(ret.columns) for s in ret.columns}, prev_bench)
        rows.append(dict(date=d, long_gross_return=gross, long_net_return=net,
                         benchmark_net_return=bench, long_turnover=turnover,
                         long_holdings=len(picked), retained=retain))
        holdings = set(picked)
    curve = pd.DataFrame(rows)
    curve['long_net_equity'] = (1 + curve.long_net_return).cumprod()
    curve['long_relative_equity'] = curve.long_net_equity / (1 + curve.benchmark_net_return).cumprod()
    return curve


def summarize(curve, label):
    net = performance(curve.long_net_return, PPY)
    bench = performance(curve.benchmark_net_return, PPY)
    excess = curve.long_net_return - curve.benchmark_net_return
    dd = net['max_drawdown']
    return dict(label=label, periods=len(curve),
                net_annualized=net['annualized_return'], net_sharpe=net['sharpe'],
                net_max_drawdown=dd,
                net_calmar=net['annualized_return'] / abs(dd) if dd else np.nan,
                relative_return=float(curve.long_relative_equity.iloc[-1] - 1),
                weekly_win_rate=float((excess > 0).mean()),
                mean_turnover=float(curve.long_turnover.mean()),
                mean_retained=float(curve.retained.mean()) if 'retained' in curve else np.nan,
                share_weeks_filled=float((curve.retained < TOP_N).mean()) if 'retained' in curve else np.nan)


def main():
    pred = pd.read_parquet(RUN / 'predictions.parquet')
    s = pred.pivot(index='date', columns='symbol', values='score').sort_index()
    r1 = pred.pivot(index='date', columns='symbol', values='realized_return').sort_index()
    s = s.reindex(sorted(s.columns), axis=1)
    r1 = r1.reindex(index=s.index, columns=s.columns)

    panel = pd.read_parquet(CACHE, columns=['date', 'symbol', 'close'])
    panel['date'] = pd.to_datetime(panel['date']).astype(str)
    close = panel.pivot(index='date', columns='symbol', values='close').reindex(index=s.index, columns=s.columns)
    r2 = np.log(close.shift(-2) / close)

    base_curve, base_metrics = long_only_backtest(
        pred, TOP_N, COST_BPS, PPY)

    rows, curves = [summarize(base_curve, 'baseline_top20_score(t)')], {'baseline': base_curve}
    for w in (20, 30, 50, 80, 100, 150):
        c = simulate(s.shift(1), s, r1, width=w, offset=1)
        rows.append(summarize(c, f'shifted 2pred: hold∩top{w}(t)∩top{w}(t+1)'))
        curves[f'shifted_w{w}'] = c
    for w in (50, 100, 150):
        c = simulate(s.shift(1), s, r1, width=w, offset=1, use_holdings=False)
        rows.append(summarize(c, f'shifted fresh: top{w}(t)∩top{w}(t+1)'))
    for w in (20, 50, 100, 150):
        c = simulate(r1, r2, r1, width=w, offset=0)
        rows.append(summarize(c, f'ORACLE 2week: hold∩top{w}(r1)∩top{w}(r2)'))
    c = simulate(r1, r2, r1, width=TOP_N, offset=0, use_week2=False)
    rows.append(summarize(c, 'ORACLE 1week: top20(r1)'))

    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / 'sweep.csv', index=False)
    for k, c in curves.items():
        c.to_csv(OUT / f'curve_{k}.csv', index=False)
    (OUT / 'metrics.json').write_text(json.dumps(dict(
        run=str(RUN), rule=dict(top_n=TOP_N, cost_bps=COST_BPS, periods_per_year=PPY),
        rows=rows, baseline_original=base_metrics), indent=2, ensure_ascii=False), encoding='utf-8')

    pd.set_option('display.width', 300)
    print(table.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'\nweeks={len(base_curve)}  saved -> {OUT}')


if __name__ == '__main__':
    main()
