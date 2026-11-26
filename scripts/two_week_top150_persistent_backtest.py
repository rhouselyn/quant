"""Two-week persistent Top-150 intersection long-only backtest.

Rule (per user):
  candidates = current holdings ∩ Top150(next week) ∩ Top150(week after)
  if < 20 names, fill from next week's score ranking (descending).
  hold 20 equal-weight, 10bps cost, weekly rebalance.

Assumption: the model at week t outputs scores for both t+1 and t+2. Saved
weekly predictions only cover t+1, so the t+2 score is proxied by the model
score computed at t+1 (one-week information lead). This is a what-if test of
the selection rule, not a tradable walk-forward result.

Run: python scripts/two_week_top150_persistent_backtest.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.long_only import long_only_backtest, performance

RUN = Path('outputs/real_hierarchical_580_path30_2004_train0418_val1821_ens3')
OUT = Path('outputs/real_hierarchical_580_path30_2004_train0418_val1821_ens3_two_week_persistent')
TOP_N = 20
WIDTH = 150
COST_BPS = 10.0
PERIODS_PER_YEAR = 52


def load_matrices(run):
    pred = pd.read_parquet(run / 'predictions.parquet')
    score = pred.pivot(index='date', columns='symbol', values='score').sort_index()
    score = score.reindex(sorted(score.columns), axis=1)
    ret = pred.pivot(index='date', columns='symbol', values='realized_return').sort_index()
    ret = ret.reindex(score.columns, axis=1).reindex(score.index)
    return pred, score, ret


def simulate(score, ret, top_n=TOP_N, width=WIDTH, cost_bps=COST_BPS, use_holdings=True,
             two_week=True):
    dates = list(score.index)
    ranks = score.rank(axis=1, ascending=False, method='first')
    in_top = ranks <= width
    holdings, prev_w, prev_bench = set(), {}, {}
    rows = []
    for i, date in enumerate(dates[:-1]):
        nxt = dates[i + 1]
        if not np.isfinite(ret.loc[date].to_numpy(dtype=float)).any():
            continue
        both = set(holdings) if use_holdings else set(ranks.columns)
        both &= set(ranks.columns[in_top.loc[date].to_numpy()])
        if two_week:
            both &= set(ranks.columns[in_top.loc[nxt].to_numpy()])
        retain = len(both)
        order = ranks.loc[date].sort_values()
        picked = sorted(both, key=lambda s: (ranks.at[date, s], s))[:top_n]
        if len(picked) < top_n:
            picked += [s for s in order.index if s not in picked][:top_n - len(picked)]
        simple = np.expm1(ret.loc[date].to_numpy(dtype=float))
        returns = {s: (float(r) if np.isfinite(r) else 0.)
                   for s, r in zip(ret.columns, simple)}
        target = {s: 1.0 / len(picked) for s in picked}

        def step(tgt, prev):
            buys = sum(max(tgt.get(s, 0.) - prev.get(s, 0.), 0.)
                       for s in set(tgt) | set(prev))
            sells = sum(max(prev.get(s, 0.) - tgt.get(s, 0.), 0.)
                        for s in set(tgt) | set(prev))
            turn = buys + sells
            gross = sum(w * returns.get(s, 0.) for s, w in tgt.items())
            net = (1 - turn * cost_bps / 1e4) * (1 + gross) - 1
            drift = {s: w * (1 + returns.get(s, 0.)) / (1 + gross)
                     for s, w in tgt.items()}
            return gross, net, turn, drift

        gross, net, turnover, prev_w = step(target, prev_w)
        bench_w = {s: 1.0 / len(ret.columns) for s in ret.columns}
        _, bench, _, prev_bench = step(bench_w, prev_bench)
        rows.append(dict(date=date, long_gross_return=gross, long_net_return=net,
                         benchmark_net_return=bench, long_turnover=turnover,
                         long_holdings=len(picked), retained=retain))
        holdings = set(picked)
    curve = pd.DataFrame(rows)
    curve['long_net_equity'] = (1 + curve.long_net_return).cumprod()
    curve['benchmark_net_equity'] = (1 + curve.benchmark_net_return).cumprod()
    curve['long_relative_equity'] = (curve.long_net_equity / curve.benchmark_net_equity)
    return curve


def summarize(curve, label):
    net = performance(curve.long_net_return, PERIODS_PER_YEAR)
    gross = performance(curve.long_gross_return, PERIODS_PER_YEAR)
    bench = performance(curve.benchmark_net_return, PERIODS_PER_YEAR)
    excess = curve.long_net_return - curve.benchmark_net_return
    out = dict(
        label=label, periods=len(curve),
        start=str(curve.date.iloc[0]), end=str(curve.date.iloc[-1]),
        net_annualized=net['annualized_return'], net_sharpe=net['sharpe'],
        net_max_drawdown=net['max_drawdown'], net_total_return=net['total_return'],
        net_calmar=net['annualized_return'] / abs(net['max_drawdown']) if net['max_drawdown'] else np.nan,
        gross_annualized=gross['annualized_return'], gross_sharpe=gross['sharpe'],
        gross_max_drawdown=gross['max_drawdown'],
        benchmark_annualized=bench['annualized_return'], benchmark_sharpe=bench['sharpe'],
        benchmark_max_drawdown=bench['max_drawdown'],
        relative_return=float(curve.long_relative_equity.iloc[-1] - 1),
        excess_mean=float(excess.mean()),
        weekly_win_rate=float((excess > 0).mean()),
        mean_turnover=float(curve.long_turnover.mean()),
        mean_holdings=float(curve.long_holdings.mean()),
    )
    if 'retained' in curve:
        out['mean_retained_before_fill'] = float(curve.retained.mean())
        out['share_weeks_filled'] = float((curve.retained < TOP_N).mean())
    return out, net


def main():
    pred, score, ret = load_matrices(RUN)
    curve = simulate(score, ret)
    # Baseline Top20 on exactly the same weeks (same dates, same cost).
    base_pred = pred[pred.date.isin(set(curve.date))]
    base_curve, base_metrics = long_only_backtest(base_pred, TOP_N, COST_BPS, PERIODS_PER_YEAR)

    new_sum, _ = summarize(curve, 'two_week_persistent')
    base_sum, _ = summarize(base_curve, 'weekly_top20_baseline')
    table = pd.DataFrame([base_sum, new_sum])
    cols = ['label', 'periods', 'net_annualized', 'net_sharpe', 'net_max_drawdown',
            'net_calmar', 'gross_annualized', 'gross_max_drawdown', 'benchmark_annualized',
            'benchmark_max_drawdown', 'relative_return', 'excess_mean', 'weekly_win_rate',
            'mean_turnover', 'mean_retained_before_fill', 'share_weeks_filled']
    table = table[[c for c in cols if c in table.columns]]

    OUT.mkdir(parents=True, exist_ok=True)
    curve.to_csv(OUT / 'curve.csv', index=False)
    (OUT / 'metrics.json').write_text(json.dumps(
        dict(run=str(RUN), rule=dict(top_n=TOP_N, width=WIDTH, cost_bps=COST_BPS,
                                     second_week_score='score at t+1 (proxy, assumes 2-week model)'),
             two_week={k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                       for k, v in new_sum.items()},
             baseline={k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                       for k, v in base_sum.items()},
             baseline_original=base_metrics),
        indent=2, ensure_ascii=False), encoding='utf-8')

    pd.set_option('display.width', 260)
    print(table.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'\nweeks={len(curve)}  saved -> {OUT}')

    sweep = []
    for w in (20, 30, 50, 80, 100, 150):
        c = simulate(score, ret, width=w)
        s, _ = summarize(c, f'holdings∩top{w}∩top{w}')
        sweep.append(s)
    fresh = simulate(score, ret, width=WIDTH, use_holdings=False)
    s, _ = summarize(fresh, 'fresh top150∩top150')
    sweep.append(s)
    one_week = []
    for w in (20, 30, 50, 80, 100, 150):
        c = simulate(score, ret, width=w, two_week=False)
        s, _ = summarize(c, f'1wk sticky top{w}')
        one_week.append(s)
    sweep.extend(one_week)
    sweep = pd.DataFrame(sweep)
    sweep = sweep[['label', 'net_annualized', 'net_sharpe', 'net_max_drawdown',
                   'net_calmar', 'relative_return', 'weekly_win_rate',
                   'mean_turnover', 'mean_retained_before_fill', 'share_weeks_filled']]
    sweep.to_csv(OUT / 'sweep.csv', index=False)
    print('\n' + sweep.to_string(index=False, float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    main()
