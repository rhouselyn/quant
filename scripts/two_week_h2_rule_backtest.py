"""Two-horizon rule: t+1 and t+2 scores both known at t.

  candidates = current holdings ∩ TopK(score_t+1) ∩ TopK(score_t+2)
  fill shortfall from next week's (t+1) ranking, hold 20 equal weight.

score_t+1 comes from the existing 1-week ensemble run; score_t+2 comes from the
quickly trained 2-week-target model (features at t only, so no look-ahead).
Realised P&L always uses the 1-week return t -> t+1.

Run: python scripts/two_week_h2_rule_backtest.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.long_only import long_only_backtest, performance

RUN1 = Path('outputs/real_hierarchical_580_path30_2004_train0418_val1821_ens3')
RUN2 = Path('outputs/real_hierarchical_580_path30_2004_h2_quick')
CACHE = Path('data/sw_580_observed_features_2004_fri_path30/weekly.parquet')
OUT = Path('outputs/two_week_h2_rule_backtest')
TOP_N = 20
COST_BPS = 10.0
PERIODS_PER_YEAR = 52


def score_matrix(run):
    pred = pd.read_parquet(run / 'predictions.parquet')
    m = pred.pivot(index='date', columns='symbol', values='score').sort_index()
    return m.reindex(sorted(m.columns), axis=1)


def return_matrices(run):
    pred = pd.read_parquet(run / 'predictions.parquet')
    r1 = pred.pivot(index='date', columns='symbol', values='realized_return')
    return r1


def simulate(s1, s2, ret, top_n=TOP_N, width=100, cost_bps=COST_BPS,
             use_holdings=True, two_week=True):
    dates = list(s1.index)
    in1 = s1.rank(axis=1, ascending=False, method='first') <= width
    in2 = s2.rank(axis=1, ascending=False, method='first') <= width
    holdings, prev_w, prev_bench = set(), {}, {}
    rows = []
    for i, date in enumerate(dates[:-1]):
        if not np.isfinite(ret.loc[date].to_numpy(dtype=float)).any():
            continue
        cand = set(holdings) if use_holdings else set(s1.columns)
        cand &= set(s1.columns[in1.loc[date].to_numpy()])
        if two_week:
            cand &= set(s1.columns[in2.loc[date].to_numpy()])
        retain = len(cand)
        order = s1.loc[date].sort_values(ascending=False)
        picked = sorted(cand, key=lambda s: (-s1.at[date, s], s))[:top_n]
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
    curve['long_relative_equity'] = curve.long_net_equity / curve.benchmark_net_equity
    return curve


def summarize(curve, label):
    net = performance(curve.long_net_return, PERIODS_PER_YEAR)
    bench = performance(curve.benchmark_net_return, PERIODS_PER_YEAR)
    excess = curve.long_net_return - curve.benchmark_net_return
    return dict(
        label=label, periods=len(curve), start=str(curve.date.iloc[0]), end=str(curve.date.iloc[-1]),
        net_annualized=net['annualized_return'], net_sharpe=net['sharpe'],
        net_max_drawdown=net['max_drawdown'], net_total_return=net['total_return'],
        net_calmar=(net['annualized_return'] / abs(net['max_drawdown'])) if net['max_drawdown'] else np.nan,
        benchmark_annualized=bench['annualized_return'], benchmark_sharpe=bench['sharpe'],
        benchmark_max_drawdown=bench['max_drawdown'],
        relative_return=float(curve.long_relative_equity.iloc[-1] - 1),
        weekly_win_rate=float((excess > 0).mean()),
        mean_turnover=float(curve.long_turnover.mean()),
        mean_retained_before_fill=float(curve.retained.mean()),
        share_weeks_filled=float((curve.retained < TOP_N).mean()),
    )


def rank_ic_rows(score, ret):
    ics = []
    for d in score.index:
        a, b = score.loc[d], ret.loc[d]
        ok = a.notna() & b.notna()
        ics.append(a[ok].corr(b[ok], method='spearman') if ok.sum() > 10 else np.nan)
    return float(np.nanmean(ics))


def main():
    s1, s2 = score_matrix(RUN1), score_matrix(RUN2)
    r1 = return_matrices(RUN1)
    dates = s1.index.intersection(s2.index)
    cols = s1.columns.intersection(s2.columns)
    s1, s2 = s1.loc[dates, cols], s2.loc[dates, cols]
    r1 = r1.reindex(index=dates, columns=cols)

    # Diagnostic: 2-week target IC from the cache close (no look-ahead in score).
    panel = pd.read_parquet(CACHE, columns=['date', 'symbol', 'close'])
    panel['date'] = pd.to_datetime(panel['date']).astype(str)
    close = panel.pivot(index='date', columns='symbol', values='close').reindex(index=dates, columns=cols)
    r2 = np.log(close.shift(-2) / close)

    diag = dict(
        ic_s1_vs_r1=rank_ic_rows(s1, r1),
        ic_s2_vs_r1=rank_ic_rows(s2, r1),
        ic_s2_vs_r2=rank_ic_rows(s2, r2),
    )

    curve = simulate(s1, s2, r1, width=100)
    base_pred = pd.read_parquet(RUN1 / 'predictions.parquet')
    base_curve, base_metrics = long_only_backtest(
        base_pred[base_pred.date.isin(set(curve.date))], TOP_N, COST_BPS, PERIODS_PER_YEAR)

    table = [summarize(base_curve, 'weekly_top20_baseline'), summarize(curve, 'h2_rule_top100')]
    cols_out = ['label', 'periods', 'net_annualized', 'net_sharpe', 'net_max_drawdown',
                'net_calmar', 'relative_return', 'weekly_win_rate', 'mean_turnover',
                'mean_retained_before_fill', 'share_weeks_filled']
    main_table = pd.DataFrame(table)[cols_out]

    sweep = []
    for w in (20, 30, 50, 80, 100, 150):
        s = summarize(simulate(s1, s2, r1, width=w), f'h2: holdings∩top{w}(t+1)∩top{w}(t+2)')
        s['width'] = w
        s['variant'] = 'two_week'
        sweep.append(s)
    for w in (30, 50, 80, 100, 150):
        s = summarize(simulate(s1, s2, r1, width=w, use_holdings=False), f'h2 fresh: top{w}∩top{w}')
        s['width'] = w
        s['variant'] = 'fresh_two_week'
        sweep.append(s)
    for w in (30, 50, 80, 100, 150):
        s = summarize(simulate(s1, s2, r1, width=w, two_week=False), f'1wk sticky top{w}')
        s['width'] = w
        s['variant'] = 'one_week'
        sweep.append(s)

    OUT.mkdir(parents=True, exist_ok=True)
    curve.to_csv(OUT / 'curve.csv', index=False)
    pd.DataFrame(sweep).to_csv(OUT / 'sweep.csv', index=False)
    (OUT / 'metrics.json').write_text(json.dumps(dict(
        run_t1=str(RUN1), run_t2=str(RUN2), rule=dict(top_n=TOP_N, cost_bps=COST_BPS,
                                                      second_week_score='2-week-target model, features at t'),
        diagnostics=diag, main={k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                for k, v in table[1].items()},
        baseline={k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                  for k, v in table[0].items()},
        baseline_original=base_metrics), indent=2, ensure_ascii=False), encoding='utf-8')

    pd.set_option('display.width', 260)
    print('diagnostics:', json.dumps({k: round(v, 4) for k, v in diag.items()}))
    print(main_table.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print('\n' + pd.DataFrame(sweep)[cols_out + ['variant', 'width']].to_string(
        index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'\nweeks={len(curve)}  saved -> {OUT}')


if __name__ == '__main__':
    main()
