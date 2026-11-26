"""Top-10 long-only with 5% drawdown stop-loss vs vanilla Top-10.

Uses the 3-seed ensemble (s42/s43/s44) on 2014-extended data.
Stop-loss: track "paper" equity as if always trading Top-10; when drawdown from
peak exceeds 5%, liquidate to cash; when paper drawdown recovers to <=5%, resume.
Cost: 10bps one-way on turnover (sell-all = 10bps, buy-all = 10bps).
No look-ahead: decisions use only past equity and current week's prediction.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import COST, perf  # noqa: E402

DATA = Path('data/sw_580_observed_features_2014/weekly.parquet')
OUT = Path('outputs/top10_drawdown_stop')
SEEDS = {
    's42': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014',
    's43': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s43',
    's44': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s44',
}
N = 10
DD_THRESHOLD = 0.05  # 5%


def prep(run, fname):
    p = pd.read_parquet(Path('outputs') / run / fname)
    p = p.dropna(subset=['score']).copy()
    p['date'] = pd.to_datetime(p['date'])
    u = pd.read_parquet(DATA)
    u['date'] = pd.to_datetime(u['date'])
    u = u[u.observed == 1][['date', 'symbol', 'amount']]
    p = p.merge(u, on=['date', 'symbol'], how='left')
    p['r'] = np.expm1(p.realized_return)
    return p


def z_frame(fname):
    base = None
    for tag, run in SEEDS.items():
        p = prep(run, fname)
        p['z'] = p.groupby('date').score.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
        col = p[['date', 'symbol', 'z']].rename(columns={'z': tag})
        base = col if base is None else base.merge(col, on=['date', 'symbol'], how='inner')
    p = prep(SEEDS['s42'], fname)[['date', 'symbol', 'amount', 'r', 'realized_return']]
    p = p.merge(base, on=['date', 'symbol'], how='inner')
    p['score'] = p[list(SEEDS.keys())].mean(axis=1)
    p['rank'] = p.groupby('date').score.rank(ascending=False, method='first')
    return p


def vanilla_top10(p):
    """Vanilla Top-10 long-only, equal weight, 10bps cost on turnover."""
    rows, prev = [], set()
    for d, g in p.groupby('date'):
        head = g[g['rank'] <= N]
        if not np.isfinite(head.r).any():
            continue
        to = (len(set(head.symbol) - prev) + len(prev - set(head.symbol))) / N if prev else 1.0
        c = to * COST / 1e4
        r_mean = head.r.mean(skipna=True)
        net = (1 - c) * (1 + r_mean) - 1
        rows.append(dict(date=d, net=net, excess=net - g.r.mean(skipna=True), to=to, in_market=1))
        prev = set(head.symbol)
    return pd.DataFrame(rows).set_index('date')


def stoploss_top10(p, dd_thresh=DD_THRESHOLD):
    """Top-10 with drawdown stop-loss: liquidate when paper DD > threshold, resume when recovered."""
    rows, prev = [], set()
    paper_equity = 1.0
    peak = 1.0
    in_market = True
    for d, g in p.groupby('date'):
        head = g[g['rank'] <= N]
        if not np.isfinite(head.r).any():
            continue
        r_mean = head.r.mean(skipna=True)
        univ_mean = g.r.mean(skipna=True)
        # Update paper equity (always tracks Top-10 as if trading)
        paper_equity *= (1 + r_mean)
        peak = max(peak, paper_equity)
        dd = (paper_equity - peak) / peak
        # Decision: in or out?
        if in_market:
            if dd < -dd_thresh:
                # Liquidate
                to = 1.0  # sell all
                c = to * COST / 1e4
                net = (1 - c) * (1 + r_mean) - 1
                rows.append(dict(date=d, net=net, excess=net - univ_mean, to=to, in_market=0))
                in_market = False
                prev = set()
            else:
                # Stay in
                to = (len(set(head.symbol) - prev) + len(prev - set(head.symbol))) / N if prev else 1.0
                c = to * COST / 1e4
                net = (1 - c) * (1 + r_mean) - 1
                rows.append(dict(date=d, net=net, excess=net - univ_mean, to=to, in_market=1))
                prev = set(head.symbol)
        else:
            # In cash; check if recovered
            if dd >= -dd_thresh:
                # Resume: buy all
                to = 1.0  # buy all
                c = to * COST / 1e4
                net = (1 - c) * (1 + r_mean) - 1
                rows.append(dict(date=d, net=net, excess=net - univ_mean, to=to, in_market=1))
                in_market = True
                prev = set(head.symbol)
            else:
                # Stay in cash
                rows.append(dict(date=d, net=0.0, excess=-univ_mean, to=0.0, in_market=0))
    return pd.DataFrame(rows).set_index('date')


def build_html(vanilla, stoploss):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plotly.offline import get_plotlyjs
    plotly_js = get_plotlyjs()

    v_perf = perf(vanilla)
    s_perf = perf(stoploss)

    # Equity curves
    v_eq = (1 + vanilla.net).cumprod()
    s_eq = (1 + stoploss.net).cumprod()

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=v_eq.index, y=v_eq.values, mode='lines', name='Vanilla Top-10',
                              line=dict(color='#72b7ff', width=2)))
    fig1.add_trace(go.Scatter(x=s_eq.index, y=s_eq.values, mode='lines', name='Top-10 + 5% 止损',
                              line=dict(color='#43d19e', width=2)))
    fig1.update_layout(height=500, title='净值曲线对比', xaxis_title='日期', yaxis_title='净值',
                       font=dict(family='Microsoft YaHei, SimHei, sans-serif', size=11),
                       legend=dict(orientation='h', y=1.1))

    # In-market indicator
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=stoploss.index, y=stoploss.in_market, mode='lines',
                              fill='tozeroy', name='持仓状态 (1=持仓, 0=空仓)',
                              line=dict(color='#ffc857', width=1.5), fillcolor='rgba(255,200,87,0.3)'))
    fig2.update_layout(height=300, title='止损策略持仓状态', xaxis_title='日期', yaxis_title='状态',
                       font=dict(family='Microsoft YaHei, SimHei, sans-serif', size=11), yaxis_range=[-0.1, 1.1])

    # Drawdown
    v_dd = v_eq / v_eq.cummax() - 1
    s_dd = s_eq / s_eq.cummax() - 1
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=v_dd.index, y=v_dd.values, mode='lines', name='Vanilla Top-10 回撤',
                              line=dict(color='#72b7ff', width=1.5)))
    fig3.add_trace(go.Scatter(x=s_dd.index, y=s_dd.values, mode='lines', name='止损策略 回撤',
                              line=dict(color='#43d19e', width=1.5)))
    fig3.add_hline(y=-DD_THRESHOLD, line_dash='dash', line_color='red', annotation_text='5% 阈值')
    fig3.update_layout(height=400, title='回撤对比', xaxis_title='日期', yaxis_title='回撤',
                       font=dict(family='Microsoft YaHei, SimHei, sans-serif', size=11),
                       legend=dict(orientation='h', y=1.1))

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Top-10 止损策略对比</title>
<script>{plotly_js}</script>
<style>
body {{ font-family:'Microsoft YaHei','SimHei',sans-serif; background:#0d1117; color:#dbe8f8; margin:24px; }}
h1 {{ color:#72b7ff; }} h2 {{ color:#43d19e; margin-top:30px; }}
table {{ border-collapse:collapse; margin:12px 0; font-size:13px; }}
th,td {{ border:1px solid #22344d; padding:6px 10px; text-align:right; }}
th {{ background:#161b22; color:#72b7ff; }} tr:nth-child(even) {{ background:#161b22; }}
.summary {{ background:#161b22; padding:14px 18px; border-radius:8px; line-height:1.7; margin-bottom:20px; }}
</style></head><body>
<h1>Top-10 多头顶仓 + 5% 回撤止损 vs 普通 Top-10</h1>
<div class="summary">
<b>止损规则：</b>跟踪"纸面"净值（假设一直持仓 Top-10），当回撤超过 5% 时清仓持现金，直到纸面净值恢复到回撤 ≤5% 时重新建仓。<br>
<b>成本：</b>清仓/建仓各 10bps（单边），持仓期间按换手率计成本。<br>
<b>无未来函数：</b>每周决策仅依赖历史净值和当周预测。<br><br>
<b>样本外（test, 133 周）：</b><br>
· Vanilla Top-10：净 Sharpe <b>{v_perf['sharpe']:.3f}</b>，超额 {v_perf['excess_bps']:.2f} bps/周，MDD {v_perf['maxdd']:.2%}，累计 {v_perf['cum']:.2%}<br>
· Top-10 + 5% 止损：净 Sharpe <b>{s_perf['sharpe']:.3f}</b>，超额 {s_perf['excess_bps']:.2f} bps/周，MDD {s_perf['maxdd']:.2%}，累计 {s_perf['cum']:.2%}，空仓周数 {len(stoploss[stoploss.in_market==0])}/{len(stoploss)}
</div>
<h2>一、净值曲线</h2>
{fig1.to_html(full_html=False, include_plotlyjs=False, div_id='fig1')}
<h2>二、止损策略持仓状态</h2>
{fig2.to_html(full_html=False, include_plotlyjs=False, div_id='fig2')}
<h2>三、回撤对比</h2>
{fig3.to_html(full_html=False, include_plotlyjs=False, div_id='fig3')}
<h2>Vanilla Top-10 明细</h2>
{vanilla.round(4).to_html(index=True, border=0)}
<h2>止损策略明细</h2>
{stoploss.round(4).to_html(index=True, border=0)}
</body></html>"""
    return html


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)

    p_test = z_frame('predictions.parquet')
    vanilla = vanilla_top10(p_test)
    stoploss = stoploss_top10(p_test)

    vanilla.to_csv(OUT / 'vanilla_top10_test.csv')
    stoploss.to_csv(OUT / 'stoploss_top10_test.csv')

    (OUT / 'compare.html').write_text(build_html(vanilla, stoploss), encoding='utf-8')

    print('\n=== Vanilla Top-10 (test) ===')
    print(perf(vanilla))
    print('\n=== Top-10 + 5% 止损 (test) ===')
    print(perf(stoploss))
    print(f'空仓周数: {len(stoploss[stoploss.in_market==0])}/{len(stoploss)}')
    print('wrote', OUT / 'compare.html')


if __name__ == '__main__':
    main()
