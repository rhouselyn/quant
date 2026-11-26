"""Top-5 pure-long with a portfolio-level take-profit at +30%, on the 3-seed
fused lambda=1 score. Compared against the plain weekly-rebalanced Top-5.

Rule (agreed with user): equal-weight Top-5, weekly close-to-close, one-way cost
10bps on traded notional. Track cumulative NET return since the current cycle
started; when it reaches +30% at a weekly close, the whole book is liquidated
at that close, the following week is held in cash, and positions are rebuilt
from the top of the ranking at that close. Two variants are computed:

  A  original      weekly rebalance, no take-profit
  B  tp-gap        take-profit, liquidate at trigger close, flat one week, rebuild
  C  tp-immediate  take-profit, liquidate and rebuild at the same close (no flat week)

No training; replays the saved fused predictions.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_ensemble import fused_frame  # noqa: E402

OUT = Path('outputs/topn5_takeprofit')
SPLITS = {'validation': 'validation_predictions.parquet', 'test': 'predictions.parquet'}
N = 5
COST = 10.0       # bps one-way
TP = 0.30         # take-profit threshold, cumulative net


def to_cost(prev, end):
    if not prev:
        return COST if end else 0.0
    if not end:
        return COST
    return (len(end - prev) + len(prev - end)) / N * COST


def backtest(df, tp=TP, gap=True):
    by_date = {d: g for d, g in df.groupby('date')}
    dates = sorted(by_date)
    prev, cash, cycle_eq = set(), False, 1.0
    rows, triggers = [], []
    for d in dates:
        g = by_date[d]
        gross = g.loc[g.symbol.isin(prev), 'r'].dropna().mean() if prev else 0.0
        if not np.isfinite(gross):
            gross = 0.0
        top = list(g.sort_values('rank').symbol.head(N))
        hit = bool(tp is not None and not cash and prev
                   and cycle_eq * (1 + gross) >= 1 + tp)
        if hit:
            triggers.append(d)
            end = set(top) if not gap else set()
            cash = bool(gap)
            cost = 2 * COST if not gap else COST
            cycle_eq = 1.0
        elif cash:
            end, cash, cost = set(top), False, COST
        else:
            end, cost = set(top), to_cost(prev, set(top))
        net = (1 - cost / 1e4) * (1 + gross) - 1
        rows.append(dict(date=d, gross=gross, net=net, to=cost / COST,
                         invested=bool(prev), trigger=hit))
        cycle_eq *= (1 + net)
        prev = end
    b = pd.DataFrame(rows).set_index('date')
    ew = df.groupby('date').r.mean()
    b['ew'] = b.index.map(ew)
    b['excess'] = b['net'] - b['ew']
    return b, triggers


def metrics(b, triggers):
    x = b['net']
    eq = (1 + x).cumprod()
    mu, sd = x.mean(), x.std(ddof=1)
    return dict(
        weeks=len(x), cum=eq.iloc[-1] - 1,
        annual=(1 + mu) ** 52 - 1, sharpe=mu / sd * np.sqrt(52),
        t=mu / (sd / np.sqrt(len(x))), maxdd=(eq / eq.cummax() - 1).min(),
        net_bps=1e4 * mu, excess_bps=1e4 * b['excess'].mean(),
        turnover=b['to'].mean(), win=(x > 0).mean() * 100,
        invested=b['invested'].mean() * 100, triggers=len(triggers))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    ARMS = [('A 原策略 Top5（每周调仓）', dict(tp=None)),
            ('B Top5+止盈30%（清仓空一周后重建）', dict(tp=TP, gap=True)),
            ('C Top5+止盈30%（当周直接重建）', dict(tp=TP, gap=False))]
    COLORS = {'A 原策略 Top5（每周调仓）': '#72b7ff',
              'B Top5+止盈30%（清仓空一周后重建）': '#43d19e',
              'C Top5+止盈30%（当周直接重建）': '#ffc857'}

    data, mets = {}, {}
    for split, fname in SPLITS.items():
        df = fused_frame(fname)
        for name, kw in ARMS:
            b, trig = backtest(df, **kw)
            data[(split, name)] = b
            mets[(split, name)] = metrics(b, trig)
    tab = pd.DataFrame(mets).T
    tab.index.names = ['split', 'arm']
    tab.to_csv(OUT / 'metrics.csv')
    for (split, name), b in data.items():
        b.to_csv(OUT / f'{split}_{name[0]}.csv')

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.62, 0.38],
                        subplot_titles=('Top-5 净值（test，扣单边10bps）', '回撤'))
    for name, _ in ARMS:
        b = data[('test', name)]
        eq = (1 + b['net']).cumprod()
        fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name=name,
                                 line=dict(color=COLORS[name], width=2.4 if name[0] == 'B' else 1.6)),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=b.index, y=(eq / eq.cummax() - 1).values,
                                 line=dict(color=COLORS[name], width=1.2),
                                 showlegend=False), row=2, col=1)
        for d in b.index[b['trigger']]:
            fig.add_trace(go.Scatter(x=[d], y=[eq.loc[d]], mode='markers',
                                     marker=dict(color='crimson', size=9, symbol='triangle-down'),
                                     name='止盈触发' if name[0] == 'B' else None,
                                     showlegend=name[0] == 'B'),
                          row=1, col=1)
    ew = (1 + data[('test', 'A 原策略 Top5（每周调仓）')]['ew']).cumprod()
    fig.add_trace(go.Scatter(x=ew.index, y=ew.values, name='580等权基准',
                             line=dict(color='#8899aa', width=1.4, dash='dash')), row=1, col=1)
    fig.update_layout(template='plotly_dark', height=780, hovermode='x unified',
                      title='纯多头 Top-5 策略对比：原策略 vs 组合级止盈30%')
    fig.update_yaxes(title_text='净值', row=1, col=1)
    fig.update_yaxes(title_text='回撤', tickformat='.0%', row=2, col=1)

    def table(split):
        sub = tab.loc[split]
        head = ['累计净收益', '年化', 'Sharpe', '最大回撤', '净超额bps/周', '周胜率%', '换手', '持仓周%', '止盈次数']
        body = ''
        for arm in sub.index:
            r = sub.loc[arm]
            cells = [f"{r['cum']*100:.1f}%", f"{r['annual']*100:.1f}%", f"{r['sharpe']:.2f}",
                     f"{r['maxdd']*100:.1f}%", f"{r['excess_bps']:+.1f}", f"{r['win']:.0f}%",
                     f"{r['turnover']:.2f}", f"{r['invested']:.0f}%", f"{int(r['triggers'])}"]
            body += '<tr>' + f'<td class="arm">{arm}</td>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>'
        return f'<h3>{split}（{int(sub.iloc[0]["weeks"])} 周）</h3><table><thead><tr><th>策略</th>' + \
               ''.join(f'<th>{h}</th>' for h in head) + f'</tr></thead><tbody>{body}</tbody></table>'

    fig_html = fig.to_html(full_html=False, include_plotlyjs=True)
    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Top-5 止盈对比</title><style>
body{{background:#0f1620;color:#dbe8f8;font-family:'Microsoft YaHei',system-ui,sans-serif;margin:0;padding:22px}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:#8ba0bd;font-size:13px;margin-bottom:16px}}
table{{border-collapse:collapse;margin:10px 0 22px;font-size:13px}}
th,td{{border:1px solid #22344d;padding:7px 12px;text-align:right}} th{{background:#16212f;color:#9fb7d6}}
td.arm{{text-align:left;color:#cfe0f5}} h3{{font-size:15px;color:#9fd3ff;margin:18px 0 0}}
.note{{background:#16212f;border:1px solid #22344d;border-radius:8px;padding:12px 16px;font-size:13px;line-height:1.7;color:#a9bed8}}
b{{color:#43d19e}}
</style></head><body>
<h1>纯多头 Top-5 策略对比</h1>
<div class="sub">底层分数：三种子融合 λ=1 · 每周等权 Top-5 · 单边成本 10bps · 收盘到收盘 · 止盈阈值＝组合累计净收益 +30%</div>
{fig_html}
{table('test')}
{table('validation')}
<div class="note">
规则：累计净收益（自本轮建仓起复利）在周收盘达到 +30% 时清仓全部持仓；
<b>B</b> 为清仓后空仓一周、于下一周收盘按榜首重建，<b>C</b> 为触发当周收盘直接按榜首重建（无空仓周）。
红色三角＝止盈触发点（对应策略 B）。样本外优先看 test。
</div>
</body></html>"""
    (OUT / 'compare.html').write_text(html, encoding='utf-8')

    print(tab.round(4).to_string())
    print('\nwrote', OUT / 'compare.html', 'and', OUT / 'metrics.csv')


if __name__ == '__main__':
    main()
