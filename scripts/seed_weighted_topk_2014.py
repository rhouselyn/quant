"""Dynamic seed-weighting vs candidate-union vs equal-weight on 2014-extended data.

Three long-only Top-20 constructions, all 10bps one-way cost on traded notional:

  A) dynamic weighted score : each week weight the 3 seeds by softmax of their PRIOR-week
     top-K excess return, form a weighted z-score for every name, long Top-20.
  B) candidate union        : candidate pool = union of the 3 seeds' top-K names; rank the
     pool by summed seed weight, long the best 20 (fill from full cross-section if <20).
  C) equal-weight ensemble  : plain mean of the 3 z-scores, long Top-N.

Sweeps A/B over K=5..20, C over N=1..20. Writes a self-contained Plotly HTML page.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import COST, perf  # noqa: E402

DATA = Path('data/sw_580_observed_features_2014/weekly.parquet')
OUT = Path('outputs/seed_weighted_topk_2014')
SEEDS = {
    's42': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014',
    's43': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s43',
    's44': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s44',
}
TEMPERATURE = 0.01  # softmax temperature on prior-week excess return (decimal weekly)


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
    for tag in SEEDS:
        p[f'rank_{tag}'] = p.groupby('date')[tag].rank(ascending=False, method='first')
    return p


def seed_topk_returns(p, K):
    """DataFrame(date, s42, s43, s44) of gross mean return for each seed's top K."""
    rows = []
    for d, g in p.groupby('date'):
        row = {'date': d}
        for tag in SEEDS:
            row[tag] = g[g[f'rank_{tag}'] <= K].r.mean(skipna=True)
        rows.append(row)
    return pd.DataFrame(rows).set_index('date')


def dynamic_weights(p, K):
    """Per-date seed weights from softmax of prior-week top-K excess return."""
    rets = seed_topk_returns(p, K)
    univ = p.groupby('date').r.mean()
    exc = rets.sub(univ, axis=0)
    dates = exc.index.tolist()
    W = pd.DataFrame(index=exc.index, columns=list(SEEDS.keys()), dtype=float)
    for i, d in enumerate(dates):
        if i == 0:
            w = {tag: 1.0 / len(SEEDS) for tag in SEEDS}
        else:
            vals = np.array([exc.loc[dates[i - 1], tag] for tag in SEEDS])
            valid = np.isfinite(vals)
            if not valid.any():
                w = {tag: 1.0 / len(SEEDS) for tag in SEEDS}
            else:
                vals = np.where(valid, vals, 0.0)
                vals = vals / TEMPERATURE
                e = np.exp(vals - vals.max())
                s = e.sum()
                w = {tag: (e[j] / s if s > 0 else 1.0 / len(SEEDS)) for j, tag in enumerate(SEEDS)}
        for tag in SEEDS:
            W.loc[d, tag] = w[tag]
    W = W.reset_index()
    W.columns = ['date'] + [f'{tag}_w' for tag in SEEDS]
    return W


def book_from_score(p, score_col, N):
    rows, prev = [], set()
    p = p.copy()
    p['rank'] = p.groupby('date')[score_col].rank(ascending=False, method='first')
    for d, g in p.groupby('date'):
        head = g[g['rank'] <= N]
        if not np.isfinite(head.r).any():
            continue
        to = (len(set(head.symbol) - prev) + len(prev - set(head.symbol))) / N if prev else 1.0
        c = to * COST / 1e4
        r_mean = head.r.mean(skipna=True)
        if not np.isfinite(r_mean):
            continue
        net = (1 - c) * (1 + r_mean) - 1
        rows.append(dict(date=d, net=net, excess=net - g.r.mean(skipna=True), to=to))
        prev = set(head.symbol)
    return pd.DataFrame(rows).set_index('date')


def _score_book(p, sel, N):
    rows, prev = [], set()
    for d, g in p.groupby('date'):
        head = sel(g)
        if head is None or not len(head):
            continue
        if not np.isfinite(head.r).any():
            continue
        to = (len(set(head.symbol) - prev) + len(prev - set(head.symbol))) / N if prev else 1.0
        c = to * COST / 1e4
        r_mean = head.r.mean(skipna=True)
        net = (1 - c) * (1 + r_mean) - 1
        rows.append(dict(date=d, net=net, excess=net - g.r.mean(skipna=True), to=to))
        prev = set(head.symbol)
    return pd.DataFrame(rows).set_index('date')


def dynamic_book(p, K, N=20):
    """Variant A: weighted z-score over full cross-section, long Top-N."""
    p = p.copy()
    p = p.merge(dynamic_weights(p, K), on='date', how='left')
    p['score'] = sum(p[tag] * p[f'{tag}_w'] for tag in SEEDS)
    return book_from_score(p, 'score', N)


def union_book(p, K, N=20):
    """Variant B: candidate pool = union of each seed's top-K; rank by summed seed weight."""
    p = p.copy()
    p = p.merge(dynamic_weights(p, K), on='date', how='left')
    p['wscore'] = sum(p[tag] * p[f'{tag}_w'] for tag in SEEDS)

    def sel(g):
        cand_score = pd.Series(0.0, index=g.index)
        in_cand = pd.Series(False, index=g.index)
        for tag in SEEDS:
            top_idx = g.index[g[f'rank_{tag}'] <= K]
            cand_score.loc[top_idx] += g.loc[top_idx, f'{tag}_w'].values
            in_cand.loc[top_idx] = True
        cand = g[in_cand].copy()
        cand['cand_score'] = cand_score[in_cand].values
        cand = cand.sort_values(['cand_score', 'wscore'], ascending=False)
        head = cand.head(N)
        if len(head) < N:
            rest = g[~g.index.isin(head.index)].sort_values('wscore', ascending=False).head(N - len(head))
            head = pd.concat([head, rest])
        return head

    return _score_book(p, sel, N)


def equal_book(p, N):
    p = p.copy()
    p['score'] = p[list(SEEDS.keys())].mean(axis=1)
    return book_from_score(p, 'score', N)


def sweep(p, fn, keys, xcol='K'):
    out = []
    for k in keys:
        b = fn(p, k)
        out.append(dict(**{xcol: k, **perf(b)}))
    return pd.DataFrame(out)


def build_html(dyn_t, uni_t, eq_t, dyn_v, uni_v, eq_v):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plotly.offline import get_plotlyjs
    plotly_js = get_plotlyjs()

    metrics = [
        ('excess_bps', '净超额 (bps/周)'),
        ('sharpe', '净 Sharpe'),
        ('maxdd', '最大回撤'),
        ('cum', '累计净收益'),
        ('annual', '年化净收益'),
        ('turnover', '平均换手率'),
    ]

    def sweep_fig(tab, xcol, color, title):
        fig = make_subplots(rows=2, cols=3, subplot_titles=[m[1] for m in metrics],
                            vertical_spacing=0.14, horizontal_spacing=0.08)
        for idx, (col, name) in enumerate(metrics, 1):
            r, c = (idx - 1) // 3 + 1, (idx - 1) % 3 + 1
            fig.add_trace(go.Scatter(x=tab[xcol], y=tab[col], mode='lines+markers',
                                     name=name, line=dict(color=color, width=2),
                                     marker=dict(size=6)), row=r, col=c)
        fig.update_layout(height=680, title_text=title, showlegend=False,
                          font=dict(family='Microsoft YaHei, SimHei, sans-serif', size=11))
        return fig

    figA = sweep_fig(dyn_t, 'K', '#43d19e', 'A) 动态种子加权（上周 Top-K 超额 softmax）· Top-20 随 K 变化')
    figB = sweep_fig(uni_t, 'K', '#ffc857', 'B) 候选并集（各种子 Top-K 并集，按权重排序）· Top-20 随 K 变化')
    figC = sweep_fig(eq_t, 'N', '#72b7ff', 'C) 等权融合（三种子 z-score 平均）· Top-N 随 N 变化')

    figD = go.Figure()
    for tab, xcol, name, col in [
        (dyn_t, 'K', 'A) 动态加权 Top-20', '#43d19e'),
        (uni_t, 'K', 'B) 候选并集 Top-20', '#ffc857'),
        (eq_t[eq_t.N >= 5], 'N', 'C) 等权融合 Top-N', '#72b7ff'),
    ]:
        figD.add_trace(go.Scatter(x=tab[xcol], y=tab.excess_bps, mode='lines+markers',
                                  name=name, line=dict(color=col, width=2)))
    figD.update_layout(height=460, title='净超额收益对比（bps/周）：三种构造 K/N = 5..20',
                       xaxis_title='K / N', yaxis_title='净超额收益 (bps/周)',
                       font=dict(family='Microsoft YaHei, SimHei, sans-serif', size=11),
                       legend=dict(orientation='h', y=1.14))

    def best(tab, xcol, split_tab):
        j = tab['sharpe'].idxmax()
        return int(tab.loc[j, xcol]), tab.loc[j]

    # validation argmax -> test read
    def pick(val_tab, test_tab, xcol):
        k = int(val_tab.loc[val_tab['sharpe'].idxmax(), xcol])
        row = test_tab[test_tab[xcol] == k].iloc[0]
        return k, row

    kA, rA = pick(dyn_v, dyn_t, 'K')
    kB, rB = pick(uni_v, uni_t, 'K')
    kC, rC = pick(eq_v, eq_t, 'N')

    bA = dyn_t.loc[dyn_t['sharpe'].idxmax()]
    bB = uni_t.loc[uni_t['sharpe'].idxmax()]
    bC = eq_t.loc[eq_t['sharpe'].idxmax()]

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>2014-extended · 种子加权 vs 候选并集 vs 等权</title>
<script>{plotly_js}</script>
<style>
body {{ font-family:'Microsoft YaHei','SimHei',sans-serif; background:#0d1117; color:#dbe8f8; margin:24px; }}
h1 {{ color:#72b7ff; }} h2 {{ color:#43d19e; margin-top:34px; }}
table {{ border-collapse:collapse; margin:10px 0; font-size:12px; }}
th,td {{ border:1px solid #22344d; padding:5px 9px; text-align:right; }}
th {{ background:#161b22; color:#72b7ff; }} tr:nth-child(even) {{ background:#161b22; }}
.summary {{ background:#161b22; padding:14px 18px; border-radius:8px; line-height:1.75; margin-bottom:20px; }}
code {{ color:#ffc857; }}
</style></head><body>
<h1>2014-extended 样本外：三种 Top-20 构造对比</h1>
<div class="summary">
<b>成本规则（三者一致）：</b>等权持有，成本 = 买入+卖出换手 / 20 × 10bps，close-to-close。<br>
<b>A 动态加权：</b>每周用各种子<b>上一周</b> Top-K 组合的超额收益（相对股票池等权均值）做 softmax，得下一周种子权重，
再对加权 z-score 全截面排序取 Top-20。<br>
<b>B 候选并集：</b>候选池 = 三种子各自 Top-K 的并集（最多 3K 只），按“种子权重求和”排序取前 20，不足 20 用全截面加权分补齐。<br>
<b>C 等权融合：</b>三种子 z-score 直接平均，取 Top-N。<br><br>
<b>样本外（test, 133 周）按净 Sharpe 最优：</b><br>
· A 动态加权 K={int(bA.K)} → Sharpe <b>{bA.sharpe:.3f}</b>，超额 {bA.excess_bps:.2f} bps/周，MDD {bA.maxdd:.2%}，换手 {bA.turnover:.2f}<br>
· B 候选并集 K={int(bB.K)} → Sharpe <b>{bB.sharpe:.3f}</b>，超额 {bB.excess_bps:.2f} bps/周，MDD {bB.maxdd:.2%}，换手 {bB.turnover:.2f}<br>
· C 等权融合 N={int(bC.N)} → Sharpe <b>{bC.sharpe:.3f}</b>，超额 {bC.excess_bps:.2f} bps/周，MDD {bC.maxdd:.2%}，换手 {bC.turnover:.2f}<br>
<b>验证集 argmax 的样本外读数：</b>A K={kA} → Sharpe {rA.sharpe:.3f}；B K={kB} → Sharpe {rB.sharpe:.3f}；C N={kC} → Sharpe {rC.sharpe:.3f}。
</div>
<h2>A) 动态种子加权 · K = 5..20</h2>
{figA.to_html(full_html=False, include_plotlyjs=False, div_id='figA')}
<h2>B) 候选并集 · K = 5..20</h2>
{figB.to_html(full_html=False, include_plotlyjs=False, div_id='figB')}
<h2>C) 等权融合 · N = 1..20</h2>
{figC.to_html(full_html=False, include_plotlyjs=False, div_id='figC')}
<h2>净超额收益对比（K/N = 5..20）</h2>
{figD.to_html(full_html=False, include_plotlyjs=False, div_id='figD')}
<h2>A 动态加权 · 明细（test）</h2>
{dyn_t.round(3).to_html(index=False, border=0)}
<h2>B 候选并集 · 明细（test）</h2>
{uni_t.round(3).to_html(index=False, border=0)}
<h2>C 等权融合 · 明细（test）</h2>
{eq_t.round(3).to_html(index=False, border=0)}
</body></html>"""
    return html


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)

    p_val = z_frame('validation_predictions.parquet')
    p_test = z_frame('predictions.parquet')
    KS = list(range(5, 21))
    NS = list(range(1, 21))

    dyn_v = sweep(p_val, lambda p, k: dynamic_book(p, k, 20), KS, 'K')
    uni_v = sweep(p_val, lambda p, k: union_book(p, k, 20), KS, 'K')
    eq_v = sweep(p_val, lambda p, n: equal_book(p, n), NS, 'N')

    dyn_t = sweep(p_test, lambda p, k: dynamic_book(p, k, 20), KS, 'K')
    uni_t = sweep(p_test, lambda p, k: union_book(p, k, 20), KS, 'K')
    eq_t = sweep(p_test, lambda p, n: equal_book(p, n), NS, 'N')

    for name, tab in [('dynamic', dyn_t), ('union', uni_t), ('equal', eq_t)]:
        tab.to_csv(OUT / f'{name}_sweep_test.csv', index=False)
    dyn_v.to_csv(OUT / 'dynamic_sweep_validation.csv', index=False)
    uni_v.to_csv(OUT / 'union_sweep_validation.csv', index=False)
    eq_v.to_csv(OUT / 'equal_sweep_validation.csv', index=False)

    (OUT / 'compare.html').write_text(build_html(dyn_t, uni_t, eq_t, dyn_v, uni_v, eq_v), encoding='utf-8')

    cols = ['excess_bps', 't', 'sharpe', 'maxdd', 'turnover']
    for name, tab in [('A dynamic', dyn_t), ('B union', uni_t), ('C equal', eq_t)]:
        print(f'\n=== {name} (test) ===')
        print(tab.round(3).to_string(index=False))
    print('\nwrote', OUT / 'compare.html')


if __name__ == '__main__':
    main()
