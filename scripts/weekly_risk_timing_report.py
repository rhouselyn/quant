"""生成首批实验的对比展示报告（波动预测 / 新架构 / 逐年三腿 / 与基线对比）。

    python scripts/weekly_risk_timing_report.py

只读 outputs/weekly_risk_timing/ 下已有产物与冻结分数，产出
outputs/weekly_risk_timing/comparison/{report.html,*.csv}。
本脚本只做描述性展示，不重新看数做决策、不改任何晋级结论。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import weekly_risk_timing as W  # noqa: E402

BASE = W.OUT
OUT = BASE / 'comparison'
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / 'outputs' / 'weekly_risk_timing'

C = dict(long='#d64545', short='#2e9e6b', combo='#2563eb', top40='#f59e0b',
         a0='#7c3aed', rv='#111827', v0='#9ca3af', v1='#2563eb', v2='#d64545',
         nd0='#9ca3af', nd1='#2563eb', nd2='#d64545', freq='#6b7280')
INK, GRID, BG = '#1f2937', '#e5e7eb', '#ffffff'


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def fmt_pct(x, d=2):
    return '—' if x is None or not np.isfinite(x) else f'{x * 100:.{d}f}%'


def fmt_num(x, d=2):
    return '—' if x is None or not np.isfinite(x) else f'{x:.{d}f}'


def svg_lines(series, xs, title, ylabel, colors=None, width=900, height=300,
              ymin=None, ymax=None, logy=False):
    """纯 SVG 折线图；series 为 {名称: 数值序列}，NaN 断开。"""
    colors = colors or {}
    pad_l, pad_r, pad_t, pad_b = 62, 18, 34, 40
    iw, ih = width - pad_l - pad_r, height - pad_t - pad_b
    vals = [v for s in series.values() for v in s if np.isfinite(v)]
    if not vals:
        return '<p>无有效数据</p>'
    lo = float(np.min(vals)) if ymin is None else ymin
    hi = float(np.max(vals)) if ymax is None else ymax
    if logy:
        pos = [v for v in vals if v > 0]
        lo = max(min(pos), 1e-8) if pos else 1e-8
        def ymap(v):
            return pad_t + ih - (math.log10(max(v, lo)) - math.log10(lo)) / \
                max(math.log10(max(hi, lo * 1.01)) - math.log10(lo), 1e-9) * ih
        ticks = np.logspace(math.log10(lo), math.log10(max(hi, lo * 1.01)), 5)
    else:
        span = max(hi - lo, 1e-12)
        lo, hi = lo - .06 * span, hi + .06 * span
        def ymap(v):
            return pad_t + ih - (v - lo) / (hi - lo) * ih
        ticks = np.linspace(lo, hi, 5)
    n = len(xs)
    def xmap(i):
        return pad_l + (i / max(n - 1, 1)) * iw
    p = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
         f'style="width:100%;height:auto;background:{BG}">',
         f'<text x="{pad_l}" y="20" font-size="14" font-weight="600" fill="{INK}">{esc(title)}</text>']
    for t in ticks:
        y = ymap(float(t))
        p.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
        lab = f'{t:.4g}' if (logy or abs(t) < .02) else f'{t:.3f}'
        p.append(f'<text x="{pad_l - 7}" y="{y + 4:.1f}" font-size="10" fill="#6b7280" '
                 f'text-anchor="end">{lab}</text>')
    for i in range(0, n, max(1, n // 6)):
        x = xmap(i)
        lab = str(xs[i])[:7] if not isinstance(xs[i], (pd.Timestamp,)) else str(xs[i].date())[:7]
        p.append(f'<text x="{x:.1f}" y="{height - 14}" font-size="10" fill="#6b7280" '
                 f'text-anchor="middle">{esc(lab)}</text>')
    for name, s in series.items():
        col = colors.get(name, '#374151')
        seg, started = [], False
        for i, v in enumerate(s):
            if np.isfinite(v):
                seg.append(f'{"M" if not started else "L"}{xmap(i):.1f},{ymap(float(v)):.1f}')
                started = True
            else:
                started = False
        if seg:
            p.append(f'<path d="{" ".join(seg)}" fill="none" stroke="{col}" '
                     f'stroke-width="1.8" stroke-linejoin="round"/>')
    lx = pad_l + 6
    for name in series:
        col = colors.get(name, '#374151')
        p.append(f'<rect x="{lx}" y="{pad_t + 4}" width="10" height="3" fill="{col}"/>')
        p.append(f'<text x="{lx + 14}" y="{pad_t + 9}" font-size="10" fill="{INK}">{esc(name)}</text>')
        lx += 22 + len(name) * 8
    p.append(f'<text x="10" y="{pad_t + ih / 2}" font-size="10" fill="#6b7280" '
             f'transform="rotate(-90 10 {pad_t + ih / 2})" text-anchor="middle">{esc(ylabel)}</text>')
    p.append('</svg>')
    return ''.join(p)


def svg_grouped_bars(years, groups, title, ylabel, colors=None, width=900, height=310):
    colors = colors or {}
    pad_l, pad_r, pad_t, pad_b = 62, 18, 34, 40
    iw, ih = width - pad_l - pad_r, height - pad_t - pad_b
    vals = [v for s in groups.values() for v in s if np.isfinite(v)]
    if not vals:
        return '<p>无有效数据</p>'
    lo, hi = min(0., min(vals)), max(0., max(vals))
    span = max(hi - lo, 1e-9)
    lo, hi = lo - .08 * span, hi + .08 * span
    def ymap(v):
        return pad_t + ih - (v - lo) / (hi - lo) * ih
    gw = iw / len(years)
    bw = gw / (len(groups) + 1.2)
    p = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
         f'style="width:100%;height:auto;background:{BG}">',
         f'<text x="{pad_l}" y="20" font-size="14" font-weight="600" fill="{INK}">{esc(title)}</text>']
    for t in np.linspace(lo, hi, 5):
        y = ymap(float(t))
        p.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
                 f'stroke="{GRID}"/>')
        p.append(f'<text x="{pad_l - 7}" y="{y + 4:.1f}" font-size="10" fill="#6b7280" '
                 f'text-anchor="end">{t * 100:.1f}%</text>')
    zero = ymap(0.)
    for gi, year in enumerate(years):
        x0 = pad_l + gi * gw
        p.append(f'<text x="{x0 + gw / 2:.1f}" y="{height - 14}" font-size="11" '
                 f'fill="#6b7280" text-anchor="middle">{esc(year)}</text>')
        for si, (name, s) in enumerate(groups.items()):
            v = s[gi]
            if not np.isfinite(v):
                continue
            x = x0 + (si + .6) * bw
            y = ymap(v)
            col = colors.get(name, '#374151')
            p.append(f'<rect x="{x:.1f}" y="{min(y, zero):.1f}" width="{bw * .82:.1f}" '
                     f'height="{abs(y - zero):.1f}" fill="{col}" rx="1"/>')
    lx = pad_l + 6
    for name in groups:
        col = colors.get(name, '#374151')
        p.append(f'<rect x="{lx}" y="{pad_t + 2}" width="10" height="8" fill="{col}"/>')
        p.append(f'<text x="{lx + 14}" y="{pad_t + 11}" font-size="10" fill="{INK}">{esc(name)}</text>')
        lx += 26 + len(name) * 9
    p.append(f'<text x="10" y="{pad_t + ih / 2}" font-size="10" fill="#6b7280" '
             f'transform="rotate(-90 10 {pad_t + ih / 2})" text-anchor="middle">{esc(ylabel)}</text>')
    p.append('</svg>')
    return ''.join(p)


def table(headers, rows, cls=''):
    h = ''.join(f'<th>{esc(x)}</th>' for x in headers)
    body = ''
    for row in rows:
        body += '<tr>' + ''.join(f'<td>{x}</td>' for x in row) + '</tr>'
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


def year_stats(g):
    r = g.net.to_numpy(float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return dict(n=len(r), ret=np.nan, ann=np.nan, sharpe=np.nan, mdd=np.nan,
                    vol=np.nan, turnover=np.nan, worst10=np.nan)
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1., eq])[1:]
    sd = float(np.std(r, ddof=1))
    tail = np.sort(r)[:max(1, math.ceil(.1 * len(r)))]
    return dict(n=len(r), ret=float(eq[-1] - 1),
                ann=float(eq[-1] ** (52 / len(r)) - 1),
                sharpe=float(np.mean(r) / sd * np.sqrt(52)) if sd > 1e-12 else np.nan,
                mdd=float(np.min(eq / peak - 1)), vol=float(sd * np.sqrt(52)),
                turnover=float(g.turnover.mean()), worst10=float(tail.mean()))


# ------------------------------------------------------------------ 1. 逐年三腿
def build_books():
    scores = W.scores_frame()
    spec = [('纯多 Top-20（基线）', 20, 0., 'long'),
            ('纯空 Bottom-20（代理）', 20, 1., 'short'),
            ('多空 50/50（代理）', 20, .5, 'combo'),
            ('Top-40（固定风控）', 40, 0., 'top40')]
    books, weekly = {}, {}
    for label, n, sf, key in spec:
        w, _, _ = W.book_replay(scores, n, 1.0, 10., False, short_frac=sf,
                                short_n=20, label=label)
        w['anchor'] = pd.to_datetime(w.anchor)
        w = w.set_index('anchor').sort_index()
        books[key] = w
        weekly[key] = w.net
    return books, weekly


def yearly_legs(books):
    rows = []
    for key, w in books.items():
        for y, g in w.groupby(w.index.year):
            s = year_stats(g)
            rows.append(dict(year=int(y), leg=key, **s))
    df = pd.DataFrame(rows)
    base = df[df.leg == 'long'].set_index('year')['ret']
    df['vs_baseline_pp'] = df.apply(
        lambda r: (r.ret - base.get(r.year, np.nan)) * 100, axis=1)
    df.to_csv(OUT / 'yearly_legs.csv', index=False, encoding='utf-8')
    return df


# ------------------------------------------------------------------ 2. 波动预测
def volatility_data():
    vp = pd.read_csv(RES / 'v' / 'market_predictions.csv', parse_dates=['anchor'])
    vp = vp.set_index('anchor')
    dev = vp.loc['2020-01-01':'2020-12-31'].copy()
    vm = json.loads((RES / 'v' / 'metrics.json').read_text(encoding='utf-8'))
    rows = []
    for k, v in vm['comparisons'].items():
        rows.append(dict(comparison=k, weeks=v.get('weeks'),
                         qlike_cand=v.get('mean_candidate'), qlike_ctrl=v.get('mean_control'),
                         improve_pct=v.get('improve_pct'), nw_t=v.get('nw_t'),
                         pass_=v.get('pass_'), status=v.get('status', ''),
                         note=v.get('reason', '')))
    pd.DataFrame(rows).to_csv(OUT / 'volatility_gate.csv', index=False, encoding='utf-8')
    # 风险分档：按 V2 预测分 5 档，看实现波动与下周市场收益（检查是否只识别上涨）
    dev = dev[np.isfinite(dev.rv) & np.isfinite(dev.v2)].copy()
    if len(dev) >= 10:
        dev['bin'] = pd.qcut(dev.v2.rank(method='first'), 5, labels=False)
        mkt = pd.read_csv(RES / 'd' / 'predictions.csv', parse_dates=['anchor']).set_index('anchor')
        bins = []
        for b, g in dev.groupby('bin'):
            ix = g.index
            bins.append(dict(bin=int(b) + 1, weeks=len(g),
                             mean_pred_rv=float(g.v2.mean()),
                             mean_realized_rv=float(g.rv.mean()),
                             mean_realized_vol=float(np.sqrt(g.rv.mean())),
                             mean_market_return_bps=float(mkt.M.reindex(ix).mean() * 1e4)
                             if 'M' in mkt else np.nan))
        pd.DataFrame(bins).to_csv(OUT / 'volatility_bins.csv', index=False, encoding='utf-8')
    else:
        bins = []
    # 逐年 QLIKE（V0 朴素逐时预测，全日历描述性展示）
    yr = []
    for y, g in vp.groupby(vp.index.year):
        g = g[np.isfinite(g.rv) & np.isfinite(g.v0_ewma)]
        if len(g) < 20:
            continue
        q0 = W.qlike(g.rv.to_numpy(), g.v0_ewma.to_numpy(), 1e-8)
        q1 = W.qlike(g.rv.to_numpy(), g.v1.to_numpy(), 1e-8) if g.v1.notna().sum() > 20 else None
        yr.append(dict(year=int(y), weeks=len(g),
                       qlike_v0_ewma=float(q0.mean()),
                       qlike_v1_har=float(q1.mean()) if q1 is not None else np.nan,
                       mean_realized_rv=float(g.rv.mean())))
    pd.DataFrame(yr).to_csv(OUT / 'volatility_yearly.csv', index=False, encoding='utf-8')
    return dev, vm, bins, yr


# ------------------------------------------------------------------ 3. 新架构
def architecture_data():
    nd = pd.read_csv(RES / 'nd' / 'predictions.csv', parse_dates=['date']).set_index('date')
    nm = json.loads((RES / 'nd' / 'metrics.json').read_text(encoding='utf-8'))
    freq = nd.up.loc[nd.index < '2020-01-01'].mean()
    rows = []
    for y, g in nd.groupby(nd.index.year):
        rec = dict(year=int(y), weeks=len(g), role='样本内（头部拟合）' if y < 2020 else '开发窗（样本外）',
                   hist_freq_brier=float(np.mean((freq - g.up) ** 2)))
        for k, col in [('nd0_log', 'nd0_log'), ('nd1_up', 'nd1_up'), ('nd2_up', 'nd2_up')]:
            rec[k + '_brier'] = float(np.mean((g[col] - g.up) ** 2)) if g[col].notna().all() else np.nan
            rec[k + '_hit'] = float(np.mean((g[col] > .5) == (g.up > .5))) if g[col].notna().all() else np.nan
        for k, col in [('nd0_ridge', 'nd0_ridge'), ('nd1_spread', 'nd1_spread_bps'),
                       ('nd2_spread', 'nd2_spread_bps')]:
            err = (g[col] / 1e4 - g.spread_bps / 1e4) if 'spread' in col else \
                  (g[col] - g.spread_bps / 1e4)
            rec[k + '_mse'] = float(np.mean(err ** 2)) if err.notna().sum() >= 20 else np.nan
        rows.append(rec)
    ydf = pd.DataFrame(rows)
    ydf.to_csv(OUT / 'architecture_yearly.csv', index=False, encoding='utf-8')
    return nd, nm, ydf


# ------------------------------------------------------------------ 4. 2020 与基线配对
def baseline_comparison(books):
    a0 = pd.read_csv(RES / 'a0' / 'paired_weekly.csv', parse_dates=['anchor'])
    a0 = a0[(a0.arm == 'risk') & (a0.cost_bps == 10.)].set_index('anchor')
    rows = []
    for label, cand in [('A0 八成仓风险规则', a0.net_cand)]:
        ctrl = a0.net_full
        ix = cand.index.intersection(ctrl.index)
        ps = W.paired_stats(cand.loc[ix], ctrl.loc[ix], ix, (8, 4, 13), 5000, 42)
        rows.append(dict(arm=label, weeks=ps['weeks'], mean_bps=ps['mean_bps'],
                         nw_t=ps['nw_t'], ci8_lo=ps['ci8_bps'][0], ci8_hi=ps['ci8_bps'][1],
                         half1_bps=ps['half1_bps'], half2_bps=ps['half2_bps'],
                         cand_ann=ps['candidate']['ann'], base_ann=ps['control']['ann'],
                         cand_mdd=ps['candidate']['mdd'], base_mdd=ps['control']['mdd']))
    for label, key in [('Top-40 固定风控', 'top40'), ('多空 50/50 代理', 'combo'),
                       ('纯空 Bottom-20 代理', 'short')]:
        c = books[key].net
        b = books['long'].net
        ix = c.index.intersection(b.index)
        ix = ix[(ix >= '2020-01-01') & (ix <= '2020-12-31')]
        ps = W.paired_stats(c.loc[ix], b.loc[ix], ix, (8, 4, 13), 5000, 42)
        rows.append(dict(arm=label, weeks=ps['weeks'], mean_bps=ps['mean_bps'],
                         nw_t=ps['nw_t'], ci8_lo=ps['ci8_bps'][0], ci8_hi=ps['ci8_bps'][1],
                         half1_bps=ps['half1_bps'], half2_bps=ps['half2_bps'],
                         cand_ann=ps['candidate']['ann'], base_ann=ps['control']['ann'],
                         cand_mdd=ps['candidate']['mdd'], base_mdd=ps['control']['mdd']))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'baseline_paired_2020.csv', index=False, encoding='utf-8')
    return a0, df


# ------------------------------------------------------------------ 报告
def main():
    books, weekly = build_books()
    ydf = yearly_legs(books)
    dev, vm, bins, vyr = volatility_data()
    nd, nm, ndy = architecture_data()
    a0, paired = baseline_comparison(books)

    years = sorted(ydf.year.unique())
    labels = {'long': '纯多 Top-20（基线）', 'short': '纯空 Bottom-20（代理）',
              'combo': '多空 50/50（代理）', 'top40': 'Top-40（固定风控）'}
    yr_ret = {labels[k]: [float(ydf[(ydf.year == y) & (ydf.leg == k)].ret.iloc[0])
                          if len(ydf[(ydf.year == y) & (ydf.leg == k)]) else np.nan
                          for y in years] for k in labels}
    chart_yearly = svg_grouped_bars([str(y) for y in years], yr_ret,
                                    '逐年三腿区间净收益（与基线逐年对照）', '区间净收益',
                                    colors={labels[k]: C[k] for k in labels})

    eq = {}
    for k in ('long', 'short', 'combo', 'top40'):
        eq[labels[k]] = (1 + weekly[k]).cumprod().to_numpy(float)
    eq_idx = weekly['long'].index
    chart_equity = svg_lines(eq, list(eq_idx), '三腿累计净值（2018–2026 完整日历，含假期记平周）',
                             '净值（起点 1）', colors={labels[k]: C[k] for k in labels})
    # 2020 基线配对净值
    eq20 = {}
    b20 = books['long'].net.loc['2020-01-01':'2020-12-31']
    common = b20.index.intersection(a0.index)
    b20 = b20.loc[common]
    eq20['固定满仓基线'] = (1 + b20).cumprod().to_numpy(float)
    eq20['A0 八成仓规则'] = (1 + a0.net_cand.reindex(common)).cumprod().to_numpy(float)
    eq20['多空 50/50 代理'] = (1 + books['combo'].net.reindex(common)).cumprod().to_numpy(float)
    chart_2020 = svg_lines(eq20, list(b20.index), '2020 开发窗：候选与固定满仓基线的净值',
                           '净值（起点 1）',
                           colors={'固定满仓基线': C['long'], 'A0 八成仓规则': C['a0'],
                                   '多空 50/50 代理': C['combo']})

    # 波动预测折线（按已实现方差尺度，统一为年化波动更直观）
    def to_vol(s):
        return np.sqrt(np.clip(np.asarray(s, float), 0, None) * 52)
    vser = {
        '已实现（周度年化）': to_vol(dev.rv),
        'V0 日度 EWMA': to_vol(dev.v0_ewma),
        'V1 日度 HAR': to_vol(dev.v1),
        'V2 +下行方差': to_vol(dev.v2),
    }
    chart_vol = svg_lines(vser, list(dev.index),
                          '2020 开发窗：下一持有周波动预测 vs 已实现（换算成年化波动）',
                          '年化波动（√周方差×√52）',
                          colors={'已实现（周度年化）': C['rv'], 'V0 日度 EWMA': C['v0'],
                                  'V1 日度 HAR': C['v1'], 'V2 +下行方差': C['v2']})
    chart_bins = svg_lines(
        {'平均预测 RV': [b['mean_pred_rv'] for b in bins],
         '平均实现 RV': [b['mean_realized_rv'] for b in bins]},
        [f"第{b['bin']}档" for b in bins],
        'V2 风险五分位：预测与实际（第 1 档被 2020 尾部周击穿，分档不单调）',
        '周实现方差',
        colors={'平均预测 RV': C['v1'], '平均实现 RV': C['rv']})

    # 新架构概率折线（2020）
    n20 = nd.loc['2020-01-01':'2020-12-31']
    pser = {'ND0 市场逻辑回归': n20.nd0_log.to_numpy(float),
            'ND1 市场 MLP': n20.nd1_up.to_numpy(float),
            'ND2 +冻结截面摘要': n20.nd2_up.to_numpy(float),
            '历史上涨频率': np.full(len(n20), float(nd.up.loc[nd.index < '2020-01-01'].mean()))}
    chart_nd = svg_lines(pser, list(n20.index), '2020 开发窗：新架构输出的上涨概率（实际涨=1／跌=0 未叠加）',
                         '上涨概率', colors={'ND0 市场逻辑回归': C['nd0'],
                                           'ND1 市场 MLP': C['nd1'],
                                           'ND2 +冻结截面摘要': C['nd2'],
                                           '历史上涨频率': C['freq']}, ymin=0., ymax=1.)

    # ---- 表格
    vrows = []
    for k, v in vm['comparisons'].items():
        if k.startswith(('V', 'PORT')):
            vrows.append([esc(k), v.get('weeks', '—'), fmt_num(v.get('mean_control'), 4),
                          fmt_num(v.get('mean_candidate'), 4),
                          f"{v.get('improve_pct', float('nan')):.1f}%",
                          fmt_num(v.get('nw_t')),
                          '通过' if v.get('pass_') else ('诊断级' if v.get('status') else '未过')])
    t_vol = table(['比较（候选 vs 对照）', '有效周', '对照 QLIKE', '候选 QLIKE',
                   '相对改善', '配对 NW5 t', '门'], vrows)
    vbin_rows = [[b['bin'], b['weeks'], fmt_num(b['mean_pred_rv'], 5),
                  fmt_num(b['mean_realized_rv'], 5), fmt_pct(b['mean_realized_vol']),
                  fmt_num(b['mean_market_return_bps'], 1)] for b in bins]
    t_vbin = table(['V2 预测风险五分位', '周数', '平均预测 RV', '平均实现 RV',
                    '平均实现波动(周)', '当周市场收益(bps)'], vbin_rows)

    yleg_rows = []
    for y in years:
        for k, lab in labels.items():
            r = ydf[(ydf.year == y) & (ydf.leg == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            role = '校准' if y <= 2019 else ('开发窗' if y == 2020 else '已读历史（仅描述）')
            yleg_rows.append([y, role, lab, r.n, fmt_pct(r.ret), fmt_pct(r.ann),
                              fmt_num(r.sharpe), fmt_pct(r.mdd), fmt_num(r.turnover),
                              f'{r.vs_baseline_pp:+.2f}'])
    t_yleg = table(['年份', '证据等级', '组合腿', '周数', '区间净收益', '年化',
                    '夏普', '最大回撤', '平均换手', '相对基线(pp)'], yleg_rows)

    nd_rows = []
    for k, lab in [('ND0_market_logistic', 'ND0 市场逻辑回归（方向）'),
                   ('ND1_market_mlp_up', 'ND1 市场 MLP（方向）'),
                   ('ND2_frozen_embedding_up', 'ND2 +冻结截面摘要（方向）'),
                   ('ND0_market_ridge_spread', 'ND0 市场岭回归（差收益）'),
                   ('ND1_market_mlp_spread', 'ND1 市场 MLP（差收益）'),
                   ('ND2_frozen_embedding_spread', 'ND2 +冻结截面摘要（差收益）')]:
        v = nm['results'][k]
        nd_rows.append([lab, v.get('weeks', '—'),
                        fmt_num(v.get('brier', v.get('mse'))),
                        fmt_num(v.get('brier_base', v.get('mse_base'))),
                        f"{v.get('brier_skill_pct', v.get('mse_skill_pct', float('nan'))):.2f}%",
                        fmt_num(v.get('hit')),
                        '通过' if v.get('pass_') else '未过'])
    t_nd = table(['臂', '有效周', '候选损失', '朴素对照损失', '技能',
                  '方向命中', '预测门'], nd_rows)
    ndyr_rows = []
    for _, r in ndy.iterrows():
        ndyr_rows.append([int(r.year), r.role, r.weeks,
                          fmt_num(r.hist_freq_brier, 4), fmt_num(r.nd0_log_brier, 4),
                          fmt_num(r.nd1_up_brier, 4), fmt_num(r.nd2_up_brier, 4),
                          fmt_pct(r.nd1_up_hit, 1), fmt_pct(r.nd2_up_hit, 1)])
    t_ndyr = table(['年份', '角色', '周数', '历史频率 Brier', 'ND0 Brier',
                    'ND1 Brier', 'ND2 Brier', 'ND1 命中', 'ND2 命中'], ndyr_rows)

    pair_rows = []
    for _, r in paired.iterrows():
        pair_rows.append([esc(r.arm), int(r.weeks), f'{r.mean_bps:+.2f}',
                          fmt_num(r.nw_t), f'[{r.ci8_lo:.1f}, {r.ci8_hi:.1f}]',
                          f'{r.half1_bps:+.1f} / {r.half2_bps:+.1f}',
                          fmt_pct(r.cand_ann), fmt_pct(r.base_ann)])
    t_pair = table(['候选（对照＝固定满仓基线）', '周数', '净差(bps/周)', 'NW5 t',
                    '95% 块自助区间', '上/下半年(bps)', '候选年化', '基线年化'], pair_rows)

    acc = nm['acceptance']
    t_acc = table(['接线自检项', '读数'], [
        ['股票次序随机置换后周度输出最大差', f"{acc['permutation_invariance_max_abs']:.2e}"],
        ['掩码股票排除后与子集重算最大差', f"{acc['masked_stocks_excluded_max_abs']:.2e}"],
        ['关闭头部时冻结 checkpoint 分数差', str(acc['scores_vs_frozen_max_abs'])],
        ['冻结时间塔是否可训练', str(acc['frozen_tower_requires_grad'])],
        ['冻结表征梯度是否为空', str(acc['temporal_grad_is_none'])],
        ['ND2 相对 ND1 的 Brier 改善', f"{nm['results']['ND2_vs_ND1_up']['brier_improve_pct']:.2f}%"],
        ['ND2 相对 ND1 的差收益 MSE 改善',
         f"{nm['results']['ND2_vs_ND1_spread']['mse_improve_pct']:.2f}%"],
    ])

    html = f'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>周频风险 / 新架构 / 逐年三腿与基线对比</title>
<style>
:root{{color-scheme:light}}
*{{box-sizing:border-box}}
body{{margin:0;background:#f7f8fa;color:{INK};
 font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;line-height:1.6}}
.wrap{{max-width:1080px;margin:0 auto;padding:28px 22px 60px}}
h1{{font-size:24px;margin:0 0 6px}} h2{{font-size:19px;margin:34px 0 10px;
 border-left:4px solid {C['combo']};padding-left:10px}}
h3{{font-size:15px;margin:22px 0 8px;color:#374151}}
.sub{{color:#6b7280;font-size:13px;margin-bottom:18px}}
.card{{background:{BG};border:1px solid #e8eaee;border-radius:10px;padding:18px 20px;
 margin:14px 0;box-shadow:0 1px 2px rgba(0,0,0,.03)}}
.warn{{background:#fff8ed;border:1px solid #f6d9a8;border-radius:8px;padding:12px 16px;
 font-size:13px;color:#7c4a10;margin:14px 0}}
.note{{font-size:12.5px;color:#6b7280;margin:8px 0 0}}
table{{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:8px}}
th,td{{padding:7px 9px;border-bottom:1px solid #eef0f3;text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}} th{{background:#f3f5f8;font-weight:600;color:#374151}}
tr:hover td{{background:#fafbfc}}
.kpi{{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}}
.kpi div{{flex:1;min-width:150px;background:#fff;border:1px solid #e8eaee;border-radius:8px;padding:12px 14px}}
.kpi b{{display:block;font-size:20px;color:{C['combo']}}} .kpi span{{font-size:12px;color:#6b7280}}
code{{background:#f1f3f6;padding:1px 5px;border-radius:4px;font-size:12px}}
</style></head><body><div class="wrap">
<h1>波动预测 · 新架构 · 逐年三腿 · 与基线对比</h1>
<div class="sub">生成于 2026-11-11 · 数据源：<code>outputs/weekly_risk_timing/</code> ·
项目 Python：<code>/c/Users/14815/anaconda3/python.exe scripts/weekly_risk_timing_report.py</code></div>
<div class="warn"><b>读图前必看：</b>本页是<b>描述性展示</b>，不重新看数做决策、不改变任何晋级结论。
① 模型级判定只有 <b>2020 固定开发窗</b>；2018–2019 是校准/拟合窗（样本内），
2021–2026 是<b>已读历史、仅作年度展示</b>，不构成新证据。
② 无中证 1000 指数可核验日线开盘，市场标签是 580 只固定池等权代理（当前池回溯、不可直接交易）。
③ 无真实券源与借券费，<b>所有空腿与多空读数都是代理</b>，不是可执行纯空。
④ 旧 <code>best.pt</code> 选轮看过 2018–2020 整段验证，新架构结果只作接线与机制诊断。
⑤ 完整日历含假期记平周（新账本 450 周，旧账本 431 周）。</div>

<div class="kpi">
<div><b>23.1%</b><span>V1 日度 HAR 相对日度 EWMA 的 QLIKE 改善（2020，过 2% 门）</span></div>
<div><b>+1.68 bps/周</b><span>A0 八成仓规则相对满仓基线（2020，未过经济门）</span></div>
<div><b>−2.26%</b><span>新架构加冻结截面摘要后的方向 Brier 变化（变差）</span></div>
<div><b>0 / 13</b><span>达到替换基准条件的臂数</span></div>
</div>

<h2>1. 波动预测效果</h2>
<div class="card">{chart_vol}
<div class="note">纵轴把周度已实现方差与预测方差换算成年化波动，便于看幅度；
预测值在决策时点只用过去数据，标签在退出开盘才成熟。2020 有 50 个有效交易周。</div></div>
<div class="card"><h3>预测门：同一有效周上的平均 QLIKE（越低越好，门＝相对改善 ≥2%）</h3>
{t_vol}
<div class="note">QLIKE＝RV/v − log(RV/v) − 1，RV 与 v 下界 1e−8。
组合 RV_L 路径覆盖 48/52＝92.3% 低于 95% 门 → 组合风险读数标数据阻塞；
V3 两腿协方差用整窗估计（含未来信息）只作量级诊断；
RS_minus 的 99.7% 改善对下界处置极敏感，不作技能证据。</div></div>
<div class="card"><h3>V2 预测风险五分位：预测高的周是否真的更波动</h3>
{chart_bins}
{t_vbin}
<div class="note"><b>关键发现（解释了 A0 为什么没用）：分档不单调。</b>
最低风险第 1 档的平均实现 RV 是 {fmt_num(bins[0]['mean_realized_rv'], 5)}，
反而高于最高风险第 5 档的 {fmt_num(bins[-1]['mean_realized_rv'], 5)}；
第 1 档实现/预测比 {bins[0]['mean_realized_rv'] / bins[0]['mean_pred_rv']:.2f} 倍，
2020 的尾部周落在了预测最低档。第 4 档（次高风险）当周市场收益
+{bins[3]['mean_market_return_bps']:.0f} bps，是明显上涨周 —— 按最高档降仓会
「在急跌后错过反弹」。最高五分位召回：V1 =
{vm['comparisons']['V1_vs_V0_EWMA'].get('highest_quintile_recall', float('nan')):.2f}、
V2 = {vm['comparisons']['V2_vs_V1'].get('highest_quintile_recall', float('nan')):.2f}
（随机基准 0.20），有信号但不强。<b>QLIKE 平均改善主要来自平滑预测不犯大错，
不是准确识别高风险周</b>，所以转成八成仓规则后没有净经济价值。</div></div>
<div class="card"><h3>逐年 QLIKE（V0 朴素逐时预测覆盖全日历，仅描述性）</h3>
{table(['年份','有效周','V0 EWMA QLIKE','V1 HAR QLIKE','平均实现 RV'],
       [[r['year'], r['weeks'], fmt_num(r['qlike_v0_ewma'],4), fmt_num(r['qlike_v1_har'],4),
         fmt_num(r['mean_realized_rv'],5)] for r in vyr])}
<div class="note">V1 只在 2018–2020 生成逐时预测（首批不读 2021–2026 的模型输出），
其余年份留空而非补值。</div></div>

<h2>2. 第 9 节新方向网络效果</h2>
<div class="card">{chart_nd}
<div class="note">结构：冻结的股票时间塔 <code>encode→[B,N,128]</code>，经 LayerNorm→Linear(128,8)→GELU
按可评分掩码池化成 16 维截面摘要，与市场向量拼接后接 32 维融合层和周度预测头。
每个锚点只计一次方向损失；2018–2019 拟合、2020 评估。</div></div>
<div class="card"><h3>预测损失（2020 开发窗；方向看 Brier、差收益看 MSE）</h3>
{t_nd}
<div class="note">对照：方向＝历史上涨频率；差收益＝滚动均值。
ND1 差收益头过 2% 预测门，但短腿是代理、D3 线性差收益为负技能，未接仓位、未进 A1。</div></div>
<div class="card"><h3>逐年（含样本内，仅看数值变化不用于判定）</h3>
{t_ndyr}</div>
<div class="card"><h3>接线自检与增量结论</h3>{t_acc}
<div class="note">结论：接线全部正确，但<b>冻结截面摘要没有提供方向或差收益增量</b>，
按 §9.2 的条件门不启动联合微调（N-D3）。要有晋级资格需重训只在 2018 前股票标签上
训练的固定轮 checkpoint，并加同折等规模控制臂。</div></div>

<h2>3. 逐年多空与两腿分别（与基线对照）</h2>
<div class="card">{chart_yearly}
<div class="note">基线＝固定满仓 Top-20 纯多（红）。纯空＝Bottom-20 做空代理（绿），
多空＝50/50 同名义组合（蓝），Top-40＝固定风控变体（橙）。
颜色遵循 A 股习惯：正收益红、负收益绿是柱体正负方向，系列色见各图图例。</div></div>
<div class="card">{chart_equity}
<div class="note">按周简单收益复利，10 bps/单边，假期无已实现收益周记平；
不是自然日账本，也不含借券费与真实券源约束。</div></div>
<div class="card"><h3>逐年明细：三腿分别的收益/风险/换手，以及相对基线的差</h3>
{t_yleg}
<div class="note">「相对基线(pp)」＝该腿区间净收益 − 同年纯多基线区间净收益（百分点）。
2026 为部分年（截至 2026-10-16）。冻结正式基线
<code>merge_abl2000_base_3seed</code> 的 283 周 27.31%/1.011/−28.97% 是不同日历与
旧账本口径，只作历史锚点，不与本表逐年直接相减。</div></div>

<h2>4. 与基线的直接配对（2020 开发窗）</h2>
<div class="card">{chart_2020}</div>
<div class="card">{t_pair}
<div class="note">配对差＝候选周净收益 − 固定满仓基线周净收益；
区间为修正后的 8 周移动块自助（5000 次、抽 ceil(N/8) 块后裁回 N），
t 为 Newey–West 滞后 5 周。A0 的 +1.68 bps/周在安慰剂（块内置换触发）与
同平均敞口常数对照下大部分可被解释，最差 10% 周损失仅降 1.6%（门要 10%）。</div></div>

<h2>5. 一句话结论</h2>
<div class="card" style="font-size:14px">
<b>方差可测、均值和方向不可测</b>：波动预测的 QLIKE 改善稳定过门，但转成仓位后
没有净经济价值；方向、尾部、两腿差收益在开发窗全部未过预测门；
新架构接线正确但冻结截面摘要无增量。<b>没有任何方案达到替换基准的条件</b>，
首批按协议停止，不读历史复检、不扩种子、不启动联合微调。
</div>
</div></body></html>'''
    (OUT / 'report.html').write_text(html, encoding='utf-8')
    print('report:', OUT / 'report.html')
    print('tables:', [p.name for p in sorted(OUT.glob('*.csv'))])
    print('yearly rows', len(ydf), '| vol dev weeks', len(dev), '| nd years', len(ndy))
    return OUT / 'report.html'


if __name__ == '__main__':
    main()
