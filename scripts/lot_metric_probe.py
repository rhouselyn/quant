"""Zero-training probe: one-lot (100 shares/stock) Top-N with different selection metrics.

Question: does ranking by score/price (cheapness tilt) beat plain score for a
one-lot portfolio?  Since one-lot returns are price-weighted, we also test
score*price (max dollar PnL per lot) and a cheapest-N control that ignores the
model entirely -- if cheapest-N matches score/price, the edge is cheap-stock
beta, not model alpha.

Usage: python scripts/lot_metric_probe.py <run_name> [<run_name> ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.long_only import performance


def run_one(run: Path, top_n: int = 10, cost_bps: float = 10.0):
    cfg = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
    pred = pd.read_parquet(run / 'predictions.parquet')
    panel = pd.read_parquet(cfg['cache_path'], columns=['date', 'symbol', 'close'])
    close = panel.pivot(index='date', columns='symbol', values='close').sort_index()
    close.index = [str(d)[:10] for d in close.index]
    mark = close.ffill()
    dates = list(close.index)
    pos = {d: i for i, d in enumerate(dates)}
    sig = pred.copy()
    sig['date'] = [str(d)[:10] for d in sig.date]
    sig = sig[np.isfinite(sig.score)]

    weeks = []  # (date, i, frame with symbol/score/px)
    for d, g in sig.groupby('date', sort=True):
        i = pos.get(d)
        if i is None or i + 1 >= len(dates):
            continue
        pt = close.iloc[i]
        g = g[g.symbol.map(lambda s: pd.notna(pt.get(s)))]
        if len(g) < top_n:
            continue
        g = g.assign(px=[float(pt[s]) for s in g.symbol])
        weeks.append((d, i, g))

    cost = cost_bps / 1e4
    metrics = {
        'score':      lambda g: g.score,
        'score/px':   lambda g: g.score / g.px,
        'score*px':   lambda g: g.score * g.px,
        'cheapest':   lambda g: -g.px,          # ignores the model: cheap-beta control
        'expensive':  lambda g: g.px,           # symmetric control
    }
    out = {}
    for name, fn in metrics.items():
        held, rows, pick_px, overlaps = set(), [], [], []
        for d, i, g in weeks:
            ranked = g.assign(m=fn(g)).sort_values(['m', 'symbol'], ascending=[False, True])
            target = list(ranked.symbol.head(top_n))
            pt = close.iloc[i]
            mn = mark.iloc[i + 1]
            sells, buys = held - set(target), set(target) - held
            turnover = sum(float(pt[s]) for s in sells | buys)
            v_t = sum(float(pt[s]) for s in target)
            v_n = sum(float(mn[s]) for s in target)
            if v_t <= 0:
                continue
            rows.append((d, i, v_n / v_t - 1 - turnover * cost / v_t))
            held = set(target)
            pick_px.append(np.mean([float(pt[s]) for s in target]))
            if name == 'score/px':
                base = set(g.sort_values(['score', 'symbol'], ascending=[False, True]).symbol.head(top_n))
                overlaps.append(len(base & set(target)) / top_n)
        cur = pd.DataFrame(rows, columns=['date', 'i', 'ret'])
        st = performance(cur.ret.tolist(), 52)
        out[name] = dict(total=st['total_return'], ann=st['annualized_return'],
                         sharpe=st['sharpe'], dd=st['max_drawdown'],
                         weeks=len(cur), mean_px=float(np.mean(pick_px)),
                         overlap=float(np.mean(overlaps)) if overlaps else np.nan)
    print(f"\n=== {run.name} ===")
    print(f"{'metric':<10}{'total':>9}{'ann':>9}{'sharpe':>8}{'maxdd':>9}{'weeks':>7}{'mean_px':>9}{'ovl(score)':>11}")
    for name, v in out.items():
        print(f"{name:<10}{v['total']:>9.3f}{v['ann']:>9.3f}{v['sharpe']:>8.3f}"
              f"{v['dd']:>9.3f}{v['weeks']:>7}{v['mean_px']:>9.1f}{v['overlap']:>11.2f}")


def _z(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / (sd + 1e-12)


def run_fusion(run: Path, top_n: int = 10, cost_bps: float = 10.0,
               ws=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9)):
    """方案①：metric = z(score) − w·z(log px)，w 越大越偏便宜，w=∞ 纯便宜。

    输出各 w 的整窗与窗口内前后分半（H1/H2）总收益，检查 w 的稳定性。
    """
    cfg = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
    pred = pd.read_parquet(run / 'predictions.parquet')
    panel = pd.read_parquet(cfg['cache_path'], columns=['date', 'symbol', 'close'])
    close = panel.pivot(index='date', columns='symbol', values='close').sort_index()
    close.index = [str(d)[:10] for d in close.index]
    mark = close.ffill()
    dates = list(close.index)
    pos = {d: i for i, d in enumerate(dates)}
    sig = pred.copy()
    sig['date'] = [str(d)[:10] for d in sig.date]
    sig = sig[np.isfinite(sig.score)]

    weeks = []
    for d, g in sig.groupby('date', sort=True):
        i = pos.get(d)
        if i is None or i + 1 >= len(dates):
            continue
        pt = close.iloc[i]
        g = g[g.symbol.map(lambda s: pd.notna(pt.get(s)))]
        if len(g) < top_n:
            continue
        px_arr = np.array([float(pt[s]) for s in g.symbol])
        g = g.assign(px=px_arr, zs=_z(g.score).values, zp=_z(np.log(px_arr)))
        weeks.append((d, i, g))

    cost = cost_bps / 1e4
    n_weeks = len(weeks)
    print(f"\n=== fusion z(score) − w·z(log px) · {run.name} · 一手 · top{top_n} ===")
    print(f"{'w':>6}{'total':>9}{'ann':>8}{'sharpe':>8}{'maxdd':>9}{'H1':>9}{'H2':>9}{'mean_px':>9}{'ovl(w=0)':>9}")
    for w in ws:
        held, rows, pick_px, overlaps = set(), [], [], []
        for d, i, g in weeks:
            metric = -g.zp if w == 1e9 else g.zs - w * g.zp
            ranked = g.assign(m=metric).sort_values(['m', 'symbol'], ascending=[False, True])
            target = list(ranked.symbol.head(top_n))
            pt = close.iloc[i]
            mn = mark.iloc[i + 1]
            sells, buys = held - set(target), set(target) - held
            turnover = sum(float(pt[s]) for s in sells | buys)
            v_t = sum(float(pt[s]) for s in target)
            v_n = sum(float(mn[s]) for s in target)
            if v_t <= 0:
                continue
            rows.append((d, i, v_n / v_t - 1 - turnover * cost / v_t))
            held = set(target)
            pick_px.append(np.mean([float(pt[s]) for s in target]))
            if w == 0.0:
                overlaps.append(1.0)
            else:
                base = set(g.sort_values(['zs', 'symbol'], ascending=[False, True]).symbol.head(top_n))
                overlaps.append(len(base & set(target)) / top_n)
        cur = pd.DataFrame(rows, columns=['date', 'i', 'ret'])
        st = performance(cur.ret.tolist(), 52)
        half = len(cur) // 2
        h1 = (1 + cur.ret.iloc[:half]).prod() - 1
        h2 = (1 + cur.ret.iloc[half:]).prod() - 1
        wlab = 'inf' if w == 1e9 else f'{w:g}'
        print(f"{wlab:>6}{st['total_return']:>9.3f}{st['annualized_return']:>8.3f}"
              f"{st['sharpe']:>8.3f}{st['max_drawdown']:>9.3f}{h1:>9.3f}{h2:>9.3f}"
              f"{np.mean(pick_px):>9.1f}{np.mean(overlaps):>9.2f}")


def run_tier(run: Path, top_n: int = 10, cost_bps: float = 10.0,
             ks=(20, 30, 50, 80, 150, 300, 10**9)):
    """两段式：先按 score 取前 K 名候选池，再在池内选价格最便宜的 top_n 只。

    K=全池 等价于 cheapest 对照；K 越小模型话语权越大。
    """
    cfg = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
    pred = pd.read_parquet(run / 'predictions.parquet')
    panel = pd.read_parquet(cfg['cache_path'], columns=['date', 'symbol', 'close'])
    close = panel.pivot(index='date', columns='symbol', values='close').sort_index()
    close.index = [str(d)[:10] for d in close.index]
    mark = close.ffill()
    dates = list(close.index)
    pos = {d: i for i, d in enumerate(dates)}
    sig = pred.copy()
    sig['date'] = [str(d)[:10] for d in sig.date]
    sig = sig[np.isfinite(sig.score)]

    weeks = []
    for d, g in sig.groupby('date', sort=True):
        i = pos.get(d)
        if i is None or i + 1 >= len(dates):
            continue
        pt = close.iloc[i]
        g = g[g.symbol.map(lambda s: pd.notna(pt.get(s)))]
        if len(g) < top_n:
            continue
        weeks.append((d, i, g.assign(px=[float(pt[s]) for s in g.symbol])))

    cost = cost_bps / 1e4
    print(f"\n=== tier: score 前 K → 价格倒数 {top_n} · {run.name} · 一手 ===")
    print(f"{'K':>6}{'total':>9}{'ann':>8}{'sharpe':>8}{'maxdd':>9}{'H1':>9}{'H2':>9}{'mean_px':>9}{'score%':>8}")
    for k in ks:
        held, rows, pick_px, score_pct = set(), [], [], []
        for d, i, g in weeks:
            pool = g.sort_values(['score', 'symbol'], ascending=[False, True]).head(min(k, len(g)))
            target = list(pool.nsmallest(top_n, 'px').symbol)
            pt = close.iloc[i]
            mn = mark.iloc[i + 1]
            sells, buys = held - set(target), set(target) - held
            turnover = sum(float(pt[s]) for s in sells | buys)
            v_t = sum(float(pt[s]) for s in target)
            v_n = sum(float(mn[s]) for s in target)
            if v_t <= 0:
                continue
            rows.append((d, i, v_n / v_t - 1 - turnover * cost / v_t))
            held = set(target)
            pick_px.append(float(pool.nsmallest(top_n, 'px').px.mean()))
            score_pct.append(float((pool.nsmallest(top_n, 'px').score > g.score.median()).mean()))
        cur = pd.DataFrame(rows, columns=['date', 'i', 'ret'])
        st = performance(cur.ret.tolist(), 52)
        half = len(cur) // 2
        h1 = (1 + cur.ret.iloc[:half]).prod() - 1
        h2 = (1 + cur.ret.iloc[half:]).prod() - 1
        klab = 'all' if k >= 10**8 else str(k)
        print(f"{klab:>6}{st['total_return']:>9.3f}{st['annualized_return']:>8.3f}"
              f"{st['sharpe']:>8.3f}{st['max_drawdown']:>9.3f}{h1:>9.3f}{h2:>9.3f}"
              f"{np.mean(pick_px):>9.1f}{np.mean(score_pct):>8.2f}")


if __name__ == '__main__':
    for name in (sys.argv[1:] or ['real_hierarchical_580_fri_path_2014_t2224_15ep_ens3']):
        run_one(Path('outputs') / name)
        run_fusion(Path('outputs') / name)
        run_tier(Path('outputs') / name)

