"""把 Top-k（k=1..20）当作 20 个"因子"，能不能按宏观状态 / 因子动量 / 风险预算
给它们配权重，再加权成个股权重？

核心事实（全篇依赖）
--------------------
第 k 个"因子"= 按当前打分排名前 k 名的等权组合，r_k = (1/k) * sum_{i<=k} r_(i)。
用 pi_k 表示因子 k 的权重，则排名第 j 的个股权重
    omega_j = sum_{k>=j} pi_k / k                    (反向累加)
是严格非增的排名衰减曲线；反过来 pi_k = k*(omega_k - omega_{k+1}), omega_21=0。
所以"给 k 配权重"和"给个股排名配权重"是同一件事，20 个因子实际只有一条曲线
（约 2 个自由度：有效宽度 + 衰减形状）。下面所有规则都输出 pi 或 omega。

规则（全部只用 t 之前的信息）
- 风险: 嵌套组合的解析协方差 Sigma_jk = a + b/max(j,k)（由 Var(r_k)=a+b/k 拟合），
  等风险贡献 ERC、HRP、逆波动率。
- 动量: r_1-r_20（集中度收益）的滚动均值 z，z>0 继续集中，z<0 转向分散。
- 均值回归: 同一 z 反号。
- 状态: 市场波动 market_vol20 的扩张分位三分组，低波集中 / 高波分散。
- 目标波动: 对基准组合做 beta_t = min(1, target/预测波动) 的总仓位缩放（现金）。

验证集选参数，测试集读数，与固定 N=20 做配对检验。

Run:  python scripts/topk_factor_weighting.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import COST, SPLITS  # noqa: E402
from longonly_topn_ensemble import fused_frame  # noqa: E402

KMAX = 20
KS = np.arange(1, KMAX + 1)
H = 26                        # 风险类规则/状态规则的最短历史（周）
MOM_H = 26                    # 动量窗口
OUT = Path('outputs/topk_factor_weighting')
MKT = Path('data/sw_580_observed_features/market_features.csv')
W_CAP = 0.10                  # 单票上限，避免"uniform pi"给出 18% 的头号票


# ---------------------------------------------------------------- 数据
def load():
    """fused 3-seed 打分；R 为 20 个嵌套等权组合的周度毛收益。"""
    frames, by_date = {}, {}
    for split, fname in SPLITS.items():
        p = fused_frame(fname)
        p['split'] = split
        frames[split] = p
        for d, g in p.groupby('date'):
            by_date[d] = g.sort_values('rank')
    dates = sorted(by_date)
    rows = {}
    for d in dates:
        r = by_date[d].r.fillna(0.).to_numpy()
        if len(r) >= KMAX:
            rows[d] = np.cumsum(r[:KMAX]) / KS
    R = pd.DataFrame.from_dict(rows, orient='index')
    R.index.name = 'date'
    R.columns = KS
    mkt = pd.read_csv(MKT, parse_dates=['date']).set_index('date')
    vol = mkt['market_vol20'].shift(1).dropna()   # 保留全部历史，供状态规则做分位
    return frames, by_date, dates, R, vol


# ---------------------------------------------------------------- 权重工具
def omega_from_pi(pi):
    """排名权重 omega_j = sum_{k>=j} pi_k / k ，任意非负 pi 都给出非增 omega。"""
    return np.cumsum((pi / KS)[::-1])[::-1]


def pi_from_omega(omega):
    """逆映射 pi_k = k*(omega_k - omega_{k+1})。"""
    return -KS * np.diff(np.append(omega, 0.))


def kernel_omega(alpha):
    """幂衰减排名权重 omega_j ~ j^-alpha（alpha=0 即等权 N=20）。"""
    w = KS ** (-alpha)
    return w / w.sum()


def cap(w, cap=W_CAP, n_iter=5):
    w = np.asarray(w, float).copy()
    for _ in range(n_iter):
        w = np.minimum(w, cap)
        w = w / w.sum()
    return w


def nested_sigma(R):
    """Var(r_k) = a + b/k 的解析嵌套协方差，协方差矩阵在 k 多时依然可逆。"""
    v = R.var(ddof=1).to_numpy()
    b, a = np.polyfit(1. / KS, v, 1)
    a, b = max(a, 0.), max(b, 1e-12)
    S = a + b / np.maximum.outer(KS, KS)
    return (S + S.T) / 2.


def erc_pi(R):
    """等风险贡献：每个 k 组合对总风险的贡献相同（SLSQP on simplex）。"""
    from scipy.optimize import minimize
    S = nested_sigma(R) + 1e-10 * np.eye(KMAX)
    def obj(w):
        rc = w * (S @ w)
        return float(((rc - rc.mean()) ** 2).sum()) * 1e4
    res = minimize(obj, np.full(KMAX, 1. / KMAX),
                   bounds=[(0., 1.)] * KMAX, method='SLSQP',
                   constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}],
                   options=dict(maxiter=200, ftol=1e-12))
    p = np.clip(res.x, 0., None)
    return p / p.sum()


def hrp_pi(R):
    """HRP：相关距离 -> 单链接层次聚类 -> 准对角序 -> 递归二分（簇内逆方差）。"""
    from scipy.cluster.hierarchy import linkage, dendrogram
    from scipy.spatial.distance import squareform
    corr = np.corrcoef(R.to_numpy().T)
    d = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))
    np.fill_diagonal(d, 0.)
    L = linkage(squareform(d, checks=False), 'single')
    order = dendrogram(L, no_plot=True)['leaves']
    cov = R.cov().to_numpy()

    def cvar(idx):
        sub = cov[np.ix_(idx, idx)]
        iv = 1. / np.diag(sub)
        w = iv / iv.sum()
        return float(w @ sub @ w)

    def rec(idx):
        if len(idx) == 1:
            return np.array([1.])
        h = len(idx) // 2
        l, r = idx[:h], idx[h:]
        vl, vr = cvar(l), cvar(r)
        a = 1. - vl / (vl + vr)
        return np.r_[a * rec(l), (1 - a) * rec(r)]

    out = np.zeros(KMAX)
    out[order] = rec(order)
    return out


# ---------------------------------------------------------------- 记账
def book(by_date, dates, omega_fn, frames):
    """按 omega 建 20 票组合；omega_fn(d) 返回长度为 20 的个股权重（含 beta 缩放）。"""
    prev, rows = {}, []
    for d in dates:
        w = omega_fn(d)
        if w is None:
            continue
        g = by_date[d]
        names = g.symbol.tolist()
        rets = dict(zip(names, g.r.fillna(0.)))
        target = {s: float(x) for s, x in zip(names[:KMAX], w) if x > 1e-6}
        cash = 1. - sum(target.values())
        keys = set(target) | set(prev)
        to = sum(max(target.get(s, 0.) - prev.get(s, 0.), 0.) for s in keys)
        to += sum(max(prev.get(s, 0.) - target.get(s, 0.), 0.) for s in keys)
        gross = sum(x * rets.get(s, 0.) for s, x in target.items())
        net = (1 - to * COST / 1e4) * (1 + gross) - 1
        prev = {s: x * (1 + rets.get(s, 0.)) / (1 + gross) for s, x in target.items()}
        rows.append(dict(date=d, net=net, gross=gross, to=to, cash=cash,
                         excess=net - float(g.r.mean()),
                         eff_n=float(np.sum(w) ** 2 / np.sum(w ** 2)),
                         max_w=float(w.max())))
    return pd.DataFrame(rows).set_index('date')


def perf(b):
    x = b.net.dropna()
    eq = (1 + x).cumprod()
    mu, sd = x.mean(), x.std(ddof=1)
    return dict(sharpe=mu / sd * np.sqrt(52), ann=(1 + mu) ** 52 - 1,
                maxdd=(eq / eq.cummax() - 1).min(), bps=1e4 * mu,
                excess_bps=1e4 * b.excess.mean(), turnover=b.to.mean(),
                eff_n=b.eff_n.mean(), max_w=b.max_w.mean(), weeks=len(x))


def paired(a, b_):
    d = (a.net - b_.net).dropna()
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return 1e4 * d.mean(), t


# ---------------------------------------------------------------- 规则工厂
def kernel_fn(alpha):
    w = cap(kernel_omega(alpha))
    return lambda d: w


def mom_z(R, vol_dates):
    """集中度收益 spread = r_1 - r_20 的滚动 26 周均值，再做扩张 z。"""
    spread = (R[1] - R[KMAX])
    m = spread.rolling(MOM_H, min_periods=MOM_H).mean()
    z = (m - m.expanding(min_periods=MOM_H).mean()) / m.expanding(min_periods=MOM_H).std()
    return z.fillna(0.).clip(-2, 2)


def state_alpha(alpha_lo, alpha_hi):
    """状态规则：波动低 -> 集中(alpha_hi)，波动高 -> 分散(alpha_lo)。"""
    def fn_factory(vol):
        def omega_fn(d):
            h = vol[vol.index < d]
            v = vol.asof(d)
            if len(h) < H or not np.isfinite(v):
                return None
            q1, q2 = h.quantile(1 / 3), h.quantile(2 / 3)
            a = alpha_hi if v <= q1 else (alpha_lo if v >= q2 else 0.5)
            return cap(kernel_omega(a))
        return omega_fn
    return fn_factory


def beta_overlay(w_fn, R, target_vol=0.02, H=26):
    """目标波动：把总仓位缩到 min(1, target / 过去 26 周组合波动)。"""
    def omega_fn(d):
        w = w_fn(d)
        if w is None:
            return None
        hist = R[R.index < d].tail(H)
        if len(hist) < H:
            return None
        r = hist.to_numpy() @ w
        s = r.std(ddof=1)
        beta = float(min(1., target_vol / s)) if s > 1e-8 else 1.
        return w * beta
    return omega_fn


def main():
    pd.set_option('display.width', 250)
    OUT.mkdir(parents=True, exist_ok=True)
    frames, by_date, dates, R, vol = load()
    val_dates = [d for d in dates if by_date[d].split.iloc[0] == 'validation']
    test_dates = [d for d in dates if by_date[d].split.iloc[0] == 'test']
    print(f'{len(val_dates)} val weeks, {len(test_dates)} test weeks, R {R.shape}')

    # ---- 结构诊断：20 个"因子"其实只有很少的自由度
    v = R.var(ddof=1).to_numpy()
    b, a = np.polyfit(1. / KS, v, 1)
    corr = R.corr().to_numpy()
    ev = np.linalg.eigvalsh(corr)[::-1]
    print('\n=== R 的结构（全样本，仅诊断）===')
    print(f'Var(r_k) 拟合 a={max(a,0):.2e}  b={max(b,0):.2e} -> 共同因子占比 rho={max(a,0)/(max(a,0)+max(b,0)):.2f}')
    print(f'corr(r_1,r_20)={corr[0, -1]:.2f}  corr(r_k,r_k+1) 均值={np.mean(np.diag(corr,1)):.3f}')
    print(f'相关阵特征值前 5: {np.round(ev[:5], 2)}  累计解释 {np.cumsum(ev[:5])[-1]/ev.sum():.2%}')
    print(f'等权组合 omega 与 20 个因子的有效数量: effN(uniform pi)={1/np.sum(omega_from_pi(np.full(KMAX,1/KMAX))**2):.1f}'
          f', effN(N=20)={1/np.sum((np.ones(KMAX)/KMAX)**2):.1f}')

    # ---- 候选规则
    z = mom_z(R, dates)
    z_series = z  # index=date
    cand = {f'pow{aa:g}': (f'固定幂衰减 alpha={aa:g}', kernel_fn(aa)) for aa in (0., .25, .5, 1., 1.5)}
    cand['uniform_pi'] = ('20 个 k 等权投票',
                          lambda d: cap(omega_from_pi(np.full(KMAX, 1. / KMAX))))
    def hist_R(d):
        return R[R.index < d].tail(H)

    def erc_fn(d):
        h = hist_R(d)
        return None if len(h) < H else cap(omega_from_pi(erc_pi(h)))

    def hrp_fn(d):
        h = hist_R(d)
        return None if len(h) < H else cap(omega_from_pi(hrp_pi(h)))

    cand['erc'] = ('风险平价 ERC（嵌套解析协差）', erc_fn)
    cand['hrp'] = ('HRP（层次聚类）', hrp_fn)
    cand['tsmom'] = ('因子动量：集中度收益 z>0 加集中',
                     lambda d: cap(kernel_omega(float(np.clip(0.5 + 0.75 * z_series.get(d, 0.), 0., 1.5)))))
    cand['revert'] = ('均值回归：集中度收益 z>0 转分散',
                      lambda d: cap(kernel_omega(float(np.clip(0.5 - 0.75 * z_series.get(d, 0.), 0., 1.5)))))
    cand['regime'] = ('状态：低波集中 / 高波分散', state_alpha(0., 1.)(vol))
    cand['regime_mid'] = ('状态：低波集中 1.5 / 高波 0.5', state_alpha(0.5, 1.5)(vol))
    cand['erc_regime'] = ('ERC 与状态规则 50/50 混合', None)  # 下面补
    base_erc = cand['erc'][1]
    base_reg = cand['regime'][1]
    cand['erc_regime'] = ('ERC 与状态规则 50/50 混合',
                          lambda d: (lambda x, y: None if x is None or y is None else cap(0.5 * x + 0.5 * y))(base_erc(d), base_reg(d)))
    cand['pow0_bvol'] = ('N=20 等权 + 目标波动 2%/周',
                         beta_overlay(cand['pow0'][1], R))

    books, rows = {}, []
    for key, (label, fn) in cand.items():
        bv = book(by_date, val_dates, fn, frames)
        bt = book(by_date, test_dates, fn, frames)
        books[key] = (bv, bt)
        rows.append(dict(key=key, label=label))
    tab = pd.DataFrame(rows)

    # 共同验证窗口（所有规则 burn-in 之后的重叠周），避免短窗口运气
    live = [k for k in cand if len(books[k][0])]
    common = sorted(set.intersection(*[set(books[k][0].index) for k in live]))
    print(f'\ncommon validation window: {len(common)} weeks '
          f'({common[0].date()} -> {common[-1].date()})')

    def val_sharpe(bv):
        x = bv.net.reindex(common).dropna()
        return x.mean() / x.std(ddof=1) * np.sqrt(52) if len(x) > 4 else np.nan

    def test_metrics(bt):
        q = perf(bt) if len(bt) else dict(sharpe=np.nan, ann=np.nan, maxdd=np.nan,
                                          bps=np.nan, excess_bps=np.nan, turnover=np.nan,
                                          eff_n=np.nan, max_w=np.nan, weeks=0)
        return q

    tab['val_sharpe'] = [val_sharpe(books[k][0]) for k in tab.key]
    for col, src in [('test_sharpe', 'sharpe'), ('test_ann', 'ann'), ('test_maxdd', 'maxdd'),
                     ('test_excess', 'excess_bps'), ('turnover', 'turnover'),
                     ('eff_n', 'eff_n'), ('max_w', 'max_w')]:
        tab[col] = [test_metrics(books[k][1])[src] for k in tab.key]
    tab = tab.sort_values('val_sharpe', ascending=False).reset_index(drop=True)

    print('\n=== 候选规则（按共同验证窗口 Sharpe 排序；测试列才是样本外）===')
    cols = ['key', 'val_sharpe', 'test_sharpe', 'test_ann', 'test_maxdd',
            'test_excess', 'turnover', 'eff_n', 'max_w']
    print(tab[cols].round(3).to_string(index=False))

    # ---- 头对头：验证集胜者 vs 部署的 N=20
    base = books['pow0'][1]
    best = tab.iloc[0]
    print(f"\n=== 验证集胜者 {best.key} ({best.label}) 的测试集读数 ===")
    for key in [best.key, 'pow0', 'uniform_pi', 'erc', 'regime', 'tsmom', 'revert']:
        bt = books[key][1]
        q = perf(bt)
        m, t = paired(bt, base)
        print(f'{key:10s} sharpe={q["sharpe"]:5.2f} ann={q["ann"]:7.1%} maxdd={q["maxdd"]:7.1%} '
              f'excess={q["excess_bps"]:6.1f}bps/wk turn={q["turnover"]:.2f} '
              f'effN={q["eff_n"]:5.1f} maxw={q["max_w"]:.1%} | vs N=20: {m:+6.1f}bps/wk t={t:5.2f}')

    # ---- 具体到"买什么"：测试集最后一周的个股权重
    last = books[best.key][1].index[-1]
    g = by_date[last].sort_values('rank')
    w = cand[best.key][1](last)
    print(f'\n=== 最后一测试周 {last.date()} 的买单（{best.key}）===')
    print(pd.DataFrame(dict(symbol=g.symbol.tolist()[:KMAX], score=g.score.to_numpy()[:KMAX].round(4),
                            weight=np.round(w, 4))).head(20).to_string(index=False))
    print(f'合计股票仓位 {w.sum():.1%}，现金 {1 - w.sum():.1%}')

    tab.to_csv(OUT / 'candidates.csv', index=False)
    for k in ('pow0', 'erc', 'regime', 'tsmom'):
        books[k][1].to_csv(OUT / f'test_weekly_{k}.csv')
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()
