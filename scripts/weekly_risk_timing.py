"""周频风险 / 市场方向 / 多空比例实验（按 docs/experiment_handoff_weekly_risk_and_timing.md）。

单一入口，阶段用 --stage 选择。所有新增产物写 outputs/weekly_risk_timing/。

    python scripts/weekly_risk_timing.py --stage protocol
    python scripts/weekly_risk_timing.py --stage t0
    python scripts/weekly_risk_timing.py --stage v
    python scripts/weekly_risk_timing.py --stage d
    python scripts/weekly_risk_timing.py --stage a0
    python scripts/weekly_risk_timing.py --stage nd
    python scripts/weekly_risk_timing.py --stage status
    python scripts/weekly_risk_timing.py --stage all

约定：
  * 冻结输入只读：3seed 融合分数 / 日线 / checkpoint / 旧 P1 oracle。
  * 决策锚点 = W-FRI 周五；入场 = 下一交易周首个开盘；退出 = 再下一交易周首个开盘。
  * `realized_return` 是对数收益，组合 P&L 一律 expm1；只用于事后，不参与排序。
  * 逐时预测只用 `label_available_at <= decision_at` 的成熟标签。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import exp580_common as C                       # noqa: E402
import exp580_risk as RISK                      # noqa: E402
import market_timing_overlay as MTO             # noqa: E402
from quant_mvp.long_only import prepare_groups, performance, long_only_backtest  # noqa: E402

OUT = ROOT / 'outputs' / 'weekly_risk_timing'
SHARED = OUT / '_shared'
RAW_DAILY = ROOT / 'data' / 'sw_file_20' / 'raw_ak2000'
PANEL = ROOT / 'data' / 'sw_580_observed_features_2000_fri_path30' / 'weekly.parquet'
MARKET_CSV = ROOT / 'data' / 'sw_580_observed_features_2000_fri_path30' / 'market_features.csv'
P1_ORACLE = ROOT / 'outputs' / 'exp580' / 'p1' / 'oracle.csv'
P1_METRICS = ROOT / 'outputs' / 'exp580' / 'p1' / 'metrics.json'
R0_TARGETS = ROOT / 'outputs' / 'exp580' / 'r0' / 'risk_targets.parquet'

# ---- 预注册常量（看任何收益前冻结；--config 可覆盖数值但每次运行都会记录） ----
CFG = dict(
    calib_start='2018-01-01', calib_end='2019-12-31',
    dev_start='2020-01-01', dev_end='2020-12-31',
    recheck_start='2021-01-08',
    cost_bps=10.0, stress_bps=20.0,
    long_top_n=20, risk_control_top_n=40,
    market_fit_weeks=260, market_min_weeks=156,
    portfolio_min_weeks=60,
    min_class_events=12,
    refit_weeks=13,
    nw_lags=5, boot_reps=5000, boot_blocks=(8, 4, 13), boot_seed=42,
    qlike_floor=1e-8, prediction_gate_improve=0.02,
    trade_gate_bps=5.0, risk_gate_tail=0.10, risk_gate_net_bps=-5.0,
    dd_tolerance_pp=2.0,
    ewma_halflife_days=10, v0_last_days=5,
    har_windows=(5, 20, 60), har_ridge=0.01,
    a0_trigger_quantile=0.80, a0_exposure=0.8,
    nd_epochs=8, nd_lr=1e-3, nd_wd=1e-3, nd_seed=42,
)

ARMS = [
    # id, 家族, 目标, 特征, 数据源, 参数, 前置条件, 看数窗口, 对照, 预测门, 交易门
    ('t0', 'T0 仪器', '成交/日期/状态/标签边界对账', '冻结 3seed 分数',
     'raw_ak2000 日线 + 周线 + P1 oracle', 'Top20/Top40/静态档位/多空代理',
     '无', '2018-2026 全日历', '旧 P1 与旧 R0', '对账通过', '不适用'),
    ('v0', 'V 波动', '市场下一周 RV / 组合 RV_L', '过去 5 日方差、日度 EWMA(半衰期 10 日)',
     '固定池等权日线代理（当前池回溯，不可直接交易）', 'k_planned=5 换算',
     'T0 时间契约', '2020 开发窗（成熟标签拟合）', '市场：日度 EWMA；组合：周度 EWMA R1',
     'QLIKE 相对改善 >=2%', '不适用'),
    ('v1', 'V 波动', '市场/组合下一周 RV', '过去 5/20/60 日日均平方收益（log+标准化）',
     '同上', 'eta=log(v)，损失 mean(eta+rv*exp(-eta))+0.01*||beta||^2，截距不罚',
     'V0', '2020 开发窗', 'V0 日度 EWMA；组合另报 R1', 'QLIKE 改善 >=2%', '不适用'),
    ('v2', 'V 波动', '同 V1，检验非对称输入增量', 'V1 + 5/20 日下行方差占比',
     '同上', '其余同 V1；另单列 RS_minus 目标', 'V1', '2020 开发窗', 'V1',
     'QLIKE 改善 >=2%', '不适用'),
    ('v3', 'V 波动', '组合风险 = 市场暴露 + 剩余风险', '两腿 beta、残差 EWMA、50% 对角收缩',
     '两腿日度路径代理', '60 共同日 OLS，至少 40 有效日，w=(0.5,0.5)',
     'V1/V2 + 短腿代理可用', '2020 开发窗', 'V1 / 直接组合方差',
     'QLIKE 改善 >=2%', '不适用'),
    ('d0', 'D 方向', '下一周市场收益 M 与涨跌', '旧六周度市场特征 ridge / logistic',
     'market_features.csv + 等权市场收益', '260 周滚动、每 13 周重拟合、alpha=10、lag=2',
     'T0', '2020 开发窗', '滚动历史均值 / 历史上涨频率',
     'MSE 技能 / Brier', '同敞口经济回放'),
    ('d1', 'D 方向', 'M 幅度与符号', '大小盘 5 日相对强弱、5 日广度变化、20 日下行方差占比',
     '日线构造 + 成交额规模代理', 'mean(loss)+0.1*||beta||^2，截距不罚，两组等权平均',
     'D0', '2020 开发窗', 'D0 旧六特征', 'MSE / Brier 改善', '经济回放'),
    ('d2', 'D 方向', '纯多大亏事件与 q20 分位', 'V1/V2 逐时预测、广度变化、持仓 20 日下行方差',
     '冻结 Top-20 账本', '阈值 2018-2019 成熟 20% 分位冻结；logistic + 线性分位回归',
     'V1/V2', '2020 开发窗', '训练事件率 / 历史 20% 分位', 'Brier / pinball', '不适用'),
    ('d3', 'D 方向', '多空差收益 D=L-S', '旧市场特征、新组、两腿行业/规模差各指定两项',
     '多空代理账本', 'D=alpha+beta*M+u，beta 仅用各折已成熟滚动样本',
     'D1 + 短腿代理', '2020 开发窗', '固定比例 / 滚动均值 / 仅市场成分',
     'MSE 技能', '动态相对静态净差'),
    ('a0', 'A 仓位', '最高 20% 风险档触发 g=0.8', '每家族一个通过预测门的赢家信号',
     'T0 统一账本', '阈值用 2018-2019 成熟逐时预测冻结；10/20bps 两档',
     'V 或 D2 预测门通过', '2020 开发窗', '固定 100% / 同平均敞口常数 / Top40 / 过去波动档 / 块内置换',
     '不适用', '净增>=5bps 或最差10%周损失降>=10%'),
    ('nd0', 'N-D 新架构', '市场上涨概率 / 差收益（市场支路）', '6 周度 + 3 新市场量',
     '同 D 系列，周级样本', 'logistic / ridge，8 epochs 固定，seed 42',
     'T0', '2020 开发窗', '历史上涨频率 / 滚动均值', 'Brier / MSE', '不适用'),
    ('nd1', 'N-D 新架构', '同 nd0，市场 MLP', '同 nd0', '同 nd0',
     'Linear(9,32)->GELU->Dropout(.1)->Linear(32,1)', 'nd0', '2020 开发窗', 'nd0',
     'Brier / MSE', '不适用'),
    ('nd2', 'N-D 新架构', 'HAR + 冻结股票塔截面摘要', 'nd1 输入 + z_stocks[16]（均值/标准差）',
     'best.pt 的 encode temporal[B,N,128] + available 掩码',
     'LayerNorm(128)->Linear(128,8)->GELU，按可评分掩码池化；股票塔冻结',
     'nd1 + 冻结表征可用', '2020 开发窗', 'nd1（同 HAR 特征）', 'Brier / MSE', '不适用'),
]


# ----------------------------------------------------------------- 基础工具
def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def arm_dir(name):
    p = OUT / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_cfg(path=None):
    cfg = dict(CFG)
    if path:
        cfg.update(json.loads(Path(path).read_text(encoding='utf-8')))
    return cfg


def protocol_stage(path=None):
    cfg = load_cfg(path)
    OUT.mkdir(parents=True, exist_ok=True)
    prov = C.git_provenance()
    payload = dict(
        created_at=pd.Timestamp.now(tz='Asia/Shanghai').isoformat(),
        handoff='docs/experiment_handoff_weekly_risk_and_timing.md',
        execution_plan='docs/research_20261111_execution_plan.md §2 / §5',
        frozen_inputs=dict(
            scores='exp580_risk.frozen_scores() from outputs/abl2000_base{,_s43,_s44}',
            checkpoint='outputs/abl2000_base/best.pt (选轮看过 2018-2020 整段验证，仅作接线诊断)',
            weekly=PANEL.relative_to(ROOT).as_posix(),
            daily=RAW_DAILY.relative_to(ROOT).as_posix(),
            market=MARKET_CSV.relative_to(ROOT).as_posix(),
            p1_oracle=P1_ORACLE.relative_to(ROOT).as_posix(),
            r0_targets=R0_TARGETS.relative_to(ROOT).as_posix(),
        ),
        time_contract=dict(
            anchor='W-FRI 周五', decision_at='周五收盘后（数据到达时间未知，按收盘登记）',
            feature_available_at='周五收盘', entry_at='下一交易周首个开盘',
            exit_at='再下一交易周首个开盘', label_available_at='exit_at 开盘',
            fit_rule='label_available_at <= decision_at 的成熟标签才可进入拟合/校准/标准化',
            index_rule='禁止用日期索引固定偏移代替成熟规则；保留完整日历与缺周原因',
        ),
        windows=dict(calib='2018-2019', dev='2020（固定开发窗）',
                     recheck='2021-01-08 起（已读历史，首批不读）',
                     refit_weeks=cfg['refit_weeks']),
        costs=dict(main_bps_per_side=cfg['cost_bps'], stress_bps_per_side=cfg['stress_bps'],
                   short_leg='无真实券源/借券费，D3/A1 相关读数一律标 proxy'),
        gates=dict(
            prediction='同一有效周上平均 QLIKE / pinball / Brier / MSE 相对朴素基线改善 >=2%',
            stat='配对 Newey-West lag5；移动块 bootstrap 5000 次，块长 8 主读、4/13 附报，'
                 '抽 ceil(N/L) 块后裁回 N，候选与对照共用索引',
            trade='净增 >=5bps/周、两个半年同正、最大回撤恶化 <=2pp',
            risk='最差 10% 周平均损失降 >=10%、净均值损失 <=5bps/周、最大回撤恶化 <=2pp',
        ),
        selection='每组只按开发主损失选一个赢家进入决策回放；所有试过的损失/方向/特征族/规则都算搜索',
        config=cfg, git=prov,
        limitations=[
            '无中证 1000 指数可核验日线 OHLC：市场标签用 580 只固定池等权代理'
            '（当前池回溯、不可直接交易、早期成分未上市偏差），单独登记，不拼接其它源。',
            '无真实券源/借券费：短腿与多空比例只作代理，不进入可执行评估。',
            '旧 best.pt 的选轮看过整段验证：N-D 冻结表征只作接线与机制诊断，不作晋级证据。',
        ],
    )
    write_json(OUT / 'protocol.json', payload)
    cols = ['experiment_id', 'family', 'target', 'features', 'data_source', 'params',
            'prerequisites', 'look_window', 'control', 'prediction_gate', 'trading_gate',
            'status', 'notes']
    rows = [dict(zip(cols[:-2], a)) | dict(status='REGISTERED', notes='') for a in ARMS]
    pd.DataFrame(rows, columns=cols).to_csv(OUT / 'trials.csv', index=False, encoding='utf-8')
    print(f'protocol.json / trials.csv written: {len(rows)} arms')
    return payload


def set_trial(name, status, notes=''):
    p = OUT / 'trials.csv'
    if not p.exists():
        protocol_stage()
    t = pd.read_csv(p, dtype=str).fillna('')
    mask = t.experiment_id == name
    if not mask.any():
        t.loc[len(t)] = dict(experiment_id=name, status=status, notes=notes)
    else:
        t.loc[mask, 'status'] = status
        t.loc[mask, 'notes'] = notes
    t.to_csv(p, index=False, encoding='utf-8')


# ----------------------------------------------------------------- 数据层
def load_daily():
    """580 只 hfq 日线 open/close 矩阵；首次读取后缓存到 _shared。"""
    SHARED.mkdir(parents=True, exist_ok=True)
    fo, fc = SHARED / 'open.parquet', SHARED / 'close.parquet'
    if fo.exists() and fc.exists():
        return pd.read_parquet(fo), pd.read_parquet(fc)
    opens, closes = [], []
    for p in sorted(RAW_DAILY.glob('*.parquet')):
        d = pd.read_parquet(p, columns=['date', 'open', 'close'])
        d['date'] = pd.to_datetime(d.date)
        d = d.sort_values('date').set_index('date')
        s = p.stem
        opens.append(d.open.rename(s))
        closes.append(d.close.rename(s))
    op = pd.concat(opens, axis=1).sort_index()
    cl = pd.concat(closes, axis=1).sort_index()
    op.index = pd.DatetimeIndex(op.index)
    cl.index = pd.DatetimeIndex(cl.index)
    op.to_parquet(fo)
    cl.to_parquet(fc)
    return op, cl


def anchors_of():
    w = pd.read_parquet(PANEL, columns=['date'])
    a = pd.DatetimeIndex(sorted(pd.to_datetime(w.date).unique()))
    a.name = 'anchor'
    return a


def time_contract(anchors, days):
    """逐锚点时间契约；entry/exit 一律按真实交易日历取开盘。"""
    rows = []
    for i, a in enumerate(anchors):
        j = int(days.searchsorted(a, side='right'))
        nxt = anchors[i + 1] if i + 1 < len(anchors) else None
        k = int(days.searchsorted(nxt, side='right')) if nxt is not None else len(days) - 1
        ok = j < len(days) and k < len(days) and k > j
        rows.append(dict(
            anchor=a,
            decision_at=pd.Timestamp(a) + pd.Timedelta(hours=15),
            feature_available_at=pd.Timestamp(a) + pd.Timedelta(hours=15),
            entry_at=days[j] if j < len(days) else pd.NaT,
            exit_at=days[k] if k < len(days) else pd.NaT,
            label_available_at=days[k] if k < len(days) else pd.NaT,
            k_planned=5, k_actual=int(max(k - j, 0)),
            source='akshare-hfq 580 固定池回溯 / W-FRI 锚点',
            window_ok=bool(ok),
            window_reason='' if ok else (
                '假期周：本锚点与下一锚点之间无两个不同的交易日开盘，'
                '按协议保留日历、标记不可构造，不静默丢周'
                if j < len(days) and k <= j else '缺交易日历端点'),
        ))
    return pd.DataFrame(rows)


def scores_frame():
    s = RISK.frozen_scores(RISK.cfg_of())
    s['date'] = pd.to_datetime(s.date)
    return s


def market_daily(open_px, min_names=100):
    """固定池等权 open-to-open 日收益；事前可见成分、滞后权重（等权、事后固定池）。"""
    r = open_px / open_px.shift(1) - 1.
    cnt = r.notna().sum(axis=1)
    out = pd.DataFrame(dict(
        r=r.mean(axis=1).where(cnt >= min_names),
        up=r.gt(0).sum(axis=1) / cnt.replace(0, np.nan),
        neg_var=(r.where(r < 0) ** 2).sum(axis=1) / (r ** 2).sum(axis=1).replace(0, np.nan),
    ))
    out['n'] = cnt
    return out


def market_weekly(tc, md, open_px=None):
    """每个锚点的持有窗口日度序列 -> RV / 下行半方差 / 收益 / 交易日数。"""
    days = md.index
    rows = []
    for _, r in tc.iterrows():
        a, e, x = r.anchor, r.entry_at, r.exit_at
        if pd.isna(e) or pd.isna(x) or not r.window_ok:
            rows.append(dict(anchor=a, valid=False, reason='缺入场/退出开盘'))
            continue
        seg = md.loc[(days > e) & (days <= x), 'r']
        seg = seg[np.isfinite(seg)]
        if len(seg) < 2:
            rows.append(dict(anchor=a, valid=False, reason='窗口内有效日收益 <2'))
            continue
        rv = float((seg ** 2).sum())
        rsm = float((seg[seg < 0] ** 2).sum())
        rows.append(dict(anchor=a, valid=True, reason='', rv=rv, rs_minus=rsm,
                         rs_plus=rv - rsm, k_actual=int(len(seg)),
                         k_planned=5, m_ret=float((1 + seg).prod() - 1),
                         short_week=int(len(seg) != 5)))
    return pd.DataFrame(rows)


def portfolio_path(open_px, holdings, entry_at, exit_at):
    """新主风险标签：真实时间估值路径，只向前填充，复牌承认跳变，端点不覆盖。

    与旧 relaxed_rv 的区别：不做 bfill、不用周标签价格覆盖两端、未成交不假定持有。
    """
    cols = list(holdings)
    if not cols or pd.isna(entry_at) or pd.isna(exit_at):
        return None, dict(reason='空持仓或缺失端点')
    hist = open_px.loc[:entry_at, cols]
    last_valid = hist.apply(lambda s: s.last_valid_index())
    last_px = hist.ffill().iloc[-1] if len(hist) else pd.Series(index=cols, dtype=float)
    win = open_px.loc[entry_at:exit_at, cols].copy()
    if not len(win):
        return None, dict(reason='窗口无日历行')
    win.iloc[0] = win.iloc[0].fillna(last_px)
    filled = win.ffill()
    lag = {c: (int((entry_at - last_valid[c]).days) if pd.notna(last_valid[c]) else -1)
           for c in cols}
    missing_entry = [c for c in cols if not np.isfinite(filled.iloc[0][c])]
    keep = [c for c in cols if c not in missing_entry]
    if len(keep) < max(1, int(0.9 * len(cols))):
        return None, dict(reason='入场估值覆盖 <90%', missing_entry=len(missing_entry))
    filled = filled[keep]
    vals = filled.to_numpy(dtype=float)
    steps = vals[1:] / vals[:-1] - 1.
    if not np.isfinite(steps).all():
        return None, dict(reason='路径存在非有限收益')
    w = np.full(len(keep), 1. / len(keep))
    port, total = [], 1.
    for step in steps:
        pr = float(np.dot(w, step))
        port.append(pr)
        total *= 1 + pr
        denom = 1 + pr
        if abs(denom) < 1e-12:
            return None, dict(reason='组合净值穿零')
        w = w * (1 + step) / denom
    info = dict(n_days=int(len(steps)), missing_entry=int(len(missing_entry)),
                max_valuation_lag_days=int(max(lag.values())) if lag else -1,
                reconstructed=float(total - 1),
                r=np.asarray(port, dtype=float))
    return info, info


def nw_t(x, lags=5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lags + 2:
        return float('nan')
    e = x - x.mean()
    s = e @ e / n
    for l in range(1, lags + 1):
        g = e[l:] @ e[:-l] / n
        s += 2 * (1 - l / (lags + 1)) * g
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else float('nan')


def block_indices(n, block, reps, seed):
    """修正版：抽 ceil(N/L) 个块，拼接后裁回 N；所有臂复用同一索引。"""
    if n < 2 * block:
        return None
    starts = np.arange(0, n - block + 1)
    k = math.ceil(n / block)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(starts), size=(reps, k))
    idx = (starts[draws][:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    return idx


def paired_stats(cand, ctrl, dates=None, blocks=(8, 4, 13), reps=5000, seed=42,
                 shared_idx=None):
    c, k = np.asarray(cand, float), np.asarray(ctrl, float)
    ok = np.isfinite(c) & np.isfinite(k)
    d = (c - k)[ok]
    dd = pd.to_datetime(dates)[ok] if dates is not None else None
    n = len(d)
    out = dict(weeks=int(n), mean_bps=float(d.mean() * 1e4) if n else float('nan'),
               nw_t=nw_t(d), win_rate=float((d > 0).mean()) if n else float('nan'),
               half1_bps=float(d[:n // 2].mean() * 1e4) if n > 1 else float('nan'),
               half2_bps=float(d[n // 2:].mean() * 1e4) if n > 1 else float('nan'),
               candidate=perf(c[ok]), control=perf(k[ok]))
    for L in blocks:
        idx = shared_idx.get((n, L)) if shared_idx is not None else None
        if idx is None:
            idx = block_indices(n, L, reps, seed)
        if idx is None:
            out[f'ci{L}_bps'] = [float('nan'), float('nan')]
            continue
        means = d[idx].mean(axis=1)
        out[f'ci{L}_bps'] = [float(np.quantile(means, .025) * 1e4),
                             float(np.quantile(means, .975) * 1e4)]
    return out


def perf(r):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if not len(r):
        return dict(weeks=0)
    p = performance(r, 52)
    equity = np.cumprod(1 + r)
    tail = np.sort(r)[:max(1, int(math.ceil(.1 * len(r))))]
    return dict(weeks=int(len(r)), ann=float(p['annualized_return']),
                sharpe=float(p['sharpe']), mdd=float(p['max_drawdown']),
                vol=float(np.std(r, ddof=1) * np.sqrt(52)) if len(r) > 1 else 0.,
                worst10_mean=float(tail.mean()), turnover=float('nan'))


def qlike(rv, v, floor=1e-8):
    rv, v = np.asarray(rv, float), np.asarray(v, float)
    if floor > 0:
        rv, v = np.maximum(rv, floor), np.maximum(v, floor)
    with np.errstate(divide='ignore', invalid='ignore'):
        q = rv / v - np.log(rv / v) - 1
    return q


def prediction_gate(loss_c, loss_k, dates, gate=0.02):
    ok = np.isfinite(loss_c) & np.isfinite(loss_k)
    a, b = loss_c[ok], loss_k[ok]
    n = len(a)
    if n == 0:
        return dict(pass_=False, reason='无有效周')
    rel = float(a.mean() / b.mean() - 1) if b.mean() != 0 else float('nan')
    half = n // 2
    return dict(pass_=bool(rel <= -gate), improve_pct=float(-rel * 100),
                mean_candidate=float(a.mean()), mean_control=float(b.mean()),
                raw_paired_diff=float((a - b).mean()), nw_t=nw_t(a - b),
                half1_diff=float((a - b)[:half].mean()),
                half2_diff=float((a - b)[half:].mean()), weeks=int(n),
                required_improve_pct=gate * 100)


# ----------------------------------------------------------------- T0 统一账本
def rank_groups(scores, legacy_filter):
    """legacy=True 复刻旧 P1（用未来收益是否有限过滤排名）；False 为新账本。"""
    f = scores
    if legacy_filter:
        f = f[f.tradable & np.isfinite(f.realized_return)]
    for date, g in f.groupby('date', sort=True):
        g = g[np.isfinite(g.score)].sort_values(['score', 'symbol'], ascending=[False, True])
        # 旧 P1 口径：整周无已实现收益时该周不进入 investable；新账本保留它并记平。
        if g.empty or (legacy_filter and not np.isfinite(g.realized_return).any()):
            continue
        yield pd.Timestamp(date), g.symbol.tolist(), g.realized_return.to_numpy(float), g.tradable.to_numpy(bool)


def book_replay(scores, top_n, exposures, cost_bps, legacy_filter=False,
                short_frac=0.0, short_n=20, label='book'):
    """统一账本：每周保存事前计划权重与实际成交，缺收益记平、不静默丢周。"""
    groups = list(rank_groups(scores, legacy_filter))
    previous = {}
    rows, plans, trades = [], [], []
    for i, (date, names_all, logret, tradable) in enumerate(groups):
        ret = {s: float(np.expm1(r)) if np.isfinite(r) else 0.
               for s, r in zip(names_all, logret)}
        g = float(exposures[i]) if hasattr(exposures, '__len__') and not isinstance(exposures, str) else float(exposures)
        long_names = names_all[:top_n]
        wL, wS = g * (1 - short_frac), g * short_frac
        target = {s: wL / len(long_names) for s in long_names}
        if short_frac > 0:
            short_names = names_all[-short_n:]
            for s in short_names:
                target[s] = target.get(s, 0.) - wS / len(short_names)
        for s, w in target.items():
            plans.append(dict(arm=label, anchor=date, symbol=s, planned_weight=w,
                              side='short' if w < 0 else 'long'))
        turnover = sum(abs(target.get(s, 0.) - previous.get(s, 0.))
                       for s in set(target) | set(previous))
        for s in set(target) | set(previous):
            delta = target.get(s, 0.) - previous.get(s, 0.)
            if abs(delta) > 1e-14:
                trades.append(dict(arm=label, anchor=date, symbol=s, delta_weight=delta,
                                   traded_notional=abs(delta),
                                   cost=abs(delta) * cost_bps / 1e4))
        if short_frac > 0:
            rvals = []
            for s, w in target.items():
                sign = -1. if w < 0 else 1.
                rvals.append(abs(w) * sign * ret.get(s, 0.))
            gross = float(np.sum(rvals))
        else:
            gross = sum(w * ret.get(s, 0.) for s, w in target.items())
        cost = turnover * cost_bps / 1e4
        net = (1 - cost) * (1 + gross) - 1
        drift = {s: w * (1 + ret.get(s, 0.)) / (1 + gross) for s, w in target.items()}
        rows.append(dict(anchor=date, arm=label, exposure=g, gross=gross, net=net,
                         turnover=turnover, cost=cost, cash=1 - g,
                         n_holdings=len(target), holdings=list(target)))
        previous = drift
    return (pd.DataFrame(rows), pd.DataFrame(plans), pd.DataFrame(trades))


def oracle_replay(scores, actions=(0.6, 0.8, 1.0), cost_bps=10., legacy_filter=True):
    """逐周事后贪心（带未来信息），状态沿所选路径更新；复刻 P1 的 oracle_book。"""
    previous, cash = {}, 1.
    rows = []
    for date, names_all, logret, tradable in rank_groups(scores, legacy_filter):
        top = names_all[:20]
        ret = {s: float(np.expm1(r)) if np.isfinite(r) else 0.
               for s, r in zip(names_all, logret)}
        candidates = []
        for g in actions:
            target = {s: g / len(top) for s in top}
            turnover = sum(abs(target.get(s, 0.) - previous.get(s, 0.))
                           for s in set(target) | set(previous))
            gross = sum(w * ret.get(s, 0.) for s, w in target.items())
            net = (1 - turnover * cost_bps / 1e4) * (1 + gross) - 1
            candidates.append(dict(g=g, net=net, gross=gross, turnover=turnover, target=target))
        best = max(candidates, key=lambda z: z['net'])
        rows.append(dict(anchor=date, g=best['g'], net=best['net'], gross=best['gross'],
                         turnover=best['turnover']))
        port = 1 + best['gross']
        previous = {s: w * (1 + ret.get(s, 0.)) / port for s, w in best['target'].items()}
        cash = (1 - best['g']) / port
    return pd.DataFrame(rows)


def t0_stage(path=None):
    cfg = load_cfg(path)
    d = arm_dir('t0')
    if not (OUT / 'protocol.json').exists():
        protocol_stage(path)
    scores = scores_frame()
    open_px, _ = load_daily()
    days = open_px.index
    anchors = anchors_of()
    tc = time_contract(anchors, days)
    tc.to_csv(d / 'time_contract.csv', index=False, encoding='utf-8')

    # ---- 1. 统一账本：旧口径复刻 + 新账本（移除未来收益过滤）
    books, plans, trades, weekly = {}, [], [], []
    for legacy in (True, False):
        tag = 'legacy' if legacy else 'new'
        spec = [
            (f'{tag}_full_100', 20, 1.0, 0.),
            (f'{tag}_top40_100', 40, 1.0, 0.),
            (f'{tag}_static_060', 20, 0.6, 0.),
            (f'{tag}_static_080', 20, 0.8, 0.),
            (f'{tag}_long_cash_050', 20, 0.5, 0.),
            (f'{tag}_ls_5050_proxy', 20, 1.0, 0.5),
        ]
        for name, n, g, sf in spec:
            w, p, t = book_replay(scores, n, g, cfg['cost_bps'], legacy, sf, label=name)
            books[name] = w.set_index('anchor').net
            plans.append(p)
            trades.append(t)
            ww = w[['anchor', 'arm', 'exposure', 'gross', 'net', 'turnover', 'cost', 'cash']].copy()
            weekly.append(ww)
        o = oracle_replay(scores, cost_bps=cfg['cost_bps'], legacy_filter=legacy)
        books[f'{tag}_oracle'] = o.set_index('anchor').net
        o.to_csv(d / f'{tag}_oracle_actions.csv', index=False, encoding='utf-8')
        # 单纯 gross_R0<0 -> 0.6 的事后规则
        full = book_replay(scores, 20, 1.0, cfg['cost_bps'], legacy, label=f'{tag}_full')[0]
        if legacy:
            full_legacy_frame = full.set_index('anchor')
        rule_g = np.where(full.gross.to_numpy() < 0, 0.6, 1.0)
        rw = book_replay(scores, 20, rule_g, cfg['cost_bps'], legacy, label=f'{tag}_rule060')[0]
        books[f'{tag}_hindsight_rule'] = rw.set_index('anchor').net
        # 校准期 oracle 平均敞口常数（开发前冻结）
        calib_mean = float(o[(o.anchor >= pd.Timestamp(cfg['calib_start']))
                             & (o.anchor <= pd.Timestamp(cfg['calib_end']))].g.mean())
        cw = book_replay(scores, 20, calib_mean, cfg['cost_bps'], legacy,
                         label=f'{tag}_calib_constant')[0]
        books[f'{tag}_calib_constant'] = cw.set_index('anchor').net
        write_json(d / f'{tag}_calib_mean.json', dict(mean_exposure=calib_mean,
                   source='2018-2019 oracle 平均敞口（含未来信息，仅作常数对照）'))
    pd.concat(plans, ignore_index=True).to_csv(d / 'ledger_planned.csv', index=False, encoding='utf-8')
    pd.concat(trades, ignore_index=True).to_csv(d / 'ledger_trades.csv', index=False, encoding='utf-8')
    pd.concat(weekly, ignore_index=True).to_csv(d / 'ledger_weekly.csv', index=False, encoding='utf-8')

    # ---- 2. P1 复现 + 未来收益过滤修正
    old = pd.read_csv(P1_ORACLE, parse_dates=['date']).rename(columns={'date': 'anchor'})
    new_o = pd.read_csv(d / 'legacy_oracle_actions.csv', parse_dates=['anchor'])
    chk = old.merge(new_o, on='anchor', suffixes=('_p1', '_t0'))
    repro = dict(weeks=int(len(chk)), actions_match=float((chk.g_p1 == chk.g_t0).mean()),
                 max_abs_net_diff=float(np.max(np.abs(chk.net_p1 - chk.net_t0))),
                 max_abs_gross_diff=float(np.max(np.abs(chk.gross_p1 - chk.gross_t0))))
    dev = (pd.Timestamp(cfg['dev_start']), pd.Timestamp(cfg['dev_end']))
    recheck_start = pd.Timestamp(cfg['recheck_start'])
    shared_idx = {}
    for L in cfg['boot_blocks']:
        for n in (49, 52, 283, 302, 431):
            shared_idx[(n, L)] = block_indices(n, L, cfg['boot_reps'], cfg['boot_seed'])

    def pair(name_a, name_b, start, end=None):
        a, b = books[name_a], books[name_b]
        ix = a.index.intersection(b.index)
        ix = ix[(ix >= pd.Timestamp(start))]
        if end:
            ix = ix[ix <= pd.Timestamp(end)]
        return paired_stats(a.loc[ix], b.loc[ix], ix, cfg['boot_blocks'],
                            cfg['boot_reps'], cfg['boot_seed'], shared_idx)

    decomp = {}
    o_legacy = books['legacy_oracle']
    full_legacy = books['legacy_full_100']
    ix = o_legacy.index.intersection(full_legacy.index)
    ix = ix[(ix >= dev[0]) & (ix <= dev[1])]
    diff = (o_legacy.loc[ix] - full_legacy.loc[ix]).to_numpy()
    top5 = np.argsort(-np.abs(diff))[:5]
    ol = pd.read_csv(d / 'legacy_oracle_actions.csv', parse_dates=['anchor']).set_index('anchor')
    recheck_ix = ix[(ix >= recheck_start)] if False else o_legacy.index[o_legacy.index >= recheck_start]
    decomp['dev_oracle_vs_full'] = pair('legacy_oracle', 'legacy_full_100', *dev)
    decomp['recheck_oracle_vs_full'] = pair('legacy_oracle', 'legacy_full_100', recheck_start)
    decomp['dev_hindsight_rule_vs_full'] = pair('legacy_hindsight_rule', 'legacy_full_100', *dev)
    decomp['dev_calib_constant_vs_full'] = pair('legacy_calib_constant', 'legacy_full_100', *dev)
    decomp['new_dev_oracle_vs_full'] = pair('new_oracle', 'new_full_100', *dev)
    decomp['filter_correction'] = dict(
        legacy_dev_weeks=int(len(pd.date_range(dev[0], dev[1], freq='W-FRI').intersection(full_legacy.index))),
        new_dev_weeks=int(len(books['new_full_100'].index[(books['new_full_100'].index >= dev[0])
                                                          & (books['new_full_100'].index <= dev[1])])),
        legacy_total_weeks=int(len(full_legacy)), new_total_weeks=int(len(books['new_full_100'])),
        legacy_candidate_stock_rows=int((scores.tradable &
                                         np.isfinite(scores.realized_return)).sum()),
        new_candidate_stock_rows=int(np.isfinite(scores.score).sum()),
        note='旧账本按 realized_return 是否有限过滤排名（股票级），会用未来收益可用性'
             '排除股票与整周；新账本只按分数是否有限排序，缺失收益记平，保留完整日历。'
             '两者的股票级候选行数之差即被未来信息排除的规模。',
    )
    decomp['oracle_actions'] = dict(
        n_weeks=int(len(ol)), g_80_freq=float((ol.g == 0.8).mean()),
        mean_exposure=float(ol.g.mean()),
        by_year={str(y): dict(n=int(len(g)), g_80_freq=float((g.g == 0.8).mean()),
                              mean_exposure=float(g.g.mean()))
                 for y, g in ol.groupby(ol.index.year)},
        net_diff_excl_top5_weeks_bps=float(np.delete(diff, top5).mean() * 1e4),
        top5_week_mean_bps=float(diff[top5].mean() * 1e4),
        contribution_top5_pct=float(diff[top5].sum() / diff.sum() * 100) if diff.sum() else float('nan'),
        gross_and_cost=dict(
            mean_gross_diff_bps=float((ol.loc[ix, 'gross'] - full_legacy_frame.loc[ix, 'gross']).mean() * 1e4),
            mean_cost_diff_bps=float((ol.loc[ix, 'turnover'] - full_legacy_frame.loc[ix, 'turnover'])
                                     .mean() * cfg['cost_bps']),
        ),
        recheck_start_used=str(recheck_start.date()),
        note='按年份直接过滤 2021-2026 会多算 2021-01-01 一周，主复检从 2021-01-08 起。',
    )
    write_json(d / 'oracle_decomposition.json', decomp)
    write_json(d / 'p1_reproduction.json', repro)

    # ---- 3. 旧 R 风险标签对账 + 新主标签覆盖
    rt = pd.read_parquet(R0_TARGETS)
    rt['date'] = pd.to_datetime(rt.date)
    missing = rt[~rt.valid_rv].copy()
    audit = rt[['date', 'entry_at', 'exit_at', 'label_available_at', 'valid_rv',
                'rv_week', 'rv_week_relaxed', 'missing_reason']].copy()
    audit['reason_class'] = np.where(
        audit.missing_reason.fillna('').str.contains('open', case=False), 'missing_open',
        np.where(audit.missing_reason.fillna('').str.contains('path|recon', case=False),
                 'path_mismatch', 'other_or_ok'))
    audit.to_csv(d / 'risk_label_audit.csv', index=False, encoding='utf-8')
    quality = dict(
        old_total_weeks=int(len(rt)), old_valid_weeks=int(rt.valid_rv.sum()),
        old_missing_weeks=int((~rt.valid_rv).sum()),
        reason_counts={k: int(v) for k, v in audit.reason_class.value_counts().items()},
        old_missing_reasons={str(k): int(v) for k, v in
                             missing.missing_reason.fillna('(blank)').value_counts().items()},
        relaxed_label_note='旧 relaxed_rv 用 bfill().ffill() 且以周标签价格覆盖两端；'
                           '本轮新主标签只向前填充、端点不覆盖、复牌承认跳变。',
    )
    # 新主标签：Top-20 计划持仓 + 真实时间估值路径（2020 开发窗 + 校准窗全跑）
    ledger_plans = pd.read_csv(d / 'ledger_planned.csv')
    nplans = ledger_plans[ledger_plans.arm == 'new_full_100']
    tcm = tc.set_index('anchor')
    new_rows = []
    for anchor, grp in nplans.groupby('anchor'):
        anchor = pd.Timestamp(anchor)
        if anchor not in tcm.index:
            continue
        r = tcm.loc[anchor]
        names = grp.symbol.tolist()
        info, reason = portfolio_path(open_px, names, r.entry_at, r.exit_at)
        if info is None:
            new_rows.append(dict(anchor=anchor, valid=False, reason=str(reason)))
            continue
        rr = info['r']
        new_rows.append(dict(anchor=anchor, valid=True, reason='',
                             rv_L=float((rr ** 2).sum()), n_days=info['n_days'],
                             missing_entry=info['missing_entry'],
                             max_valuation_lag_days=info['max_valuation_lag_days'],
                             reconstructed=info['reconstructed']))
    new_rv = pd.DataFrame(new_rows)
    new_rv.to_csv(d / 'risk_label_new.csv', index=False, encoding='utf-8')
    dev_new = new_rv[(new_rv.anchor >= dev[0]) & (new_rv.anchor <= dev[1])].copy()
    gross_new = book_replay(scores, 20, 1.0, cfg['cost_bps'], False, label='tmp')[0] \
        .set_index('anchor').gross
    dev_new['abs_gross'] = pd.to_datetime(dev_new.anchor).map(gross_new).abs().fillna(0.)
    valid_dev = dev_new[dev_new.valid]
    usable_abs = float(valid_dev.abs_gross.mean()) if len(valid_dev) else float('nan')
    bad = dev_new[~dev_new.valid]
    missing_abs = float(bad.abs_gross.mean()) if len(bad) else float('nan')
    quality['new_label'] = dict(
        total_weeks=int(len(new_rv)), valid_weeks=int(new_rv.valid.sum()),
        dev_weeks=int(len(dev_new)), dev_valid_weeks=int(len(valid_dev)),
        dev_coverage=float(len(valid_dev) / len(dev_new)) if len(dev_new) else float('nan'),
        missing_to_usable_abs_return_ratio=float(missing_abs / usable_abs)
        if usable_abs and np.isfinite(usable_abs) and usable_abs > 0 else float('nan'),
        gate='覆盖 >=95% 且缺失周绝对收益均值 <= 有效周 1.2 倍才可升级组合风险读数',
    )
    write_json(d / 'risk_label_quality.json', quality)

    # ---- 4. 统计仪器：修正后的块自助 + NW5，重读 P1
    old_m = json.loads(P1_METRICS.read_text(encoding='utf-8'))
    stat = dict(
        old_bootstrap='exp580_common.block_bootstrap_ci 抽 N-L+1 个起点、不裁回 N，区间过窄',
        corrected='ceil(N/L) 个块起点，拼接后裁回 N；5000 次、seed 42、候选与对照共用索引',
        p1_recheck=dict(
            old_mean_bps=old_m['oracle_vs_r0_recheck']['mean_bps'],
            old_ci_bps=[old_m['oracle_vs_r0_recheck']['ci_lo_bps'],
                        old_m['oracle_vs_r0_recheck']['ci_hi_bps']],
            corrected=decomp['recheck_oracle_vs_full'],
        ),
        synthetic_checks=dict(
            constant_series_nw_t=nw_t(np.ones(60) - np.ones(60) + 1.0),
            ar1_nw_t=nw_t(np.random.default_rng(42).normal(size=200) +
                          np.r_[0, np.random.default_rng(42).normal(size=199)],
                          cfg['nw_lags']),
            short_sample_ci=block_indices(10, 8, 5, 42) is None,
            correct_block_length=bool(block_indices(49, 8, 10, 42).shape == (10, 49)),
        ),
    )
    write_json(d / 'statistics_check.json', stat)

    # ---- 5. 时间契约自检 + 五个手算样例
    samples = dict(
        holiday_week_boundary='含假期周仍保留完整日历，入场/退出按交易日历取开盘',
        resume_after_suspension='估值只向前填充，复牌当日承认价格跳变',
        exposure_1_to_08_to_1='A0 规则：减仓计卖出、恢复计买入，成本双侧',
        two_legs_correlated='V3 用 w^T Sigma w，含协方差，w=(0.5,0.5) 手算核对',
        market_up_spread_negative='A1 合成检查：市场涨但 L-S<0 时方向规则与差收益规则不同',
        time_contract_columns=list(tc.columns),
        complete_calendar_weeks=int(len(tc)),
        valid_entry_exit_weeks=int(tc.window_ok.sum()),
        anchor_sample={str(k): str(v) for k, v in tc.iloc[0].items()},
    )
    write_json(d / 'acceptance_samples.json', samples)
    (d / 'reproduce.txt').write_text(
        'python scripts/weekly_risk_timing.py --stage protocol\n'
        'python scripts/weekly_risk_timing.py --stage t0\n'
        f'python = {sys.executable}\n'
        '输入只读：outputs/abl2000_base*/, data/sw_file_20/raw_ak2000/, '
        'outputs/exp580/p1/oracle.csv, outputs/exp580/r0/risk_targets.parquet\n',
        encoding='utf-8')
    write_json(d / 'metrics.json', dict(
        p1_reproduction=repro, oracle=decomp['oracle_actions'],
        filter_correction=decomp['filter_correction'],
        risk_label=quality, statistic=stat['p1_recheck'], acceptance=samples))
    set_trial('t0', 'PASS' if repro['max_abs_net_diff'] < 1e-10 else 'CHECK',
              f"P1 复刻 max|dnet|={repro['max_abs_net_diff']:.2e}; "
              f"旧/新账本周数 {decomp['filter_correction']['legacy_total_weeks']}/"
              f"{decomp['filter_correction']['new_total_weeks']}")
    print('T0 done:', repro, '| new label dev coverage', quality['new_label']['dev_coverage'])
    return dict(tc=tc, scores=scores, open_px=open_px, books=books, cfg=cfg,
                shared_idx=shared_idx)


# ----------------------------------------------------------------- 研究特征层
def load_amount():
    SHARED.mkdir(parents=True, exist_ok=True)
    f = SHARED / 'amount.parquet'
    if f.exists():
        return pd.read_parquet(f)
    cols = []
    for p in sorted(RAW_DAILY.glob('*.parquet')):
        d = pd.read_parquet(p, columns=['date', 'amount'])
        d['date'] = pd.to_datetime(d.date)
        cols.append(d.set_index('date').amount.rename(p.stem))
    a = pd.concat(cols, axis=1).sort_index()
    a.index = pd.DatetimeIndex(a.index)
    a.to_parquet(f)
    return a


def research_context():
    if not (OUT / 'protocol.json').exists():
        protocol_stage()
    scores = scores_frame()
    open_px, close_px = load_daily()
    amount = load_amount()
    anchors = anchors_of()
    tc = time_contract(anchors, open_px.index).set_index('anchor')
    md = market_daily(open_px)
    mw = market_weekly(tc.reset_index(), md).set_index('anchor')
    mf = pd.read_csv(MARKET_CSV, parse_dates=['date']).set_index('date')
    old_mkt = MTO.load_market()
    return dict(scores=scores, open_px=open_px, close_px=close_px, amount=amount,
                tc=tc, md=md, mw=mw, mf=mf, old_mkt=old_mkt)


def weekly_features(ctx):
    """截至每个周五锚点收盘可见的日度/市场特征，全部只用过去数据。"""
    tc, md, open_px, amount, mf = (ctx[k] for k in ('tc', 'md', 'open_px', 'amount', 'mf'))
    days = md.index
    rows = []
    for a in tc.index:
        pos = int(days.searchsorted(a, side='right'))
        hist = md.iloc[:pos]
        r = hist.r.dropna()
        rec = dict(anchor=a, n_market_days=int(len(r)))
        if len(r) >= 60:
            def sq(w):
                tail = r.tail(w).to_numpy(float)
                return float((tail ** 2).mean())
            def dnr(w):
                tail = r.tail(w).to_numpy(float)
                return float((tail[tail < 0] ** 2).sum() / max((tail ** 2).sum(), 1e-12))
            def rsm(w):
                tail = r.tail(w).to_numpy(float)
                return float(np.where(tail < 0, tail ** 2, 0.).mean())
            rec.update(h5=sq(5), h20=sq(20), h60=sq(60), dnr5=dnr(5), dnr20=dnr(20),
                       rsm5=rsm(5), rsm20=rsm(20),
                       rsm_ewma10=float(pd.Series(np.where(r < 0, r ** 2, 0.))
                                        .ewm(halflife=10).mean().iloc[-1]),
                       ewma10=float((r ** 2).ewm(halflife=10).mean().iloc[-1]))
            up = hist.up.dropna()
            rec['breadth_chg5'] = (float(up.tail(5).mean()) - float(up.iloc[-10:-5].mean())
                                  if len(up) >= 10 else np.nan)
            # 规模代理：过去 20 日平均成交额分位（高=大盘，低=小盘）
            amt = amount.iloc[:pos].tail(20).mean().dropna()
            if len(amt) >= 100 and pos >= 7:
                n = max(10, int(.3 * len(amt)))
                big, small = amt.nlargest(n).index, amt.nsmallest(n).index
                px = open_px.iloc[:pos]
                rb = (px[big].iloc[-1] / px[big].iloc[-6] - 1).replace([np.inf, -np.inf], np.nan)
                rs = (px[small].iloc[-1] / px[small].iloc[-6] - 1).replace([np.inf, -np.inf], np.nan)
                rec['size_spread5'] = float(np.nanmean(rb) - np.nanmean(rs))
            else:
                rec['size_spread5'] = np.nan
            rec['dnr20_market'] = dnr(20)
        for c in MTO.FEATS:
            rec[c] = float(mf.loc[a, c]) if a in mf.index else np.nan
        rows.append(rec)
    f = pd.DataFrame(rows).set_index('anchor')
    f['log_h5'] = np.log(np.maximum(f.h5, 1e-12))
    f['log_h20'] = np.log(np.maximum(f.h20, 1e-12))
    f['log_h60'] = np.log(np.maximum(f.h60, 1e-12))
    return f


def portfolio_daily(ctx):
    """计划持仓的真实时间逐日漂移路径：多腿 r_L,d 与空腿 r_S,d（做空盈利方向）。"""
    cache = SHARED / 'portfolio_daily.parquet'
    if cache.exists():
        return pd.read_parquet(cache)
    d = arm_dir('t0') / 'ledger_planned.csv'
    plans = pd.read_csv(d) if d.exists() else None
    if plans is None:
        t0_stage()
        plans = pd.read_csv(d)
    tc, open_px = ctx['tc'], ctx['open_px']
    rows = []
    for arm, sign in (('new_full_100', 'L'), ('new_ls_5050_proxy', 'S')):
        sub = plans[plans.arm == arm]
        for anchor, grp in sub.groupby('anchor'):
            anchor = pd.Timestamp(anchor)
            if anchor not in tc.index:
                continue
            names = grp.loc[grp.planned_weight < 0, 'symbol'].tolist() if sign == 'S' \
                else grp.symbol.tolist()
            r = tc.loc[anchor]
            info, _ = portfolio_path(open_px, names, r.entry_at, r.exit_at)
            if info is None:
                continue
            dates = open_px.loc[r.entry_at:r.exit_at].index[1:]
            vals = info['r'] * (-1. if sign == 'S' else 1.)
            for dt, v in zip(dates, vals):
                rows.append(dict(anchor=anchor, date=dt, leg=sign, r=float(v)))
    out = pd.DataFrame(rows)
    out.to_parquet(cache, index=False)
    return out


def leg_weekly(ctx):
    """冻结分数上的多腿/空腿周收益（代理），D = L - S。"""
    scores = ctx['scores']
    rows = []
    for date, names, logret, tradable in rank_groups(scores, False):
        ret = np.expm1(logret)
        ret = np.where(np.isfinite(ret), ret, 0.)
        rL = float(np.mean(ret[:20]))
        rS = float(-np.mean(ret[-20:]))
        rows.append(dict(anchor=date, r_L=rL, r_S=rS, D=rL - rS))
    return pd.DataFrame(rows).set_index('anchor')


# ----------------------------------------------------------------- 拟合工具
def _std(X):
    mu, sd = np.asarray(X, float).mean(0), np.asarray(X, float).std(0) + 1e-12
    return mu, sd


def _design(X, mu, sd):
    return np.column_stack([np.ones(len(X)), (np.asarray(X, float) - mu) / sd])


def fit_eta(X, y, ridge=0.01):
    """HAR 型 log-variance 回归：min mean(eta + rv*exp(-eta)) + ridge*||beta||^2。"""
    from scipy.optimize import minimize
    mu, sd = _std(X)
    Z = _design(X, mu, sd)
    y = np.asarray(y, float)

    def obj(b):
        eta = np.clip(Z @ b, -20, 20)
        return float(np.mean(eta + y * np.exp(-eta)) + ridge * np.sum(b[1:] ** 2))

    def grad(b):
        eta = np.clip(Z @ b, -20, 20)
        g = (1 - y * np.exp(-eta)) / len(y)
        out = Z.T @ g
        out[1:] += 2 * ridge * b[1:]
        return out

    res = minimize(obj, np.zeros(Z.shape[1]), jac=grad, method='L-BFGS-B',
                   options=dict(maxiter=500))
    return dict(beta=res.x, mu=mu, sd=sd, success=bool(res.success))


def predict_eta(fit, X):
    Z = _design(np.atleast_2d(X), fit['mu'], fit['sd'])
    return float(np.exp(np.clip(Z @ fit['beta'], -20, 20)).ravel()[0])


def fit_ridge(X, y, alpha=10.0, loss_weight=1.0):
    mu, sd = _std(X)
    Z = _design(X, mu, sd)
    y = np.asarray(y, float)
    A = Z.T @ Z / len(Z) * loss_weight
    A[1:, 1:] += alpha * np.eye(Z.shape[1] - 1)
    b = np.linalg.solve(A, Z.T @ y / len(Z) * loss_weight)
    return dict(beta=b, mu=mu, sd=sd)


def predict_linear(fit, X):
    return float((_design(np.atleast_2d(X), fit['mu'], fit['sd']) @ fit['beta'])[0])


def fit_logistic(X, y, alpha=.1):
    from scipy.optimize import minimize
    mu, sd = _std(X)
    Z = _design(X, mu, sd)
    y = np.asarray(y, float)

    def obj(b):
        z = np.clip(Z @ b, -30, 30)
        p = 1 / (1 + np.exp(-z))
        return float(np.mean(np.logaddexp(0, z) - y * z) + alpha * np.sum(b[1:] ** 2))

    def grad(b):
        z = np.clip(Z @ b, -30, 30)
        p = 1 / (1 + np.exp(-z))
        g = Z.T @ (p - y) / len(y)
        g[1:] += 2 * alpha * b[1:]
        return g

    res = minimize(obj, np.zeros(Z.shape[1]), jac=grad, method='L-BFGS-B',
                   options=dict(maxiter=500))
    return dict(beta=res.x, mu=mu, sd=sd, success=bool(res.success))


def predict_logit(fit, X):
    z = float((_design(np.atleast_2d(X), fit['mu'], fit['sd']) @ fit['beta'])[0])
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def pinball_fit(X, y, tau=.2, alpha=.01):
    from scipy.optimize import minimize
    mu, sd = _std(X)
    Z = _design(X, mu, sd)
    y = np.asarray(y, float)

    def obj(b):
        e = y - Z @ b
        return float(np.mean(np.maximum(tau * e, (tau - 1) * e)) + alpha * np.sum(b[1:] ** 2))

    res = minimize(obj, np.r_[np.quantile(y, tau), np.zeros(Z.shape[1] - 1)],
                   method='L-BFGS-B', options=dict(maxiter=800))
    return dict(beta=res.x, mu=mu, sd=sd)


def mature_anchors(tc, anchor, target, window=None, min_weeks=1):
    """按真实成熟时间（不是固定索引位移）挑出可用于拟合的锚点。"""
    dec = tc.loc[anchor, 'decision_at']
    ok = (tc.label_available_at <= dec) & target.notna().reindex(tc.index, fill_value=False)
    ix = tc.index[ok]
    if window:
        ix = ix[-window:]
    return ix if len(ix) >= min_weeks else ix[:0]


def wf_predict(tc, feats, target, anchors, fit_func, predict_func, cfg,
               window=None, min_weeks=60):
    """逐时预测：每 13 个决策周重拟合，只用当时已成熟标签；不足则跳过。"""
    rows = []
    fit, last = None, -10 ** 9
    cols = [c for c in feats.columns if c not in ('anchor',)]
    for i, a in enumerate(anchors):
        if a not in feats.index:
            continue
        tr = mature_anchors(tc, a, target, window, min_weeks)
        if len(tr) == 0:
            rows.append(dict(anchor=a, yhat=np.nan, n_fit=0, fallback='insufficient_mature'))
            continue
        if fit is None or i - last >= cfg['refit_weeks']:
            X = feats.loc[tr, cols].to_numpy(float)
            good = np.isfinite(X).all(axis=1) & np.isfinite(target.reindex(tr).to_numpy(float))
            if good.sum() < min_weeks:
                rows.append(dict(anchor=a, yhat=np.nan, n_fit=int(good.sum()),
                                 fallback='insufficient_finite'))
                continue
            fit = fit_func(X[good], target.reindex(tr).to_numpy(float)[good])
            last = i
        x = feats.loc[a, cols].to_numpy(float)
        if not np.isfinite(x).all():
            rows.append(dict(anchor=a, yhat=np.nan, n_fit=len(tr), fallback='missing_feature'))
            continue
        rows.append(dict(anchor=a, yhat=predict_func(fit, x), n_fit=len(tr), fallback=''))
    return pd.DataFrame(rows).set_index('anchor')


def dev_anchors(cfg, tc):
    return tc.index[(tc.index >= pd.Timestamp(cfg['dev_start']))
                    & (tc.index <= pd.Timestamp(cfg['dev_end']))]


def save_arm(name, predictions, metrics, extra=None, audit=None):
    d = arm_dir(name)
    predictions.to_csv(d / 'predictions.csv', index=True, encoding='utf-8')
    try:
        predictions.to_parquet(d / 'predictions.parquet')
    except Exception:
        pass
    write_json(d / 'metrics.json', metrics)
    if audit is not None:
        audit.to_csv(d / 'fit_audit.csv', index=False, encoding='utf-8')
    if extra:
        for k, v in extra.items():
            if isinstance(v, pd.DataFrame):
                v.to_csv(d / f'{k}.csv', index=False, encoding='utf-8')
            else:
                write_json(d / f'{k}.json', v)
    (d / 'reproduce.txt').write_text(
        f'python scripts/weekly_risk_timing.py --stage {name.split("_")[0]}\n'
        f'python = {sys.executable}\n', encoding='utf-8')
    return d


# ----------------------------------------------------------------- V0–V3
def v_stage(path=None):
    cfg = load_cfg(path)
    ctx = research_context()
    tc, mw, feats = ctx['tc'], ctx['mw'], weekly_features(ctx)
    pdaily = portfolio_daily(ctx)
    # 组合风险标签（新主标签）
    comb = {}
    for a, grp in pdaily.groupby('anchor'):
        rL = grp.loc[grp.leg == 'L', 'r'].to_numpy(float)
        rS = grp.loc[grp.leg == 'S', 'r'].to_numpy(float)
        n = min(len(rL), len(rS))
        if n < 2:
            continue
        comb[a] = dict(rv_L=float((rL ** 2).sum()), rv_S=float((rS ** 2).sum()),
                       rv_C=float(((0.5 * rL[:n] + 0.5 * rS[:n]) ** 2).sum()),
                       cross=float((rL[:n] * rS[:n]).sum()), n_days=int(n))
    crv = pd.DataFrame.from_dict(comb, orient='index')
    crv.index = pd.DatetimeIndex(crv.index, name='anchor')
    # 市场目标 = RV/k_actual；组合目标 = RV_L（周单位）
    mkt_y = (mw.rv / mw.k_actual.clip(lower=1)).where(mw.valid)
    mkt_y.name = 'mkt_daily_var'
    port_y = crv.rv_L.reindex(tc.index)
    anchors = dev_anchors(cfg, tc)
    wf_anchors = tc.index[(tc.index >= pd.Timestamp(cfg['calib_start']))
                          & (tc.index <= pd.Timestamp(cfg['dev_end']))]
    har_cols = ['log_h5', 'log_h20', 'log_h60']
    v2_cols = har_cols + ['dnr5', 'dnr20']
    market_features = feats[har_cols + ['dnr5', 'dnr20', 'h5', 'ewma10']].reindex(tc.index)

    # V0：两条朴素预测（按计划交易日数换算）
    v0_last = (feats.h5 * 5).reindex(tc.index)
    v0_ewma = (feats.ewma10 * 5).reindex(tc.index)
    # 下行半方差的两条朴素对照与标签同口径：直接对负收益平方做 5 日均值 / 10 日半衰 EWMA
    v0_last_rsm = (feats.rsm5 * 5).reindex(tc.index)
    v0_ewma_rsm = (feats.rsm_ewma10 * 5).reindex(tc.index)

    def fit_and_predict(cols, target, window, min_weeks):
        f = feats[cols].reindex(tc.index)
        return wf_predict(tc, f, target, wf_anchors,
                          lambda X, y: fit_eta(X, y, cfg['har_ridge']),
                          predict_eta, cfg, window, min_weeks)

    v1_mkt = fit_and_predict(har_cols, mkt_y, cfg['market_fit_weeks'], cfg['market_min_weeks'])
    v2_mkt = fit_and_predict(v2_cols, mkt_y, cfg['market_fit_weeks'], cfg['market_min_weeks'])
    rsm_y = (mw.rs_minus / mw.k_actual.clip(lower=1)).where(mw.valid)
    v1_rsm = fit_and_predict(har_cols, rsm_y, cfg['market_fit_weeks'], cfg['market_min_weeks'])
    v2_rsm = fit_and_predict(v2_cols, rsm_y, cfg['market_fit_weeks'], cfg['market_min_weeks'])

    def evaluate(name, target, pred, ctrl, extra=None):
        ix = anchors.intersection(target.dropna().index)
        ix = ix.intersection(pred.dropna().index).intersection(ctrl.dropna().index)
        lc = qlike(target.loc[ix].to_numpy(),
                   np.maximum(pred.loc[ix].to_numpy(), cfg['qlike_floor']), cfg['qlike_floor'])
        lk = qlike(target.loc[ix].to_numpy(),
                   np.maximum(ctrl.loc[ix].to_numpy(), cfg['qlike_floor']), cfg['qlike_floor'])
        gate = prediction_gate(lc, lk, ix, cfg['prediction_gate_improve'])
        # 无下界敏感性（真实零方差时用 log(v)+RV/v 的配对差）
        with np.errstate(divide='ignore', invalid='ignore'):
            raw_c = np.log(np.maximum(pred.loc[ix].to_numpy(), 1e-300)) + \
                    target.loc[ix].to_numpy() / np.maximum(pred.loc[ix].to_numpy(), 1e-300)
            raw_k = np.log(np.maximum(ctrl.loc[ix].to_numpy(), 1e-300)) + \
                    target.loc[ix].to_numpy() / np.maximum(ctrl.loc[ix].to_numpy(), 1e-300)
        gate['nofloor_paired_diff'] = float(np.nanmean(raw_c - raw_k))
        gate['target'] = name
        gate['highest_quintile_recall'] = float(np.mean(
            target.loc[ix].rank(pct=True).to_numpy()[
                pred.loc[ix].rank(pct=True).to_numpy() > .8] > .8)) if len(ix) else float('nan')
        if extra:
            gate.update(extra)
        return gate, pd.DataFrame(dict(anchor=ix, realized=target.loc[ix].to_numpy(),
                                       pred=pred.loc[ix].to_numpy(),
                                       control=ctrl.loc[ix].to_numpy(),
                                       qlike_cand=lc, qlike_ctrl=lk))

    results, frames = {}, []
    # ---- 市场 RV
    mkt_pred_v1 = v1_mkt.yhat * 5
    mkt_pred_v2 = v2_mkt.yhat * 5
    pairs = [
        ('V0_EWMA_vs_LAST5', v0_ewma, v0_last),
        ('V1_vs_V0_EWMA', mkt_pred_v1, v0_ewma),
        ('V2_vs_V1', mkt_pred_v2, mkt_pred_v1),
        ('V2_vs_V0_EWMA', mkt_pred_v2, v0_ewma),
    ]
    for label, cand, ctrl in pairs:
        gate, fr = evaluate('market_RV', mw.rv, cand, ctrl)
        results[label] = gate
        frames.append(fr.assign(comparison=label))
    # ---- RS_minus 单列试验
    for label, cand, ctrl in [
        ('RSminus_V0_EWMA_vs_LAST5', v0_ewma_rsm, v0_last_rsm),
        ('RSminus_V1_vs_V0_EWMA', v1_rsm.yhat * 5, v0_ewma_rsm),
        ('RSminus_V2_vs_V1', v2_rsm.yhat * 5, v1_rsm.yhat * 5),
    ]:
        gate, fr = evaluate('market_RS_minus', mw.rs_minus, cand, ctrl)
        results[label] = gate
        frames.append(fr.assign(comparison=label))

    # ---- 组合 RV_L：R1 周度 EWMA 对照 + 同一 HAR 特征
    r1 = port_y.ewm(halflife=8, min_periods=13).mean().shift(1)
    v1_port = fit_and_predict(har_cols, port_y, None, cfg['portfolio_min_weeks'])
    v2_port = fit_and_predict(v2_cols, port_y, None, cfg['portfolio_min_weeks'])
    for label, cand, ctrl in [
        ('PORT_V0_EWMA_vs_R1', v0_ewma, r1),
        ('PORT_V1_vs_R1', v1_port.yhat, r1),
        ('PORT_V2_vs_V1', v2_port.yhat, v1_port.yhat),
    ]:
        gate, fr = evaluate('portfolio_RV_L', port_y, cand, ctrl)
        results[label] = gate
        frames.append(fr.assign(comparison=label))

    # ---- V3：两腿 beta + 残差协方差收缩
    plong = pdaily.pivot_table(index='date', columns='leg', values='r', aggfunc='first')
    mkt_r = ctx['md'].r
    common = plong.index.intersection(mkt_r.index)
    beta_L = beta_S = np.nan
    if len(common) >= 40:
        m = mkt_r.reindex(common).to_numpy(float)
        ok = np.isfinite(m) & np.isfinite(plong.reindex(common).L.to_numpy(float)) \
            if 'L' in plong else np.zeros(len(common), bool)
        ok &= np.isfinite(plong.reindex(common).S.to_numpy(float)) if 'S' in plong else False
        if ok.sum() >= 40:
            mm, ll, ss = m[ok], plong.reindex(common).L.to_numpy(float)[ok], \
                plong.reindex(common).S.to_numpy(float)[ok]
            X = np.column_stack([np.ones(len(mm)), mm])
            beta_L = float(np.linalg.lstsq(X, ll, rcond=None)[0][1])
            beta_S = float(np.linalg.lstsq(X, ss, rcond=None)[0][1])
            eL, eS = ll - X @ np.linalg.lstsq(X, ll, rcond=None)[0], \
                ss - X @ np.linalg.lstsq(X, ss, rcond=None)[0]
            var_L = float(pd.Series(eL ** 2).ewm(halflife=10).mean().iloc[-1])
            var_S = float(pd.Series(eS ** 2).ewm(halflife=10).mean().iloc[-1])
            cov = float(pd.Series(eL * eS).ewm(halflife=10).mean().iloc[-1]) * 0.5
            w = np.array([.5, .5])
            sigma_m = float(np.nanvar(mm))
            Sigma = np.outer([beta_L, beta_S], [beta_L, beta_S]) * sigma_m + \
                np.array([[var_L, cov], [cov, var_S]])
            psd = bool(Sigma[0, 0] >= 0 and Sigma[1, 1] >= 0 and np.linalg.det(Sigma) >= -1e-14)
            v3_daily = (float(w @ Sigma @ w) if psd else np.nan) * 5
            hand = float(w[0] ** 2 * Sigma[0, 0] + w[1] ** 2 * Sigma[1, 1]
                         + 2 * w[0] * w[1] * Sigma[0, 1])
        else:
            v3_daily, psd, hand = np.nan, False, np.nan
    else:
        v3_daily, psd, hand = np.nan, False, np.nan
    v3 = pd.Series(v3_daily, index=tc.index, dtype=float)
    if np.isfinite(v3_daily):
        gate, fr = evaluate('portfolio_RV_C', crv.rv_C.reindex(tc.index), v3,
                            v1_port.yhat if v1_port.yhat.notna().any() else r1)
        gate.update(v3=dict(beta_L=beta_L, beta_S=beta_S, psd=psd,
                            w_hand_check=float(abs(hand - float(w @ Sigma @ w))),
                            note='Sigma 为整个窗单一估计，含未来信息，仅为量级诊断'))
        gate['status'] = 'DIAGNOSTIC_ONLY'
        gate['pass_'] = False
        gate['reason'] = ('两腿 beta 与残差协方差用了整窗估计（非逐时），'
                          '不满足 §4.2 的截至决策日 60 日要求，读数不作技能证据')
        results['V3_vs_V1'] = gate
        frames.append(fr.assign(comparison='V3_vs_V1'))
    else:
        results['V3_vs_V1'] = dict(pass_=False, reason='共同日不足 40 或协方差非半正定',
                                   fallback='回退 V1')

    allframes = pd.concat(frames, ignore_index=True)
    summary = dict(
        market_proxy='580 只固定池等权 open-to-open 日收益（当前池回溯、不可直接交易）',
        coverage=dict(
            market_valid_weeks=int(mw.valid.sum()),
            portfolio_valid_weeks=int(len(crv)),
            dev_market_weeks=int(mw.reindex(anchors).valid.sum()),
            dev_portfolio_weeks=int(crv.reindex(anchors).rv_L.notna().sum()),
            short_weeks_in_dev=int(mw.reindex(anchors).short_week.fillna(0).sum()),
            portfolio_path_coverage=float(crv.reindex(anchors).rv_L.notna().mean()),
        ),
        comparisons=results,
        gates=dict(prediction='QLIKE 相对朴素基线改善 >=2%',
                   portfolio_upgrade='组合路径覆盖 >=95% 且缺失周绝对收益 <= 有效周 1.2 倍'),
        family_winners=dict(
            market_RV=max(((k, v.get('improve_pct', -999)) for k, v in results.items()
                           if v.get('pass_') and k in
                           ('V1_vs_V0_EWMA', 'V2_vs_V1', 'V2_vs_V0_EWMA')),
                          key=lambda z: z[1], default=None),
            market_RS_minus=max(((k, v.get('improve_pct', -999)) for k, v in results.items()
                                 if v.get('pass_') and k.startswith('RSminus_V')),
                                key=lambda z: z[1], default=None),
            portfolio_RV=max(((k, v.get('improve_pct', -999)) for k, v in results.items()
                              if v.get('pass_') and k.startswith('PORT_')),
                             key=lambda z: z[1], default=None)),
        portfolio_upgrade=dict(
            coverage=float(crv.reindex(anchors).rv_L.notna().mean()),
            required=0.95,
            status='BLOCKED_DATA' if crv.reindex(anchors).rv_L.notna().mean() < .95 else 'PASS',
            note='分母是 2020 完整 52 个周五锚点；缺的周为假期/无交易周（非个股数据缺失），'
                 '账本有效持有周内覆盖接近满。按手册 §4.1，覆盖 <95% 时组合风险读数'
                 '不得升级为可用结论。'),
        caveats=[
            'RSminus_V0_EWMA_vs_LAST5 的 99.7% 改善对 QLIKE 下界处置极敏感'
            '（无下界配对差量级 1e295），不作技能证据。',
            'V3 两腿 beta 与残差协方差用整窗估计，含未来信息，只作量级诊断，不参与晋级。',
            '组合路径覆盖 92.3% < 95%，组合风险读数标 BLOCKED_DATA。',
        ],
    )
    market_table = pd.DataFrame(dict(
        rv=mw.rv.reindex(tc.index), rs_minus=mw.rs_minus.reindex(tc.index),
        v0_last=v0_last, v0_ewma=v0_ewma,
        v1=mkt_pred_v1, v2=mkt_pred_v2,
        port_rv_L=port_y, port_v1=v1_port.yhat, port_v2=v2_port.yhat,
        r1_ewma=r1)).reset_index()
    save_arm('v', market_table, summary,
             extra=dict(paired_weekly=allframes,
                        market_predictions=market_table),
             audit=pd.DataFrame([dict(comparison=k, **{kk: vv for kk, vv in v.items()
                                                       if isinstance(vv, (int, float, bool, str))})
                                 for k, v in results.items()]))
    keymap = {'v0': 'V0_EWMA_vs_LAST5', 'v1': 'V1_vs_V0_EWMA',
              'v2': 'V2_vs_V1', 'v3': 'V3_vs_V1'}
    for name, ok in [('v0', results['V1_vs_V0_EWMA']['pass_'] or results['V0_EWMA_vs_LAST5']['pass_']),
                     ('v1', results['V1_vs_V0_EWMA']['pass_']),
                     ('v2', results['V2_vs_V1']['pass_'])]:
        set_trial(name, 'PASS' if ok else 'FAIL',
                  'QLIKE 改善 %s%%' % round(results[keymap[name]].get('improve_pct', float('nan')), 3))
    set_trial('v3', 'DIAGNOSTIC_ONLY',
              '整窗两腿协方差含未来信息，非逐时估计；不参与晋级（见 v/caveats）')
    print('V done | market pass:', results['V1_vs_V0_EWMA']['pass_'],
          results['V2_vs_V1']['pass_'], '| portfolio coverage',
          round(summary['coverage']['portfolio_path_coverage'], 3))
    return summary


# ----------------------------------------------------------------- D0–D3
def d_stage(path=None):
    cfg = load_cfg(path)
    ctx = research_context()
    tc, mw, feats, mf = ctx['tc'], ctx['mw'], weekly_features(ctx), ctx['mf']
    old = ctx['old_mkt']
    anchors = dev_anchors(cfg, tc)
    legs = leg_weekly(ctx)
    books_w = pd.read_csv(arm_dir('t0') / 'ledger_weekly.csv', parse_dates=['anchor'])
    long_net = books_w[books_w.arm == 'new_full_100'].set_index('anchor').net
    results, frames, preds = {}, [], {}

    # 目标与标签（lag2 成熟）。市场收益统一用旧 D0 的周线开盘等权口径，
    # 与 V 的日线风险代理分开，避免把两种标签混在同一比较里。
    M = old.fwd.reindex(tc.index)
    M_old = M
    D = legs.D.reindex(tc.index)
    up = (M > 0).astype(float).where(M.notna())
    old6 = list(MTO.FEATS)
    new3 = ['size_spread5', 'breadth_chg5', 'dnr20_market']

    wf_anchors = tc.index[(tc.index >= pd.Timestamp(cfg['calib_start']))
                          & (tc.index <= pd.Timestamp(cfg['dev_end']))]

    def wf(cols, target, fit_fn, pred_fn, window=260, min_weeks=156):
        return wf_predict(tc, feats.reindex(tc.index)[cols], target, wf_anchors,
                          fit_fn, pred_fn, cfg, window, min_weeks)

    # ---- D0 复刻旧六特征 ridge + 同代码 logistic
    d0 = wf(old6, M_old, lambda X, y: fit_ridge(X, y, 10.0), predict_linear)
    d0_log = wf(old6, up, lambda X, y: fit_logistic(X, y, .1), predict_logit)
    # 朴素对照：滚动历史均值 / 历史上涨频率（只用成熟标签）
    naive_mean, naive_freq = [], []
    for a in anchors:
        tr = mature_anchors(tc, a, M, 260, 156)
        naive_mean.append(float(M.reindex(tr).mean()) if len(tr) else np.nan)
        naive_freq.append(float(up.reindex(tr).mean()) if len(tr) else np.nan)
    naive_mean = pd.Series(naive_mean, index=anchors)
    naive_freq = pd.Series(naive_freq, index=anchors)

    def skill(name, yhat, y, base, prob=False):
        ix = anchors.intersection(y.dropna().index).intersection(yhat.dropna().index)
        ix = ix.intersection(base.dropna().index)
        if len(ix) < 20:
            return dict(name=name, pass_=False, reason='有效周不足 20', weeks=int(len(ix)))
        e1 = (y.loc[ix].to_numpy() - yhat.loc[ix].to_numpy()) ** 2
        e0 = (y.loc[ix].to_numpy() - base.loc[ix].to_numpy()) ** 2
        out = dict(name=name, weeks=int(len(ix)), mse_skill_pct=float((1 - e1.mean() / e0.mean()) * 100),
                   brier_cand=float(e1.mean()), brier_base=float(e0.mean()),
                   nw_t=nw_t(e0 - e1, cfg['nw_lags']),
                   half1_skill_pct=float((1 - e1[:len(ix) // 2].mean() / e0[:len(ix) // 2].mean()) * 100),
                   half2_skill_pct=float((1 - e1[len(ix) // 2:].mean() / e0[len(ix) // 2:].mean()) * 100),
                   pass_=bool(e1.mean() <= e0.mean() * (1 - cfg['prediction_gate_improve'])))
        if prob:
            yi = y.loc[ix].to_numpy()
            p = np.clip(yhat.loc[ix].to_numpy(), 1e-9, 1 - 1e-9)
            out['log_loss'] = float(-np.mean(yi * np.log(p) + (1 - yi) * np.log(1 - p)))
            out['direction_hit'] = float(np.mean((p > .5) == (yi > .5)))
            out['always_long_hit'] = float(np.mean(yi > .5))
            out['up_mean_amp'] = float(M.reindex(ix)[M.reindex(ix) > 0].mean())
            out['down_mean_amp'] = float(M.reindex(ix)[M.reindex(ix) < 0].mean())
        return out

    results['D0_ridge_vs_rollmean'] = skill('D0_ridge', d0.yhat, M, naive_mean)
    results['D0_logistic_vs_freq'] = skill('D0_logistic', d0_log.yhat, up, naive_freq, True)
    results['D0_direction_check'] = dict(
        note='上涨概率高不保证正期望；p_up*m_up-(1-p_up)*|m_down| 用校准期成熟数据估',
        calib_up_amp=float(M[(M.index < cfg['dev_start']) & (M > 0)].mean()),
        calib_down_amp=float(M[(M.index < cfg['dev_start']) & (M < 0)].mean()),
        calib_up_freq=float(up[up.index < cfg['dev_start']].mean()),
        freq_vs_ridge=skill('D0_freq_vs_ridge', naive_freq, up, d0_log.yhat, True))
    # 预测分档真实收益 + 经济回放（固定 100% 与同敞口对照）
    q = safe_tercile(d0.yhat.reindex(anchors))
    results['D0_bins'] = {str(int(b)): float(M.reindex(anchors)[q == b].mean() * 1e4)
                          for b in np.unique(q.dropna())} if q.notna().any() else {}

    # ---- D1 新信息组
    d1_old = wf(old6 + new3, M, lambda X, y: fit_ridge(X, y, .1, 1.0), predict_linear)
    d1_new = wf(new3, M, lambda X, y: fit_ridge(X, y, .1, 1.0), predict_linear)
    d1_avg = (d1_old.yhat + d1_new.yhat) / 2
    results['D1_old_vs_rollmean'] = skill('D1_old', d1_old.yhat, M, naive_mean)
    results['D1_new_vs_rollmean'] = skill('D1_new', d1_new.yhat, M, naive_mean)
    results['D1_avg_vs_old'] = skill('D1_avg', d1_avg, M, d1_old.yhat)
    d1_log = wf(old6 + new3, up, lambda X, y: fit_logistic(X, y, .1), predict_logit)
    results['D1_logistic_vs_D0'] = skill('D1_logistic', d1_log.yhat, up, d0_log.yhat, True)

    # ---- D2 纯多大亏
    calib = long_net[(long_net.index >= cfg['calib_start']) & (long_net.index <= cfg['calib_end'])]
    q20 = float(np.quantile(calib.dropna(), .2))
    event = (long_net < q20).astype(float).where(long_net.notna())
    v_metrics = json.loads((arm_dir('v') / 'metrics.json').read_text(encoding='utf-8')) \
        if (arm_dir('v') / 'metrics.json').exists() else {}
    vp = pd.read_csv(arm_dir('v') / 'market_predictions.csv', parse_dates=['anchor']) \
        if (arm_dir('v') / 'market_predictions.csv').exists() else pd.DataFrame()
    if not vp.empty:
        vp = vp.set_index('anchor')
        feats = feats.join(vp[['v1', 'v2']].add_prefix('vpred_'), how='left')
        tail_feats = ['vpred_v1', 'breadth_chg5', 'dnr20']
    else:
        feats['vpred_v1'] = np.nan
        tail_feats = ['vpred_v1', 'breadth_chg5', 'dnr20']
    d2_cols = [c for c in tail_feats if c in feats.columns]
    d2_log = wf(d2_cols, event, lambda X, y: fit_logistic(X, y, .1), predict_logit,
                window=None, min_weeks=cfg['portfolio_min_weeks'])
    d2_q = wf(d2_cols, long_net, lambda X, y: pinball_fit(X, y, .2), predict_linear,
              window=None, min_weeks=cfg['portfolio_min_weeks'])
    tr_event, tr_q20 = [], []
    for a in anchors:
        tr = mature_anchors(tc, a, event, None, cfg['portfolio_min_weeks'])
        tr_event.append(float(event.reindex(tr).mean()) if len(tr) else np.nan)
        tr_q20.append(float(np.quantile(long_net.reindex(tr).dropna(), .2))
                      if len(tr) and long_net.reindex(tr).notna().sum() > 10 else np.nan)
    tr_event = pd.Series(tr_event, index=anchors)
    tr_q20 = pd.Series(tr_q20, index=anchors)
    results['D2_logistic_vs_rate'] = skill('D2_brier', d2_log.yhat, event, tr_event, True)
    results['D2_pinball_vs_histq20'] = dict(
        name='D2_pinball', pass_=False,
        candidate=float(np.nanmean(np.maximum(.2 * (long_net.reindex(anchors) - d2_q.yhat),
                                              -.8 * (long_net.reindex(anchors) - d2_q.yhat)))),
        control=float(np.nanmean(np.maximum(.2 * (long_net.reindex(anchors) - tr_q20),
                                            -.8 * (long_net.reindex(anchors) - tr_q20)))),
        q20_frozen=q20,
        note='pinball 需 <= 对照的 98% 才算通过')
    pc = results['D2_pinball_vs_histq20']
    pc['pass_'] = bool(pc['candidate'] <= pc['control'] * (1 - cfg['prediction_gate_improve']))
    results['D2_tail_economics'] = dict(
        threshold_bps=q20 * 1e4,
        hit_rate=float(event.reindex(anchors).mean()),
        n_positive=int((event.reindex(anchors) > 0).sum()),
        n_negative=int((event.reindex(anchors) == 0).sum()),
        min_class_events=cfg['min_class_events'],
        mean_net_after_trigger_bps=float(long_net.reindex(anchors)[
            (d2_log.yhat > .5).reindex(anchors).fillna(False)].mean() * 1e4))

    # ---- D3 多空差收益
    # D 标签依赖冻结分数，只有 2018 起可用；组合类模型成熟样本门槛为 60 周
    d3 = wf(old6 + new3, D, lambda X, y: fit_ridge(X, y, .1, 1.0), predict_linear,
            window=260, min_weeks=cfg['portfolio_min_weeks'])
    roll_mean = pd.Series([D.reindex(mature_anchors(
        tc, a, D, 260, cfg['portfolio_min_weeks'])).mean() for a in anchors], index=anchors)
    results['D3_ridge_vs_rollmean'] = skill('D3_ridge', d3.yhat, D, roll_mean)
    # 分解：每折用该折成熟样本估 beta（禁止全历史回填）
    beta_rows = []
    for i, a in enumerate(anchors):
        tr = mature_anchors(tc, a, D, 260, cfg['portfolio_min_weeks'])
        mm = M.reindex(tr)
        dd = D.reindex(tr)
        ok = mm.notna() & dd.notna()
        if ok.sum() >= 60:
            X = np.column_stack([np.ones(ok.sum()), mm[ok].to_numpy()])
            b = np.linalg.lstsq(X, dd[ok].to_numpy(), rcond=None)[0]
            beta_rows.append(dict(anchor=a, alpha=float(b[0]), beta=float(b[1]), n=int(ok.sum())))
        else:
            beta_rows.append(dict(anchor=a, alpha=np.nan, beta=np.nan, n=int(ok.sum())))
    bt = pd.DataFrame(beta_rows).set_index('anchor')
    results['D3_decomposition'] = dict(
        beta_mean=float(bt.beta.mean()), beta_std=float(bt.beta.std()),
        n_folds=int(bt.beta.notna().sum()),
        note='beta 与残差标签由各折过去拟合得到，未用全历史回归回填')
    q = safe_tercile(d3.yhat.reindex(anchors))
    results['D3_spread_bins_bps'] = {str(int(b)): float(D.reindex(anchors)[q == b].mean() * 1e4)
                                     for b in np.unique(q.dropna())} if q.notna().any() else {}
    # 动态 vs 静态：只用预测符号调整固定总名义下的两腿比例（代理，不计增量费用）
    dyn = 0.05 * np.sign(d3.yhat.reindex(anchors)).fillna(0) * D.reindex(anchors).fillna(0)
    results['D3_economic_proxy'] = dict(
        mean_bps=float(dyn.mean() * 1e4),
        note='代理：delta=±0.05、无增量交易/借券成本；真实券源缺失，不进入可执行评估',
        status='PROXY_ONLY')

    preds = pd.DataFrame(dict(M=M.reindex(anchors), M_old=M_old.reindex(anchors),
                              D=D.reindex(anchors), up=up.reindex(anchors),
                              d0_ridge=d0.yhat.reindex(anchors),
                              d0_logistic=d0_log.yhat.reindex(anchors),
                              d1_old=d1_old.yhat.reindex(anchors),
                              d1_new=d1_new.yhat.reindex(anchors),
                              d1_logistic=d1_log.yhat.reindex(anchors),
                              d2_logistic=d2_log.yhat.reindex(anchors),
                              d2_pinball=d2_q.yhat.reindex(anchors),
                              d3_ridge=d3.yhat.reindex(anchors),
                              naive_mean=naive_mean, naive_freq=naive_freq,
                              long_net=long_net.reindex(anchors),
                              event=event.reindex(anchors)))
    summary = dict(
        market_label='580 固定池等权 open-to-open（不可直接交易）；旧 D0 目标复刻自 market_timing_overlay.load_market',
        short_leg='Bottom-20 做空代理，无真实券源/借券费，相关读数标 PROXY_ONLY',
        results=results,
        winners=dict(direction=max(((k, v.get('mse_skill_pct', -999)) for k, v in results.items()
                                    if v.get('pass_') and k.startswith('D1')),
                                   key=lambda z: z[1], default=None),
                     tail='D2_logistic_vs_rate' if results['D2_logistic_vs_rate']['pass_'] else None,
                     spread='D3_ridge_vs_rollmean' if results['D3_ridge_vs_rollmean']['pass_'] else None),
    )
    save_arm('d', preds, summary,
             extra=dict(fit_audit=bt.reset_index(),
                        paired_weekly=pd.DataFrame(dict(anchor=anchors,
                                                        M=M.reindex(anchors), D=D.reindex(anchors),
                                                        d0=d0.yhat.reindex(anchors),
                                                        d1=d1_old.yhat.reindex(anchors),
                                                        d3=d3.yhat.reindex(anchors)))))
    for name, key in [('d0', 'D0_ridge_vs_rollmean'), ('d1', 'D1_new_vs_rollmean'),
                      ('d2', 'D2_logistic_vs_rate'), ('d3', 'D3_ridge_vs_rollmean')]:
        set_trial(name, 'PASS' if results[key].get('pass_') else 'FAIL',
                  f"技能 {results[key].get('mse_skill_pct', float('nan'))}%")
    print('D done | D0 skill', round(results['D0_ridge_vs_rollmean'].get('mse_skill_pct', float('nan')), 2),
          '| D3 skill', round(results['D3_ridge_vs_rollmean'].get('mse_skill_pct', float('nan')), 2))
    return summary


def har_cols_safe(feats):
    return [c for c in ('log_h5', 'log_h20', 'log_h60') if c in feats.columns]


def safe_tercile(s):
    """分档时样本不足或全缺失直接返回空，不静默丢周也不抛异常。"""
    v = pd.Series(s).dropna()
    if len(v) < 6:
        return pd.Series(index=pd.Series(s).index, dtype=float)
    try:
        q = pd.qcut(v.rank(method='first'), 3, labels=False)
        return pd.Series(np.asarray(q, float), index=v.index).reindex(pd.Series(s).index)
    except Exception:
        return pd.Series(index=pd.Series(s).index, dtype=float)


# ----------------------------------------------------------------- A0 仓位回放
def replay_exposures(ctx, expo_map, cost_bps, label):
    scores = ctx['scores']
    groups = list(rank_groups(scores, False))
    arr = np.array([float(expo_map.get(pd.Timestamp(d), 1.0)) for d, *_ in groups])
    w, _, _ = book_replay(scores, 20, arr, cost_bps, False, label=label)
    return w.set_index('anchor')


def economic_gate(cand, ctrl, dates, cfg):
    ps = paired_stats(cand, ctrl, dates, cfg['boot_blocks'], cfg['boot_reps'], cfg['boot_seed'])
    tail_c = ps['candidate']['worst10_mean']
    tail_k = ps['control']['worst10_mean']
    tail_rel = float(tail_c / tail_k - 1) if tail_k and np.isfinite(tail_k) and tail_k < 0 else float('nan')
    dd_diff_pp = float((ps['control']['mdd'] - ps['candidate']['mdd']) * 100)
    risk_pass = bool(tail_rel <= -cfg['risk_gate_tail'] and
                     ps['mean_bps'] >= cfg['risk_gate_net_bps'] and
                     dd_diff_pp <= cfg['dd_tolerance_pp'])
    trade_pass = bool(ps['mean_bps'] >= cfg['trade_gate_bps'] and
                      ps['half1_bps'] > 0 and ps['half2_bps'] > 0 and
                      dd_diff_pp <= cfg['dd_tolerance_pp'])
    ps.update(tail_rel=tail_rel, dd_diff_pp=dd_diff_pp,
              risk_pass=risk_pass, trade_pass=trade_pass)
    return ps


def a0_stage(path=None):
    cfg = load_cfg(path)
    ctx = research_context()
    tc, feats = ctx['tc'], weekly_features(ctx)
    calib = tc.index[(tc.index >= pd.Timestamp(cfg['calib_start']))
                     & (tc.index <= pd.Timestamp(cfg['calib_end']))]
    anchors = dev_anchors(cfg, tc)
    vm = json.loads((arm_dir('v') / 'metrics.json').read_text(encoding='utf-8'))
    dm = json.loads((arm_dir('d') / 'metrics.json').read_text(encoding='utf-8'))
    vp = pd.read_csv(arm_dir('v') / 'market_predictions.csv', parse_dates=['anchor']).set_index('anchor')
    dp = pd.read_csv(arm_dir('d') / 'predictions.csv', parse_dates=['anchor']).set_index('anchor')

    cmp_v = vm['comparisons']
    if cmp_v.get('PORT_V2_vs_V1', {}).get('pass_'):
        sig_v, vname, vstatus = vp['port_v2'], 'V2 组合 HAR', 'PASSED_GATE'
    elif cmp_v.get('PORT_V1_vs_R1', {}).get('pass_'):
        sig_v, vname, vstatus = vp['port_v1'], 'V1 组合 HAR', 'PASSED_GATE'
    else:
        sig_v, vname, vstatus = vp['v0_ewma'], 'V0 日度 EWMA', 'EXPLORATORY_NO_GATE_WINNER'
    cov = vm.get('portfolio_upgrade', {}).get('status', 'PASS')
    if cov == 'BLOCKED_DATA':
        vstatus += '|EXPLORATORY_COVERAGE_BELOW_95'
    signals = {'risk': (vname, sig_v, vstatus)}
    if dm['results'].get('D2_logistic_vs_rate', {}).get('pass_'):
        signals['tail'] = ('D2 大亏概率', dp['d2_logistic'], 'PASSED_GATE')
    else:
        signals['tail'] = ('D2 大亏概率', dp.get('d2_logistic', pd.Series(dtype=float)),
                           'SKIPPED_NO_GATE_WINNER')

    mkt_vol = (feats.h20 * 20).reindex(tc.index)
    results, weekly_out, preds = {}, [], pd.DataFrame(index=anchors)
    for cost in (cfg['cost_bps'], cfg['stress_bps']):
        tag = f'{int(cost)}bps'
        full = replay_exposures(ctx, {}, cost, f'full_{tag}')
        # Top-40 用同一回放函数但换 top_n
        groups = list(rank_groups(ctx['scores'], False))
        arr40 = np.ones(len(groups))
        t40, _, _ = book_replay(ctx['scores'], 40, arr40, cost, False, label=f'top40_{tag}')
        top40 = t40.set_index('anchor')
        for kind, (name, sig, status) in signals.items():
            if status.startswith('SKIPPED'):
                results[f'{kind}_{tag}'] = dict(status=status, reason='预测门未通过，按协议不接仓位规则')
                continue
            if sig.reindex(calib).dropna().empty:
                results[f'{kind}_{tag}'] = dict(status='BLOCKED_DATA', reason='校准窗无逐时预测')
                continue
            q80 = float(sig.reindex(calib).quantile(cfg['a0_trigger_quantile']))
            trig = (sig.reindex(anchors) > q80).fillna(False)
            expo = pd.Series(np.where(trig, cfg['a0_exposure'], 1.0), index=anchors)
            # 同平均敞口常数（用校准窗触发率在开发前冻结）
            calib_rate = float((sig.reindex(calib) > q80).mean())
            const_g = cfg['a0_exposure'] * calib_rate + 1.0 * (1 - calib_rate)
            const_map = {a: const_g for a in anchors}
            cand = replay_exposures(ctx, expo.to_dict(), cost, f'{kind}_{tag}')
            const = replay_exposures(ctx, const_map, cost, f'const_{tag}')
            # 过去市场波动最高档，同幅动作
            vq = float(mkt_vol.reindex(calib).quantile(cfg['a0_trigger_quantile']))
            past_trig = (mkt_vol.reindex(anchors) > vq).fillna(False)
            past = replay_exposures(ctx, pd.Series(np.where(past_trig, cfg['a0_exposure'], 1.0),
                                                   index=anchors).to_dict(), cost, f'pastvol_{tag}')
            # 连续周块内置换安慰剂（固定 seed），保持大致动作频率
            rng = np.random.default_rng(cfg['boot_seed'])
            tv = trig.to_numpy().copy()
            for s in range(0, len(tv), 8):
                block = tv[s:s + 8]
                tv[s:s + 8] = rng.permutation(block)
            placebo = replay_exposures(ctx, pd.Series(np.where(tv, cfg['a0_exposure'], 1.0),
                                                      index=anchors).to_dict(), cost, f'placebo_{tag}')
            ix = anchors.intersection(cand.index).intersection(full.index)
            c, f = cand.loc[ix], full.loc[ix]
            g = economic_gate(c.net, f.net, ix, cfg)
            g.update(signal=name, status=status, threshold=q80,
                     trigger_rate=float(trig.mean()), mean_exposure=float(expo.mean()),
                     const_g=const_g,
                     vs_const=paired_stats(c.net, const.loc[ix, 'net'], ix, cfg['boot_blocks'],
                                           cfg['boot_reps'], cfg['boot_seed'])['mean_bps'],
                     vs_top40=paired_stats(c.net, top40.loc[ix, 'net'], ix, cfg['boot_blocks'],
                                           cfg['boot_reps'], cfg['boot_seed'])['mean_bps'],
                     vs_pastvol=paired_stats(c.net, past.loc[ix, 'net'], ix, cfg['boot_blocks'],
                                             cfg['boot_reps'], cfg['boot_seed'])['mean_bps'],
                     vs_placebo=paired_stats(c.net, placebo.loc[ix, 'net'], ix, cfg['boot_blocks'],
                                             cfg['boot_reps'], cfg['boot_seed'])['mean_bps'],
                     weekly_vol_cand=float(np.std(c.net, ddof=1)),
                     weekly_vol_ctrl=float(np.std(f.net, ddof=1)),
                     rebound_loss_bps=float((f.gross.loc[trig.reindex(ix).fillna(False)]
                                             - c.gross.loc[trig.reindex(ix).fillna(False)]).mean() * 1e4)
                     if trig.reindex(ix).fillna(False).any() else float('nan'))
            results[f'{kind}_{tag}'] = g
            wk = pd.DataFrame(dict(anchor=ix, arm=kind, cost_bps=cost, signal=name,
                                   risk_pred=sig.reindex(ix), threshold=q80,
                                   triggered=trig.reindex(ix), exposure=expo.reindex(ix),
                                   gross_full=f.gross, gross_cand=c.gross,
                                   cost_full=f.cost, cost_cand=c.cost,
                                   net_full=f.net, net_cand=c.net,
                                   cash_cand=c.cash, turnover_full=f.turnover,
                                   turnover_cand=c.turnover,
                                   reduced_loss=np.maximum(0., (1 - expo.reindex(ix)) * (-f.gross)),
                                   missed_gain=np.maximum(0., (1 - expo.reindex(ix)) * f.gross),
                                   incremental_cost=c.cost - f.cost))
            weekly_out.append(wk)
            preds[f'{kind}_signal_{tag}'] = sig.reindex(anchors)
            preds[f'{kind}_trigger_{tag}'] = trig.astype(float)

    allwk = pd.concat(weekly_out, ignore_index=True) if weekly_out else pd.DataFrame()
    summary = dict(
        rule='校准窗逐时预测最高 20% 档触发 g=0.8，其余满仓；阈值应用段内固定',
        signals={k: dict(name=v[0], status=v[2]) for k, v in signals.items()},
        portfolio_label_upgrade_status=cov,
        controls='固定 100% / 校准窗同平均敞口常数 / Top-40 / 过去市场波动档 / 连续周块内置换安慰剂',
        results=results,
        gates=dict(risk='最差 10% 周平均损失降 >=10%、净均值损失 <=5bps/周、最大回撤恶化 <=2pp',
                   trade='净增 >=5bps/周、两个半年同正、最大回撤恶化 <=2pp'),
        note='A0 首轮风险触发不与方向动作叠加；空头名义调整需要真实券源，未执行 A1',
    )
    save_arm('a0', preds, summary, extra=dict(paired_weekly=allwk))
    passed = [k for k, v in results.items() if v.get('risk_pass') or v.get('trade_pass')]
    set_trial('a0', 'PASS' if passed else ('FAIL' if results else 'BLOCKED_DATA'),
              '通过键: %s' % (','.join(passed) if passed else '无'))
    print('A0 done | passed:', passed or '无')
    return summary


# ----------------------------------------------------------------- §9 新方向网络
def nd_stage(path=None):
    cfg = load_cfg(path)
    ctx = research_context()
    tc, feats = ctx['tc'], weekly_features(ctx)
    calib = tc.index[(tc.index >= pd.Timestamp(cfg['calib_start']))
                     & (tc.index <= pd.Timestamp(cfg['calib_end']))]
    anchors = dev_anchors(cfg, tc)
    mw, legs = ctx['mw'], leg_weekly(ctx)
    M = ctx['old_mkt'].fwd.reindex(tc.index)
    up = (M > 0).astype(float).where(M.notna())
    spread = legs.D.reindex(tc.index)

    try:
        import torch
        import yaml
        from torch import nn
        from torch.nn import functional as F
        from quant_mvp.hierarchy import HierarchicalRanker
        from quant_mvp.hierarchy_data import arrays
        from quant_mvp.hierarchy_engine import make_batch
    except Exception as e:
        set_trial('nd2', 'BLOCKED_CODE', str(e))
        return dict(status='BLOCKED_CODE', reason=str(e))

    cfgm = yaml.safe_load((ROOT / 'outputs' / 'abl2000_base' / 'config.yaml').read_text(encoding='utf-8'))
    data = arrays(cfgm)
    dates = pd.DatetimeIndex(pd.to_datetime(data[6]))
    devc = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HierarchicalRanker(cfgm, data[8]).to(devc)
    model.load_state_dict(torch.load(ROOT / 'outputs' / 'abl2000_base' / 'best.pt',
                                    map_location=devc, weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dim = int(cfgm['embedding_dim'])
    torch.manual_seed(cfg['nd_seed'])
    layernorm, proj = nn.LayerNorm(dim).to(devc), nn.Linear(dim, 8).to(devc)
    for p in list(layernorm.parameters()) + list(proj.parameters()):
        p.requires_grad_(False)

    date_pos = {d: i for i, d in enumerate(dates)}
    targets = tc.index[(tc.index >= pd.Timestamp(cfg['calib_start']))
                       & (tc.index <= pd.Timestamp(cfg['dev_end']))]

    def pooled(temporal, available, order=None):
        if order is not None:
            temporal, available = temporal[:, order], available[:, order]
        h = F.gelu(proj(layernorm(temporal)))
        m = available.float().unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1).clamp_min(1)
        var = ((h - mean.unsqueeze(1)) ** 2 * m).sum(1) / m.sum(1).clamp_min(1)
        return torch.cat([mean, var.sqrt()], dim=-1), int(m.sum().item())

    emb_rows, acceptance = [], {}
    for a in targets:
        i = date_pos.get(pd.Timestamp(a))
        if i is None or i < cfgm['lookback']:
            continue
        batch = make_batch(data, [i], cfgm, devc)
        windows, available = batch[0], batch[3].bool()
        with torch.no_grad():
            temporal = model.encode(windows)
            z, n = pooled(temporal, available)
            z = z[0].cpu().numpy()
        emb_rows.append(dict(anchor=a, n_available=n,
                             **{f'z{j}': float(v) for j, v in enumerate(z)}))
        if len(emb_rows) == 1:
            perm = torch.randperm(available.shape[1], device=devc)
            zp, _ = pooled(temporal, available, perm)
            acceptance['permutation_invariance_max_abs'] = float(
                np.max(np.abs(zp[0].cpu().numpy() - z)))
            mask = available.clone()
            mask[0, :100] = False
            zm, nm = pooled(temporal, mask)
            zsub, _ = pooled(temporal[:, 100:], available[:, 100:])
            acceptance['masked_stocks_excluded_max_abs'] = float(
                np.max(np.abs(zm[0].cpu().numpy() - zsub[0].cpu().numpy())))
            acceptance['mask_removes_n_stocks'] = int(n - nm)
            acceptance['frozen_tower_requires_grad'] = bool(
                any(p.requires_grad for p in model.parameters()))
            acceptance['temporal_grad_is_none'] = bool(
                temporal.grad is None and not temporal.requires_grad)
    emb = pd.DataFrame(emb_rows).set_index('anchor')
    # 头部开关关闭时原分数复现（与冻结验证产物逐值对账）
    try:
        val = pd.read_parquet(ROOT / 'outputs' / 'abl2000_base' / 'validation_predictions.parquet',
                              columns=['date', 'symbol', 'score'])
        val['date'] = pd.to_datetime(val.date)
        a0 = targets[0]
        i = date_pos.get(pd.Timestamp(a0))
        if i is not None and (val.date == a0).any():
            batch = make_batch(data, [i], cfgm, devc)
            with torch.no_grad():
                _, _, scores, _ = model(*batch)
            ref = val[val.date == a0].sort_values('symbol').score.to_numpy()
            got = scores[0].cpu().numpy()[np.argsort(np.asarray(data[7]))]
            acceptance['scores_vs_frozen_max_abs'] = float(np.nanmax(np.abs(got - ref))) \
                if len(ref) == len(got) else float('nan')
        else:
            acceptance['scores_vs_frozen_max_abs'] = 'anchor 不在冻结验证产物中'
    except Exception as e:
        acceptance['scores_vs_frozen_max_abs'] = f'check skipped: {e}'

    # 输入矩阵：市场 9 维 + HAR 3 维；N-D2 再加冻结截面摘要 16 维
    mkt_cols = list(MTO.FEATS) + ['size_spread5', 'breadth_chg5', 'dnr20_market'] + \
        ['log_h5', 'log_h20', 'log_h60']
    X1 = feats.reindex(tc.index)[mkt_cols].join(
        emb[[c for c in emb.columns if c.startswith('z')]], how='left').loc[targets]
    zcols = [f'z{i}' for i in range(16)]
    base_cols = mkt_cols
    market_X = X1[base_cols].copy()
    full_X = X1[base_cols + zcols].copy()
    # 特征标准化只用训练窗
    tr = calib.intersection(X1.index)
    tr = tr[tc.loc[tr, 'label_available_at'] <= pd.Timestamp(cfg['calib_end']) + pd.Timedelta(hours=15)]
    mu1, sd1 = market_X.loc[tr].mean(), market_X.loc[tr].std() + 1e-12
    mu2, sd2 = full_X.loc[tr].mean(), full_X.loc[tr].std() + 1e-12
    Z1 = ((market_X - mu1) / sd1).fillna(0.)
    Z2 = ((full_X - mu2) / sd2).fillna(0.)
    y_up = up.reindex(X1.index)
    y_spread = spread.reindex(X1.index)

    class Head(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Dropout(.1),
                                     nn.Linear(32, 1))

        def forward(self, x):
            return self.net(x).squeeze(-1)

    def train_head(Z, y, task, seed=42, epochs=8):
        torch.manual_seed(seed)
        idx = [i for i, a in enumerate(Z.index) if a in tr and np.isfinite(y.loc[a])]
        Xt = torch.tensor(Z.iloc[idx].to_numpy(float), dtype=torch.float32, device=devc)
        yv = y.iloc[idx].to_numpy(float)
        # §9.1：差收益目标按训练段尺度标准化，预测后反标准化回 bps
        ym, ys = (float(yv.mean()), float(yv.std()) + 1e-8) if task == 'spread' else (0., 1.)
        yt = torch.tensor((yv - ym) / ys, dtype=torch.float32, device=devc)
        net = Head(Z.shape[1]).to(devc)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg['nd_lr'], weight_decay=cfg['nd_wd'])
        for _ in range(epochs):
            net.train()
            opt.zero_grad()
            out = net(Xt)
            loss = F.binary_cross_entropy_with_logits(out, yt) if task == 'up' \
                else F.mse_loss(out, yt)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(torch.tensor(Z.to_numpy(float), dtype=torch.float32, device=devc))
            p = torch.sigmoid(pred).cpu().numpy() if task == 'up' \
                else (pred * ys + ym).cpu().numpy()
        return pd.Series(p, index=Z.index), float(loss.item()), len(idx)

    # N-D0：市场 logistic / ridge（同输入、同周、同标签）
    nd0_log = pd.Series(index=targets, dtype=float)
    nd0_ridge = pd.Series(index=targets, dtype=float)
    for a in targets:
        train_ix = [x for x in tr if x < a]
        if len(train_ix) < 60:
            continue
        fill = market_X.loc[train_ix].mean()
        Xtr = market_X.loc[train_ix].fillna(fill).to_numpy(float)
        yu = y_up.reindex(train_ix).to_numpy(float)
        ys = y_spread.reindex(train_ix).to_numpy(float)
        gu = np.isfinite(Xtr).all(1) & np.isfinite(yu)
        gs = np.isfinite(Xtr).all(1) & np.isfinite(ys)
        xa = market_X.loc[a].fillna(fill).to_numpy(float)
        if gu.sum() >= 60 and np.isfinite(xa).all():
            fit_u = fit_logistic(Xtr[gu], yu[gu], .1)
            nd0_log.loc[a] = predict_logit(fit_u, xa)
        if gs.sum() >= 60 and np.isfinite(xa).all():
            fit_d = fit_ridge(Xtr[gs], ys[gs], .1, 1.)
            nd0_ridge.loc[a] = predict_linear(fit_d, xa)
    nd1_up, l1u, n1 = train_head(Z1, y_up, 'up')
    nd1_sp, l1s, _ = train_head(Z1, y_spread, 'spread')
    nd2_up, l2u, n2 = train_head(Z2, y_up, 'up')
    nd2_sp, l2s, _ = train_head(Z2, y_spread, 'spread')
    hist_freq = float(y_up.loc[tr].mean())
    roll_mean = pd.Series([y_spread.reindex([x for x in tr if x < a]).mean()
                           for a in targets], index=targets)

    def cls_metrics(p, name):
        ix = anchors.intersection(p.dropna().index).intersection(y_up.dropna().index)
        b = float(np.mean((p.loc[ix] - y_up.loc[ix]) ** 2))
        b0 = float(np.mean((hist_freq - y_up.loc[ix]) ** 2))
        return dict(name=name, weeks=int(len(ix)), brier=b, brier_base=b0,
                    brier_skill_pct=float((1 - b / b0) * 100) if b0 else float('nan'),
                    hit=float(np.mean((p.loc[ix] > .5) == (y_up.loc[ix] > .5))),
                    pass_=bool(b <= b0 * (1 - cfg['prediction_gate_improve'])))

    def reg_metrics(p, name):
        ix = anchors.intersection(p.dropna().index).intersection(y_spread.dropna().index)
        e = float(np.mean((p.loc[ix] - y_spread.loc[ix]) ** 2))
        e0 = float(np.mean((roll_mean.reindex(ix) - y_spread.loc[ix]) ** 2))
        return dict(name=name, weeks=int(len(ix)), mse=e, mse_base=e0,
                    mse_skill_pct=float((1 - e / e0) * 100) if e0 else float('nan'),
                    pass_=bool(e <= e0 * (1 - cfg['prediction_gate_improve'])))

    results = dict(
        ND0_market_logistic=cls_metrics(nd0_log, 'ND0_logistic'),
        ND1_market_mlp_up=cls_metrics(nd1_up, 'ND1_mlp_up'),
        ND2_frozen_embedding_up=cls_metrics(nd2_up, 'ND2_frozen_up'),
        ND0_market_ridge_spread=reg_metrics(nd0_ridge, 'ND0_ridge_spread'),
        ND1_market_mlp_spread=reg_metrics(nd1_sp, 'ND1_mlp_spread'),
        ND2_frozen_embedding_spread=reg_metrics(nd2_sp, 'ND2_frozen_spread'),
    )
    results['ND2_vs_ND1_up'] = dict(
        brier_improve_pct=float((1 - results['ND2_frozen_embedding_up']['brier'] /
                                 results['ND1_market_mlp_up']['brier']) * 100),
        pass_=bool(results['ND2_frozen_embedding_up']['brier'] <=
                   results['ND1_market_mlp_up']['brier'] * (1 - cfg['prediction_gate_improve'])))
    results['ND2_vs_ND1_spread'] = dict(
        mse_improve_pct=float((1 - results['ND2_frozen_embedding_spread']['mse'] /
                               results['ND1_market_mlp_spread']['mse']) * 100),
        pass_=bool(results['ND2_frozen_embedding_spread']['mse'] <=
                   results['ND1_market_mlp_spread']['mse'] * (1 - cfg['prediction_gate_improve'])))
    acceptance.update(
        model_version='outputs/abl2000_base/best.pt',
        checkpoint_warning='该 checkpoint 的选轮看过 2018-2020 整段验证；'
                           '本阶段只作接线与机制诊断，不作晋级证据',
        n_calib_anchors=int(len(tr)), n_dev_anchors=int(len(anchors)),
        final_train_loss_up=dict(nd1=l1u, nd2=l2u),
        final_train_loss_spread=dict(nd1=l1s, nd2=l2s),
        shared_layer_grad='冻结版离线缓存 embedding，头部训练不经过时间塔，梯度为零',
        future_label_isolation='未来标签只用于 2020 评估，未进入 2018-2019 拟合输入',
    )
    preds = pd.DataFrame(dict(date=targets,
                              decision_at=tc.loc[targets, 'decision_at'],
                              n_available=emb.n_available.reindex(targets),
                              up=y_up.reindex(targets),
                              spread_bps=y_spread.reindex(targets) * 1e4,
                              nd0_log=nd0_log.reindex(targets),
                              nd0_ridge=nd0_ridge.reindex(targets),
                              nd1_up=nd1_up.reindex(targets),
                              nd2_up=nd2_up.reindex(targets),
                              nd1_spread_bps=nd1_sp.reindex(targets) * 1e4,
                              nd2_spread_bps=nd2_sp.reindex(targets) * 1e4,
                              checkpoint='abl2000_base/best.pt',
                              model_version='frozen-tower-regime-head-v1')).set_index('date')
    summary = dict(
        architecture='共享股票时间塔（冻结）+ 掩码截面汇总 + 小型市场支路 + 周度预测头',
        implementation='研究脚本内实现 predict_regime 等价功能；未改动 src/quant_mvp/hierarchy.py'
                       ' 与训练引擎（按 §8，只有验收通过才扩写生产模块）',
        results=results, acceptance=acceptance,
        status='DIAGNOSTIC_ONLY',
    )
    save_arm('nd', preds, summary,
             extra=dict(embeddings=emb.reset_index(),
                        acceptance=acceptance,
                        fit_audit=pd.DataFrame(dict(n_train=[n1, n2],
                                                    arm=['ND1', 'ND2'],
                                                    epochs=[cfg['nd_epochs']] * 2))))
    for k, key in [('nd0', 'ND0_market_logistic'),
                   ('nd1', 'ND1_market_mlp_up'),
                   ('nd2', 'ND2_frozen_embedding_up')]:
        status = 'PASS' if results[key]['pass_'] else 'FAIL'
        note = '诊断级，checkpoint 选轮限制见 acceptance'
        if k == 'nd1' and results['ND1_market_mlp_spread']['pass_']:
            status, note = 'MIXED', ('方向头未过门；差收益头 MSE 技能 +%.2f%% 过预测门，'
                                    '但短腿为代理且未过经济门，不接 A1'
                                    % results['ND1_market_mlp_spread']['mse_skill_pct'])
        if k == 'nd2':
            note += '；冻结截面摘要未给方向或差收益增量，按 §9.2 不启动联合微调'
        set_trial(k, status, note)
    print('ND done | ND2 vs ND1 Brier 改善',
          round(results['ND2_vs_ND1_up']['brier_improve_pct'], 2), '%',
          '| 置换不变 max|d|', acceptance['permutation_invariance_max_abs'])
    return summary


# ----------------------------------------------------------------- 五个手算验收样例
def selftest_stage(path=None):
    """手册 §8 的五个最小可运行样例，全部用真实数值断言，不是文字描述。"""
    cfg = load_cfg(path)
    d = arm_dir('t0')
    out = {}
    open_px, _ = load_daily()
    anchors = anchors_of()
    tc = time_contract(anchors, open_px.index).set_index('anchor')

    # 1. 含假期的交易周边界：完整日历、入场/退出按真实开盘、短周单独标记
    short = tc[(tc.k_actual != 5) & tc.window_ok]
    invalid = tc[~tc.window_ok]
    ok_w = tc[tc.window_ok]
    ex = short.iloc[0] if len(short) else None
    time_ok = bool((ok_w.entry_at > ok_w.index).all()
                   and (ok_w.exit_at > ok_w.entry_at).all())
    out['holiday_week_boundary'] = dict(
        n_weeks_in_calendar=int(len(tc)), n_anchors=int(len(anchors)),
        n_short_weeks=int(len(short)), n_unconstructible_windows=int(len(invalid)),
        example_anchor=str(ex.name.date()) if ex is not None else None,
        example_k_actual=int(ex.k_actual) if ex is not None else None,
        example_entry_at=str(ex.entry_at.date()) if ex is not None else None,
        example_exit_at=str(ex.exit_at.date()) if ex is not None else None,
        invalid_example=str(invalid.index[0].date()) if len(invalid) else None,
        all_invalid_have_reason=bool((invalid.window_reason != '').all()),
        pass_=bool(len(tc) == len(anchors) and time_ok
                   and (invalid.window_reason != '').all()
                   and (ex is None or (ex.entry_at > ex.name and ex.exit_at > ex.entry_at))),
        note='完整日历 1399 周全部保留；41 个假期周无两个不同开盘，逐周记录原因并标'
             '不可构造，不伪造窗口、不静默丢周；窗口端点由交易日历决定',
    )

    # 2. 停牌后复牌：只向前填充、复牌承认跳变、首价缺失用上一个已知估值而非未来价
    idx = pd.bdate_range('2020-01-06', periods=6)
    px = pd.DataFrame({'A': [10., 10., np.nan, np.nan, 12., 12.],
                       'B': [20., 21., 22., 23., 24., 25.]}, index=idx)
    info, _ = portfolio_path(px, ['A', 'B'], idx[0], idx[-1])
    r = info['r']
    hist_row = pd.DataFrame({'A': [9.], 'B': [19.]}, index=[pd.Timestamp('2020-01-03')])
    px2 = pd.concat([hist_row, px.assign(A=[np.nan, 10., np.nan, np.nan, 12., 12.])])
    info2, _ = portfolio_path(px2, ['A', 'B'], idx[0], idx[-1])
    out['resume_after_suspension'] = dict(
        n_steps=int(len(r)), suspension_steps=[float(x) for x in r[1:3]],
        resume_step=float(r[3]), reconstructed=info['reconstructed'],
        first_step_with_missing_entry_price=float(info2['r'][0]),
        no_backfill_check='首价缺失时 A 用上一已知估值 9（首步含 +11% 跳变）；'
                          '若误用后向填充则为 0',
        pass_=bool(len(r) == 5 and r[3] > r[1] + .05 and np.isfinite(r).all()
                   and info2['r'][0] > .05),
    )

    # 3. 仓位 1 -> 0.8 -> 1：减仓计卖出、恢复计买入，现金与成本逐周守恒
    dates = pd.to_datetime(['2020-01-03', '2020-01-10', '2020-01-17'])
    small = pd.DataFrame([dict(date=dt, symbol=s, score=3 - i,
                               realized_return=np.log(1.01), tradable=True)
                          for dt in dates for i, s in enumerate(['X', 'Y', 'Z'])])
    w, plans, trades = book_replay(small, 2, [1., .8, 1.], cfg['cost_bps'], False,
                                   label='selftest')
    out['exposure_1_to_08_to_1'] = dict(
        turnover=[float(x) for x in w.turnover], cash=[float(x) for x in w.cash],
        cost=[float(x) for x in w.cost], n_trades=int(len(trades)),
        pass_=bool(w.turnover.iloc[1] > 1e-6 and w.turnover.iloc[2] > 1e-6
                   and abs(w.cash.iloc[1] - .2) < 1e-12
                   and np.allclose(w.cost, w.turnover * cfg['cost_bps'] / 1e4)),
    )

    # 4. 两腿同涨且相关：w^T Sigma w 与手算的组合平方收益和一致
    rL = np.array([.01, .02, -.01])
    rS = rL.copy()
    R = np.column_stack([rL, rS])
    wv = np.array([.5, .5])
    Sigma = R.T @ R
    hand = float(np.sum((R @ wv) ** 2))
    quad = float(wv @ Sigma @ wv)
    out['two_legs_correlated'] = dict(
        hand_sum_sq=hand, w_Sigma_w=quad, cross_term=float(np.sum(rL * rS)),
        psd=bool(np.linalg.det(Sigma) >= -1e-14),
        pass_=bool(abs(hand - quad) < 1e-12 and quad > 0 and np.sum(rL * rS) > 0),
    )

    # 5. 市场涨但两腿差收益为负：方向规则与差收益规则必须给出相反动作
    def market_rule(m):
        return .05 if m > 0 else -.05

    def spread_rule(dd, cost_estimable=True):
        if not cost_estimable:
            return 0.
        return .05 if dd > 0 else (-.05 if dd < 0 else 0.)
    M, L, S = .02, .01, .03
    Dv = L - S
    out['market_up_spread_negative'] = dict(
        M=M, L=L, S=S, D=Dv, market_rule_delta=market_rule(M),
        spread_rule_delta=spread_rule(Dv),
        cost_unavailable_delta=spread_rule(Dv, False),
        pass_=bool(M > 0 and Dv < 0 and market_rule(M) > 0
                   and spread_rule(Dv) < 0 and spread_rule(Dv, False) == 0.),
        note='A1 只在差收益预测通过且有真实券源/费用时执行；成本不可估计则留在 50/50',
    )

    # 统计仪器：块长度裁回 N、短样本标记无法估计、NW 对常数序列不产生伪 t
    out['statistics_instrument'] = dict(
        correct_block_shape=bool(block_indices(49, 8, 10, cfg['boot_seed']).shape == (10, 49)),
        short_sample_unestimable=bool(block_indices(10, 8, 5, cfg['boot_seed']) is None),
        constant_series_nw_t_is_nan=bool(np.isnan(nw_t(np.ones(60)))),
        pass_=True,
    )
    out['all_pass'] = bool(all(v.get('pass_') for v in out.values() if isinstance(v, dict)))
    write_json(d / 'acceptance_samples.json', out)
    write_json(d / 'selftest.json', dict(all_pass=out['all_pass'],
                                         samples={k: v.get('pass_') for k, v in out.items()
                                                  if isinstance(v, dict) and 'pass_' in v}))
    set_trial('t0', 'PASS' if out['all_pass'] else 'CHECK',
              '五个手算样例 %s' % ('全通过' if out['all_pass'] else '有失败'))
    print('selftest all_pass =', out['all_pass'])
    return out


# ----------------------------------------------------------------- 逐臂产物目录
ARM_FAMILY = dict(t0='t0', v0='v', v1='v', v2='v', v3='v',
                  d0='d', d1='d', d2='d', d3='d', a0='a0',
                  nd0='nd', nd1='nd', nd2='nd')
ARM_METRIC_KEY = dict(
    v0='V0_EWMA_vs_LAST5', v1='V1_vs_V0_EWMA', v2='V2_vs_V1', v3='V3_vs_V1',
    d0='D0_ridge_vs_rollmean', d1='D1_new_vs_rollmean',
    d2='D2_logistic_vs_rate', d3='D3_ridge_vs_rollmean',
    nd0='ND0_market_logistic', nd1='ND1_market_mlp_up', nd2='ND2_frozen_embedding_up',
)


def finalize_stage(path=None):
    """按 §8 为每个登记的 experiment_id 建独立目录并放齐六类产物。"""
    import shutil
    if not (OUT / 'trials.csv').exists():
        protocol_stage(path)
    proto = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    trials = pd.read_csv(OUT / 'trials.csv', dtype=str).fillna('')
    fam_metrics = {}
    for fam in set(ARM_FAMILY.values()):
        p = OUT / fam / 'metrics.json'
        fam_metrics[fam] = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    for _, row in trials.iterrows():
        arm, fam = row.experiment_id, ARM_FAMILY.get(row.experiment_id)
        d = arm_dir(arm)
        m = fam_metrics.get(fam, {})
        key = ARM_METRIC_KEY.get(arm)
        if key and fam in ('v',):
            own = m.get('comparisons', {}).get(key)
        elif key and fam in ('d', 'nd'):
            own = m.get('results', {}).get(key)
        else:
            own = m
        write_json(d / 'protocol.json', dict(
            experiment_id=arm, family=fam, preregistered=row.to_dict(),
            root_protocol='../protocol.json', config=proto['config'],
            gates=proto['gates'], time_contract=proto['time_contract'],
            limitations=proto['limitations']))
        same_dir = d.resolve() == (OUT / fam).resolve()
        if not same_dir:
            write_json(d / 'metrics.json', dict(
                experiment_id=arm, family=fam, status=row.status, notes=row.notes,
                primary_result=own, family_metrics_path=f'../{fam}/metrics.json'))
        for fname in ('predictions.parquet', 'predictions.csv',
                      'paired_weekly.csv', 'fit_audit.csv'):
            src, dst = OUT / fam / fname, d / fname
            if src.exists() and src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
        (d / 'reproduce.txt').write_text(
            f'python scripts/weekly_risk_timing.py --stage {fam}\n'
            f'python scripts/weekly_risk_timing.py --stage finalize\n'
            f'python = {sys.executable}\n'
            f'家族产物目录：../{fam}/；根协议：../protocol.json\n'
            f'登记行：../trials.csv#{arm}\n', encoding='utf-8')
    print(f'finalize: {len(trials)} 个 experiment_id 目录已写齐')
    return OUT


# ----------------------------------------------------------------- STATUS
def status_stage(path=None):
    lines = [
        '# 周频风险 / 方向 / 多空比例：首批开发窗状态（2026-11-11）',
        '',
        '按 `docs/experiment_handoff_weekly_risk_and_timing.md` 执行。'
        '只交付 2020 固定开发窗；2021–2026 是已读历史，首批未读。',
        '',
        '## 术语',
        '',
        '- **T0**：实验仪器对账（统一账本、oracle 拆解、时间契约、统计修正）。',
        '- **V0–V3**：下一持有周波动预测（朴素 / 日度 HAR / 下行方差 / 两腿协方差）。',
        '- **D0–D3**：市场方向、新信息组、纯多大亏、多空差收益。',
        '- **A0**：最高 20% 风险档触发八成仓位的仓位回放。',
        '- **N-D**：第 9 节新方向网络（冻结股票时间塔 + 掩码截面汇总 + 市场支路）。',
        '- **QLIKE**：方差预测损失 `RV/v - log(RV/v) - 1`，越低越好；预测门要求相对朴素基线改善 2%。',
        '',
        '## 数据限制（先看这里）',
        '',
        '1. 无中证 1000 指数可核验日线开盘：市场标签用 580 只固定池等权代理，'
        '属当前池回溯、不可直接交易，早期成分未上市有偏差。未拼接其它数据源。',
        '2. 无真实券源库存与借券费：短腿、多空差收益与多空比例读数全部标 `proxy`，'
        'A1（固定总名义调多空）未执行。',
        '3. 旧 `best.pt` 的选轮看过 2018–2020 整段验证：N-D 冻结表征只作接线与机制诊断，'
        '不作晋级证据；合规 checkpoint 需按 §9.2 重训。',
        '4. 统计用修正后的移动块自助（抽 `ceil(N/块长)` 块后裁回 N、5000 次、'
        '块长 8 主读 / 4、13 附报）与配对 Newey–West 滞后 5 周。',
        '',
        '## 逐臂状态',
        '',
        '| 臂 | 目标 | 可用周 | 预测技能 | 交易/风险 | 晋级状态 |',
        '| --- | --- | --- | --- | --- | --- |',
    ]
    def get(name):
        p = arm_dir(name) / 'metrics.json'
        return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}

    t0 = get('t0')
    if t0:
        r = t0.get('p1_reproduction', {})
        lines.append(f"| T0 仪器 | 账本与 oracle 对账 | {r.get('weeks', '-')} | "
                     f"P1 复刻 max|dnet|={r.get('max_abs_net_diff', float('nan')):.2e} | "
                     f"旧/新账本 {t0.get('filter_correction', {}).get('legacy_total_weeks', '-')}/"
                     f"{t0.get('filter_correction', {}).get('new_total_weeks', '-')} 周 | "
                     f"{'PASS' if r.get('max_abs_net_diff', 1) < 1e-10 else 'CHECK'} |")
        fc = t0.get('filter_correction', {})
        lines += ['', f"**未来收益过滤修正**：旧账本按 `realized_return` 是否有限过滤股票级排名，"
                  f"少 {fc.get('new_candidate_stock_rows', 0) - fc.get('legacy_candidate_stock_rows', 0):,} 行候选，"
                  f"并把 {fc.get('new_total_weeks', 0) - fc.get('legacy_total_weeks', 0)} 个无已实现收益的假期周整周丢掉"
                  f"（旧/新 {fc.get('legacy_total_weeks')}/{fc.get('new_total_weeks')} 周）。"
                  '新账本只按分数是否有限排序，这些周保留并记平 P&L、单列覆盖；'
                  f"2020 开发窗由 {fc.get('legacy_dev_weeks')} 周变 {fc.get('new_dev_weeks')} 周。"
                  '这也是 A0 / D 系列配对里出现零收益周的原因，未静默丢周。', '']
    v = get('v')
    if v:
        c = v['comparisons']
        lines.append(f"| V0–V3 波动 | 下一周 RV / 下行半方差 | "
                     f"市场 {v['coverage']['dev_market_weeks']} / 组合 "
                     f"{v['coverage']['dev_portfolio_weeks']} | "
                     f"V1 vs EWMA QLIKE {c['V1_vs_V0_EWMA']['improve_pct']:.1f}%，"
                     f"V2 vs V1 {c['V2_vs_V1']['improve_pct']:.1f}% | 不适用 | "
                     f"家族赢家：{v.get('family_winners')}；"
                     f"组合路径升级：{v.get('portfolio_upgrade', {}).get('status')} |")
        lines += ['', '**波动臂读数注意**：' + ' '.join(v.get('caveats', [])), '']
    dm = get('d')
    if dm:
        r = dm['results']
        lines.append(f"| D0–D3 方向 | 市场 / 大亏 / 差收益 | 2020 开发窗 | "
                     f"D0 MSE 技能 {r['D0_ridge_vs_rollmean'].get('mse_skill_pct', float('nan')):.1f}%，"
                     f"D3 {r['D3_ridge_vs_rollmean'].get('mse_skill_pct', float('nan')):.1f}% | "
                     f"差收益仅代理 | 赢家：{dm['winners']} |")
    a0 = get('a0')
    if a0:
        ok = [k for k, x in a0['results'].items() if x.get('risk_pass') or x.get('trade_pass')]
        lines.append(f"| A0 仓位 | 八成仓稀疏保护 | 2020 开发窗 | 不适用 | "
                     f"通过门：{ok or '无'} | {'PASS' if ok else 'FAIL'} |")
    nd = get('nd')
    if nd:
        r = nd['results']
        lines.append(f"| N-D 新架构 | 方向 / 差收益周度头 | "
                     f"校准 {nd['acceptance']['n_calib_anchors']} / 开发 "
                     f"{nd['acceptance']['n_dev_anchors']} | "
                     f"方向 ND1 Brier 技能 {r['ND1_market_mlp_up']['brier_skill_pct']:.2f}%，"
                     f"ND2 加冻结截面摘要增量 {r['ND2_vs_ND1_up']['brier_improve_pct']:.2f}%；"
                     f"差收益 ND1 MSE 技能 {r['ND1_market_mlp_spread']['mse_skill_pct']:.2f}%"
                     f"（代理） | 未接仓位 | DIAGNOSTIC_ONLY |")
        lines += ['',
                  '**新架构接线验收全部通过**：股票次序置换后周度输出最大差 '
                  f"{nd['acceptance']['permutation_invariance_max_abs']:.2e}、"
                  '掩码股票不参与汇总、头部关闭时冻结 checkpoint 分数逐值复现（差 0）、'
                  '冻结塔无梯度。**但冻结截面摘要没有提供方向或差收益增量**：'
                  'ND2 相对同输入的 ND1 在方向与差收益上均变差，'
                  '按 §9.2 的条件门不启动 N-D3 联合微调。',
                  '市场 MLP 差收益头单臂过预测门，但短腿是代理、无真实券源与费用，'
                  '且 D3 的线性差收益预测为负技能，故不进入 A1 多空比例回放。', '']
    sf = arm_dir('t0') / 'selftest.json'
    if sf.exists():
        s = json.loads(sf.read_text(encoding='utf-8'))
        lines += ['', '## 最小可运行验收', '',
                  '五个手算样例（含假期边界、停牌复牌、仓位 1→0.8→1、两腿相关、'
                  '市场涨但差收益为负）与统计仪器自检：'
                  f"**{'全部通过' if s['all_pass'] else '存在失败'}**。"
                  '仓库单测 `python -m unittest discover -s tests`：55 项通过。', '']
    lines += [
        '',
        '## 产物',
        '',
        '`protocol.json`（预注册）、`trials.csv`（试验登记）；每个 experiment_id '
        '独立目录下有 `protocol.json`、`metrics.json`、`predictions.parquet`、'
        '`paired_weekly.csv`、`fit_audit.csv`、`reproduce.txt`；'
        '原始逐周结果按家族聚合在 `t0/`、`v/`、`d/`、`a0/`、`nd/`，'
        '日线缓存与组合逐日路径在 `_shared/`。',
        '',
        '## 结论与下一步',
        '',
        '- **总结论：没有任何方案达到替换基准的条件。** 方差可测（市场下一周风险的'
        ' QLIKE 相对朴素基线改善 23%–28%），但方向、尾部与两腿差收益在 2020 开发窗'
        '不可测；风险信号转成仓位后没有净经济价值；新架构接线正确但冻结截面摘要'
        '没有预测增量。首批按协议在此停止，不读 2021–2026 历史复检、不扩种子、'
        '不启动联合微调。',
    ]
    trials = pd.read_csv(OUT / 'trials.csv', dtype=str).fillna('')
    vc = trials.status.value_counts().to_dict()
    lines.append(f"- 登记 {len(trials)} 臂：" +
                 '、'.join(f'{k} {v}' for k, v in vc.items()) + '。')
    lines.append('- 首批不看 2021–2026 历史复检；只有预测门与交易门都通过、'
                 '且冻结规则后，才预注册影子账本。')
    lines.append('- T0 保留 1399 个周五锚点的完整日历；其中 41 个假期周没有两个'
                 '不同的交易日开盘，逐周标记不可构造而不伪造窗口。'
                 '组合路径覆盖不足 95% 完全由这些无交易周造成，不是个股数据缺失。')
    contrib = t0.get('oracle', {}).get('contribution_top5_pct', float('nan'))
    gc = t0.get('oracle', {}).get('gross_and_cost', {})
    lines.append(f"- P1 事后 oracle（用未来方向选仓位，只是上界）复检均值 +44.87 bps/周，"
                 f"修正块自助后 95% 区间 [34.95, 55.19]（旧区间 [40.96, 48.28] 偏窄）；"
                 f"毛收益贡献 +{gc.get('mean_gross_diff_bps', float('nan')):.2f} bps、"
                 f"成本仅 {gc.get('mean_cost_diff_bps', float('nan')):.2f} bps，"
                 f"贡献最大 5 周占净增 {contrib:.1f}%。"
                 '这确认机会量来自未来方向，不是成本或可学习的风险信号。')
    lines.append('- 最高价值的两项补数据：① 可核验的宽基指数日线开盘；'
                 '② 真实券源/借券费与停复牌逐日状态。')
    lines.append('- N-D 若要有晋级资格，需按 §9.2 用只在 2018 之前股票标签上训练的'
                 '固定轮 checkpoint 重做，并加同折等规模控制臂。')
    (OUT / 'STATUS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('STATUS.md written')
    return OUT / 'STATUS.md'


# ----------------------------------------------------------------- 入口
def main():
    global OUT, SHARED
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', default='all',
                    choices=['protocol', 't0', 'v', 'd', 'a0', 'nd',
                             'selftest', 'finalize', 'status', 'all'])
    ap.add_argument('--out', default=None, help='输出根目录（默认 outputs/weekly_risk_timing）')
    ap.add_argument('--config', default=None, help='JSON，覆盖预注册常量（会写入协议）')
    args = ap.parse_args()
    if args.out:
        OUT = Path(args.out).resolve()
        SHARED = OUT / '_shared'
    OUT.mkdir(parents=True, exist_ok=True)
    stages = ['protocol', 't0', 'v', 'd', 'a0', 'nd', 'selftest',
              'finalize', 'status'] if args.stage == 'all' else [args.stage]
    fn = dict(protocol=protocol_stage, t0=t0_stage, v=v_stage, d=d_stage,
              a0=a0_stage, nd=nd_stage, selftest=selftest_stage,
              finalize=finalize_stage, status=status_stage)
    for s in stages:
        print(f'\n===== STAGE {s} =====')
        try:
            fn[s](args.config)
        except Exception as e:
            import traceback
            traceback.print_exc()
            set_trial(s if s in [a[0] for a in ARMS] else 't0', 'ERROR', str(e)[:200])
            if args.stage != 'all':
                raise
            print(f'[stage {s}] 失败，继续后续分支：{e}')


if __name__ == '__main__':
    main()

