"""Per-year three-account tables for every three-seed arm and the promoted
route (dev 2018-2020 + history 2021-2026).  Writes yearly_3seed.csv and a
markdown report readable without abbreviations."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_weekly_architecture import (BOOKS, DEV_CUT, attach_short_eligibility,
                                      build_proxy_panel, evaluation_dates, load_scores,
                                      read_short_snapshots, replay, replay_dates)

R = ROOT / "outputs/weekly_architecture_v1"
WINDOWS = [[2, 3, 4], [1, 2, 3], [5, 6, 7]]
SEEDS = (42, 43, 44)
ARMS = [("B0", "B0"), ("W20", "W20"), ("W80", "W80"), ("P64", "P64"),
        ("CS", "CS"), ("Q2", "Q2"), ("JOIN_CS_P64", "JOIN")]

NAMES = {
    "B0": "基线 B0（四层门控因果注意力，40 周×30 特征，线性周投影 + 线性打分头）",
    "W20": "W20：回看窗口缩短到 20 周（序列长度轴）",
    "W80": "W80：回看窗口拉长到 80 周（序列长度轴）",
    "P64": "P64：周投影加残差多层感知机（30→64→128，零初始化叠加在原线性投影上）",
    "CS": "CS：同周跨股票上下文（每股读取同行业与全市场的留一均值，256→128 线性注入时间表征）",
    "Q2": "Q2：前两层更新完整序列、后两层只更新最新周（锚点单查询，K/V 冻结在第二层输出）",
    "JOIN": "JOIN：把 CS 与 P64 两个改动合并进同一个模型一起训练",
}

# ---------- dev scores, fused three seeds -----------------------------------
panel = pd.read_parquet(R / "dev_data/weekly.parquet")
proxy = attach_short_eligibility(build_proxy_panel(panel), read_short_snapshots(DEV_CUT))
proxy["date"] = pd.to_datetime(proxy["date"])
days = pd.DatetimeIndex(sorted(replay_dates(evaluation_dates(R / "dev_data"))))


def fused(arm):
    return load_scores([R / "runs" / f"{arm}_s{s}" for s in SEEDS], WINDOWS, R / "dev_data")


def frame(long_scores, short_scores):
    lg = long_scores.rename(columns={"score": "score_long"})[["date", "symbol", "score_long"]]
    sh = short_scores.rename(columns={"score": "score_short"})[["date", "symbol", "score_short"]]
    return proxy.merge(lg.merge(sh, on=["date", "symbol"], validate="one_to_one"),
                       on=["date", "symbol"], how="left", validate="one_to_one")


def yearly(net_frame, label, account, phase):
    frame = net_frame.copy()
    frame["exit_week"] = pd.to_datetime(frame["exit_week"])
    frame["year"] = frame.exit_week.dt.year
    rows = []
    for year, group in frame.groupby("year"):
        r = group["net"].to_numpy(float)
        eq = np.cumprod(1 + r)
        peak = np.maximum.accumulate(np.r_[1., eq])[1:]
        std = r.std(ddof=1) if len(r) > 1 else 0.
        rows.append(dict(phase=phase, label=label, account=account, year=int(year),
                         n_weeks=len(r), return_pp=(eq[-1] - 1) * 100,
                         sharpe=(r.mean() / std * np.sqrt(52)) if std > 1e-12 else np.nan,
                         mdd_pp=-np.min(eq / peak - 1) * 100,
                         mean_bps=r.mean() * 1e4))
    return rows


b0_scores = fused("B0")
records = []
for arm, label in ARMS:
    scores = b0_scores if arm == "B0" else fused(arm)
    scores = scores.rename(columns={"score": "score_long"})
    scores["score_short"] = scores["score_long"]
    merged = proxy.merge(scores[["date", "symbol", "score_long", "score_short"]],
                         on=["date", "symbol"], how="left", validate="one_to_one")
    for account in ("L20", "S10", "LS50"):
        week, _ = replay(merged, days, BOOKS[account], cost_bps=10.0)
        records.extend(yearly(week, label, account, "dev"))

# ---------- route (dev + history) -------------------------------------------
route = pd.read_parquet(R / "eval/route_B0long_CSshort_3seed/weekly_paired.parquet")
route = route[route.cost_bps == 10]      # main tier only; 30bps is the stress read
for account, group in route.groupby("book"):
    for cell, sub in group.groupby("cell"):
        label = "B0" if cell == "B0/B0" else "ROUTE"
        records.extend(yearly(sub.rename(columns={"net": "net"}), label, account, "dev"))
hist = pd.read_parquet(R / "eval/history_route/weekly_paired.parquet")
hist = hist[hist.cost_bps == 10]
for account, group in hist.groupby("book"):
    for cell, sub in group.groupby("cell"):
        label = "B0" if cell == "B0/B0" else "ROUTE"
        records.extend(yearly(sub, label, account, "history"))

rows = pd.DataFrame(records)
rows.to_csv(R / "yearly_3seed.csv", index=False)

# ---------- markdown report --------------------------------------------------
ACCOUNT_NAME = {"L20": "纯多 Top-20", "S10": "纯空 Bottom-10", "LS50": "多空 50/50"}
LINES = ["# 逐年对比：单臂 3 种子 与 组合", "",
         "口径：10bps/成交名义，券费 8%/年，周度开盘代理，逐年按退出周所属年份；"
         "开发段账本自 2018 连续起跑（2018–2019 为内层选轮窗，2020 为晋级窗），历史段 2021–2026。",
         "所有单臂均用固定窗口融合（种子 42=[2,3,4]、43=[1,2,3]、44=[5,6,7]），三种子等权。", ""]
for phase in ("dev", "history"):
    part = rows[rows.phase == phase]
    if part.empty:
        continue
    LINES.append(f"## {'开发段 2018–2020' if phase == 'dev' else '历史段 2021–2026'}")
    LINES.append("")
    for account in ("L20", "S10", "LS50"):
        sub = part[part.account == account]
        if sub.empty:
            continue
        LINES.append(f"### {ACCOUNT_NAME[account]}")
        LINES.append("")
        # B0 appears both as an arm and as the route control: keep one row per year.
        sub = sub.drop_duplicates(subset=["label", "year"], keep="first")
        labels = [l for l in sub.label.unique()]
        base = sub[sub.label == "B0"].set_index("year")
        header = "| 年份 | 周数 | " + " | ".join(f"{l} 收益% / 夏普 / 回撤% / 周均bp" for l in labels) + " | " + \
                 " | ".join(f"{l}−B0 (bp/周)" for l in labels if l != "B0") + " |"
        sep = "| --- " * (len(labels) * 2 + 2) + "|"
        LINES += [header, sep]
        years = [y for y in sorted(sub.year.unique())
                 if (2018 <= y <= 2020) if phase == "dev"] +                 [y for y in sorted(sub.year.unique()) if (2021 <= y <= 2026) if phase == "history"]
        for year in years:
            cells = [str(year), str(int(sub[(sub.year == year) & (sub.label == labels[0])].n_weeks.iloc[0]))]
            for l in labels:
                r = sub[(sub.year == year) & (sub.label == l)]
                cells.append(f"{r.return_pp.iloc[0]:+.1f} / {r.sharpe.iloc[0]:.2f} / {r.mdd_pp.iloc[0]:.1f} / {r.mean_bps.iloc[0]:+.0f}")
            for l in labels:
                if l == "B0":
                    continue
                r = sub[(sub.year == year) & (sub.label == l)]
                b = base.loc[year] if year in base.index else None
                delta = (r.mean_bps.iloc[0] - float(b["mean_bps"])) if b is not None else np.nan
                cells.append(f"{delta:+.1f}")
            LINES.append("| " + " | ".join(cells) + " |")
        LINES.append("")
LINES += ["## 架构名称对照（全称）", ""]
for k, v in NAMES.items():
    LINES.append(f"- **{k}** = {v}")
LINES += ["", "## 选择", "",
          "**选择 CS 作为空头腿，多头腿保持基线 B0**，可部署形态为“B0 多头 + CS 空头”的路由。", "",
          "原因：",
          "1. 多头账户（纯多 Top-20）没有任何一个改动通过三种子确认；W20/W80 单种子过门但三种子融合的后半窗为负，"
          "F 只有 +4.5（不显著），其余无信号。因此多头腿维持 B0，不做替换。",
          "2. 空头账户（纯空 Bottom-10）只有两个改动通过三种子确认：CS（+44.5bp/周，t=1.84，三种子 64.5/54.4/45.9 全正）"
          "与 P64（+17.3bp/周，t=1.68）。CS 明显更强。",
          "3. 把 CS 与 P64 组合（等权分数融合或合并训练）都不如 CS 单独：融合在空头 −39.0bp/周（交互 −44.6），"
          "联合训练相对 CS 为 −4.1（空头）/−0.6（多空），均未过“相对较强父项 +3bp/周”的组合门。所以不引入 P64。",
          "4. 路由形式优于 CS 双腿：CS 的多头腿为负（2020 −3.8，历史 −20.0），因此只用 CS 的空头腿；"
          "这让多空账户从 CS 单独的 +15.0 提升到 +22.2（开发）、从 +2.7 提升到 +12.7（历史）。", ""]
(R / "yearly_3seed_report.md").write_text("\n".join(LINES), encoding="utf-8")
print("wrote", R / "yearly_3seed.csv", "and", R / "yearly_3seed_report.md")
print(rows.groupby(["phase", "account"]).size().to_string())
