"""Yearly matrix for EVERY arm (improving or not) against its MATCHED baseline.

Matching rule: a single-seed arm is compared with B0 from the same seed and the
same epoch window (F uses its frozen window [3,4,5]); a three-seed arm is
compared with the three-seed fused B0 over the same windows.  Mixing the two
baselines would make single-seed arms look better/worse purely because the
fused B0 differs from B0_s42.
"""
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
B3 = [[2, 3, 4], [1, 2, 3], [5, 6, 7]]
B1 = [[2, 3, 4]]
BF = [[3, 4, 5]]

# (display, description, seeds, windows, baseline key, status)
ARMS = [
    ("B0", "基线：40 周×30 特征 → 线性周投影 → 四层门控因果注意力（RoPE+Q/K RMSNorm+sigmoid 门+6×GELU FFN）→ 末周线性打分头", 3, B3, "B0_3", "基线"),
    ("B0", "基线（单种子 42，用于单种子臂的对照）", 1, B1, "B0_1", "基线"),
    ("B0", "基线（单种子 42，窗口 [3,4,5]，F 的对照）", 1, BF, "B0_F", "基线"),
    ("W20", "回看窗口 40→20 周", 3, B3, "B0_3", "STOP_DEV"),
    ("W80", "回看窗口 40→80 周", 3, B3, "B0_3", "STOP_DEV"),
    ("Q0", "四层全部只更新最新周（K/V 固定取初始周投影）", 1, B1, "B0_1", "STOP_DEV"),
    ("Q2", "前两层更新全序列、后两层只更新最新周（K/V 固定取第二层输出）", 3, B3, "B0_3", "STOP_DEV"),
    ("H32", "打分头加残差 MLP：128→32→1，末层零初始化", 1, B1, "B0_1", "STOP_DEV"),
    ("P64", "周投影加残差 MLP：30→64→128，末层零初始化，叠加在原线性投影上", 3, B3, "B0_3", "PASS_SEEDS"),
    ("G256", "FFN 换成等参数 SwiGLU（128→256 门控/值双支路→128）", 1, B1, "B0_1", "STOP_DEV"),
    ("A2", "加下一周 latent 点预测辅助损失（λ=0.0343，从第 2 轮拉起，教师=EMA 周投影）", 1, B1, "B0_1", "MECHANISM_ONLY"),
    ("F", "按基线选轮 E*=3，从第 3 轮起冻结输入线性层（30→128）", 1, BF, "B0_F", "INCONCLUSIVE"),
    ("C3", "首层前加 k=3 因果深度卷积残差（128 组，零初始化，左侧补 2）", 1, B1, "B0_1", "STOP_DEV"),
    ("CS", "同周跨股票上下文：每股读取同行业与全市场留一均值，256→128 线性注入（零初始化）", 3, B3, "B0_3", "PASS_SEEDS"),
    ("JOIN", "CS + P64 两个改动合并训练", 3, B3, "B0_3", "STOP_DEV"),
]
RUN_NAME = {"JOIN": "JOIN_CS_P64"}
BASE_LABEL = {"B0_3": "B0（三种子融合）", "B0_1": "B0（单种子 42，[2,3,4]）",
              "B0_F": "B0（单种子 42，[3,4,5]）"}

panel = pd.read_parquet(R / "dev_data/weekly.parquet")
proxy = attach_short_eligibility(build_proxy_panel(panel), read_short_snapshots(DEV_CUT))
proxy["date"] = pd.to_datetime(proxy["date"])
days = pd.DatetimeIndex(sorted(replay_dates(evaluation_dates(R / "dev_data"))))


def series(prefix, windows):
    runs = [R / "runs" / f"{prefix}_s{s}" for s in (42, 43, 44)][:len(windows)]
    scores = load_scores(runs, windows, R / "dev_data")
    s = scores.rename(columns={"score": "score_long"})
    s["score_short"] = s["score_long"]
    merged = proxy.merge(s[["date", "symbol", "score_long", "score_short"]],
                         on=["date", "symbol"], how="left", validate="one_to_one")
    out = {}
    for account in ("L20", "S10", "LS50"):
        week, _ = replay(merged, days, BOOKS[account], cost_bps=10.0)
        week["exit"] = pd.to_datetime(week["exit_week"])
        week["y"] = week.exit.dt.year
        week["d"] = pd.to_datetime(week.date).dt.year
        per_year = {}
        for year in (2018, 2019, 2020):
            g = week[week.y == year]
            r = g["net"].to_numpy(float)
            eq = np.cumprod(1 + r)
            std = r.std(ddof=1) if len(r) > 1 else 0.
            per_year[year] = dict(ret=(eq[-1] - 1) * 100, bps=r.mean() * 1e4,
                                  sharpe=r.mean() / std * np.sqrt(52) if std > 1e-12 else np.nan,
                                  n=len(r))
        gate = week[week.d == 2020]
        out[account] = dict(years=per_year,
                            gate_bps=(gate.net.mean() * 1e4) if len(gate) else np.nan,
                            gate_n=len(gate))
    return out


cache = {}
records = []
for arm, desc, nseed, windows, bkey, status in ARMS:
    if bkey not in cache:
        cache[bkey] = series("B0", {"B0_3": B3, "B0_1": B1, "B0_F": BF}[bkey])
    base = cache[bkey]
    key = (RUN_NAME.get(arm, arm), tuple(map(tuple, windows)))
    got = series(RUN_NAME.get(arm, arm), windows) if arm != "B0" else base
    for account in ("L20", "S10", "LS50"):
        for year in (2018, 2019, 2020):
            v, b = got[account]["years"][year], base[account]["years"][year]
            records.append(dict(arm=arm, description=desc, seeds=nseed, status=status,
                                baseline=BASE_LABEL[bkey], account=account, year=year,
                                arm_ret_pp=v["ret"], arm_bps=v["bps"], arm_sharpe=v["sharpe"],
                                base_ret_pp=b["ret"], base_bps=b["bps"], base_sharpe=b["sharpe"],
                                delta_bps=v["bps"] - b["bps"], n_weeks=v["n"]))
        records.append(dict(arm=arm, description=desc, seeds=nseed, status=status,
                            baseline=BASE_LABEL[bkey], account=account, year=2020,
                            arm_ret_pp=np.nan, arm_bps=got[account]["gate_bps"],
                            arm_sharpe=np.nan, base_ret_pp=np.nan,
                            base_bps=base[account]["gate_bps"], base_sharpe=np.nan,
                            delta_bps=got[account]["gate_bps"] - base[account]["gate_bps"],
                            n_weeks=got[account]["gate_n"], gate=True))
frame = pd.DataFrame(records)
frame.to_csv(R / "yearly_all_arms.csv", index=False)

LINES = ["# 全部改动逐年对比（含未改进项，均对同种子同窗口的 B0）", "",
         "口径：开发段 2018–2020，10bps/成交名义；逐年按退出周年份。",
         "三种子臂 = 固定窗口融合（42=[2,3,4]、43=[1,2,3]、44=[5,6,7]）等权，对照 = 三种子融合 B0；"
         "单种子臂 = 种子 42、窗口 [2,3,4]，对照 = B0_s42 同窗口；F 用冻结后主窗 [3,4,5]，对照 = B0_s42 的 [3,4,5]。",
         "▲ = 该年跑赢同口径基线，▼ = 跑输；括号内为该臂该年绝对收益。最后一列是决策周 2020 的晋级门读数。", ""]
ACCOUNT = {"L20": "纯多 Top-20", "S10": "纯空 Bottom-10", "LS50": "多空 50/50"}
for account in ("L20", "S10", "LS50"):
    LINES += [f"## {ACCOUNT[account]}", "",
              "| 改动（含具体内容） | 种子 | 对照基线 | 2018 | 2019 | 2020 | 2020 晋级门 | 结论 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    sub = frame[(frame.account == account) & (~frame.get("gate", False).fillna(False))]
    for arm, desc, nseed, windows, bkey, status in ARMS:
        rows = sub[(sub.arm == arm) & (sub.baseline == BASE_LABEL[bkey])].sort_values("year")
        if rows.empty:
            continue
        cells = []
        for year in (2018, 2019, 2020):
            r = rows[rows.year == year].iloc[0]
            if arm == "B0":
                cells.append(f"{r.arm_ret_pp:+.1f}%（夏普 {r.arm_sharpe:.2f}）")
            else:
                mark = "▲" if r.delta_bps > 0 else "▼"
                cells.append(f"{mark}{r.delta_bps:+.1f} ({r.arm_ret_pp:+.1f}%)")
        gate = frame[(frame.account == account) & (frame.arm == arm)
                     & (frame.baseline == BASE_LABEL[bkey]) & (frame.get("gate", False).fillna(False))]
        gate_text = "—" if gate.empty or arm == "B0" else f"{gate.iloc[0].delta_bps:+.1f}"
        LINES.append(f"| {arm}：{desc} | {nseed} | {rows.iloc[0].baseline} | "
                     + " | ".join(cells) + f" | {gate_text} | {status} |")
    LINES.append("")
(R / "yearly_all_arms_report.md").write_text("\n".join(LINES), encoding="utf-8")
print("wrote yearly_all_arms.csv / .md")
for account in ("L20", "S10", "LS50"):
    p = frame[(frame.account == account) & (~frame.get("gate", False).fillna(False))]
    print("==", account)
    print(p.pivot(index="arm", columns="year", values="delta_bps").round(1).to_string())
