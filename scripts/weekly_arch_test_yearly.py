"""Test-window (2021-2026) yearly matrix for EVERY arm.

Baseline matching: three-seed arms vs three-seed fused B0; single-seed arms vs
B0_s42; F vs B0_s42 with its frozen window.  Scores come from the locked exports
where they exist (B0, CS seed 42) and from the exploratory unlocked exports
otherwise.

READ AS DESCRIPTIVE ONLY: the test window has now been looked at for every arm,
so it can no longer serve as a holdout for any future choice.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_weekly_architecture import (BOOKS, attach_short_eligibility, build_proxy_panel,
                                      perf_summary, read_short_snapshots, replay, zscore)

R = ROOT / "outputs" / "weekly_architecture_v1"
SEED_WINDOW = {42: [2, 3, 4], 43: [1, 2, 3], 44: [5, 6, 7]}
F_WINDOW = [3, 4, 5]

ARMS = [
    ("B0", "基线：四层门控因果注意力（40 周×30 特征，线性周投影+线性打分）", 3, "B0_3", "基线"),
    ("W20", "回看窗口 40→20 周", 3, "B0_3", "STOP_DEV"),
    ("W80", "回看窗口 40→80 周", 3, "B0_3", "STOP_DEV"),
    ("Q0", "四层全部只更新最新周", 1, "B0_1", "STOP_DEV"),
    ("Q2", "前两层全序列、后两层只更新最新周", 3, "B0_3", "STOP_DEV"),
    ("H32", "打分头加残差 MLP 128→32→1", 1, "B0_1", "STOP_DEV"),
    ("P64", "周投影加残差 MLP 30→64→128", 3, "B0_3", "PASS_SEEDS"),
    ("G256", "FFN 换等参数 SwiGLU", 1, "B0_1", "STOP_DEV"),
    ("A2", "下一周 latent 点预测辅助损失", 1, "B0_1", "MECHANISM_ONLY"),
    ("F", "第 3 轮起冻结输入线性层（窗 [3,4,5]）", 1, "B0_F", "INCONCLUSIVE"),
    ("C3", "首层前 k=3 因果深度卷积残差", 1, "B0_1", "STOP_DEV"),
    ("CS", "同周行业+市场留一均值", 3, "B0_3", "PASS_SEEDS"),
    ("JOIN_CS_P64", "CS+P64 合并训练", 3, "B0_3", "STOP_DEV"),
]


def load_one(prefix, seed):
    for tag in (f"history_{prefix}_s{seed}", f"histall_{prefix}_s{seed}"):
        path = R / "eval" / tag / "history_scores.parquet"
        if path.exists():
            return pd.read_parquet(path), tag
    raise FileNotFoundError(f"no history scores for {prefix}_s{seed}")


def fused(prefix, seeds, windows):
    per_seed = []
    for seed, window in zip(seeds, windows):
        scores, _ = load_one(prefix, seed)
        scores["date"] = pd.to_datetime(scores["date"])
        sub = scores[scores.epoch.isin(window)].copy()
        assert set(sub.epoch.unique()) == set(window), (prefix, seed, sorted(sub.epoch.unique()))
        sub["score"] = sub.groupby(["epoch", "date"])["score"].transform(zscore)
        frame = sub.groupby(["date", "symbol"], as_index=False)["score"].mean()
        frame["score"] = frame.groupby("date")["score"].transform(zscore)
        per_seed.append(frame)
    if len(per_seed) == 1:
        return per_seed[0]
    idx = [f.set_index(["date", "symbol"]).score.sort_index() for f in per_seed]
    for s in idx[1:]:
        assert s.index.equals(idx[0].index) and s.notna().equals(idx[0].notna())
    out = pd.concat(idx, axis=1).mean(axis=1).rename("score").reset_index()
    out["score"] = out.groupby("date")["score"].transform(zscore)
    return out


def main():
    full = pd.read_parquet("data/sw_580_observed_features_2000_fri_path30/weekly.parquet")
    full["date"] = pd.to_datetime(full["date"])
    cal = pd.DatetimeIndex(sorted(full.date.unique()))
    start = int(cal.get_loc(pd.Timestamp("2021-01-08")))
    days = cal[start:len(cal) - 2]
    proxy = attach_short_eligibility(build_proxy_panel(full),
                                     read_short_snapshots(cal[-1] + pd.Timedelta(days=1)))
    proxy["date"] = pd.to_datetime(proxy["date"])

    def nets(scores):
        s = scores.rename(columns={"score": "score_long"})
        s["score_short"] = s["score_long"]
        merged = proxy.merge(s[["date", "symbol", "score_long", "score_short"]],
                             on=["date", "symbol"], how="left", validate="one_to_one")
        out = {}
        for account in ("L20", "S10", "LS50"):
            week, _ = replay(merged, days, BOOKS[account], cost_bps=10.0)
            week["exit"] = pd.to_datetime(week.exit_week)
            week["y"] = week.exit.dt.year
            out[account] = week
        return out

    print("replaying baselines ...", flush=True)
    base_nets = {
        "B0_3": nets(fused("B0", (42, 43, 44), [SEED_WINDOW[s] for s in (42, 43, 44)])),
        "B0_1": nets(fused("B0", (42,), [[2, 3, 4]])),
        "B0_F": nets(fused("B0", (42,), [F_WINDOW])),
    }
    rows = []
    for arm, desc, nseed, bkey, status in ARMS:
        print(f"replaying {arm} ...", flush=True)
        if arm == "B0":
            arm_nets = base_nets[bkey]
        elif arm == "F":
            arm_nets = nets(fused("F", (42,), [F_WINDOW]))
        elif nseed == 3:
            arm_nets = nets(fused(arm, (42, 43, 44), [SEED_WINDOW[s] for s in (42, 43, 44)]))
        else:
            arm_nets = nets(fused(arm, (42,), [[2, 3, 4]]))
        for account in ("L20", "S10", "LS50"):
            wa, wb = arm_nets[account], base_nets[bkey][account]
            for year in range(2021, 2027):
                ga, gb = wa[wa.y == year], wb[wb.y == year]
                ra, rb = ga.net.to_numpy(float), gb.net.to_numpy(float)
                ea = np.cumprod(1 + ra)
                sa = ra.std(ddof=1) if len(ra) > 1 else 0.
                rows.append(dict(arm=arm, description=desc, seeds=nseed, status=status,
                                 account=account, year=year, weeks=len(ra),
                                 arm_ret=(ea[-1] - 1) * 100,
                                 base_ret=(np.cumprod(1 + rb)[-1] - 1) * 100,
                                 arm_sharpe=ra.mean() / sa * np.sqrt(52) if sa > 1e-12 else np.nan,
                                 delta_bps=(ra.mean() - rb.mean()) * 1e4,
                                 arm_mdd=perf_summary(ra)["max_drawdown"] * 100,
                                 base_mdd=perf_summary(rb)["max_drawdown"] * 100))
            d = wa.net.to_numpy() - wb.net.to_numpy()
            rows.append(dict(arm=arm, description=desc, seeds=nseed, status=status,
                             account=account, year="全窗", weeks=len(d),
                             arm_ret=np.nan, base_ret=np.nan, arm_sharpe=np.nan,
                             delta_bps=d.mean() * 1e4, arm_mdd=np.nan, base_mdd=np.nan))
    frame = pd.DataFrame(rows)
    frame.to_csv(R / "yearly_test_all_arms.csv", index=False)

    lines = ["# 测试集（2021-01-08 .. 2026-10-09，301 周）全部臂逐年", "",
             "**只作描述性展示**：测试窗现在已被所有臂看过，不能再作为任何未来选择的留出集。",
             "对照 = 同种子 B0（三种子臂比三种子融合 B0；单种子臂比 B0_s42；F 比 B0_s42 的 [3,4,5]）。",
             "▲/▼ = 该年相对对照跑赢/跑输；括号内为该臂该年绝对收益；最后一列是全窗 301 周均值差（bp/周）。", ""]
    account_name = {"L20": "纯多 Top-20", "S10": "纯空 Bottom-10", "LS50": "多空 50/50"}
    for account in ("L20", "S10", "LS50"):
        lines += [f"## {account_name[account]}", "",
                  "| 改动 | 种子 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | 全窗 | 结论 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        sub = frame[(frame.account == account) & (frame.year != "全窗")]
        whole = frame[(frame.account == account) & (frame.year == "全窗")]
        for arm, desc, nseed, bkey, status in ARMS:
            cells = []
            for year in range(2021, 2027):
                r = sub[(sub.arm == arm) & (sub.year == year)]
                if r.empty:
                    cells.append("—")
                    continue
                r = r.iloc[0]
                cells.append(f"{'▲' if r.delta_bps > 0 else '▼'}{r.delta_bps:+.1f} ({r.arm_ret:+.1f}%)")
            w = whole[whole.arm == arm]
            lines.append(f"| {arm}：{desc} | {nseed} | " + " | ".join(cells)
                         + f" | {w.iloc[0].delta_bps:+.1f} | {status} |")
        lines.append("")
    (R / "yearly_test_all_arms.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote yearly_test_all_arms.csv / .md")


if __name__ == "__main__":
    main()
