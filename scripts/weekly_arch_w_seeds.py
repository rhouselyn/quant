"""Per-seed detail for the 20-week and 80-week arms (and the base) on the dev
block: each seed replayed alone against that seed's own B0, yearly by exit week,
for the three accounts.  Three-seed fused rows are included for reference.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from eval_weekly_architecture import (BOOKS, DEV_CUT, attach_short_eligibility,
                                      build_proxy_panel, evaluation_dates, load_scores,
                                      read_short_snapshots, replay, replay_dates)

R = ROOT / "outputs/weekly_architecture_v1"
SEED_WINDOW = {42: [[2, 3, 4]], 43: [[1, 2, 3]], 44: [[5, 6, 7]]}
panel = pd.read_parquet(R / "dev_data/weekly.parquet")
proxy = attach_short_eligibility(build_proxy_panel(panel), read_short_snapshots(DEV_CUT))
proxy["date"] = pd.to_datetime(proxy["date"])
days = pd.DatetimeIndex(sorted(replay_dates(evaluation_dates(R / "dev_data"))))


def replay_scores(prefix, seed):
    scores = load_scores([R / "runs" / f"{prefix}_s{seed}"], SEED_WINDOW[seed], R / "dev_data")
    s = scores.rename(columns={"score": "score_long"})
    s["score_short"] = s["score_long"]
    merged = proxy.merge(s[["date", "symbol", "score_long", "score_short"]],
                         on=["date", "symbol"], how="left", validate="one_to_one")
    out = {}
    for account in ("L20", "S10", "LS50"):
        week, _ = replay(merged, days, BOOKS[account], cost_bps=10.0)
        week["exit"] = pd.to_datetime(week.exit_week)
        week["y"] = week.exit.dt.year
        week["d"] = pd.to_datetime(week.date).dt.year
        out[account] = week
    return out


rows = []
for arm in ("W20", "W80"):
    for seed in (42, 43, 44):
        a = replay_scores(arm, seed)
        b = replay_scores("B0", seed)
        for account in ("L20", "S10", "LS50"):
            wa, wb = a[account], b[account]
            for year in (2018, 2019, 2020):
                ga, gb = wa[wa.y == year], wb[wb.y == year]
                ra, rb = ga.net.to_numpy(float), gb.net.to_numpy(float)
                e = np.cumprod(1 + ra)
                std = ra.std(ddof=1) if len(ra) > 1 else 0.
                rows.append(dict(arm=arm, seed=seed, account=account, year=year,
                                 weeks=len(ra),
                                 arm_ret=(e[-1] - 1) * 100,
                                 arm_sharpe=ra.mean() / std * np.sqrt(52) if std > 1e-12 else np.nan,
                                 base_ret=(np.cumprod(1 + rb)[-1] - 1) * 100,
                                 delta_bps=(ra.mean() - rb.mean()) * 1e4))
            ga = wa[wa.d == 2020]; gb = wb[wb.d == 2020]
            rows.append(dict(arm=arm, seed=seed, account=account, year="2020门",
                             weeks=len(ga), arm_ret=np.nan, arm_sharpe=np.nan, base_ret=np.nan,
                             delta_bps=(ga.net.mean() - gb.net.mean()) * 1e4))
frame = pd.DataFrame(rows)
frame.to_csv(R / "yearly_w20_w80_by_seed.csv", index=False)

LINES = ["# W20 / W80 逐种子逐年（开发段，账本自 2018）", "",
         "每个种子只用自己的窗口、只和同种子的 B0 比（消除基线不匹配）。",
         "Δ = 该年相对同种子 B0 的 bp/周；括号内为该臂该年绝对收益。",
         "最后一行「2020门」= 决策周 2020 的晋级门读数。", ""]
ACCOUNT = {"L20": "纯多 Top-20", "S10": "纯空 Bottom-10", "LS50": "多空 50/50"}
for account in ("L20", "S10", "LS50"):
    LINES += [f"## {ACCOUNT[account]}", "",
              "| 臂 | 种子 | 窗口 | 2018 | 2019 | 2020 | 2020门 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm in ("W20", "W80"):
        for seed, win in ((42, "[2,3,4]"), (43, "[1,2,3]"), (44, "[5,6,7]")):
            sub = frame[(frame.arm == arm) & (frame.seed == seed) & (frame.account == account)]
            cells = []
            for year in (2018, 2019, 2020, "2020门"):
                r = sub[sub.year == year].iloc[0]
                if year == "2020门":
                    cells.append(f"**{r.delta_bps:+.1f}**")
                else:
                    mark = "▲" if r.delta_bps > 0 else "▼"
                    cells.append(f"{mark}{r.delta_bps:+.1f} ({r.arm_ret:+.1f}%)")
            LINES.append(f"| {arm} | {seed} | {win} | " + " | ".join(cells) + " |")
    LINES.append("")
(R / "yearly_w20_w80_by_seed.md").write_text("\n".join(LINES), encoding="utf-8")
print(frame.pivot_table(index=["arm", "seed"], columns=["account", "year"],
                        values="delta_bps", aggfunc="first").round(1).to_string())
