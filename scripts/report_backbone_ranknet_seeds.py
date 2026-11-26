"""Replay paired RankNet books and account for the 2024 concentration."""
from pathlib import Path

import numpy as np
import pandas as pd

from complementary_books_data import parquet, read, sha256, write
from complementary_books_report import condition, forecast, ledger, paired, summary
from run_backbone_complementarity import (FEES, OLD, ROOT, evaluation_frame, fuse_epochs,
                                           markdown, nominal, score_pair, targets)


OUT = ROOT / "outputs/backbone_ranknet_seeds_v1"
RESULT = ROOT / "docs/research_20261119_ranknet_seeds_results.md"
PARENT = ROOT / "outputs/backbone_complementarity_v1"


def attribution(weekly):
    stats, dates, months = [], [], []
    for (signal, fee), group in weekly.groupby(["signal", "fee"]):
        table = group.pivot(index="date", columns=["arm", "seed"], values="net").sort_index()
        assert len(table) == 295 and table.notna().all().all() and (table > -1).all().all()
        raw = table["RANK"] - table["B0"]
        logs = np.log1p(table["RANK"]) - np.log1p(table["B0"])
        mean = logs.mean(axis=1)
        y2024 = mean.index.year == 2024
        winners = mean[y2024 & (mean > 0)].sort_values(ascending=False, kind="stable")
        info = dict(signal=signal, fee=int(fee))
        for rank, (date, delta) in enumerate(winners.items(), start=1):
            dates.append(dict(**info, rank=rank, date=date, mean_log_bp=1e4 * delta,
                              mean_net_bp=1e4 * raw.loc[date].mean(),
                              seeds_positive=int((logs.loc[date] > 0).sum())))
        masks = {"all": np.ones(len(mean), dtype=bool), "only_2024": y2024, "exclude_2024": ~y2024}
        for n in (1, 3, 5):
            masks[f"exclude_2024_top{n}"] = ~mean.index.isin(winners.index[:n])
        for scope, keep in masks.items():
            difference = logs.loc[keep].sum(axis=0)
            stats.append(dict(**info, scope=scope, weeks=int(keep.sum()), seeds_positive=int((difference > 0).sum()),
                              log_gap_pct=100 * difference.mean(), **paired(raw.mean(axis=1).to_numpy(), keep)))
        for year, values in logs.groupby(logs.index.year):
            months.extend(dict(**info, year=int(year), seed=int(seed), log_gap_pct=100 * total)
                          for seed, total in values.sum().items())
        np.testing.assert_allclose(mean.sum(), mean[y2024].sum() + mean[~y2024].sum(), rtol=0, atol=1e-12)
    return tuple(pd.DataFrame(rows) for rows in (stats, dates, months))


def replay(specs, training):
    metrics, annual, complement, changes, weeks, predictions = [], [], [], [], [], []
    for phase in ("validation", "test"):
        _, frame, schedule = evaluation_frame(phase)
        old = pd.read_csv(OLD, parse_dates=["date"]).set_index("date").reindex(schedule.date)
        shares = {"fixed50": dict.fromkeys(schedule.date, .5)}
        if phase == "test":
            assert old.fixed_5.notna().all()
            shares["frozen_bce"] = dict(zip(schedule.date, old.fixed_5.gt(0).astype(float)))
        fill = frame.set_index(["date", "symbol"])[["long_entry", "short_entry"]]
        for spec in specs:
            seed, arm = spec["seed"], spec["arm"]
            lock = read(Path(spec["lock"]))
            score_path = Path(spec["validation" if phase == "validation" else "history"])
            scores = pd.read_parquet(score_path)
            scores.date = pd.to_datetime(scores.date)
            scores = scores.loc[scores.date.isin(schedule.date)]
            books = targets(score_pair(frame, *[fuse_epochs(scores, lock[k]) for k in ("long_epochs", "short_epochs")], schedule))
            if arm == "B0":
                control = books
                benchmark = nominal(frame, control)
                masks = [(benchmark[:, j] < training["thresholds"][j]) & (benchmark[:, j] < 0) for j in (0, 1)]
            for j, side in enumerate(("long", "short")):
                diff = []
                for date, book in books.items():
                    flags = fill.loc[date][f"{side}_entry"]
                    active, ref = ({s for s in names if flags.at[s]} for names in (book[j], control[date][j]))
                    diff.append((set(book[j]) != set(control[date][j]), active != ref, len(active - ref)))
                changes.append(dict(phase=phase, seed=seed, arm=arm, side=side,
                                    **dict(zip(("intended_changed", "filled_changed", "filled_new"), np.sum(diff, axis=0)))))
            for signal, share in shares.items():
                for fee, borrow in FEES:
                    info = dict(phase=phase, seed=seed, arm=arm, signal=signal, fee=fee, borrow=borrow)
                    w = ledger(frame, schedule, books, share, fee, borrow)
                    np.testing.assert_array_equal(w.date, schedule.date)
                    metrics.append(dict(**info, **summary(w)))
                    annual.extend(dict(**info, year=int(year), **summary(group)) for year, group in w.groupby(w.date.dt.year))
                    if signal == "fixed50":
                        complement.append(dict(**info, **condition(2*w.long_net.to_numpy(), 2*w.short_net.to_numpy(), *masks)))
                        if phase == "test":
                            gap = 2*(w.long_net - w.short_net).to_numpy()
                            predictions.append(dict(**{**info, "signal": "frozen_bce"}, **forecast(gap, old.fixed_5.to_numpy())))
                    weeks.append(w.assign(**info))
    week = pd.concat(weeks, ignore_index=True)
    assert len(week) == 8 * (153*2 + 295*4)
    assert not week.duplicated(["phase", "seed", "arm", "signal", "fee", "date"]).any()
    frames = dict(performance=pd.DataFrame(metrics), yearly=pd.DataFrame(annual),
                  complementarity=pd.DataFrame(complement), membership=pd.DataFrame(changes),
                  bce_direction=pd.DataFrame(predictions))
    return frames, week


def publish(specs, training):
    frames, week = replay(specs, training)
    names = ("concentration", "positive_2024_weeks", "year_contributions")
    frames.update(zip(names, attribution(week.query("phase == 'test'"))))
    reference = pd.read_parquet(PARENT / "weekly.parquet").query(
        "phase == 'test' and edition == 'locked' and arm in ['B0', 'RANK']").assign(seed=42)
    frames.update((f"seed42_{name}", value) for name, value in zip(names, attribution(reference)))
    for name, frame in frames.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
    parquet(OUT / "weekly.parquet", week)
    metrics = frames["performance"].query("phase=='test'").assign(mdd_pct=lambda x: 100*x.max_drawdown)
    weak = frames["complementarity"].query("phase=='test'")
    metrics = metrics.merge(weak, how="left", on=["seed", "arm", "signal", "fee"], suffixes=("", "_weak"))
    annual = frames["yearly"].query("phase=='test'").assign(mdd_pct=lambda x: 100*x.max_drawdown)
    annual = annual.groupby(["signal", "fee", "year", "arm"])[["net_pct", "mdd_pct"]].mean().unstack("arm")
    annual.columns = [f"{arm} {measure}" for measure, arm in annual.columns]
    main = metrics[["fee", "signal", "seed", "arm", "cagr_pct", "mdd_pct", "sharpe", "double_loss",
                    "short_common_tail_bp", "long_common_tail_bp", "short_own_loss_bp", "long_own_loss_bp"]]
    con = frames["concentration"][["signal", "fee", "scope", "weeks", "seeds_positive", "log_gap_pct",
                                  "delta_bp", "low_bp", "high_bp"]]
    top = frames["positive_2024_weeks"].query("rank<=5").copy()
    if len(top):
        top.date = top.date.dt.strftime("%Y-%m-%d")
    artifacts = {p.name: sha256(p) for p in [OUT / "input_manifest.json", OUT / "validation_locks.json",
                                          OUT / "specs.json", OUT / "weekly.parquet",
                                          *[OUT / f"{n}.csv" for n in frames]]}
    write(OUT / "complete.json", dict(input_hashes=artifacts, weekly_rows=len(week), seeds=[43, 44, 45, 46]))
    text = ["# 跨界 RankNet 四个补充种子复核", "",
            "状态完成。[协议](research_20261119_ranknet_seeds_protocol.md)。四个 RANK 各新训八轮，四个 B0 复用通过审计的权重和分数，八份验证锁齐全。295 个同周历史配对，2026 为部分年。", "",
            "## 同 seed 主表", "",
            "短腿共同弱周指 B0 多腿弱周，长腿共同弱周指 B0 空腿弱周。条件收益为单侧本金 bp/周，CAGR 和回撤为百分数。", "",
            markdown(main.round(2).fillna("—")), "", "## 各年扣费净收益与回撤", "",
            "下表按四 seed 分别计算各指标后等权平均，单位为百分数。逐 seed 数字在 `yearly.csv`。", "",
            markdown(annual.reset_index().round(2)), "", "## 2024 年贡献与极端周", "",
            "正种子数按保留周的对数净收益差判定。区间是周度算术净收益差的 8 周移动块区间。剔除项保留真实周成本。", "",
            markdown(con.round(2)), "", markdown(top.round(2)), "", "## 证据与限制", "",
            "原始账本、逐年逐 seed 指标、实际换股、BCE 方向与 seed42 初查分解在 `outputs/backbone_ranknet_seeds_v1/`。", "",
            f"产物清单 SHA256 `{sha256(OUT/'complete.json')}`。仅本机归档。四个初始化共用同一段已读市场历史。"]
    RESULT.write_text("\n".join(text) + "\n", encoding="utf8")
