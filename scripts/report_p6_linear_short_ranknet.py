"""Paired fixed-linear replay of short RankNet on the new five-seed P6."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_pseries_linear_seeds as p
import run_p6_linear_native_bce as native
from complementary_books_data import evaluation_frame
from complementary_books_report import ledger, paired
from report_rolling_anchor_seeds import checked_stats
from run_backbone_complementarity import markdown
from r1111_common import perf_summary


ROOT, q = p.ROOT, p.q
OUT = ROOT / "outputs/p6_linear_short_ranknet_v1"
DOC = ROOT / "docs/research_20261123_p6_linear_short_ranknet_results.md"
ARMS = ("ORIGINAL", "ALWAYS_NEW", "FIRST_SHORT")
FEES = ((10, .0835), (30, .12))


def baskets(frames, heads, tag):
    ordered = p.linear.ensemble_orders(frames, heads, "test", tag)
    result = {}
    for book, data in ordered.items():
        budget = p.linear.tail.BOOKS[book]
        result[book] = {}
        for day, rows in data.groupby("date"):
            target = p.linear.tail.pick_targets(rows, *budget)
            result[book][day] = tuple(tuple(s for sign, s in target if sign == side) for side in (1, -1))
    return result


def member_baskets(data, head):
    books = {book: {} for book in p.linear.tail.BOOKS}
    for day, rows in data.groupby("date"):
        long = tuple(p.linear.full_order(rows, "long", head).symbol.head(20))
        short = tuple(p.linear.full_order(rows, "short", head).symbol.head(10))
        excluded = tuple(p.linear.full_order(rows, "short", head, long).symbol.head(10))
        books["L20"][day] = (long, ())
        books["S10"][day] = ((), short)
        books["LS50"][day] = (long, excluded)
    return books


def publish(base, new):
    p.linear.OUT = OUT
    heads = [native.load_linear(s["seed"]) for s in base]
    old_frames, new_frames = [], []
    for original, candidate in zip(base, new):
        a, schedule, _ = p.source(original, "test")
        b, other, _ = p.source(candidate, "test")
        pd.testing.assert_frame_equal(schedule, other)
        np.testing.assert_array_equal(a[["date", "symbol"]], b[["date", "symbol"]])
        assert a.score_long.notna().equals(b.score_long.notna())
        b["score_long"] = a.score_long.to_numpy()
        old_frames.append(a)
        new_frames.append(b)
    old_books = baskets(old_frames, heads, "original")
    new_books = baskets(new_frames, heads, "new_short")
    for book in ("L20", "LS50"):
        assert all(old_books[book][d][0] == new_books[book][d][0] for d in schedule.date)
    _, frame, common = evaluation_frame("test")
    assert len(common) == 295
    signal = pd.read_csv(ROOT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv",
                         parse_dates=["date"]).set_index("date").reindex(common.date).fixed_5
    assert signal.notna().all()
    side = signal.gt(0)
    trigger = ~side & side.shift(fill_value=False)
    weekly = []

    def replay_pair(old, candidate, seed):
        original = {d: (old["L20"][d][0], old["S10"][d][1]) for d in common.date}
        switched = {d: (old["L20"][d][0], candidate["S10"][d][1]) for d in common.date}
        first = {d: switched[d] if trigger.at[d] else original[d] for d in common.date}
        for arm, books in zip(ARMS, (original, switched, first)):
            for fee, borrow in FEES:
                w = ledger(frame, common, books, side.astype(float).to_dict(), fee, borrow)
                weekly.append(w.assign(arm=arm, seed=seed, fee=fee, mode="frozen_bce"))
        for arm, source in zip(ARMS[:2], (old, candidate)):
            books = {d: (old["LS50"][d][0], source["LS50"][d][1]) for d in common.date}
            for fee, borrow in FEES:
                w = ledger(frame, common, books, dict.fromkeys(common.date, .5), fee, borrow)
                weekly.append(w.assign(arm=arm, seed=seed, fee=fee, mode="fixed50"))

    replay_pair(old_books, new_books, -1)
    for spec, a, b, head in zip(base, old_frames, new_frames, heads):
        per_seed = [member_baskets(data, head) for data in (a, b)]
        assert all(per_seed[0]["L20"][d][0] == per_seed[1]["L20"][d][0] for d in common.date)
        replay_pair(*per_seed, spec["seed"])
    weekly = pd.concat(weekly, ignore_index=True)
    assert len(weekly) == 17700
    np.testing.assert_allclose(weekly.net, weekly.gross_ret-weekly.trading_cost-weekly.borrow_cost, atol=1e-12, rtol=0)
    weekly.to_parquet(OUT / "weekly.parquet", index=False)
    summarize(weekly, common)


def summarize(weekly, common):
    parent = pd.read_parquet(ROOT / "outputs/p6_linear_frozen_bce_v1/weekly.parquet")
    for mode in ("fixed50", "frozen_bce"):
        for fee, _ in FEES:
            actual = weekly[weekly.seed.eq(-1) & weekly.arm.eq("ORIGINAL") & weekly["mode"].eq(mode) & weekly.fee.eq(fee)].sort_values("date")
            ref = parent[parent.arm.eq("P6_MUON_SQRELU_linear") & parent["mode"].eq(mode) & parent.trade_bps.eq(fee)].sort_values("date")
            np.testing.assert_array_equal(actual.date, ref.date)
            for col in ("net", "gross_ret", "turnover", "trading_cost", "borrow_cost"):
                np.testing.assert_allclose(actual[col], ref[col], atol=1e-12, rtol=0)
    basis = weekly[weekly.seed.eq(-1) & weekly["mode"].eq("frozen_bce") & weekly.fee.eq(10)].pivot(index="date", columns="arm", values="net")
    delta = basis.FIRST_SHORT-basis.ORIGINAL
    best = delta[delta.index.year < 2026].nlargest(5).index
    cuts = pd.DataFrame(dict(rank=range(1, 6), date=best, delta_bp=1e4*delta.loc[best].to_numpy()))
    scopes = {"full": common.date, "through_2025": common[common.date.dt.year.lt(2026)].date}
    for n in (1, 3, 5):
        scopes[f"own_top{n}"] = common[common.date.dt.year.lt(2026) & ~common.date.isin(best[:n])].date
    metrics, yearly, diffs = [], [], []
    for keys, data in weekly.groupby(["mode", "fee", "seed", "arm"]):
        case = dict(zip(("mode", "fee", "seed", "arm"), keys))
        for scope, dates in scopes.items():
            kept = data[data.date.isin(dates)]
            if scope.startswith("own"):
                stats = perf_summary(kept.net)
                stats = dict(cumulative=stats["total"], max_drawdown=stats["max_drawdown"],
                             sharpe=stats["sharpe"], mean_turnover=kept.turnover.mean(), weeks=len(kept))
            else:
                stats = checked_stats(kept)
            metrics.append(dict(**case, scope=scope, **stats))
        for year, g in data.groupby(data.date.dt.year):
            yearly.append(dict(**case, year=int(year), **checked_stats(g)))
    for (mode, fee, seed), data in weekly.groupby(["mode", "fee", "seed"]):
        panel = data.pivot(index="date", columns="arm", values="net").sort_index()
        for arm, ref in (("ALWAYS_NEW", "ORIGINAL"), ("FIRST_SHORT", "ORIGINAL"), ("FIRST_SHORT", "ALWAYS_NEW")):
            if arm not in panel:
                continue
            for scope, dates in scopes.items():
                mask = panel.index.isin(dates)
                diffs.append(dict(mode=mode, fee=fee, seed=seed, arm=arm, reference=ref, scope=scope,
                                  **paired((panel[arm]-panel[ref]).to_numpy(), mask)))
    metrics, yearly, diffs = map(pd.DataFrame, (metrics, yearly, diffs))
    weekly.to_parquet(OUT / "weekly.parquet", index=False)
    for name, table in (("metrics", metrics), ("yearly", yearly), ("paired", diffs), ("excluded_dates", cuts)):
        table.to_csv(OUT / f"{name}.csv", index=False)
    doc = ["# 新 P6＋冻结线性＋旧 BCE 加空侧 RankNet", "",
           "完成。[协议](research_20261123_p6_linear_short_ranknet_protocol.md)。五个新主干各八轮，原线性头冻结迁移，"
           "原多腿固定，同一旧 BCE。17,700 条周账，原四个集成端点逐字段复现。", "",
           "## 实际五 seed 排名集成", "", markdown(metrics[metrics.seed.eq(-1)].round(4)), "",
           "## 逐年集成", "", markdown(yearly[yearly.seed.eq(-1)].round(4)), "",
           "## 配对增量与集中度", "", markdown(diffs[diffs.seed.eq(-1)].round(4)), "",
           "逐 seed 指标、全周账本、选轮锁和删周日期保存在 outputs/p6_linear_short_ranknet_v1。"
           "删周保留原费用，四/五个训练初始化共享历史行情。全部历史已读，冻结线性迁移与原代理限制继承，原始产物仅本机。", ""]
    DOC.write_text("\n".join(doc), encoding="utf8")
    paths = [OUT / n for n in ("weekly.parquet", "metrics.csv", "yearly.csv", "paired.csv", "excluded_dates.csv",
                                "input_manifest.json", "specs.json", "validation_locks.json")]
    q.write(OUT / "complete.json", dict(status="complete", weekly_rows=len(weekly),
                                       files={str(path): q.sha(path) for path in paths}, results_sha256=q.sha(DOC)))
