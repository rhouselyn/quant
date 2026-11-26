"""Compare the short-only backbone with its two locked short-leg controls."""
from pathlib import Path

import numpy as np
import pandas as pd

from complementary_books_data import parquet, read, sha256, write
from complementary_books_report import condition, ledger, paired, summary
from run_backbone_complementarity import (FEES, OLD, ROOT, evaluation_frame, fuse_epochs,
                                           markdown, nominal, score_pair, targets)


ARMS = ("B0", "RANK_SHORT", "SHORT_ONLY")
SCOPES = ("full", "through_2025")
MIX = ROOT / "outputs/backbone_ranknet_legs_v1"
RESULT = ROOT / "docs/research_20261119_short_ranknet_results.md"


def compare(week):
    comparisons = []
    for (signal, fee), group in week.groupby(["signal", "fee"]):
        table = group.pivot(index="date", columns=["arm", "seed"], values="net").sort_index()
        assert len(table) == 295 and not table.isna().any().any()
        scopes = (np.full(len(table), True), table.index.year <= 2025)
        for ref in ARMS[:2]:
            a, b = table["SHORT_ONLY"], table[ref]
            delta = (a-b).mean(axis=1).to_numpy()
            logs = np.log1p(a)-np.log1p(b)
            for scope, keep in zip(SCOPES, scopes):
                total = logs[keep].sum()
                comparisons.append(dict(scope=scope, signal=signal, fee=int(fee), reference=ref,
                                        weeks=int(keep.sum()), seeds_positive=int((total > 0).sum()),
                                        log_gap_pct=100*total.mean(), **paired(delta, keep)))
    return pd.DataFrame(comparisons)


def publish(out, controls, specs):
    _, frame, schedule = evaluation_frame("test")
    before2026 = schedule.date.dt.year.to_numpy() <= 2025
    assert len(before2026) == 295 and before2026.sum() == 255
    logit = pd.read_csv(OLD, parse_dates=["date"]).set_index("date").reindex(schedule.date).fixed_5
    assert logit.notna().all()
    shares = {"fixed50": dict.fromkeys(schedule.date, .5),
              "frozen_bce": dict(zip(schedule.date, logit.gt(0).astype(float)))}
    training = ROOT / "outputs/backbone_complementarity_v1/training_portfolios.json"
    thresholds = read(training)["thresholds"]
    runs = {}
    for spec in [*controls, *specs]:
        lock = read(Path(spec["lock"]))
        raw = pd.read_parquet(spec["history"])
        raw.date = pd.to_datetime(raw.date)
        raw = raw[raw.date.isin(schedule.date)]
        sides = ("long", "short") if spec["arm"] == "B0" else ("short",)
        runs[spec["seed"], spec["arm"]] = {k: fuse_epochs(raw, lock[f"{k}_epochs"]) for k in sides}
    perf, annual, complement, weeks, membership = [], [], [], [], []
    for spec in specs:
        seed = spec["seed"]
        print(f"Replaying short-only seed {seed}", flush=True)
        b0 = runs[seed, "B0"]
        native = dict(zip(ARMS, ("B0", "RANK", "SHORT_ONLY")))
        for arm, source in native.items():
            books = targets(score_pair(frame, b0["long"], runs[seed, source]["short"], schedule))
            if arm == "B0":
                reference = books
                n = nominal(frame, books)
                weak = [(n[:, j] < t) & (n[:, j] < 0) for j, t in enumerate(thresholds)]
            elif arm == "RANK_SHORT":
                mix = books
            assert all(books[date][0] == reference[date][0] for date in books)
            if arm == "SHORT_ONLY":
                membership.append(dict(seed=seed, long_changed=0,
                                       short_changed_vs_b0=sum(books[d][1] != reference[d][1] for d in books),
                                       short_changed_vs_mix=sum(books[d][1] != mix[d][1] for d in books)))
            for signal, share in shares.items():
                for fee, borrow in FEES:
                    info = dict(seed=seed, arm=arm, signal=signal, fee=fee, borrow=borrow)
                    w = ledger(frame, schedule, books, share, fee, borrow)
                    np.testing.assert_array_equal(w.date, schedule.date)
                    weeks.append(w.assign(**info))
                    annual.extend(dict(**info, year=int(y), **summary(g)) for y, g in w.groupby(w.date.dt.year))
                    for scope, keep in zip(SCOPES, (np.full(len(w), True), before2026)):
                        g = w.loc[keep]
                        perf.append(dict(**info, scope=scope, **summary(g)))
                        if signal == "fixed50":
                            stats = condition(2*g.long_net.to_numpy(), 2*g.short_net.to_numpy(), weak[0][keep], weak[1][keep])
                            complement.append(dict(**info, scope=scope, **stats))
    week = pd.concat(weeks, ignore_index=True)
    old = pd.read_parquet(MIX / "weekly.parquet").query("arm in ['B0', 'RANK_SHORT']")
    current = week.query("arm in ['B0', 'RANK_SHORT']")
    index = ["date", "seed", "arm", "signal", "fee"]
    assert len(week) == 14160 and len(old) == 9440 and not week.duplicated(index).any()
    pd.testing.assert_frame_equal(old.set_index(index).sort_index().sort_index(axis=1),
                                  current.set_index(index).sort_index().sort_index(axis=1), check_exact=True)
    parquet(out / "weekly.parquet", week)
    frames = {k: pd.DataFrame(v) for k, v in dict(performance=perf, yearly=annual, complementarity=complement,
                                                membership=membership, paired=compare(week)).items()}
    for name, data in frames.items():
        data.to_csv(out / f"{name}.csv", index=False)
    paths = [out / name for name in ("input_manifest.json", "weekly.parquet", "specs.json", "validation_locks.json")]
    paths += [out / f"{n}.csv" for n in frames]
    write(out / "complete.json", dict(weeks=len(week), exact_control_rows=len(old),
                                      files={p.name: sha256(p) for p in paths}))

    values = frames["performance"].assign(mdd_pct=lambda x: 100*x.max_drawdown)
    values = values.groupby(["signal", "scope", "fee", "arm"])[["cagr_pct", "mdd_pct", "sharpe"]].mean().reset_index()
    co = frames["complementarity"].groupby(["scope", "fee", "arm"])[
        ["double_loss", "short_common_tail_bp", "long_common_tail_bp", "short_own_loss_bp", "long_own_loss_bp"]].mean().reset_index()
    annual = frames["yearly"].assign(mdd_pct=lambda x: 100*x.max_drawdown)
    annual = annual.groupby(["signal", "fee", "year", "arm"])[["net_pct", "mdd_pct"]].mean().unstack("arm")
    annual.columns = [f"{arm} {metric}" for metric, arm in annual.columns]
    lines = ["# 空侧跨界 RankNet 主干复核", "",
             "状态完成。[协议](research_20261119_short_ranknet_protocol.md)。seed43–46 四个新八轮主干。两条对照逐字段复现 9,440 行。", "",
             "## 50/50 双亏与互补", "",
             "双亏按每 seed 周数平均，条件净收益为单侧本金 bp/周。共同弱周由同种子 B0 定义。", "",
             markdown(co.round(2)), "", "## 扣费年化、回撤和 Sharpe", "",
             markdown(values.round(2)), "", "## 去掉 2026 后的增量与全期参照", "",
             "周净收益差和 95% 区间以 bp 计，四个种子在同一交易周共同抽样。through_2025 保留 255 周，原账本费用不变。", "",
             markdown(frames["paired"].drop(columns=["p", "empty_draws"]).round(2)), "", "## 各年净收益与回撤", "",
             "收益和回撤为百分数，逐 seed 指标等权平均，2026 为部分年。", "",
             markdown(annual.reset_index().round(2)), "", "## 核验", "",
             "14,160 条周账本及四份验证锁齐备。空侧训练按父批候选，正式回放逐周固定 B0 多头原名单。四个种子共用一段已读市场日历。", "",
             f"本机 `outputs/backbone_short_ranknet_v1` 的产物 manifest SHA256 `{sha256(out/'complete.json')}`。"]
    RESULT.write_text("\n".join(lines) + "\n", encoding="utf8")
