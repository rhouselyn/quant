"""Evaluate two mature weeks omitted while waiting for future prediction archives."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import prospective_p6_short_ranknet as p6
from eval_weekly_architecture import fuse_epochs
from evaluate_dataset_three_year import score_pair
from run_prospective_p6_first_week import replay_inputs
from run_backbone_complementarity import markdown


b0 = p6.b0
OUT = b0.ROOT / "outputs/short_ranknet_mature_weeks_v1"
DOC = b0.ROOT / "docs/research_20261123_short_ranknet_mature_results.md"
PROTOCOL = b0.ROOT / "docs/research_20261123_short_ranknet_mature_protocol.md"
Q1 = b0.ROOT / "outputs/complementary_books_v1/shadow/2026-11-20/snapshot"
LEGACY = b0.OUT / "inputs/2026-11-20/legacy"
DATES = pd.DatetimeIndex(["2026-10-30", "2026-11-06"])
PRIOR = pd.Timestamp("2026-10-23")


def b0_scores(member):
    paths = list(map(Path, member["weights"]))
    raw = []
    for path, (symbols, available, _, values) in zip(paths, b0.forward(Path(member["run"]), Q1, DATES, paths)):
        for i, date in enumerate(DATES):
            raw.append(pd.DataFrame(dict(date=date, symbol=symbols, epoch=int(path.stem.split("_")[-1]),
                                         score=np.where(available[i], values[i], np.nan))))
    raw = pd.concat(raw, ignore_index=True)
    return {side: fuse_epochs(raw, epochs) for side, epochs in member["epochs"].items()}


def main():
    lock = p6.verify()
    original_lock = b0.verify()
    assert not (OUT / "complete.json").exists(), "Published mature-week results already exist"
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("raw.parquet", "hfq.parquet"):
        if not (OUT / name).exists():
            os.link(Q1.parent / name, OUT / name)
    files = [Path(__file__).resolve(), PROTOCOL, p6.LOCK, b0.LOCK, Q1 / "manifest.json",
             OUT / "raw.parquet", OUT / "hfq.parquet",
             *[LEGACY / name for name in ("manifest.json", "weekly.parquet", "market_features.csv", "universe.csv")]]
    hashes = {str(path): b0.sha256(path) for path in files}
    b0.write(OUT / "input_manifest.json", dict(registered_at=b0.clock().isoformat(), dates=[str(d.date()) for d in DATES],
                                               inputs=hashes, identity="mature previously omitted history"))
    days = pd.DatetimeIndex([PRIOR, *DATES])
    logit = b0.bce_logits(LEGACY, days, lock["bce"])
    side = logit.gt(0)
    trigger = ~side & side.shift(fill_value=False)
    signals = pd.DataFrame(dict(date=days, logit=logit.values, long_share=side.astype(float).values,
                                first_short=trigger.values, evaluation=days.isin(DATES)))
    signals.to_csv(OUT / "signals.csv", index=False)
    print(signals.to_string(index=False), flush=True)
    tape = replay_inputs(OUT, Q1, pd.Timestamp("2026-11-21"))
    frame, schedule, _ = b0.phase_proxy(Q1, b0.snapshot(Q1), tape, OUT / "eligibility.parquet", phase="test")
    schedule = schedule[schedule.date.isin(DATES)].reset_index(drop=True)
    np.testing.assert_array_equal(schedule.date, DATES)
    assert (schedule.label_available_at < b0.clock()).all()
    frame = frame[frame.date.isin(DATES)]
    plans, weekly, results = {}, [], []
    for family in ("B0", "P6"):
        for seed in range(43, 47):
            if family == "B0":
                scores = [b0_scores(original_lock["checkpoints"][f"{seed}/{arm}"]) for arm in b0.ARMS[:2]]
            else:
                scores = []
                for arm in p6.ARMS[:2]:
                    per_date = [p6.fused_scores(lock["checkpoints"][f"{seed}/{arm}"], Q1, day) for day in DATES]
                    scores.append({s: pd.concat([d[s] for d in per_date], ignore_index=True) for s in per_date[0]})
            original, new = scores
            books = [b0.targets(score_pair(frame, original["long"], s["short"], schedule)) for s in scores]
            assert all(books[0][d][0] == books[1][d][0] for d in DATES)
            first = {d: books[int(trigger.at[d])][d] for d in DATES}
            plans[f"{family}/{seed}"] = {arm: {str(d.date()): v[d] for d in DATES}
                                         for arm, v in zip(p6.ARMS, (*books, first))}
            for arm, picked in zip(p6.ARMS, (*books, first)):
                for fee, borrow in lock["costs"]:
                    w = b0.ledger(frame, schedule, picked, side.astype(float).to_dict(), fee, borrow)
                    case = dict(family=family, seed=seed, arm=arm, fee=fee)
                    perf = b0.perf_summary(w.net)
                    results.append(dict(**case, weeks=len(w), net_pct=100*perf["total"],
                                        mdd_pct=100*perf["max_drawdown"], mean_bp=1e4*w.net.mean()))
                    weekly.append(w.assign(**case))
            print(family, seed, "complete", flush=True)
    week = pd.concat(weekly, ignore_index=True)
    assert len(week) == 96 and not week.duplicated(["family", "seed", "arm", "fee", "date"]).any()
    np.testing.assert_allclose(week.net, week.gross_ret-week.trading_cost-week.borrow_cost, atol=1e-12, rtol=0)
    table = pd.DataFrame(results)
    for case, g in week.groupby(["family", "seed", "arm", "fee"]):
        row = table.set_index(["family", "seed", "arm", "fee"]).loc[case]
        equity = (1 + g.net).cumprod().to_numpy()
        mdd = 100 * (1 - (equity / np.maximum.accumulate(np.r_[1., equity])[1:]).min())
        np.testing.assert_allclose([row.net_pct, row.mdd_pct], [100*(equity[-1]-1), mdd], atol=1e-11)
    b0.parquet(OUT / "weekly.parquet", week)
    table.to_csv(OUT / "performance.csv", index=False)
    b0.write(OUT / "plans.json", plans)
    average = table.groupby(["family", "fee", "arm"])[["net_pct", "mdd_pct"]].mean().reset_index()
    difference = []
    for (family, fee), data in table.groupby(["family", "fee"]):
        t = data.pivot(index="seed", columns="arm", values=["net_pct", "mdd_pct", "mean_bp"])
        for reference in p6.ARMS[:2]:
            d = t.xs("FIRST_SHORT", axis=1, level=1) - t.xs(reference, axis=1, level=1)
            difference.append(dict(family=family, fee=fee, reference=reference,
                                   net_delta_pp=d.net_pct.mean(), mdd_delta_pp=d.mdd_pct.mean(),
                                   weekly_delta_bp=d.mean_bp.mean(), seeds_positive=int(d.net_pct.gt(0).sum())))
    diff = pd.DataFrame(difference)
    diff.to_csv(OUT / "paired.csv", index=False)
    assert all(b0.sha256(Path(path)) == h for path, h in hashes.items())
    p6.verify()
    outputs = ("input_manifest.json", "signals.csv", "weekly.parquet", "performance.csv", "plans.json", "paired.csv")
    b0.write(OUT / "complete.json", dict(weekly_rows=len(week), first_short=int(trigger.loc[DATES].sum()),
                                        files={name: b0.sha256(OUT / name) for name in outputs}))
    DOC.write_text("\n".join([
        "# B0、P6 已成熟周补评结果", "",
        "2026-11-23，北京时间。完成。[补评协议与等待边界更正](research_20261123_short_ranknet_mature_protocol.md)。",
        "固定评价 2026-10-30、2026-11-06 两个连续决策周，四个配对 seed、三组、两档费用，共 96 条周账。"
        "各自原多腿与同一个冻结 BCE，现金起算，原交易与借券费，保持原选轮。",
        "", "## 共同信号", "", markdown(signals.round(8)), "",
        "## 净收益和最大回撤", "", "先逐 seed 复利和计算回撤，再平均四个 seed，单位为%。", "",
        markdown(average.round(4)), "", "## 首周规则相对两个对照", "",
        "净收益差和回撤差单位为百分点，正回撤差代表回撤增大。", "", markdown(diff.round(4)), "",
        "## 验收与边界", "",
        "原规则回放终点为 10 月 9 日，标准历史曾用到 10 月 23 日。本批两个后续周在该规则账本中首次补评。"
        "两周均早于规则登记，使用已冻结模型回放，缺少当时的前瞻签档。其它研究或部署的全局收益曝光没有逐档穷尽。"
        "固定幸存股池、复权及券源和开盘成交代理限制继承，两周不足以估计长期回撤或稳定优势。", "",
        "毛净费对账、逐 seed 复利回撤、共同日期及冻结哈希通过。原始文件仅本机，目录 "
        "`outputs/short_ranknet_mature_weeks_v1/`。11 月 27 日前瞻签档仍按原登记执行。", ""
    ]), encoding="utf8")
    print(average.round(4).to_string(index=False), flush=True)
    print(diff.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        main()
