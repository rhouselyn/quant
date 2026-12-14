"""Publish the P6 portfolio-transfer comparison after verifying all paired ledgers."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
ARMS = ("T2", "F432", "SERIAL_ID")
LEGS = {"LONG": "只换多腿", "SHORT": "只换空腿"}
CONTROLS = {"HYBRID": "B0 多头与 P6 线性空头（主对照）", "P6_LINEAR": "P6 双腿线性精排（11 月正式对照）"}
PHASES = {"validation": "验证期", "history": "历史测试期"}
FEES = {10: "主费", 30: "压力费"}
METRICS = ("cumulative", "cagr", "sharpe", "max_drawdown", "mean_bps")
BOOKS = ("L20", "S10", "LS50")
FIELDS = ("net","gross_ret","turnover","trading_cost","borrow_cost","long_w","short_w")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_receipt(path):
    receipt = json.loads((path / "complete.json").read_text(encoding="utf8"))
    for name, expected in receipt["files"].items():
        if digest(path / name) != expected:
            raise ValueError(f"File differs from producer receipt: {path / name}")
    return receipt


def require_grid(frame, columns, levels):
    actual = frame[list(columns)]
    expected = set(itertools.product(*levels))
    if len(actual) != len(expected) or set(actual.itertuples(index=False, name=None)) != expected:
        raise ValueError(f"Incomplete or duplicate comparison grid for {columns}")


def absolute_metrics(weeks):
    r = weeks.net.to_numpy()
    levels = np.r_[1., np.cumprod(1 + r)]
    days = (pd.to_datetime(weeks.exit_at, utc=True).max() -
            pd.to_datetime(weeks.entry_at, utc=True).min()).total_seconds()/86400
    return (levels[-1]-1, np.expm1(np.log1p(r).sum()*365.2425/days),
            np.mean(r)*np.sqrt(52)/np.std(r, ddof=1), np.max(1-levels/np.maximum.accumulate(levels)),
            np.mean(r)*10000)


def verify_books(folder):
    receipt = load_receipt(folder)
    pairs = pd.read_csv(folder / "paired.csv")
    keys = ["arm","control","phase","leg","fee"]
    require_grid(pairs, keys, [ARMS, CONTROLS, PHASES, LEGS, FEES])
    assert receipt["rows"] == len(pairs) and set(receipt["arms"]) == set(ARMS)
    indexed = pairs.set_index(keys)
    reference = {}
    for arm in ARMS:
        location = folder / arm
        assert digest(location / "complete.json") == receipt["arms"][arm]
        assert load_receipt(location)["arm"] == arm
        for phase in PHASES:
            weeks = pd.read_parquet(location / f"{phase}-weeks.parquet")
            assert set(weeks.arm) == {arm} and set(weeks.phase) == {phase}
            expected = 295 if phase == "history" else 153
            assert len(weeks) == expected * 12
            for (control, fee), group in weeks.groupby(["control","fee"]):
                base = group.loc[group.leg.eq("BASE")].sort_values("date")
                assert len(base) == expected and base.date.is_unique
                base_data = base.set_index("date")[list(FIELDS)]
                ref_key = phase, control, fee
                if ref_key in reference:
                    pd.testing.assert_frame_equal(base_data, reference[ref_key])
                else:
                    reference[ref_key] = base_data
                base_metrics = np.array(absolute_metrics(base))
                for leg in LEGS:
                    member = group.loc[group.leg.eq(leg)].sort_values("date")
                    pd.testing.assert_series_equal(member.date.reset_index(drop=True), base.date.reset_index(drop=True))
                    net = member.gross_ret - member.trading_cost - member.borrow_cost
                    np.testing.assert_allclose(net, member.net, atol=1e-12, rtol=0)
                    row = indexed.loc[(arm,control,phase,leg,fee)]
                    assert row.weeks == expected
                    actual = np.array(absolute_metrics(member))
                    for columns, target in [(METRICS,actual), (["delta_"+m for m in METRICS],actual-base_metrics),
                             ([m+"_base" for m in METRICS],base_metrics)]:
                        np.testing.assert_allclose(row[list(columns)].astype(float), target, atol=1e-10, rtol=1e-12)
    pairs["dd_improvement"] = -pairs.delta_max_drawdown
    pairs["better"] = (pairs.delta_cagr > 0) & (pairs.delta_sharpe > 0) & (pairs.dd_improvement > 0)
    pairs["all_four"] = pairs.better & (pairs.delta_mean_bps > 0)
    return pairs


def verify_members(folder):
    receipt = load_receipt(folder)
    table = pd.read_csv(folder / "per_seed.csv")
    agg = pd.read_csv(folder / "across_seeds.csv")
    phases = ("validation","test")
    baseline = "P6_MUON_SQRELU"
    require_grid(table, ["arm","seed","phase","book","fee"],
                 [(*ARMS,baseline), range(42,47), phases, BOOKS, FEES])
    require_grid(agg, ["arm","phase","book","fee"], [ARMS, phases, BOOKS, FEES])
    assert receipt["metric_rows"] == len(table) == 240 and receipt["weekly_rows"] == 54000
    assert agg.seeds.eq(5).all()
    for (arm, phase, book, fee), rows in table.loc[table.arm.ne(baseline)].groupby(["arm","phase","book","fee"]):
        a = agg.set_index(["arm","phase","book","fee"]).loc[arm,phase,book,fee]
        assert rows.weeks.eq(153 if phase == "validation" else 297).all()
        for metric, mean, count in [("cagr","cagr","higher_cagr"),("sharpe","sharpe","higher_sharpe"),
                                    ("max_drawdown","drawdown","lower_drawdown"),("mean_bps","weekly_bps","positive_weekly")]:
            delta = rows["delta_"+metric]
            np.testing.assert_allclose(delta, rows[metric]-rows["baseline_"+metric], atol=1e-10, rtol=1e-12)
            np.testing.assert_allclose(a["mean_delta_"+mean], delta.mean(), atol=1e-10, rtol=1e-12)
            assert a[count+"_seeds"] == ((delta < 0) if metric == "max_drawdown" else (delta > 0)).sum()
    return agg


def pct(value):
    return f"{value:.2%}"


def points(value):
    return f"{100*value:+.2f}"


def assemble(pairs, seeds, root, project, destination):
    def link(label, path):
        if not path.is_file():
            raise FileNotFoundError(path)
        return f"[{label}]({Path(os.path.relpath(path,destination.parent)).as_posix()})"

    def caption(rows):
        return "、".join(f"{arm} {LEGS[leg]}" for arm,leg in rows) or "无"

    primary = pairs[pairs.control.eq("HYBRID")]
    history = primary[primary.phase.eq("history")]
    stress = history[history.fee.eq(30)]
    best = stress.loc[stress.delta_cagr.idxmax()]
    lightest = stress.loc[stress.dd_improvement.idxmax()]
    by_case = primary.groupby(["arm","leg"])
    all_winners = [k for k,g in by_case if g.better.all()]
    four_winners = [k for k,g in by_case if g.all_four.all()]
    historic_winners = [k for k,g in history.groupby(["arm","leg"]) if g.better.all()]
    rows = ["# P6 五种子补跑与正式组合单腿替换结果", "",
        "批次 `p6_transfer_v1/a001`。三种主干各有五个锁定种子。每个候选分别接入正式组合的多头与空头，"
        "每次固定另一条腿、旧 fixed_5 方向和现金周。以 B0 多头与 P6 线性空头的组合为主对照，同时列出 11 月 P6 双腿线性组合。"
        +link("冻结协议",project/"docs/research_20261212_p6_transfer_protocol.md"), "",
        "## 主对照的判断", "",
        f"六种接法中，验证、历史各两档费均同时提高年化和夏普、降低最大回撤的有 **{len(all_winners)} 种**（{caption(all_winners)}）。"
        f"在这四种条件下周均净收益也均提高的有 {len(four_winners)} 种（{caption(four_winners)}）。"
        f"只看历史两档费用，同时改善三项的有 {len(historic_winners)} 种（{caption(historic_winners)}）。","",
        f"历史压力费下，年化相对原组合的最大差值来自 **{best.arm} {LEGS[best.leg]}**，"
        f"由 {pct(best.cagr_base)} 变为 {pct(best.cagr)}（{points(best.delta_cagr)} 个百分点），"
        f"夏普差 {best.delta_sharpe:+.3f}，回撤改善 {points(best.dd_improvement)} 个百分点。"
        f"回撤改善数值最高的是 **{lightest.arm} {LEGS[lightest.leg]}**，由 {pct(lightest.max_drawdown_base)} 变为 "
        f"{pct(lightest.max_drawdown)}（改善 {points(lightest.dd_improvement)} 个百分点）。","",
        "下表的“通过”要求同一组合在该段、该费率下三项全部严格改善。每格按主费 / 压力费排列。"
        "用未舍入结果判断。周均差的区间来自 8 周移动分块、5,000 次重抽，详见配对 CSV。","",
        "| 对照 | 主干 | 换腿 | 验证期 | 历史期 | 四组均提高周均收益且三项通过 |",
        "|---|---|---|---|---|---|"]
    for control in CONTROLS:
        for arm, leg in itertools.product(ARMS, LEGS):
            part = pairs[(pairs.control == control)&(pairs.arm == arm)&(pairs.leg == leg)].set_index(["phase","fee"])
            flags = [" / ".join("通过" if part.loc[(p,f),"better"] else "未过" for f in FEES) for p in PHASES]
            rows.append(f"| {CONTROLS[control]} | {arm} | {LEGS[leg]} | {flags[0]} | {flags[1]} | "
                        f"{'是' if part.all_four.all() else '否'} |")
    rows += ["", "## 正式账户收益和风险", "",
        "验证期 2018–2020 共 153 周，历史决策从 2021-01-08 至 2026-10-09 共 295 周。"
        "主费按单边交易 10 bp、年借券 8.35%，压力费为 30 bp、12%。同一目标在两档费用下分别结算并累计仓位漂移。"
        "累计收益与年化均已扣费，CAGR 按实际持有日历，夏普按周净收益年化、无风险利率为零。"
        "最大回撤含初始净值 1。“回撤改善”取基准回撤减候选回撤，正值表示回撤变浅。"
        "累计差、年化差和回撤改善均为百分点。", ""]
    for control, phase, fee in itertools.product(CONTROLS, ("history","validation"), FEES):
        part = pairs[(pairs.control == control)&(pairs.phase == phase)&(pairs.fee == fee)].set_index(["arm","leg"])
        b = part.iloc[0]
        rows += [f"### {CONTROLS[control]} · {PHASES[phase]} · {FEES[fee]}","",
          "| 账户 | 累计收益 | 累计差 | 年化收益 | 年化差 | 夏普 | 夏普差 | 最大回撤 | 回撤改善 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
          f"| 原组合 | {pct(b.cumulative_base)} | — | {pct(b.cagr_base)} | — | {b.sharpe_base:.3f} | — | {pct(b.max_drawdown_base)} | — |"]
        for arm, leg in itertools.product(ARMS, LEGS):
            a = part.loc[arm,leg]
            rows.append(f"| {arm} {LEGS[leg]} | {pct(a.cumulative)} | {points(a.delta_cumulative)} | {pct(a.cagr)} | "
                        f"{points(a.delta_cagr)} | {a.sharpe:.3f} | {a.delta_sharpe:+.3f} | "
                        f"{pct(a.max_drawdown)} | {points(a.dd_improvement)} |")
        rows.append("")
    rows += ["## 五种子单模型对照", "",
        "每个成员与原稠密 P6 的同一 seed 配对。这里的均值按五个种子等权计算，正式账户使用五成员秩集成后实际选股。"
        "L20 与 S10 各用满预算，LS50 多空各半。独立历史多覆盖末尾两周，共 297 周，验证为 153 周。"
        "不同设备训练的成员共享同一市场路径。表中三项计数依次为年化提高、夏普提高、回撤下降的种子个数。","",
        "| 阶段 | 主干 | 组合 | 费率 | 周均净增 bp | 平均年化差（百分点） | 平均夏普差 | 平均回撤改善（百分点） | 改善种子数（各 /5） |",
        "|---|---|---|---|---:|---:|---:|---:|---|"]
    indexed = seeds.set_index(["phase","arm","book","fee"])
    for phase, arm, book, fee in itertools.product(("test","validation"), ARMS, BOOKS, FEES):
        a = indexed.loc[(phase,arm,book,fee)]
        label = PHASES["history" if phase == "test" else phase]
        counts = " / ".join(str(int(a[k])) for k in ("higher_cagr_seeds","higher_sharpe_seeds","lower_drawdown_seeds"))
        rows.append(f"| {label} | {arm} | {book} | {FEES[fee]} | {a.mean_delta_weekly_bps:+.2f} | "
                    f"{points(a.mean_delta_cagr)} | {a.mean_delta_sharpe:+.3f} | {points(-a.mean_delta_drawdown)} | {counts} |")
    rows += ["","## 执行、解释与证据","",
        "复用 BW 的 T2 seed42、本机 F432 seed42、SERIAL_ID seed42–44；其余十个成员在 BW 上补训。"
        "所有成员按原验证规则逐腿锁定三轮。替换 B0 多头时沿用直接排序；替换 P6 线性腿时沿用同种子、同侧的原 33 维线性精排。"
        "对照逐周账本和实际五种子原始名单均经过复现，换腿逐周复算成交、漂移、换手、交易费和借券费。"
        "验证和历史均已在之前研究中使用，不能将所列区间当作未暴露市场上的确认。","",
        "下列配对 CSV 保留原始候选减基准的回撤差，负值表示回撤改善。报告表格已将其转换为正值表示改善。","",
        " · ".join([link("正式账户 48 组配对明细",root/"book_results/paired.csv"),
            link("五种子逐项成绩与区间",root/"member_report/per_seed.csv"),
            link("五种子汇总",root/"member_report/across_seeds.csv"),
            link("单成员逐周账本",root/"member_report/weekly.parquet")]),"",
        " · ".join([link("原账户复现收据",root/"book_results/parent_audit/complete.json"),
            link("三候选账户收据",root/"book_results/complete.json"),
            link("成员验收收据",root/"member_report/complete.json")]),""]
    return "\n".join(rows)


def publish(root, project):
    # Publication follows accepted results. Keep substituted pipeline checks outside the project.
    if root != project / "outputs/p6_transfer_v1/a001":
        raise ValueError("Report root must belong to the selected project's registered P6 attempt")
    pair = verify_books(root / "book_results")
    seeds = verify_members(root / "member_report")
    audit_dir = root / "book_results/parent_audit"
    assert load_receipt(audit_dir)["arm"] == "parent_audit"
    outputs = [root/"report/结果.md", project/"docs/research_20261212_p6_transfer_results.md"]
    texts = [assemble(pair, seeds, root, project, p) for p in outputs]
    for path, content in zip(outputs, texts):
        if path.exists() and path.read_text(encoding="utf8") != content:
            raise ValueError(f"Published report differs; review its producer before replacing: {path}")
    for path, content in zip(outputs, texts):
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w",
                                             encoding="utf8", newline="\n") as f:
                f.write(content)
            Path(f.name).replace(path)
    print(f"Verified and published {len(pair)} portfolio pairs, {len(seeds)} five-seed summaries.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    publish(args.root.resolve() if args.root else project/"outputs/p6_transfer_v1/a001", project)
