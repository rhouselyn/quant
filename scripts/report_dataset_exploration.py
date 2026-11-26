"""Report the fixed-window F0 Q1 research arms from inner scores and labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eval_dataset_experiments import dated, fuse_epochs, json_values, local_time, publish
from r1111_common import moving_block_bootstrap, sha256, write_json

ARMS = ("B0", "CS", "D2", "A1")
CONTEXT_CONTROLS = {"CB": "CB_SELF", "ADN": "ADN_SELF"}
CONTEXT_RECIPES = {"CB": "bilinear", "ADN": "adaln"}
ARM_CHOICES = (*ARMS, *(a for pair in CONTEXT_CONTROLS.items() for a in pair))
EPOCHS = tuple(range(1, 9))
FIXED_WINDOW = (4, 5, 6)
START = pd.Timestamp("2018-01-01")
CUTOFF = pd.Timestamp("2020-01-01")
KEY = ["date", "symbol"]
MEASURES = ("rank_ic", "long_top20", "long_spread", "short_bottom10", "short_spread")


def mature_labels(labels, sessions):
    labels, sessions = dated(labels), dated(sessions)
    if labels.duplicated(KEY).any() or sessions.date.duplicated().any():
        raise ValueError("snapshot contains duplicate keys")
    sessions = sessions.loc[sessions.date.ge(START) & sessions.date.lt(CUTOFF)]
    trading_days = sessions.loc[sessions.decision_at.notna(), "date"]
    mature = labels.valid & labels.date.isin(trading_days)
    known = local_time(labels.label_available_at)
    mature &= (known < local_time(CUTOFF)) & (known >= local_time(labels.exit_at))
    labels = labels.loc[mature, [*KEY, "ret"]].copy()
    labels["asset_return"] = np.expm1(labels.pop("ret"))
    if labels.empty or not np.isfinite(labels.asset_return).all() or not labels.asset_return.gt(-1).all():
        raise ValueError("missing or invalid mature adjusted returns")
    return labels, pd.DatetimeIndex(sorted(labels.date.unique()))


def score_panel(scores, days):
    scores = dated(scores)
    if not scores.date.ge(START).all() or not scores.date.lt(CUTOFF).all():
        raise ValueError("scores include dates outside the frozen 2018–2019 inner period")
    if (scores.duplicated([*KEY, "epoch"]).any() or set(scores.epoch) != set(EPOCHS)
            or np.isinf(scores.score).any()):
        raise ValueError("expected one score for each of the eight epochs on each date/symbol")
    scores = scores.loc[scores.date.isin(days), [*KEY, "epoch", "score"]]
    counts = scores.groupby(KEY).score.agg(["size", "count"])
    if (not counts["size"].eq(len(EPOCHS)).all()
            or not counts["count"].isin([0, len(EPOCHS)]).all()
            or set(scores.date) != set(days)):
        raise ValueError("score panel lacks matching keys or coverage across epochs and inner weeks")
    return scores


def weekly_rank(scores, labels, days):
    data = scores.merge(labels, on=KEY, how="left", validate="one_to_one")
    groups = {day: group for day, group in data.groupby("date")}
    rows = []
    for day in days:
        group = groups[day].dropna(subset="score")
        known = group.dropna(subset="asset_return")
        rank_ic = (known.score.rank().corr(known.asset_return.rank()) if len(known) >= 30
                   and known.score.nunique() > 1 and known.asset_return.nunique() > 1 else np.nan)
        upper = group.sort_values(["score", "symbol"], ascending=[False, True]).asset_return
        lower = group.sort_values(["score", "symbol"], ascending=[True, True]).asset_return
        top, next_long = upper.iloc[:20], upper.iloc[20:40]
        bottom, next_short = lower.iloc[:10], lower.iloc[10:30]
        long_ret = top.mean() if top.count() == 20 else np.nan
        short_ret = -bottom.mean() if bottom.count() == 10 else np.nan
        rows.append({"date": day, "n_scored": len(group), "n_known": len(known), "rank_ic": rank_ic,
                     "long_top20": long_ret, "long_top20_known": top.count(),
                     "long_spread": long_ret - next_long.mean() if next_long.count() == 20 else np.nan,
                     "short_bottom10": short_ret, "short_bottom10_known": bottom.count(),
                     "short_spread": short_ret + next_short.mean() if next_short.count() == 20 else np.nan})
    return pd.DataFrame(rows)


def requested_pairs(arms):
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARM_CHOICES):
        raise ValueError("report requires distinct registered experiment arms")
    pairs = [(arm, "B0") for arm in arms if arm != "B0" and "B0" in arms]
    pairs.extend((arm, control) for arm, control in CONTEXT_CONTROLS.items()
                 if arm in arms and control in arms)
    pairs.extend((arm, "CS") for arm in CONTEXT_CONTROLS if arm in arms and "CS" in arms)
    return pairs


def verify_context_configs(configs):
    for arm, control in CONTEXT_CONTROLS.items():
        for name, mode in ((arm, "cross"), (control, "self")):
            if name not in configs:
                continue
            config = configs[name]
            if (config.get("conditional_score") != CONTEXT_RECIPES[arm]
                    or config.get("conditional_context") != mode
                    or config.get("conditional_rank") != 8
                    or config.get("cross_summary", False)):
                raise ValueError(f"unexpected architecture or context configuration: {name}")
        if arm in configs and control in configs:
            a, b = ({k: v for k, v in configs[n].items() if k != "conditional_context"}
                    for n in (arm, control))
            if a != b:
                raise ValueError(f"{arm} and {control} configs differ outside conditional_context")


def compare_fixed(weekly, pairs):
    fixed = weekly.loc[weekly.window.eq("4–6")].set_index(["arm", "date"])
    rows = []
    for arm, control in pairs:
        candidate, base = fixed.loc[arm], fixed.loc[control]
        if not candidate.index.equals(base.index):
            raise ValueError("fixed-window candidate and control week keys differ")
        for name in MEASURES:
            differences = candidate[name] - base[name]
            observed = differences.notna()
            boot = moving_block_bootstrap(differences, dates=differences.index)
            scale = 1 if name == "rank_ic" else 1e4
            ci = {f"L{n}_{bound}": boot[f"L{n}"][bound] * scale for n in (8, 4, 13) for bound in ("lo", "hi")}
            rows.append({"arm": arm, "control": control, "metric": name, "paired_weeks": int(observed.sum()),
                         "missing_weeks": int((~observed).sum()), "unit": "correlation" if scale == 1 else "bp/week",
                         "mean_delta": differences.mean() * scale, **ci})
    return pd.DataFrame(rows)


def run_report(batch, snapshot, out, arms, seed=42):
    comparisons = requested_pairs(arms)
    manifest_path = snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["quality_level"] != "Q1" or manifest["evidence_mode"] != "latest_history"
            or local_time(manifest["end_exclusive"]) != local_time(CUTOFF)):
        raise ValueError("expected the frozen pre-2020 Q1 research snapshot")
    inputs = {str(manifest_path): sha256(manifest_path)}
    for name in ("labels.parquet", "sessions.parquet"):
        path = snapshot / name
        digest = sha256(path)
        if digest != manifest["files"][name]:
            raise ValueError(f"changed snapshot asset {name}")
        inputs[str(path)] = digest
    labels, days = mature_labels(
        pd.read_parquet(snapshot / "labels.parquet", filters=[("date", ">=", START), ("date", "<", CUTOFF)]),
        pd.read_parquet(snapshot / "sessions.parquet"))
    configs = {}
    for arm in arms:
        run = batch / "runs" / f"research_{arm}_F0_s{seed}_a1"
        config_path, score_path = run / "config.yaml", run / "dev_scores.parquet"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if (config["seed"] != seed or config["epochs"] != 8
                or sha256(config["snapshot_manifest"]) != inputs[str(manifest_path)]):
            raise ValueError(f"run config differs from preregistered snapshot, seed or epochs: {run}")
        configs[arm] = config
        inputs[str(config_path)] = sha256(config_path)
    verify_context_configs(configs)
    diagnostics, reference = [], None
    for arm in arms:
        score_path = batch / "runs" / f"research_{arm}_F0_s{seed}_a1" / "dev_scores.parquet"
        inputs[str(score_path)] = sha256(score_path)
        scores = score_panel(pd.read_parquet(score_path, columns=[*KEY, "epoch", "score"]), days)
        covered = scores.loc[scores.epoch.eq(1), [*KEY, "score"]].sort_values(KEY).reset_index(drop=True)
        covered["score"] = covered.score.notna()
        if reference is None:
            reference = covered
        elif not reference.equals(covered):
            raise ValueError("arms do not have the same date/symbol score coverage")
        for epoch, group in scores.groupby("epoch"):
            diagnostics.append(weekly_rank(group[[*KEY, "score"]], labels, days).assign(arm=arm, window=str(epoch)))
        fused = fuse_epochs(scores, FIXED_WINDOW)
        diagnostics.append(weekly_rank(fused, labels, days).assign(arm=arm, window="4–6"))
    weekly = pd.concat(diagnostics, ignore_index=True)
    per_epoch = (weekly.groupby(["arm", "window"], sort=False)
                 .agg(**{name: (name, "mean") for name in MEASURES},
                      **{f"{name}_weeks": (name, "count") for name in MEASURES},
                      scheduled_weeks=("date", "size"), avg_scored=("n_scored", "mean"), avg_known=("n_known", "mean"))
                 .reset_index())
    pairs = compare_fixed(weekly, comparisons) if comparisons else None
    limitations = [
        "Q1 latest-history bridge. This is a fixed 580-name survivor universe with retrospective industry labels.",
        f"2018–2019 is previously used inner validation. The listed arms use seed {seed} and fixed epochs 4–6.",
        "Ranking diagnostics use gross adjusted open-to-open labels. No trading, tax or stock-loan cost model is applied.",
        "S10 is the negative adjusted stock return of the lowest scores. It carries no locate or short execution claim.",
        "Stocks are ranked before observing outcomes. A missing chosen outcome makes that portfolio-week unavailable.",
        "Pairwise diagnostics use only weeks where the specific metric is observed on both arms; missing counts remain visible.",
    ]
    result = {"status": "RESEARCH_DIAGNOSTIC", "statistic_scope": "inner", "evidence_level": "Q1_latest_history",
              "arms": list(arms), "comparisons": comparisons, "seed": seed, "fixed_epochs": list(FIXED_WINDOW),
              "first_decision": str(days[0].date()), "last_decision": str(days[-1].date()), "mature_weeks": len(days),
              "snapshot_id": manifest["snapshot_id"], "input_hashes": inputs, "limitations": limitations}
    fixed = per_epoch.loc[per_epoch.window.eq("4–6")]
    lines = ["# F0 内层研究诊断", "", "2018–2019 已读内层验证。Q1 最新历史、固定 580 股幸存样本和回溯行业。"
             f"本次包含 {len(arms)} 个实验臂，同用 seed{seed}，固定融合第 4–6 轮。", "",
             "| 实验 | RankIC（周数） | Top-20 毛收益 bp/周（周数） | Bottom-10 方向毛收益 bp/周（周数） |",
             "| --- | ---: | ---: | ---: |"]
    for r in fixed.itertuples():
        lines.append(f"| {r.arm} | {r.rank_ic:.4f} ({r.rank_ic_weeks}) | "
                     f"{r.long_top20*1e4:.2f} ({r.long_top20_weeks}) | "
                     f"{r.short_bottom10*1e4:.2f} ({r.short_bottom10_weeks}) |")
    if pairs is not None:
        lines.extend(["", "| 实验 vs 对照 | 指标 | 配对周 | 平均差 | 8 周区块区间 | 单位 |",
                      "| --- | --- | ---: | ---: | ---: | --- |"])
        for r in pairs.itertuples():
            lines.append(f"| {r.arm} vs {r.control} | {r.metric} | {r.paired_weeks} | {r.mean_delta:.4g} | "
                         f"[{r.L8_lo:.4g}, {r.L8_hi:.4g}] | {r.unit} |")
    lines.extend(["", "排序收益只用复权开盘到开盘标签，不含撮合、佣金、税费或券费。"
                  "空腿列只是末端排序方向诊断。所选股票缺标签的周保留为缺失，配对周数逐项列出。"])

    def save(stage):
        weekly.to_parquet(stage / "weekly.parquet", index=False)
        per_epoch.to_csv(stage / "per_epoch.csv", index=False)
        if pairs is not None:
            pairs.to_csv(stage / "paired.csv", index=False)
        write_json(stage / "summary.json", json_values(result))
        (stage / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    publish(out, save)
    print(f"reported {', '.join(arms)} on {len(days)} mature inner weeks -> {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("batch", "snapshot", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--arm", choices=ARM_CHOICES)
    subset.add_argument("--arms", nargs="+", choices=ARM_CHOICES)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=42)
    seeds.add_argument("--seeds", nargs=3, type=int)
    args = parser.parse_args()
    arms = (args.arm,) if args.arm else args.arms or ARMS
    if args.seeds:
        if len(set(args.seeds)) != 3 or not requested_pairs(arms):
            parser.error("three distinct seeds and at least one paired comparison are required")

        def save(stage):
            pairs = []
            for seed in args.seeds:
                target = stage / f"seed{seed}"
                run_report(args.batch, args.snapshot, target, arms, seed)
                pairs.append(pd.read_csv(target / "paired.csv").assign(seed=seed))
            wide = pd.concat(pairs).pivot(index=["arm", "control", "metric", "unit"],
                                         columns="seed", values="mean_delta")
            seed_cols = wide.columns.tolist()
            wide["mean_across_seeds"] = wide[seed_cols].mean(axis=1, skipna=False)
            wide["positive_seeds"] = (wide[seed_cols] > 0).sum(axis=1)
            wide["available_seeds"] = wide[seed_cols].notna().sum(axis=1)
            wide.to_csv(stage / "across_seeds.csv")
            (stage / "README.md").write_text(
                "# F0 三种子复验\n\n每个种子单独用固定第 4–6 轮，和同种子的对照做配对。"
                "跨种子均值仅汇总三个点估计；验证日期相同，不把种子当成三份独立市场样本。"
                "每个种子的配对周数、缺失周和统计区间见各子目录。收益为毛收益研究诊断。\n",
                encoding="utf-8")

        publish(args.out, save)
    else:
        run_report(args.batch, args.snapshot, args.out, arms, args.seed)


if __name__ == "__main__":
    main()
