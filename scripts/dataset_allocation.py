"""Fit and replay AL1 on frozen intended baskets and mature ledger labels."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from attention_followup import LegPool
from eval_dataset_experiments import (MAIN_COST, PRESSURE_COSTS, compare_books, dated, factor_attribution,
                                      json_values, local_time, metrics, publish, read_table,
                                      rolling_market_beta, signed_targets)
from r1111_common import sha256, write_json

STATIC = (.45, .50, .55, .60)
SEEDS = (42, 43, 44)
FIT_START, FIT_CUTOFF = "2020-01-01", "2023-01-01"
SELECTION_AT = "2024-01-01"
GATES = ("G_CAUSAL", "G_LEDGER", "AL1_parent_lock", "AL1_coverage")


class AllocationPool(LegPool):
    def __init__(self):
        super().__init__(two_queries=False)

    def forward(self, x, observed):
        if x.shape[1:] != (30, 129) or observed.shape != x.shape[:2] or observed.dtype != torch.bool:
            raise ValueError("expected [weeks,30,129] and [weeks,30] Boolean mask")
        if not torch.isfinite(x[observed]).all():
            raise ValueError("non-finite observed embedding")
        h = self.proj(x.masked_fill(~observed[..., None], 0.))
        pooled = []
        for part in (slice(0, 20), slice(20, 30)):
            mask = observed[:, part]
            count = mask.sum(1, keepdim=True)
            if (count == 0).any():
                raise ValueError("empty leg requires cash-budget fallback")
            pooled.append(h[:, part].masked_fill(~mask[..., None], 0.).sum(1) / count)
        legs = self.norm(torch.stack(pooled, dim=1))
        return self.output(self.final_norm(legs + self.ffn(legs)).flatten(1)).squeeze(1)


def target_long_share(logits):
    finite = np.isfinite(logits)
    return np.where(finite & (logits > 0), .55, np.where(finite & (logits < 0), .45, .50))


def allocation_shares(predictions):
    logits = predictions.set_index("date", verify_integrity=True)[["joint", "freeze10"]]
    inner = logits.index.year == 2023
    if not inner.any():
        raise ValueError("no 2023 decisions for static exposure control")
    shares = {f"static_{round(100 * w)}": pd.Series(w, index=logits.index) for w in STATIC}
    for name in logits:
        shares[name] = pd.Series(target_long_share(logits[name]), index=logits.index)
    shares["inner_mean_exposure"] = pd.Series(shares["freeze10"].loc[inner].mean(), index=logits.index)
    shares["delay_one"] = pd.Series(target_long_share(logits.freeze10.shift()), index=logits.index)
    return shares


def labels_from_ledger(weekly):
    labels = dated(weekly)
    # Cash interest is common and split equally. Both legs use the same 0.5 budget.
    for side in ("long", "short"):
        labels[f"r_{side}"] = (labels[f"{side}_pnl"] + .5 * labels.cash_interest) / (.5 * labels.start_nav)
    labels["gap"] = labels.r_long - labels.r_short
    labels["label_valid"] = (labels.valuation_ok & labels.start_nav.gt(0)
                             & np.isfinite(labels.gap) & labels.label_available_at.notna())
    if not np.allclose(.5 * (labels.r_long + labels.r_short), labels.net, atol=1e-9, rtol=0):
        raise ValueError("the ledger's net PnL does not reconcile with AL1 leg labels")
    return labels[["date", "entry_at", "exit_at", "label_available_at",
                   "r_long", "r_short", "gap", "label_valid"]]


def feature_bundle(baskets, representations, calendar, parent):
    baskets = dated(baskets)
    representations = dated(representations)
    calendar = dated(calendar).sort_values("date").reset_index(drop=True)
    if calendar.date.duplicated().any() or baskets.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate basket/calendar keys")
    if set(baskets.date) != set(calendar.date):
        raise ValueError("calendar and intended-basket weeks differ")
    if not baskets.side.isin([-1, 0, 1]).all():
        raise ValueError("invalid basket sides")
    if "two_venue_short" not in calendar or not pd.api.types.is_bool_dtype(calendar.two_venue_short):
        raise ValueError("two-market short eligibility must be explicit")
    first = max(local_time(parent[key]) for key in ("parent_fit_end", "parent_selection_at"))
    decisions = local_time(calendar.decision_at)
    if (decisions <= first).any() or (decisions < local_time(FIT_START)).any():
        raise ValueError("parent lock is not prior to every feature decision")
    if not decisions.is_monotonic_increasing or decisions.has_duplicates or decisions.isna().any():
        raise ValueError("invalid decision timestamps")
    joined = baskets.merge(representations[["date", "symbol", "feature_available_at", "embedding"]],
                           on=["date", "symbol"], how="left", validate="one_to_one")
    groups = {day: group for day, group in joined.groupby("date")}
    x = np.zeros((len(calendar), 30, 129), dtype=np.float32)
    mask = np.zeros(x.shape[:2], dtype=bool)
    ids = np.full(mask.shape, "", dtype=f"<U{max(1, int(baskets.symbol.str.len().max()))}")
    for i, day in enumerate(calendar.date):
        group = groups[day]
        for side, off, cap in ((1, 0, 20), (-1, 20, 10)):
            members = group.loc[group.side.eq(side)].sort_values("symbol")
            if len(members) > cap:
                raise ValueError(f"too many intended names for {day.date()} side {side}")
            for j, row in enumerate(members.itertuples(), start=off):
                ids[i, j] = row.symbol
                if pd.isna(row.feature_available_at):
                    continue
                available = local_time(pd.Timestamp(row.feature_available_at))
                if available > decisions[i]:
                    raise ValueError(f"future representation for {day.date()} {row.symbol}")
                value = np.asarray(row.embedding, dtype=np.float32)
                if value.shape != (128,) or not np.isfinite(value).all():
                    raise ValueError(f"invalid representation for {day.date()} {row.symbol}")
                x[i, j, :128], x[i, j, 128], mask[i, j] = value, side, True
    # A named stock with an absent representation is missing, while padding is intentional.
    can_score = (mask[:, :20].any(1) & mask[:, 20:].any(1)
                 & np.all(mask | (ids == ""), axis=1)
                 & calendar.two_venue_short.fillna(False).to_numpy(dtype=bool))
    return x, mask, ids, can_score, calendar


def split_rows(calendar, labels, can_score):
    labels = dated(labels)
    merged = calendar[["date", "decision_at"]].merge(
        labels[["date", "label_available_at", "gap", "label_valid"]],
        on="date", how="left", validate="one_to_one")
    decision, available = (local_time(merged[key]) for key in ("decision_at", "label_available_at"))
    eligible = (can_score & np.isfinite(merged.gap) & merged.label_valid.eq(True).to_numpy(dtype=bool)
                & (available > decision))
    train = eligible & (decision >= local_time(FIT_START)) & (decision < local_time(FIT_CUTOFF))
    train &= available < local_time(FIT_CUTOFF)
    inner = eligible & (decision >= local_time(FIT_CUTOFF)) & (decision < local_time(SELECTION_AT))
    inner &= available < local_time(SELECTION_AT)
    target = (merged.gap > 0).to_numpy(dtype=np.float32)
    counts = np.bincount(target[train].astype(int), minlength=2).tolist()
    coverage = {"fit_weeks": int(train.sum()), "selection_weeks": int(inner.sum()),
                "training_classes": counts, "scoreable_weeks": int(can_score.sum()),
                "weeks": len(merged), "fit_maturity_cutoff": FIT_CUTOFF, "selection_at": SELECTION_AT}
    coverage["passed"] = coverage["fit_weeks"] >= 104 and coverage["selection_weeks"] >= 40 and min(counts) >= 10
    return np.flatnonzero(train), np.flatnonzero(inner), target, coverage


def fit_head(x, mask, train, inner, target, can_score, *, seed, freeze,
             model_factory=AllocationPool, sample_weight=None, loss_fn=F.binary_cross_entropy_with_logits):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = model_factory()
    optim = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
    target = torch.as_tensor(target)
    best_loss, trace = float("inf"), []
    frozen = None
    for step in range(1, 101):
        if freeze and step == 11:
            frozen = copy.deepcopy(model.proj.state_dict())
            model.proj.requires_grad_(False)
        optim.zero_grad(set_to_none=True)
        loss = loss_fn(model(x[train], mask[train]), target[train],
                       weight=None if sample_weight is None else sample_weight[train])
        loss.backward()
        optim.step()
        with torch.no_grad():
            val = loss_fn(model(x[inner], mask[inner]), target[inner],
                          weight=None if sample_weight is None else sample_weight[inner]).item()
        if not np.isfinite(val):
            raise ValueError("non-finite inner BCE")
        trace.append((step, loss.item(), val))
        if val < best_loss:
            best_loss, best_step, best = val, step, copy.deepcopy(model.state_dict())
    if frozen is not None and not all(torch.equal(p, model.proj.state_dict()[k]) for k, p in frozen.items()):
        raise AssertionError("freeze10 projection changed after step 10")
    model.load_state_dict(best)
    model.eval()
    logit = np.full(len(x), np.nan)
    if can_score.any():
        with torch.no_grad():
            logit[can_score] = model(x[can_score], mask[can_score]).numpy()
    return logit, best, {"seed": seed, "step": best_step, "selection_bce": best_loss,
                         "entered_freeze": bool(freeze and best_step > 10)}, trace


def fit_heads(x, mask, calendar, can_score, labels, seeds=SEEDS):
    train, inner, target, coverage = split_rows(calendar, labels, can_score)
    if not coverage["passed"]:
        return coverage, None, {}, {}, pd.DataFrame()
    fitted = x[train][mask[train]][:, :128]
    mean, std = fitted.mean(0), fitted.std(0) + 1e-6
    x = x.copy()
    x[..., :128] = (x[..., :128] - mean) / std
    x[~mask] = 0.
    x, mask = torch.from_numpy(x), torch.from_numpy(mask)
    # Historical fitted-sample predictions are excluded from the decision export.
    can_score = can_score & (local_time(calendar.decision_at) >= local_time(FIT_CUTOFF))
    predictions = calendar[["date", "decision_at"]].copy()
    checkpoints, selections, rows = {}, {}, []
    for arm in ("joint", "freeze10"):
        members = []
        for seed in seeds:
            logit, checkpoint, selection, trace = fit_head(
                x, mask, train, inner, target, can_score, seed=seed, freeze=arm == "freeze10")
            members.append(logit)
            checkpoints[f"{arm}_s{seed}"] = checkpoint
            selections[f"{arm}_s{seed}"] = selection
            rows.extend((arm, seed, *record) for record in trace)
        predictions[arm] = np.mean(members, axis=0)
        predictions[f"{arm}_probability"] = torch.from_numpy(predictions[arm].to_numpy()).sigmoid().numpy()
        predictions[f"{arm}_target_long"] = target_long_share(predictions[arm])
    predictions["target_long"] = predictions["freeze10_target_long"]
    predictions["target_short"] = 1 - predictions.target_long
    predictions["fallback_reason"] = np.where(
        local_time(predictions.decision_at) < local_time(FIT_CUTOFF), "fit_period",
        np.where(~can_score, "input_or_coverage_missing",
                 np.where(predictions.freeze10.eq(0), "zero_logit", "")))
    state = {"heads": checkpoints, "feature_mean": torch.from_numpy(mean), "feature_std": torch.from_numpy(std)}
    trace = pd.DataFrame(rows, columns=["arm", "seed", "step", "fit_bce", "selection_bce"])
    return coverage, predictions, state, selections, trace


def prediction_quality(predictions, labels):
    joined = dated(predictions).merge(dated(labels)[["date", "gap", "label_valid"]],
                                      on="date", how="left", validate="one_to_one")
    report = {}
    for year, block in joined.groupby(joined.date.dt.year):
        if year < 2023:
            continue
        for arm in ("joint", "freeze10"):
            good = block.loc[block[arm].notna() & block.label_valid.fillna(False) & np.isfinite(block.gap)]
            if good.empty:
                continue
            y, score = (good.gap > 0).astype(float), good[arm]
            prob = good[f"{arm}_probability"]
            report[f"{year}/{arm}"] = {
                "weeks": len(good), "base_rate": y.mean(),
                "bce": float(np.mean(np.logaddexp(0, score) - y * score)),
                "brier": float(((prob - y) ** 2).mean()),
                "allocation_counts": block[f"{arm}_target_long"].value_counts().to_dict(),
            }
    return report


def replay_all(predictions, execute, out, *, inner_cutoff=SELECTION_AT):
    """Execute the same intended baskets at all budgets via the caller's ledger."""
    shares = allocation_shares(predictions)
    inner = predictions.loc[predictions.date.dt.year.eq(2023), "date"]
    outer = predictions.loc[predictions.date.dt.year.ge(2024), "date"]
    if inner.empty or outer.empty:
        raise ValueError("allocation replay requires 2023 and 2024+ decisions")
    inner_books = {}
    for name in (k for k in shares if k.startswith("static_")):
        book = execute(shares[name].loc[inner], *MAIN_COST)["weekly"]
        mature = local_time(book.label_available_at) < local_time(inner_cutoff)
        if "valuation_ok" in book:
            mature &= book.valuation_ok
        picked = book.loc[mature].copy()
        if len(picked) < 40 or not np.isfinite(picked.net).all():
            raise ValueError("static comparator has fewer than 40 mature net weeks")
        inner_books[name] = picked
    dates = [pd.DatetimeIndex(frame.date) for frame in inner_books.values()]
    if any(not dates[0].equals(d) for d in dates[1:]):
        raise ValueError("static comparator calendars differ")
    choices = {name: metrics(book) for name, book in inner_books.items()}
    best = max(item["sharpe"] for item in choices.values())
    static = min((k for k in choices if best - choices[k]["sharpe"] <= 1e-8),
                 key=lambda k: (choices[k]["mean_turnover"], abs(int(k[-2:]) - 50), k))
    result, weekly = {"locked_static": static, "inner_static": choices, "outer": {}}, []
    for cost, borrow in (MAIN_COST, *PRESSURE_COSTS):
        key = f"{cost}bp_{borrow}"
        books = {}
        for name, share in shares.items():
            data = execute(share.loc[outer], cost, borrow)
            books[name] = data["weekly"]
            for table in ("daily_nav", "trade_events"):
                if table in data:
                    data[table].to_parquet(out / f"{key}_{name}_{table}.parquet", index=False)
        scenario = {}
        for name, book in books.items():
            for reference in dict.fromkeys(("static_50", static)):
                cell = f"{name}_vs_{reference}"
                scenario[cell], pair = compare_books(book, books[reference])
                weekly.append(pair.assign(scenario=key, comparison=cell))
        result["outer"][key] = scenario
    candidate = f"freeze10_vs_{static}"
    main = result["outer"][f"{MAIN_COST[0]}bp_{MAIN_COST[1]}"][candidate]
    stresses = [result["outer"][f"{cost}bp_{borrow}"][candidate] for cost, borrow in PRESSURE_COSTS]
    a, b = main["candidate"], main["control"]
    mdd_delta = a["max_drawdown"] - b["max_drawdown"]
    supported = (main["paired"]["mean_bps"] > 0 and a["cagr"] is not None and a["cagr"] > b["cagr"]
                 and mdd_delta <= .02 and all(s["paired"]["mean_bps"] >= 0 for s in stresses))
    result["decision"] = {"status": "SHADOW" if supported else "STOP", "drawdown_delta": mdd_delta,
                          "statistic_scope": "historical_recheck"}
    return result, pd.concat(weekly, ignore_index=True)


def load_inputs(protocol):
    paths = {k: Path(protocol[k]) for k in ("sessions", "quotes", "baskets")}
    if protocol.get("actions"):
        paths["actions"] = Path(protocol["actions"])
    return paths, {k: read_table(path) for k, path in paths.items()}


def replay_inputs(data, capital, calendar):
    from quant_mvp.dataset_ledger import replay

    timing = [key for key in ("date", "decision_at", "entry_at", "exit_at") if key in calendar]
    baskets = data["baskets"].drop(columns=[key for key in timing if key != "date"], errors="ignore")
    baskets = baskets.merge(calendar[timing], on="date", how="left", validate="many_to_one")

    def execute(share, cost, borrow):
        decisions = baskets.loc[baskets.date.isin(share.index)]
        return replay(data["sessions"].trade_date, data["quotes"], signed_targets(decisions, share),
                      actions=data.get("actions"), capital=capital, fee_bps=cost, annual_borrow=borrow)

    return execute


def formal(args):
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    gate_paths = {name: Path(protocol["gates"][name]) for name in GATES}
    gates = {k: json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
             for k, path in gate_paths.items()}
    failure = [k for k, gate in gates.items() if gate.get("pass") is not True]
    parent = gates["AL1_parent_lock"]
    identity = ("basket_sha256", "checkpoint_sha256", "preprocessing_sha256", "representations_sha256")
    if any(not isinstance(parent.get(k), str) or len(parent[k]) != 64 for k in identity):
        failure.append("AL1_parent_lock_missing_hashes")
    if failure:
        result = {"status": "INCOMPLETE", "unmet_gates": sorted(set(failure))}
        if protocol.get("coverage_probe"):
            result["available_coverage"] = coverage_probe(protocol["coverage_probe"])
        result["gate_records"] = gates
        result["statistic_scope"] = "historical_recheck"
        publish(args.out, lambda stage: write_json(stage / "comparison.json", json_values(result)))
        print(result, flush=True)
        return
    torch.set_num_threads(2)
    paths, data = load_inputs(protocol)
    data["baskets"] = dated(data["baskets"])
    paths.update({k: Path(protocol[k]) for k in ("representations", "calendar")})
    checks = {"basket_sha256": paths["baskets"], "representations_sha256": paths["representations"],
              "checkpoint_sha256": Path(parent["checkpoint"]),
              "preprocessing_sha256": Path(parent["preprocessing"])}
    if any(sha256(path) != parent[key] for key, path in checks.items()):
        raise ValueError("AL1 parent asset hash mismatch")
    paths.update({k: p for k, p in checks.items() if k in {"checkpoint_sha256", "preprocessing_sha256"}})
    x, mask, ids, scoreable, calendar = feature_bundle(
        data["baskets"], read_table(paths["representations"]), read_table(paths["calendar"]), parent)
    execute = replay_inputs(data, protocol["capital"], calendar)
    base = execute(pd.Series(.5, index=calendar.date), *MAIN_COST)
    labels = labels_from_ledger(base["weekly"])
    coverage, pred, states, selections, trace = fit_heads(x, mask, calendar, scoreable, labels)
    if protocol.get("factors"):
        paths["factors"] = Path(protocol["factors"])
    digest = {str(path.resolve()): sha256(path) for path in [*paths.values(), *gate_paths.values(), args.protocol]}

    def save(stage):
        write_json(stage / "parent_lock.json", parent)
        write_json(stage / "manifest.json", {"inputs": digest, "protocol": protocol})
        write_json(stage / "coverage.json", coverage)
        labels.to_parquet(stage / "labels.parquet", index=False)
        np.savez_compressed(stage / "features.npz", x=x, mask=mask, security_ids=ids,
                            dates=calendar.date.dt.strftime("%Y-%m-%d").to_numpy(dtype=str))
        if pred is None:
            write_json(stage / "comparison.json", {"status": "INCOMPLETE", "reason": "AL1 coverage minimum"})
            return
        torch.save(states, stage / "head_checkpoint.pt")
        write_json(stage / "head_selection.json", selections)
        predictions = pred.assign(generated_at=pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
                                  parent_lock_sha256=sha256(stage / "parent_lock.json"),
                                  head_checkpoint_sha256=sha256(stage / "head_checkpoint.pt"))
        predictions.to_parquet(stage / "weekly_predictions.parquet", index=False)
        trace.to_csv(stage / "head_learning_curve.csv", index=False)
        report, weekly = replay_all(predictions, execute, stage)
        report["prediction_quality"] = prediction_quality(predictions, labels)
        report["market_beta"] = {"status": "NA", "reason": "no point-in-time market factor supplied"}
        if "factors" in paths:
            factor_data = read_table(paths["factors"])
            pair = weekly.loc[weekly.scenario.eq("10bp_0.0835")
                              & weekly.comparison.eq(f"freeze10_vs_{report['locked_static']}")]
            pair = pair.drop(columns="decision_at", errors="ignore").merge(
                predictions[["date", "decision_at"]], on="date", validate="one_to_one")
            report["market_beta"] = factor_attribution(pair, factor_data, protocol["factor_names"])
            try:
                beta = rolling_market_beta(pair, factor_data)
            except (ValueError, KeyError) as exc:
                report["market_beta"]["rolling"] = {"status": "NA", "reason": str(exc)}
            else:
                beta.to_parquet(stage / "rolling_beta.parquet", index=False)
                report["market_beta"]["rolling"] = {"window": 104, "minimum": 52,
                                                    "artifact": "rolling_beta.parquet"}
        write_json(stage / "comparison.json", json_values(report))
        weekly.to_parquet(stage / "weekly.parquet", index=False)

    publish(args.out, save)
    print(coverage, flush=True)


def coverage_probe(paths):
    """Read the bridge coverage without fitting from its hypothetical stock loans."""
    chosen = []
    for path in paths:
        frame = read_table(path)
        selected = frame.loc[frame.book.eq("joint") & frame.scenario.eq("eligibility_proxy")
                             & frame.cost_bps.eq(MAIN_COST[0])]
        chosen.append(labels_from_ledger(selected))
    available = pd.concat(chosen, ignore_index=True).sort_values("date")
    if available.date.duplicated().any():
        raise ValueError("overlapping bridge coverage probes")
    result = {"input_hashes": {str(path): sha256(path) for path in paths},
              "evidence_level": "execution_proxy", "verified_actual_locate_weeks": 0}
    for phase, start, end, required in (("fit", 2020, 2023, 104), ("selection", 2023, 2024, 40)):
        rows = available.loc[available.date.dt.year.ge(start) & available.date.dt.year.lt(end)]
        mature = rows.label_valid & (local_time(rows.label_available_at) < local_time(f"{end}-01-01"))
        result[phase] = {"scheduled_weeks": len(rows), "finite_valued_and_mature_weeks": int(mature.sum()),
                         "min_required": required}
    return result


def legacy_diagnostic(out):
    """Apply the old frozen scores to v4 baskets for historical description only."""
    from eval_weekly_architecture import BOOKS, replay
    from followup_combo_controls import BCE, both_markets, proxy_and_days, route
    from followup_replay_baselines import ROOT, SESSIONS, cs_win3_scores, scores

    paths = (BCE / "portfolio_weekly.csv", BCE / "projection_freeze_sweep/weekly.csv")
    reports = [pd.read_csv(path, parse_dates=["date"]) for path in paths]
    signals = {
        "joint": reports[0].query("arm == 'mean_bce' and split == 'test'").set_index("date").score,
        "freeze10": reports[1].query("arm == 'freeze_10' and split == 'test'").set_index("date").score,
    }
    sessions = pd.read_parquet(SESSIONS)
    proxy, days = proxy_and_days(ROOT / "data/sw_580_observed_features_2000_fri_path30",
                                 sessions, pd.Timestamp("2026-10-24"))
    days = both_markets(proxy, days[days.year >= 2023])
    source = route(proxy[proxy.date.isin(days)], scores("history", "B0"), cs_win3_scores("history"))
    first_session = pd.to_datetime(sessions.groupby("week").market_date.first())
    entries = source.groupby("date").entry_week.first().map(first_session)
    exits = source.groupby("date").exit_at.first()
    predictions = pd.DataFrame({k: v.reindex(days) for k, v in signals.items()}, index=days).reset_index(names="date")

    def execute(share, cost, borrow):
        book, events = replay(source, share.index, BOOKS["LS50"], cost_bps=cost, borrow_ann=borrow,
                              long_share_by_date=share)
        book["entry_at"] = book.date.map(entries)
        book["exit_at"] = book.date.map(exits)
        # The old blocked-exit path may fall back to that week's close.
        book["label_available_at"] = book.exit_week
        book["valuation_ok"] = book.missing.eq(0)
        return {"weekly": book, "trade_events": events}

    def save(stage):
        report, weekly = replay_all(predictions, execute, stage)
        report["decision"] = {"status": "INCOMPLETE", "statistic_scope": "historical_recheck",
                              "reason": "old BCE signals were trained on another basket; old weekly proxy execution"}
        report["limits"] = ["No AL1 head fitted", "Fixed v4 score windows include 2020 research",
                            "No actual stock loan inventory", "No continuous raw daily NAV"]
        report["signal_weeks"] = {k: int(predictions[k].notna().sum()) for k in signals}
        report["input_hashes"] = {str(p): sha256(p) for p in paths}
        predictions.to_parquet(stage / "old_signals.parquet", index=False)
        weekly.to_parquet(stage / "weekly.parquet", index=False)
        write_json(stage / "comparison.json", json_values(report))
        print({"weeks": len(days), "static": report["locked_static"], "status": "INCOMPLETE"}, flush=True)

    publish(out, save)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--protocol", type=Path)
    mode.add_argument("--legacy-diagnostic", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.legacy_diagnostic:
        legacy_diagnostic(args.out)
    else:
        formal(args)


if __name__ == "__main__":
    main()
