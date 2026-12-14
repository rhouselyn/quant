"""Pair locked P6 short specialists with the official long book and direction rules."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import weekly_policy_study as study
import run_side_experts as payoff
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
if not Path(__file__).with_name("rank_risk_parent.py").is_file():
    sys.path.insert(0, str(study.REFERENCE / "source"))
import rank_risk_parent as replay

OUT = Path(__file__).resolve().parent.parent
FIT = ROOT / "outputs/side_experts_v1/a001/fit.json"
ARMS = {"G05": ("dyt_cs_industry_v1", "ENTMAX15_G05"),
        "DYT": ("dyt_cs_followup_v1", "DYT_SELF")}
KEY = ["date", "symbol"]
FEES = ((10, .0835), (30, .12))
SEEDS = (42, 43, 44)
LEGACY = ROOT / "outputs/directional_2018"
BCE = ROOT / "outputs/bce_resample_low_grid_v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def note(path, value):
    save(path, lambda tmp: tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def specs(name):
    directory, arm = ARMS[name]
    entries = [x for x in read(ROOT / "outputs" / directory / "specs.json") if x["arm"] == arm]
    assert sorted(x["seed"] for x in entries) == list(SEEDS)
    return sorted(entries, key=lambda x: x["seed"])


def cache(seed):
    return LEGACY / ("features.npz" if seed == 42 else f"features_s{seed}.npz")


def scores(name, phase, dates):
    members = []
    for spec in specs(name):
        lock = read(spec["lock"])
        epochs = lock["short_epochs"]
        path = Path(spec["validation_scores" if phase == "validation" else "test_scores"])
        meta = read(path.with_suffix(".json"))
        assert len(epochs) == 3 and len(set(epochs)) == 3 and meta["scores_sha256"] == sha(path)
        if phase == "validation":
            assert lock["validation_scores_sha256"] == meta["scores_sha256"]
        else:
            assert meta["lock_sha256"] == sha(Path(spec["lock"]))
        f = pd.read_parquet(path, columns=KEY + ["score", "available", "epoch"],
                            filters=[("epoch", "in", epochs)])
        f.date = pd.to_datetime(f.date)
        f = f.loc[f.date.isin(dates)]
        assert not f.duplicated(KEY + ["epoch"]).any()
        assert set(f.date) == set(dates)
        pivot = f.pivot(index=KEY, columns="epoch", values="score").sort_index()
        valid = f.pivot(index=KEY, columns="epoch", values="available").reindex(pivot.index)
        assert pivot.columns.tolist() == sorted(epochs)
        assert (valid.eq(valid.iloc[:, 0], axis=0)).all().all()
        assert np.array_equal(np.isfinite(pivot.to_numpy()), valid.to_numpy())
        members.append(pd.Series(np.mean(pivot.to_numpy(), axis=1), index=pivot.index))
    a = members[0]
    for b in members[1:]:
        assert a.index.equals(b.index) and a.isna().equals(b.isna())
    return pd.Series(np.mean([x.to_numpy() for x in members], axis=0), index=a.index, name="score")


def order_shorts(frame, predicted):
    merged = frame[KEY + ["amount", "short_ok"]].merge(predicted.reset_index(), on=KEY, validate="one_to_one")
    assert len(merged) == len(frame)
    output = {}
    for day, group in merged.groupby("date"):
        group = group.assign(score_long=group.score, score_short=group.score)
        output[day] = [s for _, s in replay.pick_targets(group, 0, 10, 0., 1.)]
        assert len(output[day]) <= 10 and len(set(output[day])) == len(output[day])
    return output


def signal_rosters(dates, fitted):
    standardized = []
    for seed in SEEDS:
        with np.load(cache(seed)) as values:
            if seed == 42:
                stored_dates = pd.DatetimeIndex(values["dates"])
                where = stored_dates.get_indexer(dates)
                assert (where >= 0).all()
                symbols, available = values["symbols"], values["available"][where]
            np.testing.assert_array_equal(values["dates"], stored_dates.values)
            np.testing.assert_array_equal(values["symbols"], symbols)
            np.testing.assert_array_equal(values["available"][where], available)
            standardized.append(replay.standard_scores(values["score"][where], available))
    score = np.mean(standardized, axis=0)
    original = replay.groups_for(dict(score=score, available=available, symbols=symbols), dates)
    groups = {"BASE": [(l[:40], s[:10]) for l, s in original]}
    eligibility = replay.load_eligibility()
    stock_codes = np.array([s.split(".")[0] for s in symbols])
    for name, predictions in fitted.items():
        targets = predictions.unstack("symbol").reindex(index=dates, columns=symbols).to_numpy()
        alternative = []
        for i, (long, _) in enumerate(original):
            # Preserve the old BCE signal pool while changing the short ranking.
            quarter = str((dates[i] - pd.offsets.QuarterEnd(1)).to_period("Q"))
            raw = eligibility.get(quarter, set())
            eligible = available[i] & np.isfinite(targets[i]) & np.isin(stock_codes, list(raw))
            eligible[long] = False
            ids = np.lexsort((symbols, targets[i]))
            alternative.append((long[:40], ids[eligible[ids]][:10]))
        groups[name] = alternative
    return groups, where


def frozen_logits(signal, fitted):
    groups, index = signal_rosters(signal.index, fitted)
    usable = np.flatnonzero(signal.notna().to_numpy())
    assert all(tuple(map(len, groups["BASE"][i])) == (40, 10) for i in usable)
    coverage = {k: np.array([tuple(map(len, g[i])) == (40, 10) for i in usable]) for k, g in groups.items()}
    models = {k: [] for k in groups}
    for seed in SEEDS:
        with np.load(cache(seed)) as f:
            z = f["z"][index[usable]]
        cp = torch.load(BCE / f"fixed_5_{seed}.pt", map_location="cpu", weights_only=True)
        head = replay.LegPool(False).eval()
        head.load_state_dict(cp["state"])
        for name, g in groups.items():
            entries = [g[i] if valid else groups["BASE"][i] for valid, i in zip(coverage[name], usable)]
            x = torch.from_numpy(np.stack([replay.stock_inputs(z, j, basket)[2] for j, basket in enumerate(entries)]))
            with torch.inference_mode():
                models[name].append(head((x - cp["mu"]) / cp["sd"]).flatten().numpy())
        del z
    result = {}
    for name, outputs in models.items():
        result[name] = signal.copy()
        result[name].iloc[usable] = np.mean(outputs, axis=0)
    np.testing.assert_allclose(result["BASE"].iloc[usable], signal.iloc[usable], atol=3e-6, rtol=0)
    np.testing.assert_array_equal(result["BASE"].iloc[usable].gt(0), signal.iloc[usable].gt(0))
    for name in fitted:
        result[name].iloc[usable[~coverage[name]]] = signal.iloc[usable[~coverage[name]]]
    return result, {k: int((~m).sum()) for k, m in coverage.items()}


def payoff_directions(phase, signal, frame, longs, shorts):
    model = read(FIT)
    dates = signal.index
    standard = payoff.STANDARD / ("validation" if phase == "validation" else "history")
    ranks = payoff.stock_ranks(standard, dates)
    premium = pd.DataFrame(ranks.to_numpy() @ np.asarray(model["slopes"]).T, index=ranks.index)
    features = payoff.market_inputs(dates)
    assert list(features) == model["bars"]
    p = payoff.prob(payoff.design(features, model["scaling"]), model["heads"]["PROB"])
    market = p * model["up"] + (1 - p) * model["down"]
    days = frame.groupby("date").borrow_days.first()
    output = {k: signal.copy() for k in shorts}
    for i, date in enumerate(dates):
        if pd.isna(signal.iloc[i]):
            continue
        forecast = premium.loc[date] if date in premium.index.levels[0] else premium.iloc[:0].droplevel(0)
        long = longs[date]
        payoff_long = market[i] * len(long) / 20 + payoff.premium(forecast, long, p[i], 20)
        for name, lists in shorts.items():
            short = lists[date]
            borrow = float(days.loc[date]) * .0835 / 365
            payoff_short = -(market[i] + borrow) * len(short) / 10 - payoff.premium(forecast, short, p[i], 10)
            output[name].iloc[i] = 1. if payoff_long >= payoff_short else -1.
    return output


def plan(direction, long, short):
    if pd.isna(direction):
        return {}
    return {(1, x): .05 for x in long} if direction > 0 else {(-1, x): .1 for x in short}


def preflight():
    assert plan(.1, ["x"], ["y"]) == {(1, "x"): .05}
    assert plan(0., ["x"], ["y"]) == {(-1, "y"): .1}
    assert plan(np.nan, ["x"], ["y"]) == {}
    assert read(FIT)["last_available"] < "2018"
    for name in ARMS:
        assert all(len(read(s["lock"])["short_epochs"]) == 3 for s in specs(name))
    note(OUT / "ready.json", dict(pass_=True, seeds=list(SEEDS), arms=list(ARMS)))


def compute(phase):
    signal = study.calendar(phase)
    frame, schedule, ranks = study.phase_inputs(phase, signal)
    longs = {d: ranks.get((d, "long"), [])[:20] for d in signal.index}
    all_scores = {k: scores(k, phase, signal.index) for k in ARMS}
    shorts = {"BASE": {d: ranks.get((d, "short"), [])[:10] for d in signal.index}}
    shorts.update({k: order_shorts(frame, v) for k, v in all_scores.items()})
    logits, fallback = frozen_logits(signal, all_scores)
    pay = payoff_directions(phase, signal, frame, longs, shorts)
    candidates = {"BASE": ("BASE", signal), "BASE_PAYOFF": ("BASE", pay["BASE"])}
    for arm in ARMS:
        candidates.update({arm+"_FIXED": (arm, signal), arm+"_BCE": (arm, logits[arm]), arm+"_PAYOFF": (arm, pay[arm])})
    ledgers, trades, signals = [], [], []
    for name, (book, direction) in candidates.items():
        assert direction.isna().equals(signal.isna())
        orders = {d: plan(z, longs[d], shorts[book][d]) for d, z in direction.items()}
        week, events = study.ledger(OUT, phase, name, frame, schedule, orders)
        ledgers.append(week)
        trades.append(events)
        signals.append(pd.DataFrame(dict(arm=name, date=signal.index, direction=direction.to_numpy(),
                                         old_logit=signal.to_numpy(),
                                         short_names=[len(shorts[book][d]) for d in signal.index])))
    weeks = pd.concat(ledgers, ignore_index=True)
    ref = weeks[weeks.arm.eq("BASE")].set_index(["fee", "date"])
    result = []
    for (arm, fee), g in weeks.groupby(["arm", "fee"]):
        aligned = ref.loc[fee].loc[g.date]
        m = replay.independently_calculated(g)
        result.append(dict(arm=arm, fee=fee, cagr=m["cagr"], mean_bps=g.net.mean()*10000,
                           max_drawdown=m["max_drawdown"], sharpe=m["sharpe"],
                           **replay.paired(g.net.to_numpy(), aligned.net.to_numpy())))
    metric = pd.DataFrame(result)
    reference = metric.loc[metric.arm.eq("BASE")].set_index("fee")
    gates = {}
    for arm, group in metric.groupby("arm"):
        gates[arm] = {}
        for row in group.itertuples():
            b = reference.loc[row.fee]
            gates[arm][str(row.fee)] = [bool(row.cagr >= b.cagr), bool(row.mean_bps >= b.mean_bps),
                                       bool(row.max_drawdown <= b.max_drawdown)]
    for name, tab, parquet in (("weeks", weeks, True), ("orders", pd.concat(trades, ignore_index=True), True),
                               ("directions", pd.concat(signals, ignore_index=True), False),
                               ("metrics", metric, False)):
        dest = OUT / (f"{phase}_{name}" + (".parquet" if parquet else ".csv"))
        save(dest, lambda tmp: tab.to_parquet(tmp, index=False) if parquet else tab.to_csv(tmp, index=False))
    fname = OUT / f"{phase}_metrics.csv"
    note(OUT / ("selection.json" if phase == "validation" else "historical_gate.json"),
         dict(gates=gates, candidates=list(candidates), fit=sha(FIT), metrics=sha(fname),
              fallback=fallback, weeks=len(signal), eligible=[k for k,v in gates.items()
              if k != "BASE" and all(all(x) for x in v.values())]))
    print(metric[["arm", "fee", "cagr", "mean_bps", "max_drawdown"]].to_string(index=False), flush=True)


def finish():
    val, history = [read(OUT / n) for n in ("selection.json", "historical_gate.json")]
    assert val["candidates"] == history["candidates"] and (val["weeks"], history["weeks"]) == (153, 295)
    for phase, meta in (("validation", val), ("test", history)):
        assert sha(OUT / f"{phase}_metrics.csv") == meta["metrics"]
        assert len(pd.read_parquet(OUT / f"{phase}_weeks.parquet")) == meta["weeks"] * len(meta["candidates"]) * 2
    note(OUT / "complete.json", dict(qualified=[k for k in val["eligible"] if k in history["eligible"]],
         validation=val, history=history, files={p.name:sha(p) for p in OUT.iterdir()
         if p.suffix in (".csv", ".parquet")}))


def publish():
    paths = [FIT, payoff.CONTEXT, *LEGACY.glob("features*.npz")]
    paths += [BCE / f"fixed_5_{s}.pt" for s in SEEDS]
    paths += list((ROOT / "data/margin_eligibility").glob("*Q*.json"))
    for name, (directory, _) in ARMS.items():
        paths.append(ROOT / "outputs" / directory / "specs.json")
        for member in specs(name):
            paths.append(Path(member["lock"]))
            for phase in ("validation_scores", "test_scores"):
                p = Path(member[phase])
                paths.extend([p, p.with_suffix(".json")])
    paths += [payoff.STANDARD / q / "weekly.parquet" for q in ("validation", "history")]
    source = ROOT / "scripts"
    dependencies = [source / "run_side_experts.py", source / "run_cross_rank_expert.py",
                    study.REFERENCE / "source/rank_risk_parent.py"]
    study.publish("fixed_short_specialists", "a001", Path(__file__),
                  ROOT / "docs/research_20261210_fixed_short_specialists_protocol.md",
                  dependencies, sorted(set(paths)), {"preflight":["ready.json"],
                  "validation":["validation_metrics.csv", "selection.json", "validation_weeks.parquet"],
                  "history":["test_metrics.csv", "historical_gate.json", "test_weeks.parquet"],
                  "report":["complete.json"]},
                  prerequisite=["rank_risk_a005_history", "side_experts_a001_history"])


if __name__ == "__main__":
    action = sys.argv[1]
    torch.set_num_threads(2)
    if action == "history":
        lock = read(OUT / "selection.json")
        assert lock["metrics"] == sha(OUT / "validation_metrics.csv")
        compute("test")
    else:
        {"publish":publish, "preflight":preflight, "validation":lambda:compute("validation"), "report":finish}[action]()
