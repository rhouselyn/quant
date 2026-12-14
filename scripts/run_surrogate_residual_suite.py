"""Residual-surrogate controls for weekly timing and the P6 output seam.

The suite is intentionally CPU-only.  It consumes frozen forecasts and order
panels, fits only inside the registered validation information set, and then
replays the already-read historical window.  ``register`` freezes the runner
and publishes four jobs to the centralized durable worker.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd


PROJECT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
SOURCE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SOURCE_ROOT / "scripts"), str(SOURCE_ROOT / "src")]

from eval_weekly_architecture import BOOKS, replay  # noqa: E402
from r1111_common import paired_stats  # noqa: E402


OUT = PROJECT / "outputs/surrogate_residual_suite_v1"
ATTEMPT_ID = os.environ.get("SURROGATE_ATTEMPT", "a001")
ATTEMPT = OUT / "attempts" / ATTEMPT_ID
QUEUE = PROJECT / "outputs/research_worker_v1"
P6 = PROJECT / "outputs/p6_muon_seeds_v1"
LINEAR = PROJECT / "outputs/p6_muon_linear_seeds_v1"
MULTIVIEW = PROJECT / "outputs/multiview_bridge_v1"
OLD = PROJECT / "outputs/bce_old_roster_vectors_v1"
VENV_PYTHON = PROJECT / "outputs/pretrained_longshort_v1/venv/Scripts/python.exe"
SEEDS = (42, 43, 44, 45, 46)
KEY = ["date", "symbol"]
SAFE_LAMBDAS = (-.25, -.125, -.0625, 0., .0625, .125, .25)


def sha(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf8"))


def score_spec(seed, arm):
    matches = [row for row in read(P6 / "specs.json")
               if int(row["seed"]) == int(seed) and row["arm"] == arm]
    if len(matches) != 1:
        raise ValueError(f"missing or duplicate score spec: {seed} {arm}")
    return matches[0]


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf8")
    os.replace(temporary, path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def complete(path: Path, files: list[Path], **extra) -> None:
    atomic_json(path, {
        "status": "complete", "attempt": ATTEMPT_ID, **extra,
        "files": {str(file.resolve()): sha(file) for file in files},
    })


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def bce(logit, y):
    logit, y = np.asarray(logit, float), np.asarray(y, float)
    return float(np.mean(np.maximum(logit, 0) - logit * y + np.log1p(np.exp(-np.abs(logit)))))


def auc(logit, y):
    y = np.asarray(y, int)
    positives, negatives = y.sum(), len(y) - y.sum()
    if not positives or not negatives:
        return float("nan")
    ranks = pd.Series(np.asarray(logit)).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def classification(logit, y):
    logit, y = np.asarray(logit, float), np.asarray(y)
    if not set(np.unique(y)).issubset({0, 1, False, True}):
        raise ValueError("classification labels must be binary")
    y = y.astype(int)
    return {"bce": bce(logit, y), "auc": auc(logit, y),
            "accuracy": float(np.mean((logit > 0) == y)),
            "positive_rate": float(np.mean(logit > 0)), "weeks": len(y)}


def direction_labels(gap):
    """Convert continuous long-minus-short return gaps to the legacy BCE target."""
    gap = np.asarray(gap, float)
    if not np.isfinite(gap).all():
        raise ValueError("direction-label source contains non-finite gaps")
    return (gap > 0).astype(np.int8)


def ridge(x, y, penalty):
    x, y = np.asarray(x, float), np.asarray(y, float)
    eye = np.eye(x.shape[1])
    return np.linalg.solve(x.T @ x + penalty * eye, x.T @ y)


def linear_residual(train_base, train_signal, values_base, values_signal, penalty=1e-3):
    """Return signal minus its train-only projection on [1, base, tanh(base)]."""
    design = np.column_stack([np.ones(len(train_base)), train_base, np.tanh(train_base)])
    beta = ridge(design, train_signal, penalty)
    current = np.column_stack([np.ones(len(values_base)), values_base, np.tanh(values_base)])
    return values_signal - current @ beta, beta


def scaled(values, reference, target_scale):
    sd = float(np.std(reference))
    if not np.isfinite(sd) or sd <= 1e-12:
        raise ValueError("surrogate residual has zero train variation")
    return np.asarray(values) * (target_scale / sd)


def shuffled(values, seed):
    return np.asarray(values)[np.random.default_rng(seed).permutation(len(values))]


def select_theta(base, feature, y):
    grid = (-1., -.5, -.25, 0., .25, .5, 1.)
    rows = [(bce(base + theta * feature, y), abs(theta), theta) for theta in grid]
    return min(rows)[2], pd.DataFrame(rows, columns=["bce", "abs_theta", "theta"])


def performance(weekly):
    weekly = weekly.sort_values("date").reset_index(drop=True)
    values = weekly.net.to_numpy(float)
    level = np.r_[1., np.cumprod(1 + values)]
    entries = pd.to_datetime(weekly.entry_at, utc=True)
    exits = pd.to_datetime(weekly.exit_at, utc=True)
    elapsed = (exits.max() - entries.min()).total_seconds() / 86400
    return {
        "weeks": len(weekly),
        "cagr": float(np.expm1(np.log1p(values).sum() * 365.2425 / elapsed)),
        "max_drawdown": float((1 - level / np.maximum.accumulate(level)).max()),
        "sharpe": float(values.mean() / values.std(ddof=1) * math.sqrt(52)),
        "mean_net_bps": float(values.mean() * 1e4),
        "mean_turnover": float(weekly.turnover.mean()),
    }


def paired(candidate, control):
    candidate = candidate.sort_values("date").reset_index(drop=True)
    control = control.sort_values("date").reset_index(drop=True)
    if not candidate.date.equals(control.date):
        raise ValueError("paired ledgers use different dates")
    result = paired_stats(candidate.net.to_numpy(), control.net.to_numpy())
    return {"mean_delta_bps": float((candidate.net - control.net).mean() * 1e4),
            "ci_L8_lo_bps": float(result["ci_L8"]["lo"] * 1e4),
            "ci_L8_hi_bps": float(result["ci_L8"]["hi"] * 1e4)}


def linear_order_frame(phase="test"):
    folder = LINEAR / f"orders/{phase}/P6_MUON_SQRELU_linear"
    long = pd.read_parquet(folder / "L20.parquet")
    short = pd.read_parquet(folder / "S10.parquet", columns=[*KEY, "score_short"])
    return long.drop(columns=["score_short"]).merge(short, on=KEY, validate="one_to_one")


def timing_replay(signals):
    reference = pd.read_parquet(PROJECT / "outputs/p6_linear_frozen_bce_v1/weekly.parquet")
    reference = reference[(reference.arm == "P6_MUON_SQRELU_linear") &
                          (reference["mode"] == "frozen_bce")]
    dates = pd.DatetimeIndex(sorted(reference.date.unique()))
    frame = linear_order_frame("test")
    frame = frame[frame.date.isin(dates)]
    schedule = frame[["date", "decision_at", "entry_at", "exit_at"]].drop_duplicates("date")
    pieces = []
    for arm, values in signals.items():
        weights = dict(zip(dates, (np.asarray(values) > 0).astype(float)))
        for fee, borrow in ((10, .0835), (30, .12)):
            weekly, _ = replay(frame, dates, BOOKS["LS50"], cost_bps=fee,
                               borrow_ann=borrow, long_share_by_date=weights)
            weekly = weekly.merge(schedule, on="date", validate="one_to_one")
            pieces.append(weekly.assign(arm=arm, trade_bps=fee, borrow_annual=borrow))
    weekly = pd.concat(pieces, ignore_index=True)
    base = weekly[weekly.arm == "BASE"]
    for fee, borrow in ((10, .0835), (30, .12)):
        actual = base[(base.trade_bps == fee) & (base.borrow_annual == borrow)].sort_values("date")
        expected = reference[(reference.trade_bps == fee) &
                             (reference.borrow_annual == borrow)].sort_values("date")
        np.testing.assert_allclose(actual.net, expected.net, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual.turnover, expected.turnover, rtol=0, atol=1e-12)
    return weekly


def timing():
    target = OUT / "timing"
    signals = pd.read_csv(MULTIVIEW / "signals.csv", parse_dates=["date"])
    dates = read(OLD / "dates.json")
    pivot = {phase: signals[signals.phase == phase].pivot(index="date", columns="arm", values="logit")
             .reindex(pd.to_datetime(dates[phase])) for phase in ("train", "validation", "test")}
    with np.load(MULTIVIEW / "labels.npz") as labels:
        # The stored arrays are continuous long-minus-short return gaps.  The
        # frozen BCE task is their direction, exactly as legacy.quality uses it.
        y = {"train": direction_labels(labels["y"]),
             "validation": direction_labels(labels["vy"]),
             "test": direction_labels(labels["hy"])}
    baseline = {}
    for phase, key in (("train", "base"), ("validation", "vx"), ("test", "hx")):
        baseline[phase] = np.mean([np.load(MULTIVIEW / f"baseline_s{seed}.npz")[key]
                                   for seed in (42, 43, 44)], axis=0)
    target_scale = float(np.std(baseline["train"]))
    features = {phase: {} for phase in pivot}
    detail = []
    residuals = {}
    for family, column in (("K", "FREE_K"), ("C", "FREE_C")):
        train_u, beta = linear_residual(baseline["train"], pivot["train"][column].to_numpy(),
                                        baseline["train"], pivot["train"][column].to_numpy())
        residuals[family] = {}
        for phase in pivot:
            raw = pivot[phase][column].to_numpy()
            u, _ = linear_residual(baseline["train"], pivot["train"][column].to_numpy(),
                                   baseline[phase], raw)
            residuals[family][phase] = scaled(u, train_u, target_scale)
            centered = raw - float(np.mean(pivot["train"][column]))
            features[phase][f"RAW_{family}"] = scaled(
                centered, pivot["train"][column].to_numpy() - float(np.mean(pivot["train"][column])),
                target_scale)
            features[phase][f"RESID_{family}"] = residuals[family][phase]
        detail.append({"family": family, "projection": beta.tolist(),
                       "train_raw_base_corr": float(np.corrcoef(pivot["train"][column], baseline["train"])[0, 1]),
                       "train_residual_base_corr": float(np.corrcoef(train_u, baseline["train"])[0, 1])})
    for phase in pivot:
        features[phase]["RESID_KC"] = .5 * (residuals["K"][phase] + residuals["C"][phase])
        features[phase]["SHUFFLE_KC"] = shuffled(features[phase]["RESID_KC"], {"train": 41, "validation": 42, "test": 43}[phase])
    logits, locks = {"BASE": baseline["test"]}, []
    quality = []
    for phase in ("validation", "test"):
        quality.append({"arm": "BASE", "phase": phase, **classification(baseline[phase], y[phase])})
    for arm in ("RAW_K", "RAW_C", "RESID_K", "RESID_C", "RESID_KC", "SHUFFLE_KC"):
        theta, trace = select_theta(baseline["validation"], features["validation"][arm], y["validation"])
        locks.append({"arm": arm, "theta": theta, "validation_bce": float(trace.loc[trace.theta.eq(theta), "bce"].iloc[0])})
        logits[arm] = baseline["test"] + theta * features["test"][arm]
        for phase, value in (("validation", baseline["validation"] + theta * features["validation"][arm]),
                             ("test", logits[arm])):
            quality.append({"arm": arm, "phase": phase, **classification(value, y[phase])})
    weekly = timing_replay(logits)
    metrics, comparisons = [], []
    for (arm, fee, borrow), rows in weekly.groupby(["arm", "trade_bps", "borrow_annual"]):
        metrics.append({"arm": arm, "trade_bps": fee, "borrow_annual": borrow, **performance(rows)})
        if arm != "BASE":
            comparisons.append({"arm": arm, "trade_bps": fee, "borrow_annual": borrow,
                                **paired(rows, weekly[(weekly.arm == "BASE") &
                                                     (weekly.trade_bps == fee) &
                                                     (weekly.borrow_annual == borrow)])})
    validation = pd.DataFrame(quality).query("phase == 'validation'").set_index("arm")
    best_residual = min(("RESID_K", "RESID_C", "RESID_KC"), key=lambda name: validation.loc[name, "bce"])
    gate = {"pass": bool(validation.loc[best_residual, "bce"] <= validation.loc["BASE", "bce"] - .002 and
                          validation.loc[best_residual, "bce"] < min(validation.loc["RAW_K", "bce"],
                                                                    validation.loc["RAW_C", "bce"])),
            "criterion": "validation BCE improves BASE by >=0.002 and beats both RAW controls",
            "best_residual": best_residual,
            "base_bce": float(validation.loc["BASE", "bce"]),
            "best_bce": float(validation.loc[best_residual, "bce"])}
    atomic_csv(pd.DataFrame(quality), target / "quality.csv")
    atomic_csv(pd.DataFrame(locks), target / "validation_lock.csv")
    atomic_csv(pd.DataFrame(metrics), target / "metrics.csv")
    atomic_csv(pd.DataFrame(comparisons), target / "paired.csv")
    atomic_parquet(weekly, target / "weekly.parquet")
    atomic_json(target / "gate.json", gate)
    atomic_json(target / "orthogonalization.json", detail)
    files = [target / name for name in ("quality.csv", "validation_lock.csv", "metrics.csv",
                                        "paired.csv", "weekly.parquet", "gate.json", "orthogonalization.json")]
    complete(target / "complete.json", files, gate=gate)


def direct_frame(phase):
    folder = LINEAR / f"orders/{phase}/P6_MUON_SQRELU_direct"
    long = pd.read_parquet(folder / "L20.parquet")
    short = pd.read_parquet(folder / "S10.parquet", columns=[*KEY, "score_short"])
    return long.drop(columns=["score_short"]).merge(short, on=KEY, validate="one_to_one")


def fused_components(arm, phase, leg):
    members = []
    columns = [*KEY, "score", "market_log", "industry_log", "alpha_log",
               "effective_group", "available", "epoch"]
    for seed in SEEDS:
        spec = score_spec(seed, arm)
        lock = read(spec["lock"])
        epochs = lock[f"{leg}_epochs"]
        path = Path(spec["validation_scores"] if phase == "validation" else spec["test_scores"])
        frame = pd.read_parquet(path, columns=columns, filters=[("epoch", "in", epochs)])
        frame["date"] = pd.to_datetime(frame.date)
        frame = frame[frame.available].copy()
        values = frame.groupby(KEY, as_index=False).agg(
            score=("score", "mean"), market_log=("market_log", "mean"),
            industry_log=("industry_log", "mean"), alpha_log=("alpha_log", "mean"),
            effective_group=("effective_group", "first"), count=("epoch", "size"))
        if not values["count"].eq(len(epochs)).all():
            raise ValueError(f"incomplete locked epochs: {arm} seed{seed} {phase} {leg}")
        members.append(values.drop(columns="count").set_index(KEY).sort_index())
    first = members[0]
    if not all(item.index.equals(first.index) for item in members[1:]):
        raise ValueError("seed score masks differ")
    result = first[["effective_group"]].copy()
    for column in ("score", "market_log", "industry_log", "alpha_log"):
        result[column] = np.mean([item[column].to_numpy(float) for item in members], axis=0)
    return result.reset_index()


def cs_z(frame, column):
    return frame.groupby("date")[column].transform(
        lambda values: (values - values.mean()) / (values.std(ddof=0) + 1e-12))


def decompose(frame, column="u"):
    result = frame.copy()
    result["u_market"] = result.groupby("date")[column].transform("mean")
    group_mean = result.groupby(["date", "effective_group"])[column].transform("mean")
    result["u_group"] = group_mean - result["u_market"]
    result["u_stock"] = result[column] - group_mean
    np.testing.assert_allclose(result[column], result[["u_market", "u_group", "u_stock"]].sum(axis=1), atol=1e-12)
    return result


def fit_projection(train, holdout, full, penalty_grid=(1e-4, 1e-2, 1., 100.)):
    predictors = ["market_log", "industry_log", "alpha_log"]
    mu = train[predictors].mean().to_numpy()
    sd = train[predictors].std(ddof=0).replace(0, 1).to_numpy()
    def design(frame):
        return np.column_stack([np.ones(len(frame)), (frame[predictors].to_numpy() - mu) / sd])
    choices = []
    for penalty in penalty_grid:
        beta = ridge(design(train), train.surrogate.to_numpy(), penalty)
        mse = float(np.mean(np.square(holdout.surrogate.to_numpy() - design(holdout) @ beta)))
        choices.append((mse, penalty))
    _, selected = min(choices)
    mu = full[predictors].mean().to_numpy()
    sd = full[predictors].std(ddof=0).replace(0, 1).to_numpy()
    x = np.column_stack([np.ones(len(full)), (full[predictors].to_numpy() - mu) / sd])
    beta = ridge(x, full.surrogate.to_numpy(), selected)
    return {"penalty": selected, "mu": mu, "sd": sd, "beta": beta, "choices": choices}


def apply_projection(frame, model):
    predictors = ["market_log", "industry_log", "alpha_log"]
    x = np.column_stack([np.ones(len(frame)),
                         (frame[predictors].to_numpy() - model["mu"]) / model["sd"]])
    return frame.surrogate.to_numpy() - x @ model["beta"]


def feature_panel(phase, leg):
    base = fused_components("P6_MUON_SQRELU", phase, leg)
    surrogate = fused_components("P6", phase, leg)[[*KEY, "score"]].rename(columns={"score": "surrogate"})
    return base.merge(surrogate, on=KEY, validate="one_to_one")


def joined_panel(base_frame, feature, leg):
    score = "score_" + leg
    labels = base_frame[[*KEY, score, "long_r"]].rename(columns={score: "base_rank"})
    panel = labels.merge(feature, on=KEY, how="inner", validate="one_to_one")
    panel = panel[np.isfinite(panel.base_rank) & np.isfinite(panel.long_r)].copy()
    panel["y"] = np.log1p(panel.long_r)
    panel["y_cs"] = panel.y - panel.groupby("date").y.transform("mean")
    panel["base_z"] = cs_z(panel, "base_rank")
    return panel


def arm_features(panel, arm):
    if arm == "RAW":
        columns = ["surrogate"]
    elif arm == "RESID":
        columns = ["u"]
    elif arm in ("HIER", "SHUFFLE"):
        columns = ["u_group", "u_stock"]
    else:
        raise ValueError(arm)
    values = np.column_stack([cs_z(panel, column).to_numpy() for column in columns])
    if arm == "SHUFFLE":
        shuffled_values = np.empty_like(values)
        for date, positions in panel.groupby("date", sort=True).indices.items():
            rng = np.random.default_rng(int(pd.Timestamp(date).strftime("%Y%m%d")) + 17)
            shuffled_values[positions] = values[positions][rng.permutation(len(positions))]
        values = shuffled_values
    return values


def fit_rank_model(panel, arm, penalty):
    base = panel.base_z.to_numpy()
    y = panel.y_cs.to_numpy()
    beta_base = float(base @ y / (base @ base))
    if beta_base <= 0:
        raise ValueError("base validation rank has non-positive return slope")
    x = arm_features(panel, arm)
    theta = ridge(x, y - beta_base * base, penalty)
    return {"beta_base": beta_base, "theta": theta, "arm": arm, "penalty": penalty}


def score_rank_model(panel, model):
    return model["beta_base"] * panel.base_z.to_numpy() + arm_features(panel, model["arm"]) @ model["theta"]


def apply_scores(frame, panels, models):
    output = frame.copy()
    for leg in ("long", "short"):
        panel = panels[leg].copy()
        panel["corrected"] = score_rank_model(panel, models[leg])
        update = panel.set_index(KEY).corrected
        index = pd.MultiIndex.from_frame(output[KEY])
        values = update.reindex(index).to_numpy()
        mask = np.isfinite(values)
        output.loc[mask, "score_" + leg] = values[mask]
    return output


def replay_scores(frame, arm, phase, dates=None):
    dates = pd.DatetimeIndex(sorted(frame.date.unique()) if dates is None else dates)
    frame = frame[frame.date.isin(dates)]
    schedule = frame[["date", "decision_at", "entry_at", "exit_at"]].drop_duplicates("date")
    pieces = []
    for book in ("L20", "S10", "LS50"):
        for fee, borrow in ((10, .0835), (30, .12)):
            weekly, _ = replay(frame, dates, BOOKS[book], cost_bps=fee, borrow_ann=borrow)
            weekly = weekly.merge(schedule, on="date", validate="one_to_one")
            pieces.append(weekly.assign(arm=arm, phase=phase, book=book,
                                        trade_bps=fee, borrow_annual=borrow))
    return pd.concat(pieces, ignore_index=True)


def build_panels(base_frame, features, projection_models):
    panels = {}
    for leg in ("long", "short"):
        panel = joined_panel(base_frame, features[leg], leg)
        panel["u"] = apply_projection(panel, projection_models[leg])
        panels[leg] = decompose(panel)
    return panels


def backbone():
    target = OUT / "backbone"
    base_validation = direct_frame("validation")
    base_test = direct_frame("test")
    mature_dates = pd.DatetimeIndex(pd.read_parquet(
        PROJECT / "outputs/p6_linear_frozen_bce_v1/weekly.parquet", columns=["date"]).date.unique())
    base_test = base_test[base_test.date.isin(mature_dates)]
    validation_features = {leg: feature_panel("validation", leg) for leg in ("long", "short")}
    test_features = {leg: feature_panel("test", leg) for leg in ("long", "short")}
    train_cut = pd.Timestamp("2020-01-01")
    projections_train, projections_full = {}, {}
    projection_rows = []
    for leg in ("long", "short"):
        panel = joined_panel(base_validation, validation_features[leg], leg)
        train, holdout = panel[panel.date < train_cut], panel[panel.date >= train_cut]
        selected = fit_projection(train, holdout, panel)
        projections_full[leg] = selected
        # Refit the same selected penalty on the inner train for honest 2020 tuning.
        inner = fit_projection(train, holdout, train, penalty_grid=(selected["penalty"],))
        projections_train[leg] = inner
        projection_rows.append({"leg": leg, "penalty": selected["penalty"],
                                "holdout_choices": selected["choices"],
                                "beta_full": selected["beta"].tolist()})
    train_panels = build_panels(base_validation, validation_features, projections_train)
    holdout_panels = {leg: panel[panel.date >= train_cut].copy() for leg, panel in train_panels.items()}
    inner_panels = {leg: panel[panel.date < train_cut].copy() for leg, panel in train_panels.items()}
    holdout_dates = pd.DatetimeIndex(sorted(base_validation.loc[base_validation.date >= train_cut, "date"].unique()))
    base_holdout = replay_scores(base_validation, "BASE", "holdout", holdout_dates)
    penalties = (.01, .1, 1., 10., 100.)
    lock_rows, holdout_ledgers = [], [base_holdout]
    selected_penalties = {}
    for arm in ("RAW", "RESID", "HIER"):
        candidates = []
        for penalty in penalties:
            models = {leg: fit_rank_model(inner_panels[leg], arm, penalty) for leg in ("long", "short")}
            corrected = apply_scores(base_validation, holdout_panels, models)
            weekly = replay_scores(corrected, arm, "holdout", holdout_dates)
            primary = weekly[(weekly.book == "LS50") & (weekly.trade_bps == 10)]
            stats = performance(primary)
            candidates.append((stats["sharpe"], stats["mean_net_bps"], -penalty, penalty, models, weekly))
        selected = max(candidates, key=lambda row: row[:3])
        selected_penalties[arm] = selected[3]
        holdout_ledgers.append(selected[5])
        lock_rows.append({"arm": arm, "penalty": selected[3], "holdout_sharpe": selected[0],
                          "holdout_mean_net_bps": selected[1],
                          "long_beta_base": selected[4]["long"]["beta_base"],
                          "short_beta_base": selected[4]["short"]["beta_base"],
                          "long_theta": selected[4]["long"]["theta"].tolist(),
                          "short_theta": selected[4]["short"]["theta"].tolist()})
    # SHUFFLE is a falsification control and inherits HIER's locked penalty.
    shuffle_models = {leg: fit_rank_model(inner_panels[leg], "SHUFFLE", selected_penalties["HIER"])
                      for leg in ("long", "short")}
    holdout_ledgers.append(replay_scores(apply_scores(base_validation, holdout_panels, shuffle_models),
                                         "SHUFFLE", "holdout", holdout_dates))
    full_panels = build_panels(base_validation, validation_features, projections_full)
    test_panels = build_panels(base_test, test_features, projections_full)
    test_ledgers = [replay_scores(base_test, "BASE", "test", mature_dates)]
    model_rows = []
    for arm in ("RAW", "RESID", "HIER"):
        models = {leg: fit_rank_model(full_panels[leg], arm, selected_penalties[arm])
                  for leg in ("long", "short")}
        test_ledgers.append(replay_scores(apply_scores(base_test, test_panels, models), arm, "test", mature_dates))
        for leg in ("long", "short"):
            model_rows.append({"arm": arm, "leg": leg, "penalty": selected_penalties[arm],
                               "beta_base": models[leg]["beta_base"], "theta": models[leg]["theta"].tolist()})
    shuffle_models = {leg: fit_rank_model(full_panels[leg], "SHUFFLE", selected_penalties["HIER"])
                      for leg in ("long", "short")}
    test_ledgers.append(replay_scores(apply_scores(base_test, test_panels, shuffle_models),
                                      "SHUFFLE", "test", mature_dates))
    weekly = pd.concat([*holdout_ledgers, *test_ledgers], ignore_index=True)
    # Exact base reproduction against the registered five-seed direct ledger.
    reference = pd.read_parquet(LINEAR / "report/weekly.parquet")
    expected = reference[(reference.phase == "test") & (reference.arm == "P6_MUON_SQRELU_direct") &
                         reference.ensemble & (reference.seed == -1)]
    for (book, fee, borrow), rows in weekly[(weekly.phase == "test") & (weekly.arm == "BASE")].groupby(
            ["book", "trade_bps", "borrow_annual"]):
        other = expected[(expected.book == book) & (expected.trade_bps == fee) &
                         (expected.borrow_annual == borrow) & expected.date.isin(mature_dates)].sort_values("date")
        rows = rows.sort_values("date")
        np.testing.assert_allclose(rows.net, other.net, rtol=0, atol=1e-12)
    metrics, comparisons = [], []
    for (phase, arm, book, fee, borrow), rows in weekly.groupby(
            ["phase", "arm", "book", "trade_bps", "borrow_annual"]):
        metrics.append({"phase": phase, "arm": arm, "book": book, "trade_bps": fee,
                        "borrow_annual": borrow, **performance(rows)})
        if arm != "BASE":
            control = weekly[(weekly.phase == phase) & (weekly.arm == "BASE") &
                             (weekly.book == book) & (weekly.trade_bps == fee) &
                             (weekly.borrow_annual == borrow)]
            comparisons.append({"phase": phase, "arm": arm, "book": book, "trade_bps": fee,
                                "borrow_annual": borrow, **paired(rows, control)})
    metric = pd.DataFrame(metrics)
    primary = metric[(metric.phase == "holdout") & (metric.book == "LS50") &
                     (metric.trade_bps == 10)].set_index("arm")
    delta = primary.loc["HIER", "mean_net_bps"] - primary.loc["BASE", "mean_net_bps"]
    gate = {"pass": bool(primary.loc["HIER", "sharpe"] >= primary.loc["BASE", "sharpe"] + .05 and
                          delta >= 1.0 and primary.loc["HIER", "sharpe"] > primary.loc["SHUFFLE", "sharpe"]),
            "criterion": "2020 LS50 10bp: HIER Sharpe >= BASE+0.05, mean >= BASE+1bp, and Sharpe > SHUFFLE",
            "base_sharpe": float(primary.loc["BASE", "sharpe"]),
            "hier_sharpe": float(primary.loc["HIER", "sharpe"]),
            "shuffle_sharpe": float(primary.loc["SHUFFLE", "sharpe"]),
            "hier_mean_delta_bps": float(delta)}
    atomic_parquet(weekly, target / "weekly.parquet")
    atomic_csv(metric, target / "metrics.csv")
    atomic_csv(pd.DataFrame(comparisons), target / "paired.csv")
    atomic_csv(pd.DataFrame(lock_rows), target / "validation_lock.csv")
    atomic_json(target / "projection_lock.json", projection_rows)
    atomic_json(target / "fitted_models.json", model_rows)
    atomic_json(target / "gate.json", gate)
    files = [target / name for name in ("weekly.parquet", "metrics.csv", "paired.csv",
                                        "validation_lock.csv", "projection_lock.json",
                                        "fitted_models.json", "gate.json")]
    complete(target / "complete.json", files, gate=gate)


def apply_safe_lambda(frame, panels, value):
    """Add one shared, jointly scaled residual gate to both ranking legs."""
    if value == 0:
        return frame.copy()
    output = frame.copy()
    index = pd.MultiIndex.from_frame(output[KEY])
    for leg in ("long", "short"):
        score = "score_" + leg
        base = cs_z(output, score).to_numpy()
        panel = panels[leg].copy()
        panel["combined"] = panel.u_group + panel.u_stock
        residual = pd.Series(cs_z(panel, "combined").to_numpy(),
                             index=pd.MultiIndex.from_frame(panel[KEY]))
        correction = residual.reindex(index).fillna(0.).to_numpy()
        output[score] = base + value * correction
    return output


def select_safe_lambda(metrics, min_sharpe_delta=.05, min_mean_delta=1.):
    """Release a non-zero lambda only when every rolling fold clears the gate."""
    metrics = pd.DataFrame(metrics)
    base = metrics[metrics["lambda"].eq(0.)].set_index("fold")
    qualified = []
    for value in SAFE_LAMBDAS:
        if value == 0:
            continue
        rows = metrics[metrics["lambda"].eq(value)].set_index("fold").reindex(base.index)
        sharpe_delta = rows.sharpe - base.sharpe
        mean_delta = rows.mean_net_bps - base.mean_net_bps
        if sharpe_delta.notna().all() and (sharpe_delta >= min_sharpe_delta).all() and \
                (mean_delta >= min_mean_delta).all():
            qualified.append((float(sharpe_delta.min()), float(mean_delta.min()),
                              -abs(value), value))
    selected = max(qualified)[-1] if qualified else 0.
    return {
        "pass": bool(qualified),
        "lambda": selected,
        "criterion": "each 2019/2020 fold: Sharpe >= BASE+0.05 and mean >= BASE+1bp",
        "qualified_lambdas": [row[-1] for row in sorted(qualified, reverse=True)],
    }


def safe_preflight():
    target = OUT / "safe_gate"
    validation, test = direct_frame("validation"), direct_frame("test")
    years = validation.groupby(validation.date.dt.year).date.nunique().to_dict()
    if years != {2018: 51, 2019: 51, 2020: 51} or test.date.nunique() != 297:
        raise ValueError({"validation_years": years, "test_dates": test.date.nunique()})
    checks = {"status": "pass", "attempt": ATTEMPT_ID,
              "validation_dates_by_year": years, "test_dates": int(test.date.nunique()),
              "lambda_grid": SAFE_LAMBDAS, "shared_lambda": True,
              "scale": "one cross-sectional z-score of u_group+u_stock"}
    atomic_json(target / "preflight.json", checks)


def safe_gate():
    target = OUT / "safe_gate"
    base_validation = direct_frame("validation")
    features = {leg: feature_panel("validation", leg) for leg in ("long", "short")}
    fold_metrics, fold_ledgers, projection_rows = [], [], []
    latest_penalties = {}
    for year in (2019, 2020):
        projection_models = {}
        for leg in ("long", "short"):
            panel = joined_panel(base_validation, features[leg], leg)
            train, holdout = panel[panel.date.dt.year < year], panel[panel.date.dt.year == year]
            projection_models[leg] = fit_projection(train, holdout, train)
            latest_penalties[leg] = projection_models[leg]["penalty"]
            projection_rows.append({"fold": year, "leg": leg,
                                    "penalty": projection_models[leg]["penalty"],
                                    "choices": projection_models[leg]["choices"]})
        panels = build_panels(base_validation, features, projection_models)
        panels = {leg: panel[panel.date.dt.year == year].copy() for leg, panel in panels.items()}
        dates = pd.DatetimeIndex(sorted(base_validation.loc[base_validation.date.dt.year == year, "date"].unique()))
        base_weekly = replay_scores(base_validation, "BASE", str(year), dates)
        base_primary = base_weekly[(base_weekly.book == "LS50") & (base_weekly.trade_bps == 10)]
        for value in SAFE_LAMBDAS:
            arm = f"LAMBDA_{value:+.4f}"
            corrected = apply_safe_lambda(base_validation, panels, value)
            weekly = replay_scores(corrected, arm, str(year), dates)
            primary = weekly[(weekly.book == "LS50") & (weekly.trade_bps == 10)]
            stats = performance(primary)
            fold_metrics.append({"fold": year, "lambda": value, **stats,
                                 **paired(primary, base_primary)})
            fold_ledgers.append(weekly)
            if value == 0:
                np.testing.assert_allclose(primary.net, base_primary.net, rtol=0, atol=1e-12)
                np.testing.assert_allclose(primary.turnover, base_primary.turnover, rtol=0, atol=1e-12)
    fold_metric = pd.DataFrame(fold_metrics)
    lock = select_safe_lambda(fold_metric)
    lock["fold_best_by_sharpe"] = {
        str(year): float(rows.sort_values(["sharpe", "mean_net_bps", "lambda"],
                                          ascending=[False, False, True]).iloc[0]["lambda"])
        for year, rows in fold_metric.groupby("fold")
    }
    full_projection = {}
    for leg in ("long", "short"):
        panel = joined_panel(base_validation, features[leg], leg)
        full_projection[leg] = fit_projection(
            panel, panel, panel, penalty_grid=(latest_penalties[leg],))
    base_test = direct_frame("test")
    mature_dates = pd.DatetimeIndex(pd.read_parquet(
        PROJECT / "outputs/p6_linear_frozen_bce_v1/weekly.parquet", columns=["date"]).date.unique())
    base_test = base_test[base_test.date.isin(mature_dates)]
    test_features = {leg: feature_panel("test", leg) for leg in ("long", "short")}
    test_panels = build_panels(base_test, test_features, full_projection)
    selected = apply_safe_lambda(base_test, test_panels, lock["lambda"])
    base_weekly = replay_scores(base_test, "BASE", "test", mature_dates)
    safe_weekly = replay_scores(selected, "SAFE", "test", mature_dates)
    test_weekly = pd.concat([base_weekly, safe_weekly], ignore_index=True)
    test_metrics, test_paired = [], []
    for (arm, book, fee, borrow), rows in test_weekly.groupby(
            ["arm", "book", "trade_bps", "borrow_annual"]):
        test_metrics.append({"arm": arm, "book": book, "trade_bps": fee,
                             "borrow_annual": borrow, **performance(rows)})
        if arm == "SAFE":
            control = test_weekly[(test_weekly.arm == "BASE") & (test_weekly.book == book) &
                                  (test_weekly.trade_bps == fee) &
                                  (test_weekly.borrow_annual == borrow)]
            test_paired.append({"arm": arm, "book": book, "trade_bps": fee,
                                "borrow_annual": borrow, **paired(rows, control)})
    if lock["lambda"] == 0:
        for columns, rows in test_weekly.groupby(["book", "trade_bps", "borrow_annual"]):
            if len(rows.arm.unique()) == 2:
                left = rows[rows.arm == "BASE"].sort_values("date")
                right = rows[rows.arm == "SAFE"].sort_values("date")
                np.testing.assert_allclose(left.net, right.net, rtol=0, atol=1e-12)
                np.testing.assert_allclose(left.turnover, right.turnover, rtol=0, atol=1e-12)
    atomic_csv(fold_metric, target / "fold_metrics.csv")
    atomic_parquet(pd.concat(fold_ledgers, ignore_index=True), target / "fold_weekly.parquet")
    atomic_csv(pd.DataFrame(test_metrics), target / "test_metrics.csv")
    atomic_csv(pd.DataFrame(test_paired), target / "test_paired.csv")
    atomic_parquet(test_weekly, target / "test_weekly.parquet")
    atomic_json(target / "projection_folds.json", projection_rows)
    atomic_json(target / "lock.json", lock)
    files = [target / name for name in ("fold_metrics.csv", "fold_weekly.parquet",
                                        "test_metrics.csv", "test_paired.csv", "test_weekly.parquet",
                                        "projection_folds.json", "lock.json")]
    complete(target / "complete.json", files, gate=lock)


def preflight():
    checks = {
        "timing_dates": len(read(OLD / "dates.json")["test"]),
        "timing_signal_rows": len(pd.read_csv(MULTIVIEW / "signals.csv")),
        "validation_direct_dates": int(direct_frame("validation").date.nunique()),
        "test_direct_dates": int(direct_frame("test").date.nunique()),
        "score_inputs": 0,
    }
    with np.load(MULTIVIEW / "labels.npz") as labels:
        for source, name in (("y", "train"), ("vy", "validation"), ("hy", "test")):
            raw = labels[source]
            binary = direction_labels(raw)
            if len(np.unique(binary)) != 2 or np.array_equal(raw, binary):
                raise ValueError(f"{name} gaps must be continuous with both directions")
            checks[f"{name}_positive_labels"] = int(binary.sum())
            checks[f"{name}_label_count"] = int(len(binary))
    for seed in SEEDS:
        for arm in ("P6", "P6_MUON_SQRELU"):
            spec = score_spec(seed, arm)
            for phase in ("validation", "test"):
                path = Path(spec["validation_scores"] if phase == "validation" else spec["test_scores"])
                if not path.is_file() or not path.with_suffix(".json").is_file():
                    raise FileNotFoundError(path)
                checks["score_inputs"] += 1
    if checks["timing_dates"] != 295 or checks["validation_direct_dates"] != 153:
        raise ValueError(checks)
    # Synthetic algebra checks prevent a silently non-orthogonal implementation.
    frame = pd.DataFrame({"date": [1] * 4, "effective_group": [0, 0, 1, 1], "u": [1., 3., 4., 8.]})
    decomposed = decompose(frame)
    np.testing.assert_allclose(decomposed.groupby("date").u_group.mean(), 0., atol=1e-12)
    np.testing.assert_allclose(decomposed.groupby(["date", "effective_group"]).u_stock.mean(), 0., atol=1e-12)
    atomic_json(OUT / "preflight.json", {"status": "pass", "attempt": ATTEMPT_ID, **checks})


def report():
    timing_gate, backbone_gate = read(OUT / "timing/gate.json"), read(OUT / "backbone/gate.json")
    timing_metrics = pd.read_csv(OUT / "timing/metrics.csv")
    backbone_metrics = pd.read_csv(OUT / "backbone/metrics.csv")
    timing_primary = timing_metrics[timing_metrics.trade_bps.eq(10)].copy()
    backbone_primary = backbone_metrics[(backbone_metrics.phase == "test") &
                                        (backbone_metrics.book == "LS50") &
                                        (backbone_metrics.trade_bps == 10)].copy()
    summary = {
        "status": "complete", "attempt": ATTEMPT_ID,
        "timing_gate": timing_gate, "backbone_gate": backbone_gate,
        "release_trainable_surrogate_adapter": bool(timing_gate["pass"] and backbone_gate["pass"]),
        "release_rule": "both validation-only gates must pass; test performance never releases training",
        "linked_trainable_chain": str(PROJECT / "outputs/dyt_cs_recovery_chain_v1/state.json"),
    }
    lines = ["# Surrogate residual suite machine summary", "",
             "This file is generated from machine outputs; the versioned interpretation is written separately.", "",
             f"Timing validation gate: `{timing_gate['pass']}`.",
             f"Backbone 2020 gate: `{backbone_gate['pass']}`.", "",
             "## Timing, historical test, 10bp", "", timing_primary.to_markdown(index=False, floatfmt=".6f"), "",
             "## Backbone output seam, historical test LS50 10bp", "",
             backbone_primary.to_markdown(index=False, floatfmt=".6f"), ""]
    path = OUT / "report/summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.md")
    temporary.write_text("\n".join(lines), encoding="utf8")
    os.replace(temporary, path)
    atomic_json(OUT / "report/decision.json", summary)
    complete(OUT / "report/complete.json", [path, OUT / "report/decision.json"], decision=summary)


def input_paths(source: Path):
    paths = [source / "scripts/run_surrogate_residual_suite.py",
             source / "scripts/eval_weekly_architecture.py", source / "scripts/r1111_common.py",
             PROJECT / "docs/research_20261201_surrogate_residual_suite_protocol.md",
             MULTIVIEW / "signals.csv", MULTIVIEW / "labels.npz", OLD / "dates.json",
             P6 / "specs.json",
             PROJECT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv",
             PROJECT / "outputs/p6_linear_frozen_bce_v1/weekly.parquet",
             LINEAR / "report/weekly.parquet"]
    paths += list((source / "src/quant_mvp").glob("*.py"))
    paths += [MULTIVIEW / f"baseline_s{seed}.npz" for seed in (42, 43, 44)]
    for phase in ("validation", "test"):
        for kind in ("P6_MUON_SQRELU_direct", "P6_MUON_SQRELU_linear"):
            paths += [LINEAR / f"orders/{phase}/{kind}/{book}.parquet" for book in ("L20", "S10")]
    for seed in SEEDS:
        for arm in ("P6", "P6_MUON_SQRELU"):
            spec = score_spec(seed, arm)
            paths.append(Path(spec["lock"]))
            for phase in ("validation", "test"):
                path = Path(spec["validation_scores"] if phase == "validation" else spec["test_scores"])
                paths += [path, path.with_suffix(".json")]
    return sorted(set(path.resolve() for path in paths))


def register():
    source = ATTEMPT / "source"
    if (ATTEMPT / "jobs.json").exists():
        raise FileExistsError("attempt already registered; inspect its durable jobs")
    (source / "scripts").mkdir(parents=True, exist_ok=True)
    (source / "src/quant_mvp").mkdir(parents=True, exist_ok=True)
    for name in ("run_surrogate_residual_suite.py", "eval_weekly_architecture.py", "r1111_common.py"):
        shutil.copy2(PROJECT / "scripts" / name, source / "scripts" / name)
    for path in (PROJECT / "src/quant_mvp").glob("*.py"):
        shutil.copy2(path, source / "src/quant_mvp" / path.name)
    files = input_paths(source)
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    manifest = {
        "files": {str(path): sha(path) for path in files},
        "python": sys.version,
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "pyarrow")},
        "source": str(source.resolve()),
    }
    atomic_json(ATTEMPT / "input_manifest.json", manifest)
    atomic_json(ATTEMPT / "rule_lock.json", {
        "attempt": ATTEMPT_ID,
        "timing_arms": ["BASE", "RAW_K", "RAW_C", "RESID_K", "RESID_C", "RESID_KC", "SHUFFLE_KC"],
        "backbone_arms": ["BASE", "RAW", "RESID", "HIER", "SHUFFLE"],
        "timing_fit": "473 train orthogonalization; 123 validation theta; 295 read historical test",
        "backbone_fit": "2018-2019 fit; 2020 penalty lock; 2021+ read historical test",
        "backbone_surrogate": "original P6 five-seed locked score; not an LLM",
        "downstream": "no new full-section external adapter without full-section causal external features",
    })
    python = str(VENV_PYTHON.resolve())
    runner = str((source / "scripts/run_surrogate_residual_suite.py").resolve())
    prefix = f"surrogate_residual_{ATTEMPT_ID}"
    priority = 40 if ATTEMPT_ID == "a001" else 50
    common = dict(attempt=f"surrogate-residual-{ATTEMPT_ID}", resource="cpu", cwd=str(source.resolve()),
                  hash_manifest=str((ATTEMPT / "input_manifest.json").resolve()), resume_safe=True,
                  env={"QUANT_PROJECT_ROOT": str(PROJECT), "SURROGATE_ATTEMPT": ATTEMPT_ID,
                       "PYTHONDONTWRITEBYTECODE": "1"})
    jobs = [
        dict(id=f"{prefix}_preflight", priority=priority, commands=[[python, "-B", "-u", runner, "preflight"]],
             outputs=[str((OUT / "preflight.json").resolve())], needs_states=[], **common),
        dict(id=f"{prefix}_timing", priority=priority + 1, commands=[[python, "-B", "-u", runner, "timing"]],
             outputs=[str((OUT / "timing/complete.json").resolve())], needs_states=[f"{prefix}_preflight"], **common),
        dict(id=f"{prefix}_backbone", priority=priority + 2, commands=[[python, "-B", "-u", runner, "backbone"]],
             outputs=[str((OUT / "backbone/complete.json").resolve())], needs_states=[f"{prefix}_preflight"], **common),
        dict(id=f"{prefix}_report", priority=priority + 3, commands=[[python, "-B", "-u", runner, "report"]],
             outputs=[str((OUT / "report/complete.json").resolve())],
             needs_states=[f"{prefix}_timing", f"{prefix}_backbone"], **common),
    ]
    sys.path.insert(0, str(PROJECT / "scripts"))
    import durable_research_worker as worker
    worker.validate_jobs(jobs)
    atomic_json(ATTEMPT / "jobs.json", {"attempt": ATTEMPT_ID, "jobs": jobs})
    for job in jobs:
        worker.publish_job(QUEUE, job)
    atomic_json(OUT / "current_attempt.json", {"attempt": ATTEMPT_ID,
                                                "jobs": str((ATTEMPT / "jobs.json").resolve())})
    print(f"published {len(jobs)} CPU jobs", flush=True)


def register_safe():
    source = ATTEMPT / "source"
    if ATTEMPT_ID == "a001" or (ATTEMPT / "jobs.json").exists():
        raise FileExistsError("set a new SURROGATE_ATTEMPT for the safe-gate batch")
    (source / "scripts").mkdir(parents=True, exist_ok=True)
    (source / "src/quant_mvp").mkdir(parents=True, exist_ok=True)
    for name in ("run_surrogate_residual_suite.py", "eval_weekly_architecture.py", "r1111_common.py"):
        shutil.copy2(PROJECT / "scripts" / name, source / "scripts" / name)
    for path in (PROJECT / "src/quant_mvp").glob("*.py"):
        shutil.copy2(path, source / "src/quant_mvp" / path.name)
    files = input_paths(source) + [
        (PROJECT / "docs/research_20261201_safe_residual_gate_protocol.md").resolve()]
    files = sorted(set(files))
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    manifest = {
        "files": {str(path): sha(path) for path in files}, "python": sys.version,
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "pyarrow")},
        "source": str(source.resolve()),
    }
    atomic_json(ATTEMPT / "input_manifest.json", manifest)
    atomic_json(ATTEMPT / "rule_lock.json", {
        "attempt": ATTEMPT_ID, "lambda_grid": SAFE_LAMBDAS,
        "folds": {"2019": "fit through 2018", "2020": "fit through 2019"},
        "release": "each fold Sharpe >= BASE+0.05 and mean >= BASE+1bp; else lambda=0",
        "test": "refit projection through 2020; read 2021+ only after lambda lock",
        "non_goals": "no separate group/stock scale, per-leg lambda, adapter training, or GPU work",
    })
    python = str(VENV_PYTHON.resolve())
    runner = str((source / "scripts/run_surrogate_residual_suite.py").resolve())
    prefix = f"safe_residual_{ATTEMPT_ID}"
    common = dict(attempt=f"safe-residual-{ATTEMPT_ID}", resource="cpu", cwd=str(source.resolve()),
                  hash_manifest=str((ATTEMPT / "input_manifest.json").resolve()), resume_safe=True,
                  env={"QUANT_PROJECT_ROOT": str(PROJECT), "SURROGATE_ATTEMPT": ATTEMPT_ID,
                       "PYTHONDONTWRITEBYTECODE": "1"})
    jobs = [
        dict(id=f"{prefix}_preflight", priority=60,
             commands=[[python, "-B", "-u", runner, "safe_preflight"]],
             outputs=[str((OUT / "safe_gate/preflight.json").resolve())], needs_states=[], **common),
        dict(id=f"{prefix}_evaluate", priority=61,
             commands=[[python, "-B", "-u", runner, "safe_gate"]],
             outputs=[str((OUT / "safe_gate/complete.json").resolve())],
             needs_states=[f"{prefix}_preflight"], **common),
    ]
    sys.path.insert(0, str(PROJECT / "scripts"))
    import durable_research_worker as worker
    worker.validate_jobs(jobs)
    atomic_json(ATTEMPT / "jobs.json", {"attempt": ATTEMPT_ID, "jobs": jobs})
    for job in jobs:
        worker.publish_job(QUEUE, job)
    atomic_json(OUT / "current_attempt.json", {"attempt": ATTEMPT_ID,
                                                "jobs": str((ATTEMPT / "jobs.json").resolve())})
    print(f"published {len(jobs)} safe-gate CPU jobs", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "timing", "backbone", "report", "register",
                                             "safe_preflight", "safe_gate", "register_safe"))
    args = parser.parse_args(argv)
    globals()[args.command]()


if __name__ == "__main__":
    main()
