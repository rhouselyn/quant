"""Frozen-roster panels and original-baseline bridges for AllocFlow.

No work runs on import. prepare_panel and baseline_bridge are worker stages,
not interactive probes. Labels never select decision dates or roster members.
"""
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
import yaml

from allocflow_ledger import settle_numpy


DAY_NS = 86400 * 10**9
NAT = np.iinfo(np.int64).min
CUTOFF = pd.Timestamp("2018-01-01", tz="Asia/Shanghai").tz_convert("UTC").value
BASELINES = {
    "L_TAIL40": ("pure_hybrid_rosters_v1/a001", "L", 1),
    "S_DIRECT90": ("pure_backbone_execution_v1/a002", "S", -1),
    "S_STATIC90": ("pure_short_underwater_v1/a001", "S", -1),
}
NATIVE_CHECKPOINTS = {
    "L": "dae6fd9ea63cc38f49d1cf3221deaf60a0acbf939bed38cb6b9ceb8371147124",
    "S": "1627e9612b5e1b3500934205cca2494e34e944ed930453305357b84f8f3967f3",
}


def _native_spec(root, side, phase, out=None):
    root = Path(root)
    if side == "L":
        family = "B0"
        run = root / "outputs/dataset_v2/exploratory_F0/runs/research_B0_F0_s42_a1"
        cache = root / f"outputs/dataset_v2/standard_v1/scores/research_B0_F0_s42_a1/{phase}.parquet"
    elif side == "S":
        family = "P6_MUON_SQRELU"
        run = root / "outputs/p6_muon_seeds_v1/seed42/runs/research_P6_MUON_SQRELU_F0_s42_a1"
        cache = root / f"outputs/p6_muon_seeds_v1/seed42/scores/P6_MUON_SQRELU/{phase}.parquet"
        if phase == "test" and out is not None:
            cache = Path(out) / "native_short_test_e8.parquet"
    else:
        raise ValueError("native score side must be L or S")
    snapshot = root / "outputs/dataset_v2/standard_v1/snapshots" / ("validation" if phase == "validation" else "history") / "manifest.json"
    return dict(family=family, run=run, cache=cache, receipt=cache.with_suffix(".json"), snapshot=snapshot)


def native_score_inputs(root):
    """Return all original scalar-cache and producer identity inputs to freeze."""
    paths = set()
    for side in ("L", "S"):
        for phase in ("validation", "test"):
            spec = _native_spec(root, side, phase)
            paths.update(spec[k] for k in ("cache", "receipt", "snapshot"))
            paths.update(spec["run"] / name for name in ("config.yaml", "preprocessing.json", "epoch_8.pt"))
    return sorted(paths)


def native_model_spec(root, side):
    """Identify the original 2018-prefix e8 model, including recovery inputs."""
    spec = _native_spec(root, side, "validation")
    meta = json.loads(spec["receipt"].read_text(encoding="utf8"))
    config_path = spec["run"] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf8"))
    if (config.get("seed") != 42 or config.get("epochs") != 8 or config.get("n_stocks") != 580
            or _clock([config["fit_cutoff"]])[0] != CUTOFF):
        raise ValueError("native score run seed/budget/2018 prefix identity mismatch")
    if side == "L":
        family_ok = config.get("model_type") == "hierarchical_market" and config.get("rankic_weight") == .5
    else:
        family_ok = (config.get("model_type") == "financial_return_v1" and config.get("optimizer") == "muon"
                     and config.get("temporal_ffn_activation") == "squared_relu"
                     and config.get("within_group_pair_weight") == .1)
    if not family_ok:
        raise ValueError("native score model family mismatch")
    paths = dict(config=config_path, preprocessing=spec["run"] / "preprocessing.json", checkpoint=spec["run"] / "epoch_8.pt")
    hashes = {"config_sha256": meta["config_sha256"], "preprocessing_sha256": meta["preprocessing_sha256"],
              "checkpoint_sha256": NATIVE_CHECKPOINTS[side]}
    if meta.get("checkpoint_sha256", {}).get("8") != NATIVE_CHECKPOINTS[side]:
        raise ValueError("native validation producer epoch8 checkpoint identity mismatch")
    for name, path in paths.items():
        if _sha(path) != hashes[name + "_sha256"]:
            raise ValueError(f"native producer SHA identity mismatch: {path}")
    return dict(run=spec["run"], family=spec["family"], seed=42,
                fit_cutoff="2018-01-01T00:00:00+08:00", **paths, **hashes)


def _native_identity(root, side, phase, inputs, out=None):
    if phase not in ("validation", "test"):
        raise ValueError("native cache phase must be validation or test")
    spec = _native_spec(root, side, phase, out)
    meta = json.loads(spec["receipt"].read_text(encoding="utf8"))
    model = native_model_spec(root, side)
    snapshot = json.loads(spec["snapshot"].read_text(encoding="utf8"))
    private_history = side == "S" and phase == "test" and out is not None
    if private_history:
        bridge = meta.get("validation_bridge", {})
        error = bridge.get("max_abs_error", np.inf)
        if (meta.get("kind") != "allocflow_native_short_e8_v1" or meta.get("stage") != "history"
                or meta.get("family") != model["family"] or meta.get("seed") != 42 or meta.get("epochs") != [8]
                or Path(meta.get("run", "")).resolve() != model["run"].resolve()
                or bridge.get("passed") is not True or not np.isfinite(error) or error > 1e-6
                or error < 0 or meta.get("snapshot_sha256") != _sha(spec["snapshot"])):
            raise ValueError("private native historical recovery identity/validation bridge mismatch")
    elif (meta.get("stage") != phase or meta.get("snapshot_id") != snapshot["snapshot_id"]
          or (phase == "validation" and _clock([snapshot["end_exclusive"]])[0] != _clock(["2021-01-08"])[0])):
        raise ValueError("native score stage/snapshot split identity mismatch")
    for name in ("config_sha256", "preprocessing_sha256"):
        if meta.get(name) != model[name]:
            raise ValueError(f"native cache {name} identity mismatch")
    checkpoint = meta.get("checkpoint_sha256", {})
    checkpoint = checkpoint.get("8") if isinstance(checkpoint, dict) else checkpoint
    if 8 not in meta.get("epochs", []):
        raise ValueError(f"fixed epoch8 missing from native {side}/{phase} cache; restore the same asset")
    if checkpoint != model["checkpoint_sha256"]:
        raise ValueError("native cache epoch8 checkpoint identity mismatch")
    checks = {spec["cache"]: meta["scores_sha256"], **{model[name]: model[name + "_sha256"] for name in ("config", "preprocessing", "checkpoint")}}
    for path, expected in checks.items():
        actual = _sha(path)
        if actual != expected:
            raise ValueError(f"native producer SHA identity mismatch: {path}")
        inputs[str(path)] = actual
    inputs[str(spec["receipt"])] = _sha(spec["receipt"])
    inputs[str(spec["snapshot"])] = _sha(spec["snapshot"])
    epochs = pd.read_parquet(spec["cache"], columns=["epoch"], filters=[("epoch", "=", 8)])
    if epochs.empty or not epochs.epoch.eq(8).all():
        raise ValueError("native fixed epoch8 cache has no valid rows")
    if side == "S" and not private_history and meta.get("score_semantics") != "conditional_mean_log_return":
        raise ValueError("native P6 score must be conditional mean log return")
    return dict(side=side, phase=phase, family=spec["family"], seed=42, epoch=8,
                fit_cutoff="2018-01-01T00:00:00+08:00", cache=str(spec["cache"]),
                cache_sha256=checks[spec["cache"]], checkpoint_sha256=NATIVE_CHECKPOINTS[side],
                snapshot_id=snapshot["snapshot_id"])


def native_identity_gate(root, out=None):
    """Verify scalar assets without inference; missing historical e8 fails closed.

    validation_passed and history_ready distinguish the conditional history asset
    from development inputs. No selected-epoch fusion substitutes a missing e8.
    """
    records, pending, inputs = [], [], {}
    for side in ("L", "S"):
        for phase in ("validation", "test"):
            try:
                records.append(_native_identity(root, side, phase, inputs, out) if out is not None
                               else _native_identity(root, side, phase, inputs))
            except (FileNotFoundError, ValueError) as error:
                if phase == "test" and (isinstance(error, FileNotFoundError) or "fixed epoch8 missing" in str(error)):
                    pending.append(dict(side=side, phase=phase, reason=str(error)))
                else:
                    raise
    return dict(passed=not pending, validation_passed=True, history_ready=not pending,
                records=records, pending_restores=pending, inputs=inputs)


def _native_score_matrix(root, side, phase, dates, symbols, inputs, out=None):
    _native_identity(root, side, phase, inputs, out)
    spec = _native_spec(root, side, phase, out)
    value = "score" if side == "L" else "mu_log"
    columns = ["date", "symbol", "epoch", value] + (["available"] if side == "S" else [])
    frame = _keyed(pd.read_parquet(spec["cache"], columns=columns, filters=[("epoch", "=", 8)]))
    if frame.empty or not frame.epoch.eq(8).all():
        raise ValueError("native fixed epoch8 cache has no valid rows")
    frame[value] = frame[value].astype(np.float64).where(np.isfinite(frame[value]))
    if side == "S":
        frame[value] = frame[value].where(frame.available.eq(True))
        frame[value] = frame.groupby("date")[value].transform(lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-12))
    # Date and symbol alignment only; no execution or outcome fields are read.
    return _matrix(frame, value, pd.DatetimeIndex(dates), symbols)


def _native_flow(panel, flow, native_sides=("L", "S")):
    failed = []
    for side in ("L", "S"):
        rows, slots = np.nonzero(panel[f"roster_{side}"] >= 0)
        ids = panel[f"roster_{side}"][rows, slots]
        missing = int((~np.isfinite(panel[f"policy_score_{side}"][rows, ids])).sum())
        rate = missing / len(ids) if len(ids) else 0.
        flow[f"{side}_native_score_missing"] = missing
        flow[f"{side}_native_score_missing_rate"] = rate
        flow[f"{side}_native_score_required"] = side in native_sides
        if side in native_sides and rate > .05:
            failed.append(side)
    return failed


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _json(path, value):
    _atomic(path, lambda temporary: temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"))


def _read(root, relative, inputs, columns=None):
    path = Path(root) / relative
    if str(path) not in inputs:
        inputs[str(path)] = _sha(path)
    return pd.read_parquet(path, columns=columns)


def _receipt_file(directory, name):
    directory = Path(directory)
    receipt = json.loads((directory / "complete.json").read_text(encoding="utf8"))
    path = directory / name
    if _sha(path) != receipt["files"][name]:
        raise ValueError(f"original receipt hash mismatch: {path}")
    return path


def _clock(values):
    stamps = pd.DatetimeIndex(pd.to_datetime(values))
    stamps = stamps.tz_localize("Asia/Shanghai") if stamps.tz is None else stamps
    return stamps.tz_convert("UTC").as_unit("ns").asi8


def _local_dates(ns):
    return pd.DatetimeIndex(pd.to_datetime(ns, utc=True)).tz_convert("Asia/Shanghai").tz_localize(None).normalize()


def _keyed(frame):
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame.date)
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate date/symbol input")
    return frame


def _matrix(frame, column, dates, symbols, fill=np.nan, dtype=np.float64):
    if np.issubdtype(np.dtype(dtype), np.integer):
        keys = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        return (frame.set_index(["date", "symbol"])[column].astype("Int64")
                .reindex(keys).fillna(fill).to_numpy(dtype=dtype).reshape(len(dates), len(symbols)))
    result = frame.pivot(index="date", columns="symbol", values=column).reindex(index=dates, columns=symbols)
    return result.fillna(fill).to_numpy(dtype=dtype) if not pd.isna(fill) else result.to_numpy(dtype=dtype)


def _embeddings(out, phase, dates=None):
    parts = ("2010", "2014") if phase == "train" else (("validation",) if phase == "validation" else ("history",))
    items, hashes = [], {}
    for part in parts:
        path = Path(out) / f"embeddings_{part}.npz"
        receipt_path = Path(out) / f"embeddings_{part}.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf8"))
        actual = _sha(path)
        if actual != receipt["sha256"]:
            raise ValueError(f"embedding producer receipt hash mismatch: {path}")
        hashes.update({str(path): actual, str(receipt_path): _sha(receipt_path)})
        with np.load(path, allow_pickle=False) as source:
            items.append({k: source[k] for k in ("dates", "symbols", "h", "available", "score")})
    symbols = items[0]["symbols"].astype(str)
    if len(symbols) != 580 or len(set(symbols)) != len(symbols):
        raise ValueError("embeddings must retain the original 580 unique symbols")
    if any(not np.array_equal(symbols, item["symbols"].astype(str)) for item in items):
        raise ValueError("embedding prefix symbol order differs")
    panel = {k: np.concatenate([item[k] for item in items]) for k in ("dates", "h", "available", "score")}
    panel["dates"] = panel["dates"].astype("datetime64[ns]")
    order = np.argsort(panel["dates"])
    panel = {k: value[order] for k, value in panel.items()}
    if pd.Index(panel["dates"]).has_duplicates:
        raise ValueError("duplicate embedding dates")
    if dates is not None:
        positions = pd.DatetimeIndex(panel["dates"]).get_indexer(dates)
        if (positions < 0).any():
            raise ValueError("missing registered decision embedding date")
        panel = {k: value[positions] for k, value in panel.items()}
    shape = (len(panel["dates"]), len(symbols))
    if panel["h"].shape != (*shape, 128) or any(panel[k].shape != shape for k in ("available", "score")):
        raise ValueError("embedding shape mismatch")
    panel["available"] = panel["available"].astype(bool)
    if not np.isfinite(panel["h"][panel["available"]]).all() or not np.isfinite(panel["score"][panel["available"]]).all():
        raise ValueError("nonfinite visible embedding or score")
    panel["h"] = np.where(panel["available"][..., None], panel["h"], 0.).astype(np.float32)
    panel["score"] = panel["score"].astype(np.float32)
    panel["symbols"] = symbols
    return panel, hashes


def _calendar(root, phase, inputs):
    reference = Path(root) / "outputs/rank_risk_v1/a005"
    if phase == "validation":
        path = _receipt_file(reference, "validation_calendar.csv")
        inputs[str(path)] = _sha(path)
        dates = pd.DatetimeIndex(pd.read_csv(path, parse_dates=["date"]).date)
        expected = (153, pd.Timestamp("2018-01-05"), pd.Timestamp("2020-12-25"))
    else:
        path = Path(root) / "outputs/bce_final_audit_v1/complete_calendar_signals.csv"
        inputs[str(path)] = _sha(path)
        dates = pd.DatetimeIndex(pd.read_csv(path, usecols=["date"], parse_dates=["date"]).date)
        reference_path = _receipt_file(reference, "test_weeks.parquet")
        inputs[str(reference_path)] = _sha(reference_path)
        original = pd.read_parquet(reference_path, columns=["date"]).date.drop_duplicates().sort_values()
        if not dates.equals(pd.DatetimeIndex(original)):
            raise ValueError("history calendar differs from rank-risk baseline")
        expected = (295, pd.Timestamp("2021-01-08"), pd.Timestamp("2026-10-09"))
    if len(dates) != expected[0] or dates[0] != expected[1] or dates[-1] != expected[2] or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("registered evaluation calendar mismatch")
    inputs[str(reference / "complete.json")] = _sha(reference / "complete.json")
    return dates


def _roster(frame, dates, symbols, capacity):
    frame = _keyed(frame)
    result = np.full((len(dates), capacity), -1, dtype=np.int64)
    positions = pd.Index(symbols)
    for day, group in frame.groupby("date", sort=False):
        if day not in dates:
            continue
        names = group.symbol.sort_values().to_numpy()
        ids = positions.get_indexer(names)
        if len(names) > capacity or (ids < 0).any():
            raise ValueError(f"roster outside fixed stock universe/capacity: {day}")
        result[dates.get_loc(day), :len(ids)] = ids
    return result


def _original_short_roster(root, phase, dates, symbols, inputs):
    anchor = Path(root) / "outputs/announcement_drift_v1/a001"
    path = _receipt_file(anchor, f"{phase}_events.parquet")
    inputs.update({str(path): _sha(path), str(anchor / "complete.json"): _sha(anchor / "complete.json")})
    frame = pd.read_parquet(path, filters=[("arm", "=", "S")], columns=["date", "symbol", "desired"])
    if not np.isfinite(frame.desired).all() or frame.desired.lt(0).any():
        raise ValueError("invalid original short intentions")
    # Exit records have zero intentions; rejected positive intentions remain eligible.
    return _roster(frame[frame.desired.gt(0)], dates, symbols, len(symbols))


def _teacher(roster, scores):
    result = np.zeros(roster.shape, dtype=np.float64)
    for t, ids in enumerate(roster):
        valid = ids >= 0
        count = int(valid.sum())
        if not count:
            continue
        score = scores[t, ids[valid]]
        # Missing evaluation representation is explicit; training picks are finite.
        score = np.where(np.isfinite(score), score, 0.)
        standardized = (score - score.mean()) / (score.std(ddof=0) + 1e-6)
        logits = .25 * np.tanh(standardized)
        lower, upper = -4., 4.
        for _ in range(64):
            middle = (lower + upper) * .5
            q = np.clip(np.exp(logits - middle) / count, .5 / count, 1.5 / count)
            if q.sum() > 1:
                lower = middle
            else:
                upper = middle
        q = np.clip(np.exp(logits - (lower + upper) * .5) / count, .5 / count, 1.5 / count)
        if abs(q.sum() - 1) > 1e-13:
            raise ArithmeticError("teacher projection does not sum to one")
        result[t, valid] = q
    return result


def _training_rosters(root, dates, symbols, inputs):
    selected, score_panels, decisions, sources = {}, {}, [], []
    for side, relative, score, capacity in (
        ("L", "outputs/tail_rerank_v1/oof_source.parquet", "score", 20),
        ("S", "outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed42/oof_source.parquet", "score_short", 10)):
        columns = ["date", "symbol", "decision_at", "fold_cutoff", score, "amount"]
        frame = _keyed(_read(root, relative, inputs, columns))
        frame = frame[frame.date.ge("2010-01-01") & frame.date.lt("2018-01-01")].copy()
        if (_clock(frame.fold_cutoff) > _clock(frame.decision_at)).any():
            raise ValueError(f"noncausal {side} OOF prefix")
        sources.append((side, frame, score, capacity))
    common = pd.DatetimeIndex(sources[0][1].date.unique()).intersection(pd.DatetimeIndex(sources[1][1].date.unique()))
    common = dates.intersection(common).sort_values()
    if common.empty:
        raise ValueError("no common OOF decision dates")
    for side, frame, score, capacity in sources:
        frame = frame[frame.date.isin(common)]
        times = frame[["date", "decision_at"]].drop_duplicates().set_index("date").reindex(common)
        if times.index.has_duplicates or times.decision_at.isna().any():
            raise ValueError("inconsistent OOF decision clocks")
        decisions.append(_clock(times.decision_at))
        score_panels[side] = _matrix(frame, score, common, symbols)
        picks = []
        for _, group in frame.groupby("date", sort=True):
            if side == "S":
                # Same direction as run_pure_short_context_training.train_windows;
                # liquidity is ranked before missing future labels are inspected.
                group = group[group.amount.gt(0) & np.isfinite(group.amount)]
                group = group[group.amount.rank(pct=True).gt(.6)]
            group = group[np.isfinite(group[score])]
            picks.append(group.sort_values([score, "symbol"], ascending=[side == "S", True]).head(capacity))
        selected[side] = _roster(pd.concat(picks, ignore_index=True), common, symbols, capacity)
    if not np.array_equal(*decisions):
        raise ValueError("long/short OOF decision clocks disagree")
    return common, selected, score_panels, decisions[0], dict(
        embedding_dates=len(dates), common_oof_dates=len(common),
        dates_not_common_oof=len(dates.difference(common)),
        roster_filter="OOF scores and prior amount only; no label/return fields read")


def _schedule(frame, dates):
    fields = ["date", "decision_at", "entry_at", "exit_at"]
    schedule = frame[fields].drop_duplicates().set_index("date")
    if schedule.index.has_duplicates:
        raise ValueError("ambiguous execution calendar per decision")
    schedule = schedule.reindex(dates)
    if schedule.isna().any().any():
        raise ValueError("missing decision/entry/exit calendar")
    decision, entry, exit_ = [_clock(schedule[k]) for k in fields[1:]]
    if ((decision >= entry) | (entry >= exit_)).any():
        raise ValueError("invalid decision < entry < exit ordering")
    return dict(decision_ns=decision, entry_ns=entry, exit_ns=exit_)


def _raw_execution(root, panel, inputs):
    """Early execution proxy, matching raw_quotes' observed-close/board bands."""
    frame = _keyed(_read(root, "data/akshare_580_daily/daily_raw/daily.parquet", inputs,
                         ["date", "symbol", "open", "close", "volume"]))
    final = _local_dates(panel["exit_ns"])[-1]
    frame = frame[frame.date.le(final) & frame.symbol.isin(panel["symbols"])
                  & frame.volume.gt(0) & frame.open.gt(0) & frame.close.gt(0)
                  & np.isfinite(frame.open) & np.isfinite(frame.close)].sort_values(["symbol", "date"])
    previous = frame.groupby("symbol").close.shift()
    code = frame.symbol.str.split(".").str[0]
    band = np.select([frame.symbol.str.endswith(".BJ"), code.str.startswith("688"),
                      code.str.startswith(("300", "301")) & frame.date.ge("2020-08-24")],
                     [.298, .198, .198], default=.098)
    gap = frame.open / previous - 1
    frame["can_buy"], frame["can_sell"] = gap.lt(band), gap.gt(-band)
    keyed = frame.set_index(["date", "symbol"])
    result = {}
    for prefix, clocks in (("entry", panel["entry_ns"]), ("exit", panel["exit_ns"])):
        keys = pd.MultiIndex.from_product([_local_dates(clocks), panel["symbols"]], names=["date", "symbol"])
        # Entry dates are unique; product keeps the exact panel row order.
        aligned = keyed.reindex(keys)
        for action in ("buy", "sell"):
            result[f"{prefix}_{action}"] = aligned[f"can_{action}"].eq(True).to_numpy().reshape(len(clocks), -1)
    return result


def _marks(root, panel, inputs):
    frame = _keyed(_read(root, "data/akshare_580_daily/daily_hfq/daily.parquet", inputs,
                         ["date", "symbol", "open", "close", "volume"]))
    decision_days = _local_dates(panel["decision_ns"])
    frame = frame[frame.date.le(decision_days[-1]) & frame.symbol.isin(panel["symbols"]) & frame.volume.gt(0)]
    opened = frame.pivot(index="date", columns="symbol", values="open").reindex(columns=panel["symbols"]).sort_index()
    closed = frame.pivot(index="date", columns="symbol", values="close").reindex(index=opened.index, columns=panel["symbols"])
    opened = opened.where(opened.gt(0) & np.isfinite(opened))
    closed = closed.where(closed.gt(0) & np.isfinite(closed))
    quote_clocks = _clock(closed.index + pd.Timedelta(hours=15))
    last_indices = np.maximum.accumulate(np.where(closed.notna(), np.arange(len(closed))[:, None], -1), axis=0)
    stamps = np.full(closed.shape, NAT, dtype=np.int64)
    observed = last_indices >= 0
    if observed.any():
        stamps[observed] = quote_clocks[last_indices[observed]]
    last_close = closed.ffill()
    shape = panel["available"].shape
    returns, latest = np.full(shape, np.nan), np.full(shape, NAT, dtype=np.int64)
    valid, mode, elapsed = np.zeros(shape, dtype=bool), np.zeros(shape[0], dtype=np.int8), np.zeros(shape[0])
    for t in range(1, shape[0]):
        entry, exit_, now = panel["entry_ns"][t-1], panel["exit_ns"][t-1], panel["decision_ns"][t]
        if exit_ <= now:
            mode[t] = 2
            continue
        if entry > now:
            raise ValueError("prior order has not entered by next decision")
        mode[t] = 1
        elapsed[t] = (int(now) - int(entry)) / DAY_NS
        start = _local_dates([entry])[0]
        end = opened.index.searchsorted(decision_days[t], side="right") - 1
        if start not in opened.index or end < 0:
            continue
        entry_open = opened.loc[start].to_numpy(float)
        close = last_close.iloc[end].to_numpy(float)
        observed = stamps[end]
        ok = np.isfinite(entry_open) & np.isfinite(close) & (observed != NAT) & (observed >= entry) & (observed <= now)
        valid[t] = ok
        latest[t, ok] = observed[ok].astype(np.int64)
        returns[t, ok] = close[ok] / entry_open[ok] - 1
    return dict(mark_returns=returns, mark_mode=mode, elapsed_days=elapsed,
                mark_valid=valid, latest_mark_ns=latest)


def _windows(panel, side):
    roster = panel[f"roster_{side}"]
    valid = panel["label_valid"]
    fill = panel[f"fill_{side}"]
    supervised = np.ones(len(roster), dtype=bool)
    for t, ids in enumerate(roster):
        ids = ids[ids >= 0]
        supervised[t] = valid[t, ids[fill[t, ids]]].all()
    clock = (panel["entry_ns"] < panel["exit_ns"]) & (panel["exit_ns"] < CUTOFF)
    starts = []
    failures = dict(possible=max(0, len(roster)-5), discontinuous=0, invalid_clock=0, missing_filled_label=0)
    for start in range(len(roster)-5):
        ix = slice(start, start+6)
        if not np.array_equal(panel["exit_ns"][start:start+5], panel["entry_ns"][start+1:start+6]):
            failures["discontinuous"] += 1
        elif not clock[ix].all():
            failures["invalid_clock"] += 1
        elif not supervised[ix].all():
            failures["missing_filled_label"] += 1
        else:
            starts.append(start)
    failures["accepted"] = len(starts)
    return np.asarray(starts, dtype=np.int64), failures


def prepare_panel(root: Path, out: Path, phase: str, native_sides=("L", "S")) -> None:
    """Build a registered panel atomically; call only in the frozen worker."""
    if phase not in ("train", "validation", "test"):
        raise ValueError("phase must be train, validation, or test")
    native_sides = tuple(native_sides)
    if any(side not in ("L", "S") for side in native_sides):
        raise ValueError("native_sides must contain only L and S")
    root, out, inputs = Path(root), Path(out), {}
    dates = None if phase == "train" else _calendar(root, phase, inputs)
    panel, embedding_hashes = _embeddings(out, phase, dates)
    inputs.update(embedding_hashes)
    symbols = panel["symbols"]
    flow = {}
    if phase == "train":
        original_dates = pd.DatetimeIndex(panel["dates"])
        dates, rosters, scores, oof_decision, flow = _training_rosters(root, original_dates, symbols, inputs)
        positions = original_dates.get_indexer(dates)
        panel = {k: (value if k == "symbols" else value[positions]) for k, value in panel.items()}
        schedule = _read(root, "outputs/dataset_v2/snapshots/BQ_F0_r2/sessions.parquet", inputs,
                         ["date", "decision_at", "entry_at", "exit_at"])
        panel.update(_schedule(schedule, dates))
        if not np.array_equal(oof_decision, panel["decision_ns"]):
            raise ValueError("OOF versus snapshot decision clock mismatch")
    else:
        frame = _keyed(_read(root, f"outputs/p6_muon_linear_seeds_v1/orders/{phase}/P6_MUON_SQRELU_linear/L20.parquet", inputs,
                             ["date", "symbol", "decision_at", "entry_at", "exit_at", "label_available_at", "borrow_days",
                              "long_r", "short_r", "long_entry", "short_entry", "long_close", "short_close"]))
        frame = frame[frame.date.isin(dates)]
        panel.update(_schedule(frame, dates))
        if not np.array_equal(panel["exit_ns"][:-1], panel["entry_ns"][1:]):
            raise ValueError("evaluation execution intervals are not continuous")
        directory = root / "outputs/hybrid_benchmark_v1/a001"
        path = directory / f"{phase}_orders.parquet"
        receipt = directory / f"{phase}.json"
        expected = json.loads(receipt.read_text(encoding="utf8"))["files"][path.name]
        if _sha(path) != expected:
            raise ValueError("B0 original roster receipt mismatch")
        inputs.update({str(path): expected, str(receipt): _sha(receipt)})
        longs = pd.read_parquet(path, filters=[("side", "=", 1)], columns=["date", "symbol"])
        rosters = {"L": _roster(longs, dates, symbols, 20),
                   "S": _original_short_roster(root, phase, dates, symbols, inputs)}
        scores = {"L": panel["score"].astype(np.float64), "S": panel["score"].astype(np.float64)}
    for side in ("L", "S"):
        panel[f"roster_{side}"] = rosters[side]
        panel[f"teacher_{side}"] = _teacher(rosters[side], scores[side] * (1 if side == "L" else -1))
        rows, slots = np.nonzero(rosters[side] >= 0)
        ids = rosters[side][rows, slots]
        missing = int((~panel["available"][rows, ids]).sum())
        rate = missing / len(ids) if len(ids) else 0.
        flow[f"{side}_roster_stock_weeks"] = len(ids)
        flow[f"{side}_missing_embeddings"] = missing
        flow[f"{side}_missing_rate"] = rate
        flow[f"{side}_empty_roster_dates"] = int((rosters[side] < 0).all(1).sum())
        if rate > .05:
            _json(out / f"{phase}_panel.json", dict(status="failed", reason=f"{side} embedding missing rate exceeds 5%", flow=flow, inputs=inputs))
            raise ValueError(f"{side} roster embedding missing rate {rate:.6%} exceeds 5%")
    for side in ("L", "S"):
        if side not in native_sides:
            panel[f"policy_score_{side}"] = np.full(panel["score"].shape, np.nan, dtype=np.float64)
        elif phase == "train":
            panel[f"policy_score_{side}"] = scores[side].copy()
        else:
            panel[f"policy_score_{side}"] = _native_score_matrix(root, side, phase, dates, symbols, inputs, out)
    failed_native = _native_flow(panel, flow, native_sides)
    if failed_native:
        reason = "native score missing rate exceeds 5%: " + ",".join(failed_native)
        _json(out / f"{phase}_panel.json", dict(status="failed", reason=reason, flow=flow, inputs=inputs))
        raise ValueError(reason)
    if phase == "train":
        labels = _keyed(_read(root, "outputs/dataset_v2/snapshots/BQ_F0_r2/labels.parquet", inputs,
                             ["date", "symbol", "decision_at", "entry_at", "exit_at", "label_available_at", "valid", "ret"]))
        labels = labels[labels.date.isin(dates)].copy()
        t = dates.get_indexer(labels.date)
        for column in ("decision", "entry", "exit"):
            if not np.array_equal(_clock(labels[f"{column}_at"]), panel[f"{column}_ns"][t]):
                raise ValueError(f"label {column} clock differs from calendar")
        available = _clock(labels.label_available_at)
        labels["label_clock"] = available
        labels["supervised"] = (labels.valid.eq(True).to_numpy() & np.isfinite(labels.ret)
                                & (available != NAT) & (available >= panel["exit_ns"][t]) & (available < CUTOFF))
        labels["simple_return"] = np.expm1(labels.ret.where(labels.supervised))
        labels["supervised"] &= np.isfinite(labels.simple_return)
        panel["label_valid"] = _matrix(labels, "supervised", dates, symbols, False, bool)
        panel["label_available_ns"] = _matrix(labels, "label_clock", dates, symbols, NAT, np.int64)
        for side in ("L", "S"):
            panel[f"returns_{side}"] = _matrix(labels, "simple_return", dates, symbols)
        execution = _raw_execution(root, panel, inputs)
        panel.update(fill_L=execution["entry_buy"], fill_S=execution["entry_sell"],
                     close_L=~execution["exit_sell"], close_S=~execution["exit_buy"])
        panel["borrow_days"] = (panel["exit_ns"] - panel["entry_ns"]) / DAY_NS
    else:
        for side, prefix in (("L", "long"), ("S", "short")):
            panel[f"returns_{side}"] = _matrix(frame, f"{prefix}_r", dates, symbols)
            panel[f"fill_{side}"] = _matrix(frame, f"{prefix}_entry", dates, symbols, False, bool)
            panel[f"close_{side}"] = _matrix(frame, f"{prefix}_close", dates, symbols, True, bool)
        clocks = _clock(frame.label_available_at)
        frame["label_clock"] = clocks
        frame["valid"] = np.isfinite(frame.long_r) & np.isfinite(frame.short_r) & (clocks != NAT)
        panel["label_valid"] = _matrix(frame, "valid", dates, symbols, False, bool)
        panel["label_available_ns"] = _matrix(frame, "label_clock", dates, symbols, NAT, np.int64)
        bydate = frame[["date", "borrow_days"]].drop_duplicates().set_index("date")
        if bydate.index.has_duplicates:
            raise ValueError("ambiguous borrow days")
        panel["borrow_days"] = bydate.reindex(dates).borrow_days.to_numpy(np.float64)
    panel.update(_marks(root, panel, inputs))
    for side in ("L", "S"):
        if phase == "train":
            panel[f"window_starts_{side}"], flow[f"{side}_sixweek_flow"] = _windows(panel, side)
        else:
            panel[f"window_starts_{side}"] = np.empty(0, dtype=np.int64)
    flow.update(dates=len(dates), label_valid_stock_weeks=int(panel["label_valid"].sum()),
                missing_mark_stock_weeks=int(((panel["mark_mode"] == 1)[:, None] & ~panel["mark_valid"]).sum()))
    path = out / f"{phase}_panel.npz"
    def write(temporary):
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **panel)
    _atomic(path, write)
    _json(out / f"{phase}_panel.json", dict(status="complete", phase=phase, sha256=_sha(path),
          shapes={k: list(v.shape) for k, v in panel.items()}, flow=flow, inputs=inputs,
          clock="UTC int64 nanoseconds; decision accrual uses exact (decision-entry)/86400e9",
          mark="entry HFQ open to latest positive-volume close <= decision; quote must be >= entry; mode 0/2 has no partial mark",
          training_execution_differences=["No early historical stock locates; short roster uses past-amount top40% proxy",
              "Raw daily observed-close/board-band flags; no ST/IPO reference prices or first-session rejection evidence",
              "Exit-close proxy follows parent weekly semantics, not pending-share carry",
              "Training BQ labels use their original price-adjustment contract; no account-return clipping"] if phase == "train" else []))


def load_panel(out, phase):
    out = Path(out)
    receipt = json.loads((out / f"{phase}_panel.json").read_text(encoding="utf8"))
    path = out / f"{phase}_panel.npz"
    if receipt.get("status") != "complete" or _sha(path) != receipt["sha256"]:
        raise ValueError("panel incomplete or receipt hash mismatch")
    with np.load(path, allow_pickle=False) as source:
        return {k: source[k] for k in source.files}


def baseline_orders(root, phase, arm, symbols, dates):
    directory, _, sign = BASELINES[arm]
    path = _receipt_file(Path(root) / "outputs" / directory, f"{phase}_events.parquet")
    frame = pd.read_parquet(path, filters=[("arm", "=", arm)], columns=["date", "symbol", "side", "desired"])
    frame = _keyed(frame)
    dates, symbols = pd.DatetimeIndex(dates), pd.Index(symbols)
    if not frame.side.eq(sign).all() or not np.isfinite(frame.desired).all() or frame.desired.lt(0).any():
        raise ValueError("invalid original baseline targets")
    if not frame.date.isin(dates).all() or not frame.symbol.isin(symbols).all():
        raise ValueError("baseline targets outside registered dates/symbols")
    return _matrix(frame, "desired", dates, symbols, 0.)


def baseline_weeks(root, phase, arm):
    directory = Path(root) / "outputs" / BASELINES[arm][0]
    path = _receipt_file(directory, f"{phase}_weeks.parquet")
    frame = pd.read_parquet(path, filters=[("arm", "=", arm)])
    if frame.empty or frame.duplicated(["date", "fee"]).any() or set(frame.fee) != {10, 30}:
        raise ValueError("invalid original baseline weekly rows")
    return frame


def baseline_bridge(root, out, phase, panel):
    """Replay only the three existing baselines, never candidate targets."""
    if phase not in ("validation", "test"):
        raise ValueError("baseline bridge requires validation or test")
    dates = pd.DatetimeIndex(panel["dates"])
    fields = ("net", "gross_ret", "turnover", "trading_cost", "borrow_cost")
    rows, inputs, passed = [], {}, True
    for arm, (relative, side, sign) in BASELINES.items():
        original = baseline_weeks(root, phase, arm)
        targets = baseline_orders(root, phase, arm, panel["symbols"], dates)
        directory = Path(root) / "outputs" / relative
        for name in ("complete.json", f"{phase}_events.parquet", f"{phase}_weeks.parquet"):
            inputs[str(directory / name)] = _sha(directory / name)
        for fee, borrow in ((10, .0835), (30, .12)):
            reference = original[original.fee.eq(fee)].set_index("date").sort_index()
            if not reference.index.equals(dates):
                raise ValueError("baseline weekly date set differs from fixed panel")
            previous = np.zeros(len(panel["symbols"]), dtype=np.float64)
            actual = []
            for t in range(len(dates)):
                result = settle_numpy(previous, targets[t], panel[f"returns_{side}"][t], panel[f"fill_{side}"][t],
                                      sign, fee, borrow, panel["borrow_days"][t])
                actual.append([result[k] for k in fields])
                previous = result["next_previous"]
            error = np.abs(np.asarray(actual) - reference[list(fields)].to_numpy(np.float64))
            if not np.isfinite(error).all():
                raise ArithmeticError("nonfinite original baseline bridge")
            maxima = error.max(0)
            ok = bool((maxima <= 1e-10).all())
            passed &= ok
            rows.append(dict(arm=arm, fee=fee, weeks=len(dates), passed=ok,
                             maximum_absolute_error=dict(zip(fields, maxima.tolist()))))
    receipt = dict(phase=phase, passed=bool(passed), tolerance=1e-10, comparisons=rows, inputs=inputs,
                   scope="original frozen baseline intentions only; settlement never supplies Friday policy features")
    panel_path = Path(out) / f"{phase}_panel.npz"
    if panel_path.exists():
        receipt["panel_sha256"] = _sha(panel_path)
    _json(Path(out) / f"{phase}_baseline_bridge.json", receipt)
    if not passed:
        raise ArithmeticError("original baseline settlement bridge exceeds 1e-10")
    return receipt
