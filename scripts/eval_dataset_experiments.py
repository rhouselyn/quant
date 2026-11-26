"""Evaluate frozen dataset experiments with strictly aligned decision weeks."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from eval_weekly_architecture import BOOKS, fuse_epochs, fuse_seeds, pick_targets, replay
from r1111_common import paired_stats, perf_summary, sha256, write_json

WINDOWS = tuple(tuple(range(i, i + 3)) for i in range(1, 7))
MAIN_COST = (10, .0835)
PRESSURE_COSTS = ((30, .0835), (30, .12))
SCOPES = {"inner", "development", "historical_recheck", "forward_shadow"}
TZ = "Asia/Shanghai"


def local_time(values):
    """Interpret naive timestamps in the market timezone, not UTC."""
    if isinstance(values, (str, pd.Timestamp)):
        value = pd.Timestamp(values)
        return value.tz_localize(TZ) if value.tz is None else value.tz_convert(TZ)
    index = pd.DatetimeIndex(pd.to_datetime(values))
    return index.tz_localize(TZ) if index.tz is None else index.tz_convert(TZ)


def read_table(path):
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def dated(frame):
    frame = frame.copy()
    frame["date"] = local_time(frame.date).tz_localize(None).normalize()
    if frame.date.isna().any():
        raise ValueError("missing decision date")
    return frame


def book_frame(frame):
    book = dated(frame).sort_values("date").reset_index(drop=True)
    if book.empty or book.date.duplicated().any():
        raise ValueError("weekly ledger must have unique nonempty dates")
    if not np.isfinite(book.net).all() or book.net.le(-1).any():
        raise ValueError("weekly ledger has missing valuation or return <= -100%")
    return book


def assert_pair(candidate, control):
    if not candidate.date.equals(control.date):
        raise ValueError("candidate and control decision weeks differ")
    for field in ("decision_at", "entry_at", "exit_at"):
        if field in candidate or field in control:
            if field not in candidate or field not in control:
                raise ValueError(f"only one ledger declares {field}")
            a, b = (local_time(frame[field]) for frame in (candidate, control))
            if a.isna().any() or not a.equals(b):
                raise ValueError(f"candidate and control {field} differ or are incomplete")


def elapsed_days(book):
    if {"entry_at", "exit_at"} <= set(book):
        entries, exits = (local_time(book[k]) for k in ("entry_at", "exit_at"))
        if entries.isna().any() or exits.isna().any() or (exits <= entries).any():
            raise ValueError("invalid holding interval")
        if not entries[1:].equals(exits[:-1]):
            raise ValueError("weekly holding intervals must be continuous")
        return (exits[-1] - entries[0]).total_seconds() / 86400
    return None


def metrics(book):
    """Retain the existing weekly conventions, add elapsed-time CAGR when known."""
    result = perf_summary(book.net)
    days = elapsed_days(book)
    result.update(
        cagr=(math.expm1(np.log1p(book.net).sum() * 365.2425 / days)
              if days is not None else None),
        elapsed_days=days,
        mean_bps=float(book.net.mean() * 1e4),
    )
    for col in ("turnover", "trading_cost", "borrow_cost", "gross_ret", "long_w", "short_w",
                "fill_rate", "capacity", "residual_days"):
        if col in book:
            finite = book[col].replace([np.inf, -np.inf], np.nan)
            result[f"mean_{col}"] = finite.mean() if finite.notna().all() else None
    if "gross_ret" in book and np.isfinite(book.gross_ret).all() and book.gross_ret.gt(-1).all():
        result["gross_cagr"] = (math.expm1(np.log1p(book.gross_ret).sum() * 365.2425 / days)
                                if days is not None else None)
    return result


def compare_books(candidate, control):
    candidate, control = book_frame(candidate), book_frame(control)
    assert_pair(candidate, control)
    continuous = elapsed_days(candidate) is not None
    # Adjacent holding intervals remain adjacent across exchange holidays.
    statistics = paired_stats(candidate.net, control.net, dates=None if continuous else candidate.date)
    weekly = pd.DataFrame({"date": candidate.date, "candidate": candidate.net,
                           "control": control.net, "diff": candidate.net - control.net})
    for field in ("decision_at", "entry_at", "exit_at"):
        if field in candidate:
            weekly[field] = candidate[field]
    if "label_available_at" in candidate and "label_available_at" in control:
        a, b = (local_time(frame.label_available_at) for frame in (candidate, control))
        weekly["return_available_at"] = pd.Series(a).where(a >= b, b).where(a.notna() & b.notna())
    for side, book in (("candidate", candidate), ("control", control)):
        for field in ("gross_ret", "trading_cost", "borrow_cost", "turnover", "long_w", "short_w"):
            if field in book:
                weekly[f"{side}_{field}"] = book[field]
    return {
        "candidate": metrics(candidate), "control": metrics(control), "paired": statistics,
        "n_effective_weeks": len(weekly), "ci_unit": "weekly return, decimal",
        "bootstrap_calendar": "adjacent holding intervals" if continuous else "calendar-week blocks",
    }, weekly


def yearly(weekly):
    rows = []
    groupings = {"decision_year": weekly.date.dt.year}
    if "exit_at" in weekly:
        groupings["exit_year"] = local_time(weekly.exit_at).year
    for basis, values in groupings.items():
        for year, group in weekly.groupby(values):
            rows.append({
                "basis": basis, "year": year, "weeks": len(group),
                "candidate_total": np.prod(1 + group.candidate) - 1,
                "control_total": np.prod(1 + group.control) - 1,
                "mean_diff_bps": group["diff"].mean() * 1e4,
            })
    return pd.DataFrame(rows)


def align_factors(weekly, factors, columns):
    factors = dated(factors).sort_values("date").reset_index(drop=True)
    if factors.date.duplicated().any() or not factors.date.equals(weekly.date):
        raise ValueError("factor and ledger decision weeks must match exactly")
    for name in ("entry_at", "exit_at"):
        if name not in weekly or name not in factors:
            raise ValueError("factor data requires the same holding interval as the ledger")
        t = local_time(factors[name])
        if t.isna().any() or not t.equals(local_time(weekly[name])):
            raise ValueError(f"factor and ledger {name} differ")
    if not np.isfinite(factors[columns].to_numpy(float)).all():
        raise ValueError("factor data is incomplete on the common holding calendar")
    return factors


def factor_attribution(weekly, factors, factor_names):
    try:
        factors = align_factors(weekly, factors, ["cash", *factor_names])
    except (ValueError, KeyError) as exc:
        return {"status": "NA", "reason": str(exc)}
    values = factors[["cash", *factor_names]].to_numpy(float)
    if len(values) < max(26, len(factor_names) + 2):
        return {"status": "NA", "reason": "insufficient matched, finite factor weeks",
                "matched_weeks": len(values)}
    x = np.column_stack((np.ones(len(values)), values[:, 1:]))
    fits = {}
    for col in ("candidate", "control", "diff"):
        y = weekly[col].to_numpy()
        if col != "diff":
            y = y - values[:, 0]
        beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        if rank != x.shape[1]:
            return {"status": "NA", "reason": "rank-deficient factor design"}
        fits[col] = {"alpha_weekly_bps": beta[0] * 1e4,
                     "betas": dict(zip(factor_names, beta[1:].tolist()))}
    return {"status": "conditional_ex_post", "matched_weeks": len(values), "omitted_weeks": 0, "fits": fits}


def rolling_market_beta(weekly, factors, *, window=104, minimum=52):
    """Use only returns and factor observations released before each decision."""
    if "available_at" not in factors or "decision_at" not in weekly:
        raise ValueError("rolling beta requires market/cash releases and decision/exit times")
    factors = align_factors(weekly, factors, ["cash", "market"])
    market = factors.market.to_numpy(float)
    cash = factors.cash.to_numpy(float)
    known = local_time(factors.available_at)
    portfolio_known = local_time(weekly.return_available_at)
    exits, decisions = (local_time(weekly[key]) for key in ("exit_at", "decision_at"))
    if known.isna().any() or portfolio_known.isna().any() or (known < exits).any() or (portfolio_known < exits).any():
        raise ValueError("factor and portfolio returns need availability times on or after exit")
    outputs = weekly[["date", "decision_at"]].copy()
    for key in ("candidate", "control"):
        response = weekly[key].to_numpy(float) - cash
        beta, weeks = [], []
        finite = np.isfinite(market) & np.isfinite(response)
        for at in decisions:
            ix = np.flatnonzero(finite & (known < at) & (portfolio_known < at) & (exits < at))[-window:]
            weeks.append(len(ix))
            x = market[ix]
            centered = x - x.mean() if len(x) else x
            variance = centered @ centered
            beta.append(centered @ response[ix] / variance
                        if len(ix) >= minimum and variance > 1e-12 else np.nan)
        outputs[f"{key}_market_beta"] = beta
        outputs[f"{key}_fit_weeks"] = weeks
    return outputs


def screening(main, stress, data_passed, max_other_loss_pp=0., max_mean_loss_bps=0.):
    """Return a budget decision. Independent confirmation is a different gate."""
    a, b = (main[x] for x in ("candidate", "control"))
    if not data_passed or not stress or a["cagr"] is None or b["cagr"] is None:
        return {"status": "INCOMPLETE", "reason": "data gate, pressure, or holding intervals missing"}
    mean_delta = main["paired"]["mean_bps"]
    cagr_delta_pp = (a["cagr"] - b["cagr"]) * 100
    mdd_delta_pp = (a["max_drawdown"] - b["max_drawdown"]) * 100
    keep = ((mean_delta > 0 or cagr_delta_pp > 0) and mean_delta >= -max_mean_loss_bps
            and cagr_delta_pp >= -max_other_loss_pp and mdd_delta_pp <= 2
            and all(s["paired"]["mean_bps"] >= 0 for s in stress))
    return {"status": "KEEP_RESEARCH" if keep else "STOP", "screen_passed": keep,
            "mean_delta_bps": mean_delta, "cagr_delta_pp": cagr_delta_pp, "mdd_delta_pp": mdd_delta_pp,
            "stress_mean_bps": [s["paired"]["mean_bps"] for s in stress]}


def selection_dates(calendar, start, cutoff, require_two_venues):
    calendar = dated(calendar).sort_values("date")
    if calendar.date.duplicated().any():
        raise ValueError("selection calendar has duplicate dates")
    decision = local_time(calendar.decision_at)
    labels = local_time(calendar.label_available_at)
    if not decision.dropna().is_monotonic_increasing or decision.dropna().has_duplicates:
        raise ValueError("decision times must be ordered and unique")
    included = ((decision >= local_time(start)) & (decision < local_time(cutoff))
                & (labels > decision) & (labels < local_time(cutoff)))
    if require_two_venues:
        flags = calendar.two_venue_short
        if not pd.api.types.is_bool_dtype(flags):
            raise ValueError("two_venue_short must be a Boolean eligibility record")
        included &= flags.fillna(False).to_numpy(dtype=bool)
    return pd.DatetimeIndex(calendar.date[included])


def select_window(scores, calendar, replay_book, *, start, cutoff, leg, fixed):
    """The replay callable receives one fused score frame, dates, and L20/S10."""
    if leg not in {"L20", "S10"} or tuple(fixed) not in WINDOWS:
        raise ValueError("expected L20/S10 and a registered consecutive 3-epoch window")
    days = selection_dates(calendar, start, cutoff, leg == "S10")
    record = {"leg": leg, "eligible_weeks": len(days), "selection_at": str(local_time(cutoff)),
              "dates": [d.date().isoformat() for d in days], "fixed": list(fixed)}
    if len(days) < 80:
        return dict(record, epochs=list(fixed), reason="fewer_than_80_eligible_weeks")
    scores = dated(scores)
    scores = scores.loc[scores.date.isin(days)]
    if scores.duplicated(["date", "symbol", "epoch"]).any() or set(scores.epoch) != set(range(1, 9)):
        raise ValueError("selection requires unique scores for all eight epochs")
    groups = scores.groupby(["date", "symbol"]).score.agg(["size", "count"])
    if (not groups["size"].eq(8).all() or not groups["count"].isin([0, 8]).all()
            or np.isinf(scores.score).any()):
        raise ValueError("epoch coverage differs")
    finite_dates = set(scores.loc[scores.score.notna(), "date"])
    if finite_dates != set(days):
        raise ValueError("missing finite inner scores for eligible weeks")
    results = []
    common = None
    for epochs in WINDOWS:
        book = book_frame(replay_book(fuse_epochs(scores, epochs), days, leg))
        if not pd.DatetimeIndex(book.date).equals(days):
            raise ValueError("epoch replay changed its date scope")
        if common is None:
            common = book
        else:
            assert_pair(book, common)
        if not np.isfinite(book.turnover).all():
            raise ValueError("epoch replay missing turnover")
        results.append({"epochs": list(epochs), "net_sharpe": perf_summary(book.net)["sharpe"],
                        "turnover": float(book.turnover.mean())})
    best = max(row["net_sharpe"] for row in results)
    tied = [row for row in results if best - row["net_sharpe"] <= 1e-8]
    winner = min(tied, key=lambda row: (row["turnover"], row["epochs"]))
    return dict(record, epochs=winner["epochs"], reason="max_inner_net_sharpe", candidates=results)


def fuse_locked(members, windows):
    frames = [fuse_epochs(dated(members[seed]), windows[seed]) for seed in sorted(windows)]
    if not frames:
        raise ValueError("no seed members")
    return fuse_seeds(frames) if len(frames) > 1 else frames[0]


def frozen_baskets(scores_long, scores_short, universe, days, *, book=BOOKS["LS50"]):
    """Use the same selection function for static and dynamic budgets."""
    key = ["date", "symbol"]
    a = dated(scores_long)[[*key, "score"]].rename(columns={"score": "score_long"})
    b = dated(scores_short)[[*key, "score"]].rename(columns={"score": "score_short"})
    source = dated(universe)[[*key, "amount", "short_ok"]]
    source = source.loc[source.date.isin(days)].merge(a, on=key, how="left", validate="one_to_one")
    source = source.merge(b, on=key, how="left", validate="one_to_one")
    if not pd.api.types.is_bool_dtype(source.short_ok) or source.short_ok.isna().any():
        raise ValueError("short eligibility must be explicit")
    if book[0] and book[1] and not np.array_equal(np.isfinite(source.score_long), np.isfinite(source.score_short)):
        raise ValueError("long/short masks differ and would change the jointly selected basket")
    by_date = {day: group for day, group in source.groupby("date")}
    if set(by_date) != set(days):
        raise ValueError("incomplete frozen universe")
    rows = []
    for day in days:
        targets = pick_targets(by_date[day], *book)
        # A zero-weight row retains a cash-only decision for continuous replay.
        rows.extend((day, symbol, side, weight) for (side, symbol), weight in targets.items())
        if not targets:
            rows.append((day, by_date[day].symbol.iloc[0], 0, 0.))
    return pd.DataFrame(rows, columns=["date", "symbol", "side", "base_weight"])


def signed_targets(baskets, shares):
    if not shares.index.is_unique or not np.isfinite(shares).all() or not shares.between(0, 1).all():
        raise ValueError("expected a finite long share for each decision")
    decisions = baskets.copy()
    long = decisions.date.map(shares)
    if long.isna().any():
        raise ValueError("missing long share")
    scale = np.where(decisions.side > 0, long, 1 - long)
    decisions["weight"] = decisions.side * decisions.base_weight * scale
    return decisions.drop(columns=["side", "base_weight"])


def json_values(obj):
    if isinstance(obj, dict):
        return {key: json_values(value) for key, value in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [json_values(value) for value in obj]
    if isinstance(obj, (float, np.floating)) and not math.isfinite(obj):
        return None
    return obj


def publish(out, write):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        stage = Path(work) / "report"
        stage.mkdir()
        write(stage)
        stage.rename(out)


def run_compare(args):
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    required = {"statistic_scope", "evidence_level", "cost_schema", "capital",
                "borrow_mode", "epoch_windows"}
    if not required <= set(protocol) or protocol["statistic_scope"] not in SCOPES:
        raise ValueError(f"protocol needs {sorted(required)}")
    candidate, control = read_table(args.candidate), read_table(args.control)
    main, weekly = compare_books(candidate, control)
    factor_data = read_table(args.factors) if args.factors else None
    factors = (factor_attribution(weekly, factor_data, protocol["factor_names"])
               if factor_data is not None else {"status": "NA", "reason": "no frozen factor input supplied"})
    beta = None
    if (factors["status"] == "conditional_ex_post" and {"market", "available_at"} <= set(factor_data)
            and {"decision_at", "exit_at", "return_available_at"} <= set(weekly)):
        try:
            beta = rolling_market_beta(weekly, factor_data)
            factors["rolling_market_beta"] = {"window": 104, "minimum": 52, "artifact": "rolling_beta.parquet"}
        except ValueError as exc:
            factors["rolling_market_beta"] = {"status": "NA", "reason": str(exc)}
    else:
        factors["rolling_market_beta"] = {"status": "NA", "reason": "market releases or timing absent"}
    inputs = [args.candidate, args.control, args.protocol]
    stress = []
    pressure_valued = True
    for a, b in args.stress:
        pair = (read_table(a), read_table(b))
        stress_result, stress_weekly = compare_books(*pair)
        assert_pair(weekly, stress_weekly)
        pressure_valued &= all("valuation_ok" in frame and frame.valuation_ok.eq(True).all() for frame in pair)
        stress.append(stress_result)
        inputs += [a, b]
    if args.factors:
        inputs.append(args.factors)
    valued = all("valuation_ok" in frame and frame.valuation_ok.eq(True).all()
                 for frame in (candidate, control))
    data_passed = protocol.get("data_passed") is True and valued and pressure_valued
    decision = screening(main, stress, data_passed,
                         protocol.get("max_other_loss_pp", 0.), protocol.get("max_mean_loss_bps", 0.))
    files = {str(path.resolve()): sha256(path) for path in inputs}

    def save(stage):
        write_json(stage / "manifest.json", {"input_hashes": files, "protocol": protocol})
        write_json(stage / "metrics.json", json_values(dict(protocol, **main, stress=stress)))
        write_json(stage / "factor_attribution.json", json_values(factors))
        write_json(stage / "decision.json", json_values(decision))
        write_json(stage / "coverage.json", {
            "n_effective_weeks": len(weekly), "first": str(weekly.date.iloc[0]),
            "last": str(weekly.date.iloc[-1]), "dates_dropped": 0,
        })
        weekly.to_parquet(stage / "weekly.parquet", index=False)
        yearly(weekly).to_csv(stage / "yearly.csv", index=False)
        if beta is not None:
            beta.to_parquet(stage / "rolling_beta.parquet", index=False)

    publish(args.out, save)
    print(json.dumps(json_values(decision), ensure_ascii=False), flush=True)


def run_select(args):
    split = json.loads(args.split.read_text(encoding="utf-8"))
    inputs = [args.split, args.scores, Path(split["calendar"])]
    calendar = read_table(inputs[-1])
    evidence = split["evidence_level"]
    cost, borrow = MAIN_COST
    if split["replay_mode"] == "legacy_proxy":
        inputs.append(Path(split["proxy"]))
        proxy = dated(read_table(inputs[-1]))

        def replay_book(fused, days, leg):
            source = proxy.loc[proxy.date.isin(days)].merge(
                fused.rename(columns={"score": "score_long"}),
                on=["date", "symbol"], how="left", validate="one_to_one")
            source["score_short"] = source.score_long
            return replay(source, days, BOOKS[leg], cost_bps=cost, borrow_ann=borrow)[0]

    elif split["replay_mode"] == "daily_ledger":
        from quant_mvp.dataset_ledger import replay as replay_daily

        paths = [Path(split[key]) for key in ("sessions", "quotes", "universe")]
        sessions, quotes, universe = map(read_table, paths)
        inputs += paths
        actions = None
        if split.get("actions"):
            inputs.append(Path(split["actions"]))
            actions = read_table(inputs[-1])

        def replay_book(fused, days, leg):
            ln, sn = BOOKS[leg][:2]
            baskets = frozen_baskets(fused, fused, universe, days, book=(ln, sn, 1., 1.))
            share = pd.Series(float(ln > 0), index=days)
            schedule = dated(calendar)[["date", "decision_at", "entry_at", "exit_at"]]
            decisions = signed_targets(baskets, share).merge(schedule, on="date", validate="many_to_one")
            return replay_daily(sessions.trade_date, quotes, decisions,
                                actions=actions, capital=split["capital"], fee_bps=cost,
                                annual_borrow=borrow)["weekly"]
    else:
        raise ValueError("unknown replay mode")
    result = select_window(read_table(args.scores), calendar, replay_book,
                           start=split["inner_start"], cutoff=split["selection_at"],
                           leg=split["leg"], fixed=split["fixed"])
    result.update(seed=split["seed"], statistic_scope="inner", evidence_level=evidence,
                  cost_bps=cost, borrow_annual=borrow,
                  input_hashes={str(path.resolve()): sha256(path) for path in inputs})
    publish(args.out, lambda stage: write_json(stage / "selection.json", result))
    print(f"selected {result['epochs']} on {result['eligible_weeks']} eligible weeks", flush=True)


def legacy_windows(out):
    """Recompute the chronological selection rule on the frozen 580-name proxy."""
    from followup_combo_controls import both_markets, proxy_and_days
    from followup_replay_baselines import CS_WIN3, DEV_CUT, RUNS, SESSIONS, WINDOWS as B0_FIXED

    sessions = pd.read_parquet(SESSIONS)
    directory = RUNS / "dev_data"
    proxy, days = proxy_and_days(directory, sessions, DEV_CUT)
    starts = pd.Timestamp("2018-01-01")
    cutoff = pd.Timestamp("2020-01-01")
    calendar = proxy.groupby("date", as_index=False).agg(exit_week=("exit_week", "first"))
    calendar = calendar.loc[calendar.date.isin(days)]
    calendar["decision_at"] = calendar.date + pd.Timedelta(hours=18)
    calendar["label_available_at"] = calendar.exit_week + pd.Timedelta(hours=18)
    calendar["two_venue_short"] = calendar.date.isin(both_markets(proxy, days))

    def replay_book(fused, selected, leg):
        frame = proxy.loc[proxy.date.isin(selected)].merge(
            fused.rename(columns={"score": "score_long"}),
            on=["date", "symbol"], how="left", validate="one_to_one")
        frame["score_short"] = frame.score_long
        return replay(frame, selected, BOOKS[leg], cost_bps=MAIN_COST[0], borrow_ann=MAIN_COST[1])[0]

    results, paths = {}, [SESSIONS, directory / "weekly.parquet"]
    for seed, b0 in B0_FIXED.items():
        for arm, legs, fixed in (("B0", ["L20"], b0), ("CS", ["L20", "S10"], CS_WIN3)):
            score_path = RUNS / "runs" / f"{arm}_s{seed}" / "dev_scores.parquet"
            paths.append(score_path)
            scores = pd.read_parquet(score_path, filters=[("date", "<", "2020-01-01")])
            for leg in legs:
                result = select_window(scores, calendar, replay_book, start=starts, cutoff=cutoff,
                                       leg=leg, fixed=fixed)
                results[f"{arm}/{seed}/{leg}"] = result
    result = {"statistic_scope": "inner", "evidence_level": "legacy_weekly_execution_proxy",
              "classification": "already_read_research",
              "fallback_note": "CS [4,5,6] is the registered research reference and was previously chosen on 2020; "
                               "these fallbacks do not qualify as a CS parent lock for 2020-start AL1.",
              "results": results, "inputs": {str(path): sha256(path) for path in paths}}
    publish(out, lambda stage: write_json(stage / "selection.json", result))
    for key, entry in results.items():
        print(key, entry["eligible_weeks"], entry["epochs"], entry["reason"], flush=True)


def index_factors(index, weekly):
    prices = dated(index).set_index("date", verify_integrity=True).open
    if not np.isfinite(prices).all() or not prices.gt(0).all():
        raise ValueError("index has invalid opening prices")
    result = weekly[["date", "entry_at", "exit_at"]].copy()
    keys = [local_time(result[k]).tz_localize(None).normalize() for k in ("entry_at", "exit_at")]
    entry, exit_ = [prices.reindex(k).to_numpy() for k in keys]
    if not np.isfinite(entry).all() or not np.isfinite(exit_).all():
        raise ValueError("index opening prices do not cover all exact holding boundaries")
    result["market"] = exit_ / entry - 1
    result["cash"] = 0.
    result["available_at"] = (keys[1] + pd.Timedelta(hours=18)).tz_localize(TZ)
    return result


def index_diagnostic(weekly_path, out):
    """Download one original index history and align its opens to the proxy ledger."""
    import akshare
    import requests

    symbol = "sh000300"
    # Freeze the original response before decoding using the installed AKShare provider logic.
    get = akshare.stock_zh_index_daily.__globals__
    url = get["zh_sina_index_stock_hist_url"].format(symbol)
    response = requests.get(url, params={"d": "2020_2_4"}, timeout=20)
    response.raise_for_status()
    captured = pd.Timestamp.now(tz=TZ).isoformat()
    script = response.content.decode("ascii").partition("=")[2].partition(";")[0].strip()
    payload = json.loads(script)
    if not isinstance(payload, str) or len(payload) < 100:
        raise ValueError("provider did not return a valid encoded index history")
    decoder = get["py_mini_racer"].MiniRacer()
    decoder.eval(get["hk_js_decode"])
    index = pd.DataFrame(decoder.call("d", payload))
    index = dated(index)
    index["open"] = pd.to_numeric(index.open, errors="raise")
    weekly = dated(read_table(weekly_path)).sort_values("date").reset_index(drop=True)
    factors = index_factors(index, weekly)
    report = factor_attribution(weekly, factors, ["market"])
    report["evidence_level"] = "execution_proxy_and_latest_history_index"
    report["statistic_scope"] = "historical_recheck"
    report["index"] = "CSI 300 price index (000300)"
    report["source_methodology"] = (
        "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/"
        "000300_Index_Methodology_cn.pdf")
    report["interpretation"] = [
        "Same opening sessions, descriptive one-factor exposure with zero cash return.",
        "Sina response captured now; no historical provider vintage.",
        "Index prices are a benchmark, with no benchmark trades, distributions, or costs.",
        "Underlying book values include unresolved company actions and hypothetical locates.",
        "The regression intercept is conditional on the price-index specification.",
    ]
    # An OLS beta on fixed historical rows is useful; missing valuations prevent a causal beta series.
    report["rolling"] = {"status": "NA", "reason": "portfolio return availability is incomplete"}

    def save(stage):
        raw = stage / "sina_sh000300_response.js"
        raw.write_bytes(response.content)
        index.to_parquet(stage / "sina_sh000300_daily.parquet", index=False)
        factors.to_parquet(stage / "factors.parquet", index=False)
        write_json(stage / "source.json", {
            "retrieved_at": captured, "url": response.url, "provider": "Sina Finance",
            "akshare_decoder_version": akshare.__version__, "http_status": response.status_code,
            "raw_sha256": sha256(raw), "weekly_sha256": sha256(weekly_path), "rows": len(index),
            "first": str(index.date.min().date()), "last": str(index.date.max().date()),
            "evidence_level": "latest_history",
        })
        write_json(stage / "factor_attribution.json", json_values(report))

    publish(out, save)
    print(json.dumps(json_values(report), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cmp = commands.add_parser("compare")
    for key in ("candidate", "control", "protocol", "out"):
        cmp.add_argument(f"--{key}", required=True, type=Path)
    cmp.add_argument("--stress", nargs=2, type=Path, action="append", default=[])
    cmp.add_argument("--factors", type=Path)
    sel = commands.add_parser("select")
    for key in ("scores", "split", "out"):
        sel.add_argument(f"--{key}", required=True, type=Path)
    old = commands.add_parser("legacy-windows")
    old.add_argument("--out", required=True, type=Path)
    index = commands.add_parser("index-diagnostic")
    index.add_argument("--weekly", required=True, type=Path)
    index.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "legacy-windows":
        legacy_windows(args.out)
    elif args.command == "index-diagnostic":
        index_diagnostic(args.weekly, args.out)
    else:
        (run_compare if args.command == "compare" else run_select)(args)


if __name__ == "__main__":
    main()
