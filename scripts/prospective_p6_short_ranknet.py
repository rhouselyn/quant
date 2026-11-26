"""Sign P6 and settle its paired forward comparison with registered B0."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import prospective_short_ranknet as b0
from quant_mvp.financial_return import build_model, score_columns
from quant_mvp.financial_scoring import fuse_probability_epochs
from quant_mvp.hierarchy_engine import predict
from score_dataset_standard import financial_run_identity
from evaluate_dataset_three_year import score_pair


OUT = b0.ROOT / "outputs/p6_short_ranknet_prospective_v1"
LOCK = OUT / "rule_lock.json"
PARENT = b0.ROOT / "outputs/p4_p6_short_ranknet_v1"
PROTOCOL = b0.ROOT / "docs/research_20261121_p6_short_ranknet_prospective_protocol.md"
PILOT = b0.FIRST
FIRST = pd.Timestamp("2026-11-27")
ARMS = ("ORIGINAL", "ALWAYS_NEW", "FIRST_SHORT")


def verify():
    old = b0.verify()
    lock = b0.read(LOCK)
    assert all(b0.sha256(Path(p)) == h for p, h in lock["inputs"].items())
    assert lock["costs"] == old["costs"] and lock["bce"] == old["bce"]
    return lock


def freeze():
    if LOCK.is_file():
        verify()
        return
    old = b0.verify()
    marker, specs, selections = (PARENT / name for name in
                                 ("complete.json", "specs.json", "validation_locks.json"))
    complete = b0.read(marker)
    assert b0.read(PARENT / "state.json")["status"] == "complete"
    for path in (specs, selections):
        assert b0.sha256(path) == complete["files"][path.name]
    files = [Path(__file__).resolve(), b0.LOCK, PROTOCOL, marker, specs, selections]
    files += [b0.ROOT / "scripts" / f"{name}.py" for name in
              ("score_dataset_standard", "build_raw_ak2000", "complementary_books_live",
               "complementary_books_data", "run_backbone_complementarity")]
    files += [b0.ROOT / "src/quant_mvp" / f"{name}.py" for name in
              ("financial_return", "financial_scoring")]
    selected = b0.read(selections)
    members = {}
    for item in b0.read(specs):
        if item["family"] != "P6":
            continue
        seed, arm = item["seed"], item["arm"]
        run, path = Path(item["run"]), Path(item["lock"])
        assert b0.sha256(path) == selected[f"{seed}/{arm}"]
        saved = b0.read(path)
        cfg, prep = run / "config.yaml", run / "preprocessing.json"
        assert b0.sha256(cfg) == saved["config_sha256"]
        assert b0.sha256(prep) == saved["preprocessing_sha256"]
        financial_run_identity(run, b0.cfg_for(run), b0.read(prep))
        sides = ("long", "short") if arm == "P6" else ("short",)
        epochs = {side: saved[f"{side}_epochs"] for side in sides}
        weights = {str(e): run / f"epoch_{e}.pt" for e in sorted(set().union(*epochs.values()))}
        assert all(b0.sha256(p) == saved["checkpoint_sha256"][e] for e, p in weights.items())
        name = "ORIGINAL" if arm == "P6" else "ALWAYS_NEW"
        members[f"{seed}/{name}"] = dict(run=str(run), epochs=epochs,
                                       weights={e: str(p) for e, p in weights.items()})
        files.extend([path, cfg, prep, run / "distribution.json", *weights.values()])
    assert set(members) == {f"{seed}/{arm}" for seed in range(43, 47) for arm in ARMS[:2]}
    stamp = b0.clock()
    assert stamp < b0.schedule(FIRST)[0]
    b0.write(LOCK, dict(registered_at=stamp.isoformat(), first_date=str(FIRST.date()),
                       pilot=str(PILOT.date()), checkpoints=members, bce=old["bce"],
                       costs=old["costs"], arms=ARMS, phase_weeks=old["phase_weeks"],
                       inputs={str(p): b0.sha256(p) for p in files}))


def fused_scores(member, q1, day):
    run = Path(member["run"])
    cfg = b0.cfg_for(run)
    preprocessing = b0.read(run / "preprocessing.json")
    cfg.update(cache_path=str(q1 / "weekly.parquet"), market_path=str(q1 / "market_features.csv"),
               universe_path=str(q1 / "universe.csv"), scores_only=True, frozen_preprocessing=preprocessing)
    data = b0.arrays(cfg)
    idx = pd.DatetimeIndex(data[6]).get_loc(day)
    assert idx >= cfg["lookback"]
    model = build_model(cfg, data[8], data[9]).eval()
    scores = []
    for epoch, path in member["weights"].items():
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        frame = predict(model, data, cfg, idx, idx + 1, "cpu")
        frame.date = pd.to_datetime(frame.date)
        assert len(frame) == len(data[7]) and frame.date.eq(day).all()
        scores.append(frame[score_columns(frame)].assign(epoch=int(epoch)))
    joined = pd.concat(scores, ignore_index=True)
    return {side: fuse_probability_epochs(joined, epochs) for side, epochs in member["epochs"].items()}


def existing_b0(day):
    archive = b0.OUT / "signed" / f"{day.date()}.json"
    record = b0.read(archive)
    close, entry, exit_at = b0.schedule(day)
    assert record["date"] == str(day.date()) and record["lock_sha256"] == b0.sha256(b0.LOCK)
    assert close <= pd.Timestamp(record["signed_at"]) < entry
    assert pd.Timestamp(record["entry"]) == entry and pd.Timestamp(record["exit_at"]) == exit_at
    assert record["first_short"] == (record["prior_logit"] > 0 and record["logit"] <= 0)
    return archive, record


def sign(day, q1):
    lock = verify()
    q1 = q1.resolve()
    close, entry, exit_at = b0.schedule(day)
    registered = pd.Timestamp(lock["registered_at"])
    pilot = day == PILOT
    assert (pilot or day >= FIRST and registered < close) and max(registered, close) <= b0.clock() < entry
    out = OUT / ("pilot" if pilot else "signed") / f"{day.date()}.json"
    assert not out.exists(), out
    archive, reference = existing_b0(day)
    meta = b0.snapshot(q1)
    assert pd.Timestamp(meta["end_exclusive"]) == day.tz_localize(b0.TZ) + pd.Timedelta(days=1)
    manifest_sha = b0.sha256(q1 / "manifest.json")
    assert manifest_sha in reference["inputs"].values()
    for name in ("market_features.csv", "universe.csv"):
        assert b0.sha256(q1 / name) == meta["files"][name]
    panel = pd.read_parquet(q1 / "weekly.parquet", columns=["date", "symbol", "amount", "observed"],
                            filters=[("date", "==", day)])
    assert panel.symbol.nunique() == len(panel) == 580 and panel.observed.sum() >= 464
    short = b0.eligibility(panel[["date", "symbol"]], b0.read_short_snapshots(day + pd.Timedelta(days=1)))
    proxy = short.groupby("venue").agg(known=("eligibility_known", "sum"), eligible=("short_ok", "sum"),
                                       snapshot=("short_snapshot", "max")).reset_index()
    panel = panel.merge(short[["date", "symbol", "short_ok"]], on=["date", "symbol"], validate="one_to_one")
    plans = {}
    for seed in range(43, 47):
        original, new = (fused_scores(lock["checkpoints"][f"{seed}/{arm}"], q1, day) for arm in ARMS[:2])
        cases = {arm: b0.targets(score_pair(panel, original["long"], score["short"], panel))[day]
                 for arm, score in zip(ARMS[:2], (original, new))}
        assert cases["ORIGINAL"][0] == cases["ALWAYS_NEW"][0]
        assert all(len(long) == 20 and len(short) <= 10 for long, short in cases.values())
        cases["FIRST_SHORT"] = cases["ALWAYS_NEW" if reference["first_short"] else "ORIGINAL"]
        plans[str(seed)] = cases
    stamp = b0.clock()
    assert stamp < entry and not out.exists()
    b0.write(out, dict(date=str(day.date()), signed_at=stamp.isoformat(), decision_close=close.isoformat(),
                       entry=entry.isoformat(), exit_at=exit_at.isoformat(), lock_sha256=b0.sha256(LOCK),
                       b0_sha256=b0.sha256(archive), q1_sha256=manifest_sha, pilot=pilot, plans=plans,
                       short_proxy=proxy.assign(snapshot=proxy.snapshot.dt.strftime("%Y-%m-%d").fillna("")).to_dict("records"),
                       **{k: reference[k] for k in ("prior_date", "prior_logit", "logit", "first_short")}))
    print(out)


def settle(q1, tape, pilot):
    lock = verify()
    folder = OUT / ("pilot" if pilot else "signed")
    meta = b0.snapshot(q1)
    cutoff = min(pd.Timestamp(meta["end_exclusive"]), b0.clock())
    pairs = []
    for path in sorted(folder.glob("*.json")):
        record = b0.read(path)
        if pd.Timestamp(record["exit_at"]).normalize() + pd.Timedelta(hours=18) >= cutoff:
            break
        day = pd.Timestamp(record["date"])
        archive, ref = existing_b0(day)
        close, entry, exit_at = b0.schedule(day)
        assert record["lock_sha256"] == b0.sha256(LOCK) and record["b0_sha256"] == b0.sha256(archive)
        assert max(close, pd.Timestamp(lock["registered_at"])) <= pd.Timestamp(record["signed_at"]) < entry
        assert pd.Timestamp(record["entry"]) == entry and pd.Timestamp(record["exit_at"]) == exit_at
        assert record["pilot"] == pilot and (day == PILOT if pilot else day >= FIRST)
        pairs.append((record, ref))
    pairs = pairs[:lock["phase_weeks"]]
    assert pairs, "No common mature signed weeks"
    dates = pd.DatetimeIndex([p["date"] for p, _ in pairs])
    trading_days = pd.DatetimeIndex([pd.Timestamp(p[key]).tz_localize(None).normalize()
                                     for p, _ in pairs for key in ("entry", "exit_at")]).unique()
    opening = pd.read_parquet(tape, columns=["date"], filters=[("date", "in", list(trading_days))])
    assert set(trading_days) == set(pd.to_datetime(opening.date)), "Opening data do not cover every entry and exit"
    frame, schedule, _ = b0.phase_proxy(q1, meta, tape, tape.with_name("eligibility.parquet"), phase="test")
    schedule = schedule[schedule.date.between(dates[0], dates[-1])]
    np.testing.assert_array_equal(schedule.date, dates)
    for (record, ref), row in zip(pairs, schedule.itertuples()):
        assert pd.Timestamp(record["entry"]) == row.entry_at and pd.Timestamp(record["exit_at"]) == row.exit_at
        assert record["logit"] == ref["logit"] and record["first_short"] == ref["first_short"]
    shares = {d: float(p["logit"] > 0) for d, (p, _) in zip(dates, pairs)}
    weekly, results = [], []
    for family, index, names in (("P6", 0, ARMS), ("B0", 1, b0.ARMS)):
        for seed in range(43, 47):
            for name, arm in zip(names, ARMS):
                books = {d: pair[index]["plans"][str(seed)][name] for d, pair in zip(dates, pairs)}
                for fee, borrow in lock["costs"]:
                    case = dict(family=family, seed=seed, arm=arm, fee=fee)
                    w = b0.ledger(frame[frame.date.isin(dates)], schedule, books, shares, fee, borrow)
                    perf = b0.perf_summary(w.net)
                    weekly.append(w.assign(**case))
                    results.append(dict(**case, weeks=len(w), net_pct=100*perf["total"],
                                        mdd_pct=100*perf["max_drawdown"], mean_bp=1e4*w.net.mean()))
    week = pd.concat(weekly, ignore_index=True)
    assert len(week) == 48 * len(dates)
    np.testing.assert_allclose(week.net, week.gross_ret - week.trading_cost - week.borrow_cost, atol=1e-12, rtol=0)
    table = pd.DataFrame(results)
    out = OUT / ("pilot_settled" if pilot else f"settled_{dates[-1].date()}")
    out.mkdir(exist_ok=False)
    b0.parquet(out / "weekly.parquet", week)
    table.to_csv(out / "performance.csv", index=False)
    sessions = pd.DatetimeIndex(pd.read_parquet(b0.CALENDAR).trade_date)
    anchors = sessions.to_period("W-FRI").end_time.normalize().unique()
    missing = anchors[(anchors >= (PILOT if pilot else FIRST)) & (anchors < dates[0])]
    b0.write(out / "complete.json", dict(dates=[str(d.date()) for d in dates], weekly_rows=len(week),
                                        first_short=sum(p["first_short"] for p, _ in pairs),
                                        missing_days_from_start=[str(d.date()) for d in missing],
                                        q1_sha256=b0.sha256(q1 / "manifest.json"),
                                        tape_sha256=b0.sha256(tape), eligibility_sha256=b0.sha256(tape.with_name("eligibility.parquet")),
                                        files={name: b0.sha256(out / name) for name in ("weekly.parquet", "performance.csv")}))
    print(table.groupby(["family", "fee", "arm"])[["net_pct", "mdd_pct", "mean_bp"]].mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "sign", "settle"))
    parser.add_argument("--date", type=pd.Timestamp, default=FIRST)
    parser.add_argument("--q1", type=Path)
    parser.add_argument("--tape", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        freeze()
    elif args.stage == "sign" and args.q1:
        sign(args.date, args.q1)
    elif args.stage == "settle" and args.q1 and args.tape:
        settle(args.q1, args.tape, args.pilot)
    else:
        parser.error("sign requires --q1; settle requires --q1 and --tape")
