"""Lock, sign and settle a forward-only short RankNet comparison."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from attention_followup import LegPool
from build_dataset_replay_inputs import eligibility
from complementary_books_data import ROOT, TZ, cfg_for, parquet, read, sha256, write
from complementary_books_report import ledger
from complementary_books_live import CALENDAR, schedule
from directional_2018_experiment import groups_for
from directional_three_seed import standard_scores, stock_inputs
from evaluate_dataset_three_year import phase_proxy, snapshot
from eval_weekly_architecture import fuse_epochs, read_short_snapshots
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch
from r1111_common import perf_summary
from run_backbone_complementarity import FEES, OLD, targets


OUT = ROOT / "outputs/backbone_short_ranknet_prospective_v1"
ORIGINAL_LOCK = OUT / "rule_lock.json"
LOCK = OUT / "rule_lock_v2.json"
PROTOCOL = ROOT / "docs/research_20261120_short_ranknet_prospective_protocol.md"
FIRST = pd.Timestamp("2026-11-20")
ARMS = ("B0", "SHORT_ONLY", "FIRST_SHORT")
BCE = ROOT / "outputs/bce_final_audit_v1"


def clock():
    return pd.Timestamp.now(tz=TZ)


def calendar_identity(through=None):
    dates = pd.DatetimeIndex(pd.read_parquet(CALENDAR).trade_date)
    assert dates.is_unique and dates.is_monotonic_increasing
    if through is not None:
        dates = dates[dates <= pd.Timestamp(through)]
    text = "\n".join(dates.strftime("%Y-%m-%d"))
    return dict(through=str(dates[-1].date()), sha256=hashlib.sha256(text.encode()).hexdigest())


def members():
    runs = {}
    for batch, group in (("backbone_ranknet_seeds_v1", "B0"), ("backbone_short_ranknet_v1", "SHORT_ONLY")):
        folder = ROOT / "outputs" / batch
        specs = folder / "specs.json"
        complete = read(folder / "complete.json")
        hashes = complete["input_hashes"] if group == "B0" else complete["files"]
        assert sha256(specs) == hashes["specs.json"]
        locks = folder / "validation_locks.json"
        assert sha256(locks) == hashes[locks.name]
        for item in read(specs):
            if item["arm"] != group:
                continue
            seed, run, lock = item["seed"], Path(item["run"]), Path(item["lock"])
            key = f"{seed}/{group}" if group == "B0" else str(seed)
            assert sha256(lock) == read(locks)[key]
            doc = read(lock)
            assert doc["config_sha256"] == sha256(run / "config.yaml")
            assert doc["preprocessing_sha256"] == sha256(run / "preprocessing.json")
            sides = ("long", "short") if group == "B0" else ("short",)
            epochs = dict((side, doc[f"{side}_epochs"]) for side in sides)
            states = {str(run / f"epoch_{e}.pt"): doc["checkpoint_sha256"][str(e)]
                      for e in {e for v in epochs.values() for e in v}}
            assert all(sha256(Path(p)) == h for p, h in states.items())
            runs[f"{seed}/{group}"] = dict(run=str(run), lock=str(lock), epochs=epochs, weights=states)
    assert len(runs) == 8
    return runs


@torch.inference_mode()
def forward(run, directory, days, weights):
    original = cfg_for(run)
    before = read(run / "preprocessing.json")
    cfg = dict(original)
    if directory is not None:
        cfg.update(cache_path=str(directory / "weekly.parquet"), market_path=str(directory / "market_features.csv"),
                   universe_path=str(directory / "universe.csv"), scores_only=True, frozen_preprocessing=before)
    data = arrays(cfg)
    for field in ("symbols", "feature_names", "market_names", "industry_ids"):
        assert data[9][field] == before[field], (run, field)
    for field in ("feature_mean", "feature_std", "market_mean", "market_std"):
        np.testing.assert_allclose(data[9][field], before[field], rtol=1e-7, atol=1e-8, err_msg=f"{run}: {field}")
    idx = pd.DatetimeIndex(data[6]).get_indexer(days)
    assert (idx >= cfg["lookback"]).all()
    model = HierarchicalRanker(cfg, data[8]).eval()
    batch = make_batch(data, idx.tolist(), cfg, "cpu")
    for path in weights:
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        _, z, score, _ = model(*batch)
        yield data[7], data[4][idx], z.numpy(), score.numpy()


def bce_logits(directory, days, bce):
    encoded = [next(forward(Path(m["run"]), directory, days, (m["weights"],))) for m in bce]
    symbols, available, *_ = encoded[0]
    for items in encoded:
        assert list(items[0]) == list(symbols)
    group_input = dict(symbols=np.asarray(symbols), available=available,
                       score=np.mean([standard_scores(s, available) for _, _, _, s in encoded], axis=0))
    baskets = [(a[:40], b[:10]) for a, b in groups_for(group_input, days)]
    assert all((len(a), len(b)) == (40, 10) for a, b in baskets)
    predictions = []
    for params, (_, _, z, _) in zip(bce, encoded):
        head = LegPool(False).eval()
        weights = torch.load(params["head"], map_location="cpu", weights_only=True)
        head.load_state_dict(weights["state"])
        x = torch.from_numpy(np.stack([stock_inputs(z, i, g)[2] for i, g in enumerate(baskets)]))
        with torch.inference_mode():
            predictions.append(head((x-weights["mu"])/weights["sd"])[:, 0].numpy())
    return pd.Series(np.mean(predictions, axis=0), index=days)


def freeze():
    if LOCK.exists():
        verify()
        return
    previous = read(ORIGINAL_LOCK) if ORIGINAL_LOCK.is_file() else None
    assert not list((OUT / "signed").glob("*.json"))
    bce, files = [], [PROTOCOL, Path(__file__), OLD]
    if previous is not None:
        assert sha256(CALENDAR) == previous["inputs"][str(CALENDAR)]
        files.append(ORIGINAL_LOCK)
    old_assets = read(BCE / "final_inputs.json")
    for seed, suffix in ((42, ""), (43, "_s43"), (44, "_s44")):
        run = ROOT / "outputs" / f"abl2000_base{suffix}"
        head = ROOT / "outputs/bce_resample_low_grid_v1" / f"fixed_5_{seed}.pt"
        for p in (run / "config.yaml", run / "best.pt", head):
            assert sha256(p) == old_assets[str(p)]
        files += [head, run / "best.pt", run / "config.yaml", run / "preprocessing.json"]
        bce.append(dict(seed=seed, run=str(run), weights=str(run / "best.pt"), head=str(head)))
    book = members()
    for m in book.values():
        files += [Path(m["lock"]), Path(m["run"]) / "config.yaml", Path(m["run"]) / "preprocessing.json", *map(Path, m["weights"])]
    for name in ("attention_followup", "directional_2018_experiment", "directional_three_seed", "skipfill_short",
                 "eval_weekly_architecture", "complementary_books_report", "evaluate_dataset_three_year",
                 "prepare_hierarchy_580_mon", "build_dataset_snapshot", "build_dataset_replay_inputs"):
        files.append(ROOT / "scripts" / f"{name}.py")
    files += [ROOT / "src/quant_mvp" / f"{n}.py" for n in ("hierarchy", "model", "hierarchy_engine", "hierarchy_data", "data")]
    days = pd.DatetimeIndex(["2026-10-09"])
    ref = pd.read_csv(OLD, parse_dates=["date"]).set_index("date").loc[days, "fixed_5"]
    actual = bce_logits(None, days, bce)
    np.testing.assert_allclose(actual, ref, atol=2e-5, rtol=0)
    np.testing.assert_array_equal(actual.gt(0), ref.gt(0))
    assert clock() < schedule(FIRST)[0]
    stamp = clock().isoformat()
    if previous is not None:
        assert previous["checkpoints"] == book and previous["bce"] == bce
    write(LOCK, dict(registered_at=previous["registered_at"] if previous is not None else stamp,
                     revised_at=stamp, calendar=calendar_identity(),
                     first_date=str(FIRST.date()), checkpoints=book, bce=bce,
                     arms=ARMS, costs=FEES, phase_weeks=26, rule="long->short only; otherwise B0; common BCE fixed_5",
                     check=dict(date=str(days[0].date()), logit=float(actual.iloc[0]), original=float(ref.iloc[0])),
                     inputs={str(p): sha256(p) for p in files}))
    print(LOCK, flush=True)


def verify():
    lock = read(LOCK)
    assert all(sha256(Path(p)) == h for p, h in lock["inputs"].items())
    assert calendar_identity(lock["calendar"]["through"]) == lock["calendar"]
    return lock


def sign(day, q1, legacy):
    lock = verify()
    close, entry, exit_at = schedule(day)
    assert day >= FIRST and pd.Timestamp(lock["registered_at"]) < close <= clock() < entry
    assert not (OUT / "signed" / f"{day.date()}.json").exists()
    previous = pd.DatetimeIndex(pd.read_parquet(CALENDAR).trade_date)
    previous = previous[previous < day - pd.Timedelta(days=6)][-1].to_period("W-FRI").end_time.normalize()
    days = pd.DatetimeIndex([previous, day])
    q1_manifest = snapshot(q1)
    assert pd.Timestamp(q1_manifest["end_exclusive"]) == day.tz_localize(TZ) + pd.Timedelta(days=1)
    panel = pd.read_parquet(q1 / "weekly.parquet", columns=["date", "symbol", "amount", "observed"])
    panel = panel[panel.date.eq(day)]
    assert len(panel) == 580 and panel.observed.any()
    assert pd.to_datetime(pd.read_parquet(legacy / "weekly.parquet", columns=["date"]).date).max() == day
    logit = bce_logits(legacy, days, lock["bce"])
    last = OUT / "signed" / f"{previous.date()}.json"
    previous_logit = float(read(last)["logit"]) if last.is_file() else float(logit.iloc[0])
    first_short = previous_logit > 0 and logit.iloc[-1] <= 0
    selected = eligibility(panel[["date", "symbol"]], read_short_snapshots(day + pd.Timedelta(days=1)))
    panel = panel.merge(selected[["date", "symbol", "short_ok"]], on=["date", "symbol"], validate="one_to_one")
    picked = {}
    for seed in range(43, 47):
        fused = {}
        for arm in ARMS[:2]:
            m = lock["checkpoints"][f"{seed}/{arm}"]
            scores = []
            paths = [Path(p) for p in m["weights"]]
            for path, (symbols, available, _, values) in zip(paths, forward(Path(m["run"]), q1, days[-1:], paths)):
                scores.append(pd.DataFrame(dict(date=day, symbol=symbols, epoch=int(path.stem.split("_")[-1]),
                                                score=np.where(available[0], values[0], np.nan))))
            fused[arm] = {side: fuse_epochs(pd.concat(scores), e).rename(columns={"score": f"score_{side}"})
                          for side, e in m["epochs"].items()}
        for arm in ARMS[:2]:
            source = panel.merge(fused["B0"]["long"], on=["date", "symbol"], validate="one_to_one")
            source = source.merge(fused[arm]["short"], on=["date", "symbol"], validate="one_to_one")
            picked.setdefault(str(seed), {})[arm] = targets(source)[day]
        a = picked[str(seed)]
        assert a["B0"][0] == a["SHORT_ONLY"][0]
        a["FIRST_SHORT"] = a["SHORT_ONLY" if first_short else "B0"]
    stamp = clock()
    assert stamp < entry
    used = [q1 / "manifest.json", *[legacy / name for name in ("weekly.parquet", "market_features.csv", "universe.csv")]]
    write(OUT / "signed" / f"{day.date()}.json", dict(date=str(day.date()), signed_at=stamp.isoformat(),
          entry=entry.isoformat(), exit_at=exit_at.isoformat(), lock_sha256=sha256(LOCK), prior_date=str(previous.date()),
          prior_logit=previous_logit, logit=float(logit.iloc[-1]), first_short=bool(first_short), plans=picked,
          inputs={str(p): sha256(p) for p in used}))


def settle(q1, tape):
    lock = verify()
    records = [read(path) for path in sorted((OUT / "signed").glob("*.json"))]
    assert records, "No pre-entry signed weeks"
    meta = snapshot(q1)
    frame, schedule_, _ = phase_proxy(q1, meta, tape, tape.with_name("eligibility.parquet"), phase="test")
    cutoff = min(pd.Timestamp(meta["end_exclusive"]), clock())
    records = [r for r in records if pd.Timestamp(r["exit_at"]).normalize() + pd.Timedelta(hours=18) < cutoff]
    records = records[:lock["phase_weeks"]]
    assert records, "First signed outcome is not mature"
    dates = pd.to_datetime([r["date"] for r in records])
    sample = schedule_[schedule_.date.between(dates[0], dates[-1])]
    np.testing.assert_array_equal(sample.date, dates)
    for r, row in zip(records, sample.itertuples()):
        assert r["lock_sha256"] == sha256(LOCK)
        assert pd.Timestamp(lock["registered_at"]) <= pd.Timestamp(r["signed_at"]) < row.entry_at
        assert pd.Timestamp(r["entry"]) == row.entry_at and pd.Timestamp(r["exit_at"]) == row.exit_at
    shares = {d: float(r["logit"] > 0) for d, r in zip(dates, records)}
    results, weeks = [], []
    for seed in range(43, 47):
        for arm in ARMS:
            books = {d: r["plans"][str(seed)][arm] for d, r in zip(dates, records)}
            for fee, borrow in FEES:
                w = ledger(frame[frame.date.isin(dates)], sample, books, shares, fee, borrow)
                perf = perf_summary(w.net)
                case = dict(seed=seed, arm=arm, fee=fee, weeks=len(w), net_pct=100*perf["total"],
                            mdd_pct=100*perf["max_drawdown"], mean_bp=1e4*w.net.mean())
                results.append(case)
                weeks.append(w.assign(seed=seed, arm=arm, fee=fee))
    out = OUT / f"settled_{dates[-1].date()}"
    out.mkdir(exist_ok=False)
    parquet(out / "weekly.parquet", pd.concat(weeks, ignore_index=True))
    table = pd.DataFrame(results)
    table.to_csv(out / "performance.csv", index=False)
    print(table.groupby(["fee", "arm"])[["net_pct", "mdd_pct", "mean_bp"]].mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "sign", "settle"))
    parser.add_argument("--date", type=pd.Timestamp, default=FIRST)
    parser.add_argument("--q1", type=Path)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--tape", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "freeze":
        freeze()
    elif args.stage == "sign":
        if not (args.q1 and args.legacy):
            parser.error("sign requires both --q1 and --legacy snapshots")
        sign(args.date, args.q1, args.legacy)
    else:
        if not (args.q1 and args.tape):
            parser.error("settle requires --q1 and --tape")
        settle(args.q1, args.tape)
