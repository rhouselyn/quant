"""CPU-only validation audit of the locked P6 parent, the common shift, and label support."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def training_coverage(run, train):
    from quant_mvp.hierarchy_data import arrays
    from quant_mvp.financial_return import training_anchors
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf8"))
    for key in ("cache_path", "labels_path", "universe_path", "market_path", "snapshot_manifest"):
        cfg[key] = str(train / Path(cfg[key].replace("\\", "/")).name)
    # Use the parent's full candidate mask, fit boundary, group inputs, and label range.
    cfg["frozen_preprocessing"] = read(run / "preprocessing.json")
    _, y, valid, _, avail, _, dates, *_ = arrays(cfg)
    ts = training_anchors(cfg, valid, avail)
    stats = cfg["frozen_preprocessing"]["financial_return"]
    keep = valid[ts] & avail[ts]
    for key, values in (("train_dates_sha256", ts), ("label_mask_sha256", keep),
                        ("labels_sha256", np.where(keep, y[ts], 0))):
        if hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest() != stats[key]:
            raise ValueError(f"training label identity differs: {key}")
    rows = []
    for t, mask in zip(ts, keep):
        target = y[t, mask]
        n = len(target)
        k = min(n // 2, max(1, (2 * n + 5) // 10))
        flat = n < 2 or np.ptp(target) == 0
        rows.append(dict(date=pd.Timestamp(dates[t]), available=int(avail[t].sum()), mature=n,
                         k_per_tail=k, degenerate=flat))
    return pd.DataFrame(rows)


def validation_labels(score, panel, s_ref):
    # The same close of the validation snapshot is checked by phase_proxy.
    labeled = score.loc[score.available].merge(panel[["date", "symbol", "long_r"]],
        on=["date", "symbol"], validate="many_to_one")
    labeled["target"] = np.log1p(labeled.long_r)
    keys = ["epoch", "date"]
    y = labeled.groupby(keys).target.transform("mean")
    industry = labeled.groupby([*keys, "effective_group"]).target.transform("mean") - y
    stock = labeled.target - industry
    error_d = labeled.industry_log - industry
    error_q = labeled.market_log + labeled.alpha_log - stock
    labeled["cross"] = error_d * error_q / s_ref**2
    labeled["d_sq"] = error_d**2
    labeled["q_sq"] = error_q**2
    labeled["market_bias"] = (labeled.market_log - y).where(labeled.target.notna())
    labeled["cross"] = labeled.cross.where(labeled.target.notna())
    labeled["d_sq"] = labeled.d_sq.where(labeled.target.notna())
    return labeled.groupby(keys).agg(available=("symbol", "size"), mature=("target", "count"),
        standardized_cross=("cross", "mean"), sector_mse=("d_sq", "mean"),
        stock_mse=("q_sq", "mean"), market_bias=("market_bias", "mean")).reset_index()


def run(root, source, out):
    sys.path[:0] = [str(source / "scripts"), str(source / "src")]
    import evaluate_dataset_three_year as ev
    from quant_mvp import financial_return
    if any(not Path(m.__file__).resolve().is_relative_to(source.resolve()) for m in (ev, financial_return)):
        raise RuntimeError("wrong code path for frozen replay")
    parent = root / "outputs/p6_muon_seeds_v1/seed42"
    name = "P6_MUON_SQRELU"
    run_dir = parent / f"runs/research_{name}_F0_s42_a1"
    scores = parent / "scores" / name / "validation.parquet"
    lock = read(parent / "selections" / name / "lock.json")
    data = root / "outputs/dataset_v2"
    val = data / "standard_v1/snapshots/validation"
    train = data / "snapshots/BQ_F0_r2"
    tape = data / "replay_inputs_full/raw_open.parquet"
    elig = tape.with_name("eligibility.parquet")
    manifest = ev.snapshot(val)
    if (sha(scores) != lock["validation_scores_sha256"] or sha(tape) != lock["tape_sha256"]
            or manifest["snapshot_id"] != lock["validation_snapshot_id"]):
        raise ValueError("mismatched parent validation inputs")
    if out.exists():
        receipt = read(out / "receipt.json")
        if (not receipt["passed"] or not receipt["files"] or
                any(sha(out / name) != digest for name, digest in receipt["files"].items())):
            raise ValueError("invalid existing audit output")
        return receipt
    coverage = training_coverage(run_dir, train)
    panel, schedule, digest = ev.phase_proxy(val, manifest, tape, elig, phase="validation")
    if digest != lock["short_information_sets_sha256"] or len(schedule) != lock["validation_weeks"]:
        raise ValueError("eligibility or calendar mismatch")
    archive = parent.parent / "report/weekly.parquet"
    evidence = read(archive.with_name("complete.json"))["evidence"]
    archive_sha = sha(archive)
    if [v for k,v in evidence.items() if k.replace("\\", "/").endswith("/report/weekly.parquet")] != [archive_sha]:
        raise ValueError("parent weekly ledger hash changed")
    parent_weeks = pd.read_parquet(archive, filters=[("phase", "=", "validation"), ("seed", "=", 42),
                                                    ("arm", "=", name), ("ensemble", "=", False)])
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf8"))
    epochs = list(range(1, 9))
    ev.verify_financial_scores(scores, run_dir, cfg, epochs)
    raw = ev.valid_scores(scores, ev.START, ev.TEST_START, epochs, cfg)
    daily = validation_labels(raw, panel, lock["s_ref"])
    liquid = panel.loc[panel.amount.gt(0)].copy()
    liquid = liquid[liquid.groupby("date").amount.rank(pct=True).gt(.6)]
    market = liquid[liquid.long_entry & ~liquid.long_close & np.isfinite(liquid.long_r)]
    proxy = market.groupby("date").long_r.agg(["mean", "count"]).query("count >= 30")
    daily["liquid_market"] = daily.date.map(proxy["mean"])
    # Use double precision as stored in the parent tape. Orders use symbol tie-breaking.
    raw["m1"] = raw.score - raw.market_log
    groups = raw.loc[raw.available].groupby(["epoch", "date"])
    if groups.market_log.nunique().max() != 1:
        raise ValueError("market column is not a common date/epoch shift")
    ranked = raw.loc[raw.available].sort_values(["epoch", "date", "symbol"]).copy()
    grouped = ranked.groupby(["epoch", "date"])
    ranked["rank_change"] = grouped.score.rank(method="first") != grouped.m1.rank(method="first")
    ranked["sign_change"] = (ranked.score > 0) != (ranked.m1 > 0)
    checked = ranked.groupby(["epoch", "date"])[["rank_change", "sign_change"]].sum().reset_index()
    events_out, weeks_out, checks = [], [], []
    for mode, (le, se) in {"locked": (lock["long_epochs"], lock["short_epochs"]), "epoch8": ([8], [8])}.items():
        legs = []
        for window in (le, se):
            # Match _aggregate exactly: sorted member keys, NumPy mean along the epoch axis.
            members = [raw.loc[raw.epoch.eq(e)].set_index(ev.KEY).sort_index() for e in window]
            if not all(m.index.equals(members[0].index) for m in members):
                raise ValueError("epoch score keys differ")
            leg = members[0][["score", "m1"]].copy()
            for col in leg:
                leg[col] = np.mean([m[col].to_numpy() for m in members], axis=0)
            leg = leg.reset_index()
            legs.append(leg)
        for book in ("L20", "S10", "LS50"):
            for fee, borrow in ((10, .0835), (30, .12)):
                books = []
                for col in ("score", "m1"):
                    sides = [leg[[*ev.KEY, col]].rename(columns={col: "score"}) for leg in legs]
                    inputs = ev.score_pair(panel, *sides, schedule)
                    weeks, events = ev.run_book(inputs, schedule, ev.SCOPES[book], fee, borrow)
                    books.append((weeks, events))
                (w0, e0), (w1, e1) = books
                pd.testing.assert_frame_equal(w0, w1, rtol=0, atol=1e-12)
                pd.testing.assert_frame_equal(e0, e1, rtol=0, atol=1e-12)
                if mode == "locked":
                    ref = parent_weeks[parent_weeks.book.eq(book) & parent_weeks.trade_bps.eq(fee)
                                       & parent_weeks.borrow_annual.eq(borrow)].sort_values("date")
                    if not np.array_equal(w0.date.to_numpy(), ref.date.to_numpy()):
                        raise ValueError("archived parent calendar differs")
                    for col in ("net", "gross_ret", "turnover", "trading_cost", "borrow_cost", "long_w", "short_w"):
                        np.testing.assert_allclose(w0[col], ref[col], atol=1e-12, rtol=0)
                tags = dict(mode=mode, book=book, fee=fee)
                events_out.append(e0.assign(**tags))
                weeks_out.append(w0.assign(liquid_market=w0.date.map(proxy["mean"]), **tags))
                checks.append(dict(**tags, weeks=len(w0), orders=len(e0),
                                   max_net_diff=float((w0.net - w1.net).abs().max())))
    def save(stage):
        coverage.to_csv(stage / "training_tail_coverage.csv", index=False)
        daily.to_parquet(stage / "validation_labels.parquet", index=False)
        checked.to_csv(stage / "rank_audit.csv", index=False)
        pd.concat(events_out, ignore_index=True).to_parquet(stage / "equal_orders.parquet", index=False)
        pd.concat(weeks_out, ignore_index=True).to_parquet(stage / "equal_weeks.parquet", index=False)
        passed = not checked.rank_change.any()
        receipt = dict(passed=passed, training_weeks=len(coverage),
                       degenerate_training_weeks=int(coverage.degenerate.sum()),
                       train_partial_label_weeks=int((coverage.mature < coverage.available).sum()),
                       validation_weeks=len(schedule), epoch_week_rank_changes=int(checked.rank_change.sum()),
                       sign_changes=int(checked.sign_change.sum()), strong_broad_up_weeks=int((proxy["mean"]>.025).sum()),
                       parent_score_sha256=sha(scores), parent_weekly_sha256=archive_sha, checks=checks,
                       files={p.name:sha(p) for p in sorted(stage.iterdir())})
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf8")
    ev.publish(out, save)
    receipt = read(out / "receipt.json")
    if not receipt["passed"]:
        raise ValueError("M1 changed within-epoch ranks; inspect rank_audit.csv")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root.resolve(), args.source.resolve(), args.out.resolve()), indent=2))
