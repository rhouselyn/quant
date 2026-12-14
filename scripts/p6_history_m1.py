"""Replay the frozen common market shift on the parent's historical test scores."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(root, output):
    source = root / "outputs/p6_dec_design_v1/audit/a001/source"
    sys.path[:0] = [str(source / "scripts"), str(source / "src")]
    import evaluate_dataset_three_year as ev

    parent = root / "outputs/p6_muon_seeds_v1"
    arm = "P6_MUON_SQRELU"
    seed = parent / "seed42"
    run = seed / "runs" / f"research_{arm}_F0_s42_a1"
    lock_path = seed / "selections" / arm / "lock.json"
    score = seed / "scores" / arm / "test.parquet"
    lock = json.loads(lock_path.read_text(encoding="utf8"))
    meta = json.loads(score.with_suffix(".json").read_text(encoding="utf8"))
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf8"))
    db = root / "outputs/dataset_v2"
    history = db / "standard_v1/snapshots/history"
    snap = ev.snapshot(history)
    assert meta["stage"] == "test" and meta["lock_sha256"] == sha(lock_path)
    assert meta["snapshot_id"] == snap["snapshot_id"] and meta["epochs"] == lock["epochs"]
    ev.verify_financial_scores(score, run, cfg, lock["epochs"])
    raw = ev.valid_scores(score, ev.TEST_START, ev.local_time(snap["end_exclusive"]).tz_localize(None),
                          lock["epochs"], cfg)
    raw["m1"] = raw.score - raw.market_log
    assert raw.loc[raw.available].groupby(["date", "epoch"]).market_log.nunique().eq(1).all()
    tape = db / "replay_inputs_full/raw_open.parquet"
    assert sha(tape) == lock["tape_sha256"]
    grid, cal, _ = ev.phase_proxy(history, snap, tape, tape.with_name("eligibility.parquet"), phase="test")
    reference_path = parent / "report/weekly.parquet"
    expected = json.loads((parent / "report/complete.json").read_text(encoding="utf8"))["evidence"]
    assert [v for k, v in expected.items() if Path(k).name == "weekly.parquet" and
            Path(k).parent.name == "report"] == [sha(reference_path)]
    reference = pd.read_parquet(reference_path, filters=[("phase","=","test"),("arm","=",arm),
                               ("seed","=",42),("ensemble","=",False)])
    legs = []
    for window in (lock["long_epochs"], lock["short_epochs"]):
        parts = [raw.loc[raw.epoch.eq(e)].set_index(ev.KEY).sort_index() for e in window]
        assert all(p.index.equals(parts[0].index) for p in parts)
        leg = parts[0][["score","m1"]].copy()
        for col in leg:
            leg[col] = np.mean([p[col].to_numpy() for p in parts], axis=0)
        legs.append(leg.reset_index())
    ledgers, checks = [], []
    for col in ("score", "m1"):
        pair = [s[[*ev.KEY,col]].rename(columns={col:"score"}) for s in legs]
        frame = ev.score_pair(grid, *pair, cal)
        for book in ("L20", "S10", "LS50"):
            for fee, borrow in ((10,.0835),(30,.12)):
                weeks, events = ev.run_book(frame, cal, ev.SCOPES[book], fee, borrow)
                path = output / f"{book}-{fee}-orders.parquet"
                if col == "score":
                    ref = reference[reference.book.eq(book) & reference.trade_bps.eq(fee) &
                                    reference.borrow_annual.eq(borrow)].sort_values("date")
                    assert len(ref) == len(weeks) == 297 and np.array_equal(weeks.date, ref.date)
                    for field in ("net","turnover","trading_cost","borrow_cost","gross_ret"):
                        np.testing.assert_allclose(weeks[field],ref[field],atol=1e-12,rtol=0)
                    events.to_parquet(path,index=False)
                else:
                    same = events.reset_index(drop=True).equals(pd.read_parquet(path))
                    checks.append(dict(book=book,fee=fee,identical_orders=same,orders=len(events)))
                    ledgers.append(weeks.assign(arm="M1",seed=42,book=book,fee=fee))
    weeks = pd.concat(ledgers,ignore_index=True)
    weeks.to_parquet(output / "weekly.parquet",index=False)
    receipt = dict(checks=checks,lock_sha256=sha(lock_path),test_sha256=sha(score),
                   weekly_sha256=sha(output / "weekly.parquet"),weeks=len(cal),snapshot=snap["snapshot_id"])
    (output / "complete.tmp").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    (output / "complete.tmp").replace(output / "complete.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
