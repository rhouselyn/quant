"""Compare each locked transfer member to the original dense P6 of the same seed."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from report_p6_all_history import hash_file, interval, summaries


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEC = OUT / "p6_dec_history_v1"
DESIGN = OUT / "p6_dec_design_v1"
DENSE = OUT / "p6_muon_seeds_v1"
ATTEMPT = OUT / "p6_transfer_v1/a001"
BASE = "P6_MUON_SQRELU"
SEEDS = range(42, 47)
CANDIDATES = ("T2", "F432", "SERIAL_ID")
REUSED = {("T2",42), ("F432",42), *(("SERIAL_ID",s) for s in (42,43,44))}
KEY = ["arm","seed","phase","book","fee"]
COLS = KEY + ["date","entry_at","exit_at","net"]
STATS = ("total","cagr","sharpe","max_drawdown","mean_bps")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verified(path, expected, sources):
    sha = hash_file(path)
    if sha != expected:
        raise ValueError(f"Producer hash mismatch: {path}")
    sources[str(path)] = sha
    return sha


def ledger(path, filters, sources, **labels):
    receipt = read(path.with_name("complete.json"))
    verified(path, receipt["files"][path.name], sources)
    return pd.read_parquet(path, filters=filters).assign(**labels)[COLS]


def identity(source, digest, lock):
    return dict(source=source, lock_sha256=digest,
                long_epochs="/".join(map(str,lock["long_epochs"])),
                short_epochs="/".join(map(str,lock["short_epochs"])))


def collect(members, existing):
    rows, locks, sources = [], {}, {}
    path = DENSE / "report/weekly.parquet"
    evidence = read(path.with_name("complete.json"))["evidence"]
    verified(path, evidence[str(path)], sources)
    base = pd.read_parquet(path, filters=[("ensemble","=",False),("arm","=",BASE)])
    assert np.array_equal(base.borrow_annual, base.trade_bps.map({10:.0835,30:.12}))
    rows.append(base.rename(columns={"trade_bps":"fee"})[COLS])
    for seed in SEEDS:
        path = DENSE / f"seed{seed}/selections/{BASE}/lock.json"
        locks[(BASE,seed)] = identity("original", verified(path, evidence[str(path)], sources), read(path))

    bw = OUT / "p6_bw_followup_v1/a004"
    match = [("arm","=","T2"),("mode","=","locked")]
    rows.append(ledger(bw/"report/weekly.parquet", match, sources, phase="validation", seed=42))
    rows.append(ledger(DEC/"bw/a001/report/weekly.parquet", match, sources, phase="test", seed=42))
    rec = read(DEC/"bw/a001/receipts/T2-history.json")
    assert rec["lock_sha256"] == read(bw/"receipts/T2-select.json")["files"]["products/T2/selection/lock.json"]
    locks[("T2",42)] = identity("bw",rec["lock_sha256"],rec)
    for arm, seed in sorted(REUSED - {("T2",42)}):
        group = "a002_serial_id" if seed > 42 else "a001"
        orig = DESIGN / f"width/{group}/{arm}/s{seed}"
        match = [("arm","=",arm),("mode","=","locked")]
        rows.append(ledger(orig/"weekly.parquet", match, sources, phase="validation", seed=seed))
        rows.append(ledger(DEC/"local/a001/weekly.parquet", match+[("seed","=",seed)], sources, phase="test"))
        lockfile = orig/"selection/lock.json"
        score_meta = read(DEC/f"local/a001/members/{arm}_s{seed}/scores.json")
        digest = verified(lockfile, score_meta["lock_sha256"], sources)
        locks[(arm,seed)] = identity("local",digest,read(lockfile))

    if not existing:
        for arm in CANDIDATES:
            for seed in SEEDS:
                if (arm,seed) in REUSED:
                    continue
                directory = members / f"{arm}-{seed}"
                rec = read(directory/"complete.json")
                assert (rec["arm"],rec["seed"]) == (arm,seed)
                frame = ledger(directory/"weekly.parquet", [("mode","=","locked")], sources)
                assert frame.arm.eq(arm).all() and frame.seed.eq(seed).all()
                rows.append(frame)
                locks[(arm,seed)] = identity("bw",rec["files"]["selection/lock.json"],rec)
    return pd.concat(rows,ignore_index=True), locks, sources


def compare(weekly, locks):
    phase_weeks = {"validation":153,"test":297}
    expected = {(a,s,p,b,f) for a,s in locks for p in phase_weeks
                for b in ("S10","L20","LS50") for f in (10,30)}
    groups = weekly.groupby(KEY)
    assert set(groups.groups) == expected and not weekly.duplicated(KEY+["date"]).any()
    results = []
    for key, frame in groups:
        arm,seed,phase,book,fee = key
        data = frame.sort_values("date").reset_index(drop=True)
        base = groups.get_group((BASE,seed,phase,book,fee)).sort_values("date").reset_index(drop=True)
        calendar = ["date","entry_at","exit_at"]
        assert len(data) == phase_weeks[phase] and data[calendar].equals(base[calendar])
        actual, original = summaries(data), summaries(base)
        delta = (data.net - base.net).to_numpy() * 10000
        lo, hi = (0.,0.) if arm == BASE else interval(delta)
        row = dict(zip(KEY,key), **locks[(arm,seed)], weeks=len(data),
                   first_entry=data.entry_at.iat[0], last_exit=data.exit_at.iat[-1],
                   reference=BASE, **{"baseline_"+k:v for k,v in locks[(BASE,seed)].items()},
                   delta_weekly_ci_low_bps=lo,delta_weekly_ci_high_bps=hi)
        for c in STATS:
            row[c], row["baseline_"+c], row["delta_"+c] = actual[c], original[c], actual[c]-original[c]
        np.testing.assert_allclose(row["delta_mean_bps"], delta.mean(), atol=1e-10)
        results.append(row)
    detail = pd.DataFrame(results)
    candidates = detail[detail.arm.ne(BASE)].copy()
    aggregate = candidates.groupby(["arm","phase","book","fee"],as_index=False).agg(
        seeds=("seed","nunique"),positive_weekly_seeds=("delta_mean_bps",lambda x:int((x>0).sum())),
        higher_cagr_seeds=("delta_cagr",lambda x:int((x>0).sum())),
        higher_sharpe_seeds=("delta_sharpe",lambda x:int((x>0).sum())),
        lower_drawdown_seeds=("delta_max_drawdown",lambda x:int((x<0).sum())),
        mean_delta_weekly_bps=("delta_mean_bps","mean"),mean_delta_cagr=("delta_cagr","mean"),
        mean_delta_sharpe=("delta_sharpe","mean"),mean_delta_drawdown=("delta_max_drawdown","mean"))
    return detail, aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members",type=Path, default=ATTEMPT/"members")
    parser.add_argument("--out",type=Path, default=ATTEMPT/"member_report")
    parser.add_argument("--check-existing",action="store_true",help="verify reused members without publishing")
    args = parser.parse_args()
    weekly, locks, sources = collect(args.members.resolve(), args.check_existing)
    detail, aggregate = compare(weekly, locks)
    if args.check_existing:
        prior = pd.read_csv(DEC/"report/metrics.csv")
        check = detail[detail.arm.ne(BASE)].merge(prior,on=["source",*KEY],validate="one_to_one")
        assert len(check) == 60
        for c in STATS:
            np.testing.assert_allclose(check[c+"_x"],check[c+"_y"],rtol=0,atol=1e-10)
        print(f"{len(weekly)} weekly rows; 5 dense controls, 5 reused candidates; 60 prior metric rows match.")
        return
    assert len(weekly)==54000 and len(detail)==240 and len(aggregate)==36 and aggregate.seeds.eq(5).all()
    out = args.out.resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        rec = read(out/"complete.json")
        assert sources == rec["sources"]
        for name,expected in rec["files"].items():
            assert hash_file(out/name)==expected
        return
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp)/"report"
        folder.mkdir()
        detail.to_csv(folder/"per_seed.csv",index=False,encoding="utf-8-sig")
        aggregate.to_csv(folder/"across_seeds.csv",index=False,encoding="utf-8-sig")
        weekly.sort_values(KEY+["date"]).to_parquet(folder/"weekly.parquet",index=False)
        names = ("per_seed.csv","across_seeds.csv","weekly.parquet")
        receipt = dict(sources=sources,weekly_rows=len(weekly),metric_rows=len(detail),
                       files={n:hash_file(folder/n) for n in names})
        (folder/"complete.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
        folder.rename(out)
    print(f"Published {len(detail)} metric rows and {len(aggregate)} seed summaries to {out}")


if __name__=="__main__":
    main()
