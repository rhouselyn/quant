"""Compare each December P6 experiment to the matching frozen historical control."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from r1111_common import perf_summary


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/p6_dec_history_v1"
PARENT = ROOT / "outputs/p6_dec_design_v1"
KEY = ["source", "arm", "seed", "book", "fee"]
LONG_REFS = dict(B0_EQ="B0_EQ", ES_STRESS="B0_EQ", ES_B_ONLY="B0_EQ", ES_ALL="B0_EQ",
                 P6_DIRECT="P6_DIRECT", MU20="P6_DIRECT", MU20_BUDGET="MU20",
                 ENDS_EQ="MU20_BUDGET", ENDS_MINVAR="ENDS_EQ", ENDS_MINVAR_BETA="ENDS_MINVAR")
LOCAL = {42: set("ABCD") | {"M1","M2","M3","T2","E64","Q32MATH","Q40","V40","F432","SERIAL","SERIAL_ID"},
         43: {"A","SERIAL","SERIAL_ID"}, 44: {"A","SERIAL","SERIAL_ID"}}
BW = {"A","T1","T2","Q32MATH","Q40","F416","F421","E64","E128"}


def tidy(frame, source):
    f = frame.copy()
    f["source"] = source
    if "mode" in f:
        f = f[f["mode"].eq("locked")].copy()
    if source == "long":
        f["seed"], f["book"] = -1, "LONG"
    f["seed"] = f.seed.astype(int)
    f["date"] = pd.to_datetime(f.date).dt.tz_localize(None)
    return f


def summaries(frame):
    d = frame.sort_values("date")
    assert d.date.is_unique and np.isfinite(d.net).all() and d.net.gt(-1).all()
    rows = perf_summary(d.net)
    days = (d.exit_at.iloc[-1] - d.entry_at.iloc[0]).total_seconds() / 86400
    rows["cagr"] = np.expm1(np.log1p(d.net).sum() * 365.2425 / days)
    rows["mean_bps"] = d.net.mean() * 1e4
    return rows


def primary(source, arm):
    if source == "long":
        return LONG_REFS[arm]
    if arm in ("Q40", "V40"):
        return "Q32MATH"
    if arm in ("F416", "F421"):
        return "Q40"
    if arm == "E128":
        return "E64"
    return "A"


def references(source, arm, seed):
    first = primary(source, arm)
    extra = {"D": ["B","C"], "T1": ["T2"], "E128": ["A"], "F416": ["Q32MATH"],
             "F421": ["Q32MATH"], "SERIAL_ID": ["SERIAL","F432"] if seed == 42 else ["SERIAL"],
             "SERIAL": ["F432"] if seed == 42 else [],
             "ES_STRESS": ["ES_B_ONLY","ES_ALL"], "ENDS_MINVAR": ["MU20_BUDGET","P6_DIRECT"],
             "ENDS_EQ": ["P6_DIRECT"], "M2": ["C"]}
    return list(dict.fromkeys([first, *extra.get(arm, [])]))


def validation():
    rows = []
    for p in sorted(PARENT.glob("*/*/*/s*/weekly.parquet")):
        arm = p.parent.parent.name
        f = pd.read_parquet(p, filters=[("arm","=",arm),("mode","=","locked")])
        rows.append(tidy(f.assign(seed=int(p.parent.name[1:])), "local"))
    parent = pd.read_parquet(ROOT/"outputs/p6_muon_seeds_v1/report/weekly.parquet",
              filters=[("phase","=","validation"),("ensemble","=",False),("arm","=","P6_MUON_SQRELU"),
                       ("seed","in",[42,43,44])])
    parent = parent.rename(columns={"trade_bps":"fee"}).assign(arm="A")
    parent = parent[((parent.fee == 10) & np.isclose(parent.borrow_annual,.0835)) |
                    ((parent.fee == 30) & np.isclose(parent.borrow_annual,.12))]
    rows.append(tidy(parent, "local"))
    m1 = pd.read_parquet(PARENT/"audit/a001/parent_audit/equal_weeks.parquet")
    rows.append(tidy(m1.assign(arm="M1",seed=42), "local"))
    rows.append(tidy(pd.read_parquet(ROOT/"outputs/p6_bw_followup_v1/a004/report/weekly.parquet").assign(seed=42),"bw"))
    rows.append(tidy(pd.read_parquet(PARENT/"long/a001/replay/q3_weeks.parquet"),"long"))
    return pd.concat(rows,ignore_index=True)


def align_sessions(f):
    snap = ROOT/"outputs/dataset_v2/standard_v1/snapshots/history"
    schedule = pd.read_parquet(snap/"sessions.parquet",columns=["date","entry_at","exit_at"]).set_index("date")
    for c in ("entry_at","exit_at"):
        truth = pd.to_datetime(f.date.map(schedule[c]), utc=True)
        assert truth.notna().all()
        if c in f:
            present = f[c].notna()
            assert (pd.to_datetime(f.loc[present,c],utc=True) == truth[present]).all()
        f[c] = truth.dt.tz_convert("Asia/Shanghai")
    assert not f.duplicated(KEY+["date"]).any()
    return f


def check_coverage(f,phase):
    parent = pd.read_parquet(ROOT/"outputs/p6_muon_seeds_v1/report/weekly.parquet",columns=["date"],
                    filters=[("phase","=",phase),("arm","=","P6_MUON_SQRELU"),("seed","=",42),
                             ("ensemble","=",False),("book","=","S10"),("trade_bps","=",10)])
    long_parent = pd.read_parquet(ROOT/f"outputs/pure_hybrid_rosters_v1/a001/{phase}_weeks.parquet",
                                  columns=["date"],filters=[("arm","=","L"),("fee","=",10)])
    model_dates,long_dates = [pd.DatetimeIndex(pd.to_datetime(x.date).unique()).sort_values() for x in (parent,long_parent)]
    assert (len(model_dates),len(long_dates)) == ((297,295) if phase=="test" else (153,153))
    expect = [("local",s,arms) for s,arms in LOCAL.items()] + [("bw",42,BW), ("long",-1,set(LONG_REFS))]
    assert set(zip(f.source,f.seed)) == {(src,s) for src,s,_ in expect}
    for src,seed,arms in expect:
        sub = f[f.source.eq(src) & f.seed.eq(seed)]
        books = {"LONG"} if src == "long" else {"S10","L20","LS50"}
        assert set(zip(sub.arm,sub.book,sub.fee)) == {(a,b,h) for a in arms for b in books for h in (10,30)}
        dates = long_dates if src=="long" else model_dates
        for _, part in sub.groupby(["arm","book","fee"]):
            assert pd.DatetimeIndex(part.date).sort_values().equals(dates)
    return f


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main(long_file):
    report = OUT/"report"
    report.mkdir(exist_ok=True)
    files = [OUT/"local/a001/weekly.parquet",OUT/"m1/a002/weekly.parquet",
             OUT/"bw/a001/report/weekly.parquet",long_file]
    for path in files:
        name = "q3_complete.json" if path == long_file else "complete.json"
        receipt = json.loads(path.with_name(name).read_text(encoding="utf8"))
        expected = receipt.get("weekly_sha256") or receipt["files"][path.name]
        if hash_file(path) != expected:
            raise ValueError(f"weekly ledger differs from producer receipt: {path}")
    frames = [tidy(pd.read_parquet(path),src) for path,src in zip(files,["local","local","bw","long"])]
    test = check_coverage(align_sessions(pd.concat(frames,ignore_index=True)),"test")
    val = check_coverage(align_sessions(validation()),"validation")
    metrics, comparisons, years, factorial = [], [], [], []
    for phase,f in (("test",test),("validation",val)):
        groups = {k:g.sort_values("date").set_index("date",drop=False) for k,g in f.groupby(KEY)}
        for book in ("L20","S10","LS50"):
            for fee in (10,30):
                cols = {arm:groups[("local",arm,42,book,fee)].net for arm in "ABCD"}
                z = pd.DataFrame(cols)
                assert z.notna().all().all()
                contrasts = {"B−A":z.B-z.A,"C−A":z.C-z.A,"D−C":z.D-z.C,"D−B":z.D-z.B,
                             "D−A":z.D-z.A,"交互":(z.D-z.C)-(z.B-z.A)}
                for name, delta in contrasts.items():
                    d = delta.to_numpy()*1e4
                    lo,hi = interval(d)
                    factorial.append(dict(phase=phase,book=book,fee=fee,contrast=name,
                                          mean_bps=d.mean(),ci_lo=lo,ci_hi=hi))
        for key, g in groups.items():
            src, arm, seed, book, fee = key
            tags = dict(zip(KEY,key),phase=phase)
            summary = summaries(g.reset_index(drop=True))
            metrics.append(dict(**tags, first=g.date.min().date(),last=g.date.max().date(),
                                first_entry=g.entry_at.iloc[0].date(),last_exit=g.exit_at.iloc[-1].date(),
                                turnover=g.turnover.mean(), gross_bps=g.gross_ret.mean()*1e4,
                                trading_bps=g.trading_cost.mean()*1e4,
                                borrow_bps=g.borrow_cost.mean()*1e4 if src != "long" else 0.,
                                **summary))
            if phase == "test":
                for year, h in g.groupby(g.exit_at.dt.year):
                    years.append(dict(**tags,year=int(year),**summaries(h.reset_index(drop=True))))
            for ref in references(src,arm,seed):
                base = groups[(src,ref,seed,book,fee)]
                assert g.index.equals(base.index) and g.entry_at.equals(base.entry_at) and g.exit_at.equals(base.exit_at)
                original = summaries(base.reset_index(drop=True))
                diff = (g.net-base.net).to_numpy()*1e4
                ci = interval(diff)
                comparisons.append(dict(**tags,reference=ref,primary=ref==primary(src,arm),
                      mean_bps=diff.mean(),ci_lo=ci[0],ci_hi=ci[1],delta_cagr=summary["cagr"]-original["cagr"],
                      delta_sharpe=summary["sharpe"]-original["sharpe"],
                      delta_mdd=summary["max_drawdown"]-original["max_drawdown"],
                      delta_tail=summary["worst10_avg"]-original["worst10_avg"],
                      ex_best3_bps=np.sort(diff)[:-3].mean(),positive_years=int((pd.Series(diff,index=g.exit_at.dt.year).groupby(level=0).mean()>0).sum())))
    for name,rows in (("metrics",metrics),("paired",comparisons),("annual",years),("factorial",factorial)):
        pd.DataFrame(rows).to_csv(report/(name+".csv"),index=False,encoding="utf-8-sig")
    columns = KEY+["date","entry_at","exit_at","net","gross_ret","turnover","trading_cost","borrow_cost"]
    test.loc[test.source.eq("long"),"borrow_cost"] = 0
    test[columns].sort_values(KEY+["date"]).to_parquet(report/"weekly.parquet",index=False)
    receipt = dict(sources={str(p.relative_to(ROOT)):hash_file(p) for p in files},
                   files={s:hash_file(report/s) for s in ("metrics.csv","paired.csv","annual.csv","factorial.csv","weekly.parquet")},
                   test_strategy_fee_rows=len(test.groupby(KEY)),test_weekly_rows=len(test))
    (report/"complete.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


def interval(d):
    n = len(d)
    origin = np.random.default_rng(42).integers(0,n-7,size=(5000,(n+7)//8))
    blocks = (origin[:,:,None]+np.arange(8)).reshape(5000,-1)[:,:n]
    return np.quantile(d[blocks].mean(axis=1), [.025,.975])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("long_weekly",type=Path)
    main(parser.parse_args().long_weekly.resolve())
