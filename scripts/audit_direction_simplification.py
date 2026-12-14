"""Independently recompute the dual-fee decision and check the worker receipts."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def metrics(g):
    r = g.net.to_numpy()
    v = np.r_[1., np.cumprod(1+r)]
    elapsed = (g.exit_at.iloc[-1]-g.entry_at.iloc[0]).total_seconds()/86400
    assert elapsed>0 and (v>0).all()
    return np.array([v[-1]**(365.2425/elapsed)-1, r.mean()*1e4, np.max(1-v/np.maximum.accumulate(v))])


def check(batch):
    name,_,attempt = batch.partition("/")
    out = ROOT/"outputs"/(name+"_v1")/(attempt or "a001")
    strict = (name=="basket_likelihood" and attempt=="a002") or name=="rank_reduced_heads"
    manifest = read(out/"manifest.json")
    for p,h in manifest["files"].items():
        assert sha(Path(p))==h, p
    jobs = read(out/"jobs.json")
    for job in jobs:
        s = read(ROOT/"outputs/research_worker_v1/queue/state"/(job["id"]+".json"))
        assert s["state"]=="done" and s["exit_codes"]==[0]
        assert all(Path(p).is_file() for p in job["outputs"])
    for receipt in out.glob("*_receipt.json"):
        for p,h in read(receipt).get("files",{}).items():
            assert sha(out/p)==h, p
    lock, final = read(out/"selection.json"), read(out/"complete.json")
    assert final["selection"]==sha(out/"selection.json")
    phases = ["validation","test"] if lock["selected"] else ["validation"]
    if not lock["selected"]:
        assert final["historical_weeks_scored"]==0 and not (out/"test_weeks.parquet").exists()
    evidence = {}
    for phase in phases:
        rec = lock if phase=="validation" else final
        for key,filename in [("weeks","weeks.parquet"),("signals","signals.csv"),("metrics","metrics.csv")]:
            assert sha(out/f"{phase}_{filename}")==rec[key]
        assert rec["fit"]==sha(out/"fit.json")
        w = pd.read_parquet(out/f"{phase}_weeks.parquet")
        expected = 153 if phase=="validation" else 295
        assert not w.duplicated(["arm","fee","date"]).any()
        np.testing.assert_allclose(w.net,w.gross_ret-w.trading_cost-w.borrow_cost,rtol=0,atol=1e-12)
        table = pd.read_csv(out/f"{phase}_metrics.csv").query("period=='all'").set_index(["arm","fee"])
        outcome = {}
        for (arm,fee), g in w.groupby(["arm","fee"]):
            g = g.sort_values("date")
            b = w.loc[(w.arm=="BASE") & (w.fee==fee)].sort_values("date")
            assert len(g)==expected and int(fee) in (10,30)
            np.testing.assert_array_equal(g.date,b.date)
            values = metrics(g)
            np.testing.assert_allclose(values,table.loc[(arm,fee),["cagr","mean_bps","max_drawdown"]].to_numpy(float),
                                       rtol=0,atol=1e-10)
            delta = values-metrics(b)
            limits = [0.,0.,0.] if strict else [-.01,-1.,-.01]
            outcome.setdefault(arm,[]).append(bool((delta*np.array([1,1,-1]) >= limits).all()))
        if phase=="test":
            assert bool(final["historical_pass"])==any(all(v) for a,v in outcome.items() if a!="BASE")
            simultaneous = name in ("basket_likelihood","rank_reduced_heads")
            assert set(outcome)-{"BASE"}==set(lock["accepted"] if simultaneous else [lock["selected"]])
        for a in rec["accepted"]:
            assert len(outcome[a])==2 and all(outcome[a])
        evidence[phase] = dict(weeks=expected,rows=len(w),dual_fee_pass={a:all(v) for a,v in outcome.items()})
    audit = dict(jobs=len(jobs),inputs=len(manifest["files"]),manifest_sha256=sha(out/"manifest.json"),
                 phases=evidence,selected_validation=lock["selected"],accepted_history=final.get("accepted",[]))
    path = out/"independent_acceptance.json"
    if path.exists():
        assert read(path)==audit
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(audit,indent=2),encoding="utf8")
        tmp.replace(path)
    print(name,evidence)


if __name__=="__main__":
    for batch in sys.argv[1:]:
        check(batch)
