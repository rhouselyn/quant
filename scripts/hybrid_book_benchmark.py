"""Rebuild the B0-direct long, P6-linear short benchmark on both registered calendars."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
ARCH = ROOT / "outputs/b0_long_p6_short_v1"
B0 = ROOT / "outputs/linear_seed_ensemble_v1/orders"
BENCH = ROOT / "outputs/hybrid_benchmark_v1/a001"
ARM = "B0_direct_long_P6_linear_short"
FIELDS = ["net","gross_ret","turnover","trading_cost","borrow_cost","long_w","short_w"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def control(phase):
    receipt = read(BENCH / (phase + ".json"))
    result = []
    for key in ("weeks","events"):
        path = BENCH / f"{phase}_{key}.parquet"
        assert sha(path) == receipt["files"][path.name]
        result.append(pd.read_parquet(path).assign(arm="BASE"))
    return tuple(result)


def rebuild(phase):
    import rank_risk_parent as parent
    source = read(ARCH / "complete.json")["files"]
    assert all(sha(Path(p)) == v for p,v in source.items())
    signal = study.calendar(phase)
    frame,schedule,names = study.phase_inputs(phase,signal)
    long = pd.read_parquet(B0 / phase / "direct/L20.parquet")
    longs = {d:[s for _,s in parent.pick_targets(g,20,0,1.,0.)] for d,g in long.groupby("date")}
    plans = {}
    books = []
    for d,z in signal.items():
        sides = [(1,longs[d],20),(-1,names.get((d,"short"),[])[:10],10)]
        for sign,assets,n in sides:
            books.extend((d,sign,i,s) for i,s in enumerate(assets,1))
        sign,assets,n = sides[0 if z>0 else 1]
        plans[d] = {(sign,s):1/n for s in assets} if pd.notna(z) else {}
    books = pd.DataFrame(books,columns=["date","side","rank","symbol"])
    weekly,events = study.ledger(OUT,phase,"HYBRID",frame,schedule,plans)
    error = None
    if phase=="test":
        expected = pd.read_parquet(ARCH/"orders.parquet",filters=[("arm","=",ARM)]).drop(columns="arm")
        expected["side"] = expected.side.map({"long":1,"short":-1})
        key = ["date","side","rank"]
        pd.testing.assert_frame_equal(books.sort_values(key).reset_index(drop=True),
                                      expected[books.columns].sort_values(key).reset_index(drop=True),check_dtype=False)
        old = pd.read_parquet(ARCH/"weekly.parquet",filters=[("arm","=",ARM)]).rename(columns={"trade_bps":"fee"})
        idx = ["fee","date"]
        left,right = [f.set_index(idx)[FIELDS].sort_index() for f in (weekly,old)]
        assert left.index.equals(right.index) and len(left)==590
        error = np.abs(left-right).to_numpy().max().item()
        assert error < 1e-12
    metrics = []
    for fee,g in weekly.groupby("fee"):
        metrics.append(dict(fee=int(fee),**parent.independently_calculated(g),weekly_bps=g.net.mean()*1e4))
    files = {}
    for kind,f in (("weeks",weekly),("events",events),("orders",books)):
        p = OUT/f"{phase}_{kind}.parquet"
        save(p,lambda tmp:f.to_parquet(tmp,index=False))
        files[p.name] = sha(p)
    result = dict(arm=ARM,weeks=len(signal),cash=int(signal.isna().sum()),metrics=metrics,
                  full_order_rows=len(books),max_history_error=error,files=files)
    save(OUT/(phase+".json"),lambda p:p.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8"))


def publish():
    sources = ROOT/"outputs/rank_risk_v1/a005/source"
    inputs = [ARCH/"complete.json",*[Path(p) for p in read(ARCH/"complete.json")["files"]],
              *[B0/ph/"direct/L20.parquet" for ph in ("validation","test")]]
    study.publish("hybrid_benchmark","a001",Path(__file__),ROOT/"docs/research_20261204_hybrid_benchmark_protocol.md",
                  [sources/"rank_risk_parent.py",ROOT/"scripts/run_cross_rank_expert.py"],inputs,
                  {ph:[ph+".json",ph+"_weeks.parquet",ph+"_events.parquet",ph+"_orders.parquet"] for ph in ("validation","test")})


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish()
    else:
        rebuild(sys.argv[1])
