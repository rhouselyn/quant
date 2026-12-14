"""Isolate the value of previously trained stock specialists under exactly the benchmark's direction."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import hybrid_book_benchmark as bench
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT = study.ROOT,Path(__file__).resolve().parent.parent
LEG = ROOT/"outputs/announcement_drift_v1/a001"
SHORT = ROOT/"outputs/specialist_risk_budget_v1/a001"
ARMS = ("LONG_PAIR","SHORT_DYT","SHORT_80","SHORT_BLEND","BOTH")


def orders(path,arm,side):
    f = pd.read_parquet(path,filters=[("arm","=",arm)])
    assert f.side.eq(side).all() and f.desired.gt(0).all() and not f.duplicated(["date","symbol"]).any()
    return {d:g.set_index("symbol").desired.to_dict() for d,g in f.groupby("date")}


def evaluate(phase):
    arms = ["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    pairs = [bench.control(phase)]
    if len(arms)>1:
        sig = study.calendar(phase)
        frame,schedule,_ = study.phase_inputs(phase,sig)
        source = pd.read_parquet(bench.BENCH/f"{phase}_orders.parquet")
        old = {(d,s):dict.fromkeys(g.symbol,1/(20 if s==1 else 10)) for (d,s),g in source.groupby(["date","side"])}
        long = orders(LEG/f"{phase}_events.parquet","L",1)
        short = orders(LEG/f"{phase}_events.parquet","S",-1)
        dyt = orders(SHORT/f"{phase}_events.parquet","S_SEED",-1)
        rows = []
        for a in arms[1:]:
            plans = {d:{} for d in sig.index}
            for d,z in sig.dropna().items():
                side = 1 if z>0 else -1
                base = old[d,side]
                target = base
                if side==1 and a in ("LONG_PAIR","BOTH"):
                    target = long.get(d,{})
                if side==-1:
                    if a=="SHORT_DYT":
                        target = dyt.get(d,{})
                    if a in ("SHORT_80","BOTH"):
                        target = short.get(d,{})
                    if a=="SHORT_BLEND":
                        other = short.get(d,{})
                        target = {s:(base.get(s,0.)+other.get(s,0.))/2 for s in base.keys()|other.keys()}
                assert sum(target.values())<=1+1e-12
                plans[d] = {(side,s):float(w) for s,w in target.items()}
                rows.append(dict(date=d,arm=a,side=side,nominal=sum(target.values()),names=len(target)))
            pairs.append(study.ledger(OUT,phase,a,frame,schedule,plans))
        save(OUT/f"{phase}_directions.csv",lambda p:pd.DataFrame(rows).to_csv(p,index=False))
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def preflight():
    receipts = {}
    for root in (LEG,SHORT):
        meta = bench.read(root/"complete.json")
        for ph in ("validation","test"):
            p = root/f"{ph}_events.parquet"
            assert sha(p)==meta["files"][p.name]
            receipts[str(p)] = sha(p)
    for ph in ("validation","test"):
        a = orders(LEG/f"{ph}_events.parquet","S",-1)
        b = orders(SHORT/f"{ph}_events.parquet","S_CASH80",-1)
        assert a==b
        assert all(np.isclose(sum(v.values()),.8) for v in a.values())
    save(OUT/"fit.json",lambda p:p.write_text(json.dumps(receipts,indent=2),encoding="utf8"))


def publish():
    inputs = [LEG/"complete.json",SHORT/"complete.json"]
    for ph in ("validation","test"):
        receipt = bench.BENCH/(ph+".json")
        inputs += [receipt,*[bench.BENCH/n for n in bench.read(receipt)["files"]],
                   LEG/f"{ph}_events.parquet",SHORT/f"{ph}_events.parquet"]
    deps = [ROOT/"scripts"/n for n in ("hybrid_book_benchmark.py","run_side_experts.py","run_cross_rank_expert.py")]
    deps += [ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py"]
    study.publish("hybrid_specialist_ablation","a001",Path(__file__),ROOT/"docs/research_20261204_hybrid_specialist_ablation_protocol.md",
                  deps,inputs,{"preflight":["fit.json"],"validation":["selection.json","validation_directions.csv"],
                               "history":["complete.json","test_metrics.csv"]},
                  prerequisite=["hybrid_benchmark_a001_test","announcement_drift_a001_history","specialist_risk_budget_a001_history"])


if __name__=="__main__":
    act = sys.argv[1]
    if act=="publish":
        publish()
    elif act=="preflight":
        preflight()
    else:
        evaluate("test" if act=="history" else act)
