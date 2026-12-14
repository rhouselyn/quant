"""Measure whether independently validated single-side weights transfer to the fixed hybrid benchmark."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import hybrid_book_benchmark as bench
import pure_sleeve_study as pure
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
LONG=ROOT/"outputs/pure_hybrid_rosters_v1/a001"
SHORT=ROOT/"outputs/pure_backbone_execution_v1/a002"
ARMS=("LONG_WEIGHTS","SHORT_WEIGHTS","BOTH_WEIGHTS")


def by_day(data,arm,sign):
    data=data[data.arm.eq(arm)]
    assert data.side.eq(sign).all() and data.desired.gt(0).all()
    assert not data.duplicated(["date","symbol"]).any()
    return {d:g.set_index("symbol").desired.to_dict() for d,g in data.groupby("date")}


def specialist(root,phase,arm,sign):
    path=root/f"{phase}_events.parquet"
    assert sha(path)==pure.read(root/"complete.json")["files"][path.name]
    return by_day(pd.read_parquet(path),arm,sign)


def select(day,val,original,long,short,arm):
    if pd.isna(val):
        return {}
    side=1 if val>0 else -1
    if side==1 and arm in ("LONG_WEIGHTS","BOTH_WEIGHTS"):
        orders=long[day]
    elif side==-1 and arm in ("SHORT_WEIGHTS","BOTH_WEIGHTS"):
        orders=short.get(day,{})
    else:
        orders=original.get((day,side),{})
    return {(side,s):w for s,w in orders.items()}


def gate(table,arm):
    rows=table[table.period.eq("all")].set_index(["arm","fee"])
    return bool((rows.loc[arm].sharpe>rows.loc["BASE"].sharpe).all() and (rows.loc[arm].mean_delta_bps>0).all())


def evaluate(phase):
    arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    out=[bench.control(phase)]
    detail=[]
    if len(arms)>1:
        g=study.calendar(phase)
        frame,schedule,_=study.phase_inputs(phase,g)
        p=bench.BENCH/f"{phase}_orders.parquet"
        assert sha(p)==bench.read(bench.BENCH/f"{phase}.json")["files"][p.name]
        f=pd.read_parquet(p)
        old={(d,s):dict.fromkeys(t.symbol,1/(20 if s==1 else 10)) for (d,s),t in f.groupby(["date","side"])}
        long=specialist(LONG,phase,"L_TAIL40",1)
        short=specialist(SHORT,phase,"S_DIRECT90",-1)
        assert set(long)==set(g.index)
        for d,v in long.items():
            assert v.keys()==old[d,1].keys()
        for a in arms[1:]:
            orders={d:select(d,z,old,long,short,a) for d,z in g.items()}
            out.append(study.ledger(OUT,phase,a,frame,schedule,orders))
            detail.extend((d,a,1 if z>0 else -1 if pd.notna(z) else 0,len(orders[d]),sum(orders[d].values()))
                          for d,z in g.items())
    save(OUT/f"{phase}_decisions.csv",lambda p:pd.DataFrame(detail,columns=[
        "date","arm","side","names","target_gross"]).to_csv(p,index=False))
    study.finish(OUT,phase,arms,out,gate,gate)


def preflight():
    assert pure.read(LONG/"complete.json")["accepted"]["L"]=="L_TAIL40"
    assert pure.read(SHORT/"complete.json")["accepted"]["S"]=="S_DIRECT90"
    old={("t",1):{"a":1.},("t",-1):{"b":1.}}
    assert select("t",np.nan,old,{},{},"BOTH_WEIGHTS")=={}
    assert select("t",1.,old,{"t":{"a":.9}},{},"LONG_WEIGHTS")=={(1,"a"):.9}
    assert select("t",-1.,old,{},{"t":{"z":.72}},"BOTH_WEIGHTS")=={(-1,"z"):.72}
    assert select("t",-1.,old,{},{},"LONG_WEIGHTS")=={(-1,"b"):1.}
    pure.dump(OUT/"fit.json",dict(long=sha(LONG/"complete.json"),short=sha(SHORT/"complete.json"),
                                 directions="fixed historical control",arms=ARMS))


def publish():
    src=ROOT/"scripts"
    deps=[src/n for n in ("hybrid_book_benchmark.py","pure_sleeve_study.py","run_cross_rank_expert.py")]
    deps.append(ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py")
    files=[LONG/"complete.json",SHORT/"complete.json"]
    for ph in ("validation","test"):
        p=bench.BENCH/(ph+".json")
        files.extend([p,*[bench.BENCH/n for n in bench.read(p)["files"]],
                      LONG/f"{ph}_events.parquet",SHORT/f"{ph}_events.parquet"])
    study.publish("hybrid_weight_bridge","a001",Path(__file__),ROOT/"docs/research_20261204_hybrid_weight_bridge_protocol.md",
                  deps,files,{"preflight":["fit.json"],"validation":["selection.json","validation_decisions.csv"],
                             "history":["complete.json","test_metrics.csv"]},
                  prerequisite=["pure_hybrid_rosters_a001_history","pure_backbone_execution_a002_history"])


if __name__=="__main__":
    a=sys.argv[1]
    if a in ("preflight","publish"):
        {"preflight":preflight,"publish":publish}[a]()
    else:
        evaluate("test" if a=="history" else a)

