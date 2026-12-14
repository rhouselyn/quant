"""Extend the accepted portfolio-tail long model to six more archived weeks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import pure_sleeve_study as pure
import run_pure_backbone_extension as quote_bridge
import run_pure_tail_long_execution as long_model
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
DATA=ROOT/"outputs/weekly_extension_v1/a001"
EXT=ROOT/"outputs/pair43_extension_v1/a001"
TAPE=ROOT/"outputs/p6_reference_extension_v1/a002"
FIT=ROOT/"outputs/pure_daily_backbone_v1/a001"
ADOPTED=ROOT/"outputs/pure_tail_long_execution_v1/a001"
MODEL=ROOT/"outputs/pure_long_net_training_v1/a001"
NAME="L_NEAR40"


def preflight():
    assert pure.read(ADOPTED/"complete.json")["accepted"]["L"]==NAME
    for path in (ADOPTED,EXT):
        for name,h in pure.read(path/"complete.json")["files"].items():
            assert sha(path/name)==h
    assert sha(TAPE/"execution.parquet")==pure.read(TAPE/"execution.json")["frame"]
    pure.dump(OUT/"ready.json",dict(selection=sha(ADOPTED/"selection.json"),extended_bars=sha(DATA/"hfq.parquet")))


def replay():
    long_model.daily.OUT=FIT
    old=long_model.daily.get_panel()
    dates=pd.date_range("2021-01-08","2026-11-20",freq="W-FRI")
    required=pd.read_parquet(EXT/"weeks.parquet",filters=[("ranking","=","rank_43")])
    days=pd.DatetimeIndex(sorted(required.date.unique()))
    assert len(days)==301 and days.isin(dates).all()
    quotes=quote_bridge.extended_panel(DATA/"hfq.parquet",days[-1],old)
    old_ord=pd.read_parquet(EXT/"events.parquet",filters=[("ranking","=","rank_43")])
    base={d:g.set_index("symbol").desired.sort_index() for d,g in old_ord.groupby("date")}
    targets=long_model.proposal("test",days,base,quotes)
    plans={"L":{},NAME:{}}
    prev=pd.Series(dtype=float)
    records=[]
    for d in days:
        b=base[d].sort_index()
        q=targets[d]
        w=long_model.cost.project(b,q,prev,long_model.PENALTIES["NEAR40"])
        plans["L"][d]={(1,n):v for n,v in b.items()}
        plans[NAME][d]={(1,n):v for n,v in w.items()}
        prev=w
        records.extend((d,n,b[n],q[n],v) for n,v in w.items())
    tape=pd.read_parquet(study.ORDERS/"test"/study.TAG/"L20.parquet")
    fresh=pd.read_parquet(TAPE/"execution.parquet")
    frame=pd.concat([tape,fresh[~fresh.date.isin(tape.date)]],ignore_index=True)
    schedule=frame[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date")
    assert list(schedule.date)==list(days)
    source=pd.read_parquet(ADOPTED/"test_weeks.parquet")
    before=pd.read_parquet(ADOPTED/"test_orders.parquet").set_index(["date","symbol"]).target.sort_index()
    comp=pd.DataFrame(records,columns=["date","symbol","base","proposed","target"])
    np.testing.assert_allclose(comp.set_index(["date","symbol"]).loc[before.index].target,before,atol=1e-12,rtol=0)
    weeks,events=zip(*(study.ledger(OUT,"test",k,frame,schedule,v) for k,v in plans.items()))
    weeks,events=pd.concat(weeks,ignore_index=True),pd.concat(events,ignore_index=True)
    full=weeks.set_index(["date","arm","fee"])
    cols=["net","gross_ret","turnover","long_w","short_w","trading_cost","borrow_cost"]
    for w in (source,required.assign(arm="L")):
        w=w.set_index(["date","arm","fee"])
        np.testing.assert_allclose(full.loc[w.index,cols],w[cols],atol=1e-12,rtol=0)
    products=("weeks.parquet","events.parquet","orders.parquet")
    for name,f in zip(products,(weeks,events,comp)):
        save(OUT/name,lambda p:f.to_parquet(p,index=False))
    summary=[]
    from rank_risk_parent import independently_calculated
    for (k,f),v in weeks.groupby(["arm","fee"]):
        for n,z in (("all",v),("new6",v.tail(6)),("new4",v.tail(4))):
            summary.append(dict(arm=k,fee=int(f),period=n,mean_bps=z.net.mean()*1e4,**independently_calculated(z)))
    pure.dump(OUT/"complete.json",dict(summary=summary,prices_bridge=len(old["dates"]),orders_bridge=len(before),
                                     files={k:sha(OUT/k) for k in products}))


def publish(attempt):
    src=ADOPTED/"source"
    mods=["pure_sleeve_study.py","run_cross_rank_expert.py","rank_risk_parent.py","run_pure_daily_backbone.py",
          "run_pure_backbone_execution.py","run_pure_long_net_training.py","run_pure_long_persistence.py"]
    deps=[src/n for n in mods]+[ROOT/"scripts"/n for n in ("run_pure_tail_long_execution.py","run_pure_backbone_extension.py")]
    files=[DATA/"hfq.parquet",TAPE/"execution.json",TAPE/"execution.parquet",FIT/"panel.npz",FIT/"data.json",
           *[MODEL/n for n in ("fit.json","TAIL_42.pt","TAIL_43.pt")]]
    for path in (ADOPTED,EXT):
        files.extend([path/"complete.json",*[path/n for n in pure.read(path/"complete.json")["files"]]])
    study.publish("pure_tail_long_extension",attempt,Path(__file__),ROOT/"docs/research_20261204_pure_tail_long_extension_protocol.md",
                  [*deps,ROOT/"docs/research_20261204_pure_tail_long_extension_a002.md"],files,{"preflight":["ready.json"],"replay":["complete.json","weeks.parquet"]},
                  prerequisite=["pure_tail_long_execution_a001_history","pair43_extension_a001_replay"])


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"replay":replay}[sys.argv[1]]()

