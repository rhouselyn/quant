"""Extend the accepted pure-short backbone using two more weeks with archived orders."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import pure_sleeve_study as pure
import run_pure_daily_backbone as daily
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
FIT=ROOT/"outputs/pure_daily_backbone_v1/a001"
WIN=ROOT/"outputs/pure_backbone_execution_v1/a002"
SHORT=ROOT/"outputs/pure_short_extension_v1/a001"
EXTRA=pd.DatetimeIndex(["2026-10-16","2026-10-23"])


def preflight():
    c=pure.read(WIN/"complete.json")
    assert c["accepted"]["S"]=="S_DIRECT90"
    for path in (SHORT,WIN):
        for k,v in pure.read(path/"complete.json")["files"].items():
            assert sha(path/k)==v
    pure.dump(OUT/"ready.json",dict(winner=sha(WIN/"complete.json"),roster=sha(SHORT/"complete.json")))


def extended_panel(quotes, end, old):
    fields=["close","open","high","low","volume","amount"]
    prices=pd.read_parquet(quotes,columns=["date","symbol",*fields],filters=[("date","<=",end)])
    prices=prices[prices.volume.gt(0)]
    cols=[prices.pivot(index="date",columns="symbol",values=k).sort_index() for k in fields]
    dates,names=cols[0].index,cols[0].columns
    x=daily.input_channels(*cols)
    train=x[dates<pd.Timestamp("2018")]
    lo,med,hi=np.nanpercentile(train.reshape(-1,x.shape[-1]),[25,50,75],axis=0)
    x=np.clip((x-med)/np.maximum(hi-lo,.05),-6,6)
    ok=np.isfinite(x)
    x=np.concatenate([np.where(ok,x,0.),ok.all(-1)[...,None]],axis=-1).astype("float32")
    np.testing.assert_array_equal(names,old["names"])
    np.testing.assert_array_equal(dates[:len(old["dates"])],old["dates"])
    np.testing.assert_array_equal(x[:len(old["dates"])],old["x"])
    return dict(dates=dates.to_numpy(),names=old["names"],x=x)


def replay():
    daily.OUT=FIT
    old=daily.get_panel()
    pack=extended_panel(daily.QUOTES,EXTRA[-1],old)
    prev=pd.read_parquet(WIN/"test_weeks.parquet")
    days=pd.DatetimeIndex(sorted(prev.date.unique())).append(EXTRA)
    forecast=daily.infer(pack,days,"S",["CONV_LIST"])
    f=pd.read_parquet(SHORT/"events.parquet",filters=[("arm","=","S_CASH80")])
    base={d:g.set_index("symbol").desired.sort_index() for d,g in f.groupby("date")}
    frame,schedule,_=study.phase_inputs("test",pd.Series(0.,index=days))
    orders={"S":{},"S_DIRECT90":{}}
    evidence=[]
    for d in days:
        b=base.get(d,pd.Series(dtype=float))
        components=forecast[d]["CONV_LIST"]
        score=components.sum(1)
        w=daily.choose("TILT",b,score,[],10)*.9
        orders["S"][d]={(-1,n):z for n,z in b.items()}
        orders["S_DIRECT90"][d]={(-1,n):z for n,z in w.items()}
        for n,z in w.items():
            evidence.append((d,n,z,score.get(n,np.nan)))
    g=pd.DataFrame(evidence,columns=["date","symbol","target","score"]).set_index(["date","symbol"])
    expected=pd.read_parquet(WIN/"test_inventory.parquet",filters=[("rule","=","DIRECT90")]).set_index(["date","symbol"]).target.sort_index()
    np.testing.assert_allclose(g.loc[expected.index].target,expected,rtol=0,atol=1e-12)
    w,e=zip(*(study.ledger(OUT,"test",k,frame,schedule,a) for k,a in orders.items()))
    w,e=pd.concat(w),pd.concat(e)
    compare=w.set_index(["date","fee","arm"])
    fields=["net","gross_ret","turnover","trading_cost","borrow_cost","short_w"]
    for p in (prev[prev.arm.isin(orders)],pd.read_parquet(SHORT/"weeks.parquet",filters=[("arm","=","S_CASH80")]).assign(arm="S")):
        p=p.set_index(["date","fee","arm"])
        np.testing.assert_allclose(compare.loc[p.index,fields],p[fields],rtol=0,atol=1e-12)
    columns=("weeks.parquet","events.parquet","orders.parquet")
    for k,value in zip(columns,(w,e,g.reset_index())):
        save(OUT/k,lambda p:value.to_parquet(p,index=False))
    two=w[w.date.isin(EXTRA)]
    rows=[]
    for (k,f),z in two.groupby(["arm","fee"]):
        rows.append(dict(arm=k,fee=int(f),compound=float((1+z.net).prod()-1),weeks=dict(zip(z.date.dt.strftime("%Y-%m-%d"),z.net))))
    pure.dump(OUT/"complete.json",dict(orders_bridge=len(expected),old_days=len(old["dates"]),comparison=rows,
                                      files={k:sha(OUT/k) for k in columns}))


def publish():
    src=FIT/"source"
    dependencies=[src/n for n in ("run_pure_daily_backbone.py","pure_sleeve_study.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    files=[daily.QUOTES,*[FIT/n for n in ("panel.npz","data.json","fit.json","S_CONV_LIST_42.pt","S_CONV_LIST_43.pt")],
           *[WIN/n for n in ("complete.json",*pure.read(WIN/"complete.json")["files"])],
           *[SHORT/n for n in ("complete.json",*pure.read(SHORT/"complete.json")["files"])]]
    study.publish("pure_backbone_extension","a001",Path(__file__),ROOT/"docs/research_20261204_pure_backbone_extension_protocol.md",
                  dependencies,files,{"preflight":["ready.json"],"replay":["complete.json","weeks.parquet"]},
                  prerequisite="pure_backbone_execution_a002_history")


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    {"publish":publish,"preflight":preflight,"replay":replay}[sys.argv[1]]()

