"""Carry the locked single-sided strategy through two further archived weeks."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_side_experts as prior
import run_side_specialist_blends as blend
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
PARENT=ROOT/"outputs/specialist_risk_budget_v1/a001"
ARMS=("S","S_CASH80")
MEASURES=["net","gross_ret","turnover","trading_cost","borrow_cost","long_w","short_w"]


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def preflight():
    receipt=json.loads((PARENT/"complete.json").read_text())
    assert sha(PARENT/"test_weeks.parquet")==receipt["files"]["test_weeks.parquet"]
    assert json.loads((PARENT/"pure_history.json").read_text())["sides"]=={"S":"S_CASH80"}
    dump("ready.json",dict(parent=sha(PARENT/"pure_history.json"),reference=sha(PARENT/"test_weeks.parquet")))


def independent(events,fee,week,prev):
    filled=events[events.filled>0]
    assert filled.side.eq(-1).all() and filled.symbol.is_unique
    current=dict(zip(filled.symbol,filled.filled))
    asset=dict(zip(filled.symbol,filled.asset_r.fillna(0.)))
    gross=-sum(v*asset[k] for k,v in current.items())
    turn=sum(abs(current.get(k,0.)-prev.get(k,0.)) for k in set(current)|set(prev))
    trade=turn*fee/10000
    borrow=sum(current.values())*{10:.0835,30:.12}[fee]*(week.exit_at-week.entry_at).total_seconds()/86400/365
    net=gross-trade-borrow
    return net,{k:v*(1+asset[k])/(1+net) for k,v in current.items()}


def extension():
    d=pd.read_parquet(blend.DYT/"report/weekly.parquet",columns=["date"],filters=[
        ("phase","=","test"),("book","=","S10"),("arm","=","DYT_SELF"),("seed","=",44),("trade_bps","=",10)])
    dates=pd.DatetimeIndex(d.date.sort_values())
    np.testing.assert_array_equal(dates[:-2],study.calendar("test").index)
    np.testing.assert_array_equal(dates[-2:],pd.to_datetime(["2026-10-16","2026-10-23"]))
    frame,schedule,_,experts=prior.baskets("test",pd.Series(0.,index=dates))
    alt=blend.alternatives("test",frame,dates,{"S"})
    orders={a:{} for a in ARMS};last=set()
    for day in dates:
        primary,other=experts[day,"short"],alt[day,"S"]
        orders["S"][day]={(-1,s):.1 for s in primary}
        mixed=blend.merge(primary,other,last,10,"STICKY");last=set(primary)|set(other)
        orders["S_CASH80"][day]={(-1,s):.8*w for s,w in mixed.items()}
    ref=pd.read_parquet(PARENT/"test_weeks.parquet").set_index(["arm","fee","date"])
    weeks=[];events=[];worst=0.
    for arm in ARMS:
        w,e=study.ledger(OUT,"test",arm,frame,schedule,orders[arm]);weeks.append(w);events.append(e)
        for fee,g in w.groupby("fee"):
            prior_rows=g.iloc[:-2].set_index("date")[MEASURES]
            np.testing.assert_allclose(prior_rows,ref.loc[arm,fee].loc[prior_rows.index,MEASURES],rtol=0,atol=1e-12)
            prev={}
            for week in g.itertuples():
                net,prev=independent(e[e.date.eq(week.date)],fee,week,prev)
                worst=max(worst,abs(net-week.net));assert abs(net-week.net)<1e-12
    w=pd.concat(weeks);e=pd.concat(events);new=w[w.date.isin(dates[-2:])]
    save(OUT/"weeks.parquet",lambda p:w.to_parquet(p,index=False))
    save(OUT/"events.parquet",lambda p:e.to_parquet(p,index=False))
    save(OUT/"two_weeks.csv",lambda p:new.to_csv(p,index=False))
    result=new.groupby(["arm","fee"]).net.agg(lambda r:(1+r).prod()-1).rename("compound").reset_index()
    save(OUT/"compounded.csv",lambda p:result.to_csv(p,index=False))
    dump("complete.json",dict(weeks=len(dates),weekly_rows=len(w),max_abs_error=worst,prefix_checked=295,
                              files={n:sha(OUT/n) for n in ("ready.json","weeks.parquet","events.parquet","two_weeks.csv","compounded.csv")}))


def publish(attempt):
    src=PARENT/"source"
    files=[Path(p) for p in json.loads((PARENT/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    files.extend([PARENT/"pure_history.json",PARENT/"complete.json",PARENT/"test_weeks.parquet"])
    study.publish("pure_short_extension",attempt,Path(__file__),ROOT/"docs/research_20261203_pure_short_extension_protocol.md",
                  [src/n for n in ("run_side_specialist_blends.py","run_offshore_equity.py","run_characteristic_books.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  files,{"preflight":["ready.json"],"extension":["complete.json","two_weeks.csv","compounded.csv"]},
                  prerequisite="specialist_risk_budget_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"extension":extension}[sys.argv[1]]()
