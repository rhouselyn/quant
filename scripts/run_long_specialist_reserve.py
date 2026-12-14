"""Apply the project's previously published pure-long fee budget to its locked specialist."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_characteristic_books as characteristic
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
PARENT = ROOT/"outputs/specialist_refits_v1/a001"
RULE = ROOT/"outputs/side_reserve_v1/a001/fit.json"
FRACTION = 1/(1+2*.003)
FIELDS = ["net","gross_ret","turnover","trading_cost","borrow_cost","short_w","long_w"]


def dump(name,data):
    save(OUT/name,lambda p:p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8"))


def preflight():
    assert json.loads((PARENT/"pure_lock.json").read_text())["sides"]=={"L":"L_COST"}
    assert not json.loads((PARENT/"pure_history.json").read_text())["sides"]
    old=json.loads(RULE.read_text())["side_fractions"]
    np.testing.assert_allclose(FRACTION,old["1"],atol=1e-15,rtol=0)
    np.testing.assert_allclose(1-FRACTION,.006*FRACTION,atol=1e-15,rtol=0)
    dump("fit.json",dict(fraction=FRACTION,rule=sha(RULE),parent=sha(PARENT/"complete.json")))


def evaluate(phase):
    import rank_risk_parent as stats
    signal=study.calendar(phase)
    frame,schedule,p6=study.phase_inputs(phase,signal)
    run=True
    if phase=="test":
        lock=json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        run=lock["passed"]
    plans={"BASE":{}}
    for d,z in signal.items():
        key,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(z) else {(sign,n):1/cap for n in p6.get((d,key),[])[:cap]}
    if run:
        for src,dest in (("L","CASH_L"),("L_COST","RESERVED")):
            raw=pd.read_parquet(PARENT/f"{phase}_events.parquet",filters=[("arm","=",src)])
            assert raw.side.eq(1).all() and not raw.duplicated(["date","symbol"]).any()
            by={d:dict(zip(g.symbol,g.desired)) for d,g in raw.groupby("date")}
            for name,q in ((src,1.),(dest,FRACTION)):
                plans[name]={d:{(1,n):q*v for n,v in by.get(d,{}).items()} for d in signal.index}
    pairs=[]
    for a in plans:
        pair=study.ledger(OUT,phase,a,frame,schedule,plans[a])
        if a in ("L","L_COST"):
            ref=pd.read_parquet(PARENT/f"{phase}_weeks.parquet",filters=[("arm","=",a)]).set_index(["date","fee"])
            got=pair[0].set_index(["date","fee"])[FIELDS]
            np.testing.assert_allclose(got,ref.loc[got.index,FIELDS],atol=1e-12,rtol=0)
        pairs.append(pair)
    study.finish(OUT,phase,list(plans),pairs,lambda t,a:False,lambda t,a:False)
    path=OUT/f"{phase}_metrics.csv"
    t=pd.read_csv(path,dtype={"period":str},float_precision="round_trip")
    rows=[]
    passed=False
    if run:
        full=t[t.period.eq("all")].set_index(["arm","fee"])
        passed=characteristic.pure_gate(t,"RESERVED","L")
        passed=passed and (full.loc["RESERVED"].cagr>full.loc["CASH_L"].cagr).all()
        passed=passed and (full.loc["RESERVED"].max_drawdown<full.loc["L_COST"].max_drawdown).all()
        if phase=="test":
            through=t[t.period.eq("through2025")].set_index(["arm","fee"])
            passed=passed and (through.loc["RESERVED"].cagr>through.loc["L"].cagr).all()
        weekly=pd.concat([pair[0] for pair in pairs])
        for fee,g in weekly.groupby("fee"):
            by=g.pivot(index="date",columns="arm",values="net")
            for a in ("L","CASH_L","L_COST"):
                excess=(by.RESERVED-by[a])*1e4
                rows.append(dict(control=a,fee=fee,**stats.paired(by.RESERVED.to_numpy(),by[a].to_numpy()),
                                 ex_best3=np.sort(excess)[:-3].mean(),
                                 yearly=json.dumps(excess.groupby(excess.index.year).mean().to_dict()),
                                 invested=float(g[g.arm.eq("RESERVED")].long_w.mean())))
    pp=OUT/f"{phase}_attribution.csv"
    save(pp,lambda p:pd.DataFrame(rows,columns=["control","fee","mean_delta_bps","mean_lo_bps","mean_hi_bps","tail10_delta_bps",
        "tail10_lo_bps","tail10_hi_bps","ex_best3","yearly","invested"]).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(passed=bool(passed),metrics=sha(path),attribution=sha(pp)))


def publish(attempt):
    src=PARENT/"source"
    deps=[src/n for n in ("run_characteristic_books.py","run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    files=[RULE,ROOT/"docs/research_20261202_side_reserve_protocol.md",*(PARENT/k for k in ("pure_lock.json","pure_history.json","complete.json")),
           *(PARENT/f"{ph}_{k}.parquet" for ph in ("validation","test") for k in ("weeks","events"))]
    study.publish("long_specialist_reserve",attempt,Path(__file__),ROOT/"docs/research_20261203_long_specialist_reserve_protocol.md",deps,files,
                  {"preflight":["fit.json"],"validation":["pure_lock.json","selection.json","validation_attribution.csv"],
                   "history":["pure_history.json","complete.json","test_attribution.csv"]},prerequisite=["specialist_refits_a001_history","side_reserve_a001_history"])


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
