"""Evaluate the validated stock networks on standalone B0-long and P6-short rosters."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import hybrid_book_benchmark as bench
import pure_sleeve_study as pure
import run_pure_backbone_extension as quotes
import run_pure_daily_backbone as daily
import run_pure_tail_long_execution as long_model
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
PRE=ROOT/"outputs/pure_daily_backbone_v1/a001"
TAIL=ROOT/"outputs/pure_long_net_training_v1/a001"
LONG=ROOT/"outputs/pure_tail_long_execution_v1/a001"
SHORT=ROOT/"outputs/pure_backbone_execution_v1/a002"
EXTRA=ROOT/"outputs/p6_reference_extension_v1/a002"
DATA=ROOT/"outputs/weekly_extension_v1/a001"
MODEL="CONV_LIST"
RULES=("TAIL40","CONV100","CONV72")


def targets(g,unit):
    assert not g.duplicated(["date","symbol"]).any()
    return {d:pd.Series(unit,index=pd.Index(f.symbol.sort_values(),name="symbol"),dtype=float)
            for d,f in g.groupby("date")}


def roster(phase):
    path=bench.BENCH/f"{phase}_orders.parquet"
    assert sha(path)==bench.read(bench.BENCH/f"{phase}.json")["files"][path.name]
    f=pd.read_parquet(path)
    return {s:targets(f[f.side.eq(sign)],unit) for s,sign,unit in (("L",1,.05),("S",-1,.1))}


def as_orders(days,book,sign):
    return {d:{(sign,s):w for s,w in book.get(d,pd.Series(dtype=float)).items()} for d in days}


def short_scores(pack,days,book,scale):
    daily.OUT=PRE
    scores=daily.infer(pack,days,"S",[MODEL])
    return {d:daily.choose("TILT",book.get(d,pd.Series(dtype=float)),scores[d][MODEL].sum(1),[],10)*scale
            for d in days}


def long_scores(pack,days,book):
    proposals=long_model.proposal("test",days,book,pack)
    old=pd.Series(dtype=float)
    positions={}
    for d in days:
        old=long_model.cost.project(book[d],proposals[d],old,long_model.PENALTIES["NEAR40"])
        positions[d]=old
    return positions


def evaluate(phase):
    selected=pure.requested(OUT,phase,RULES)
    selected["L"]=[k for k in selected["L"] if k=="TAIL40"]
    selected["S"]=[k for k in selected["S"] if k.startswith("CONV")]
    days=study.calendar(phase).index
    f,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=days))
    book=roster(phase)
    results={"L":[study.ledger(OUT,phase,"L",f,schedule,as_orders(days,book["L"],1))],
             "S":[study.ledger(OUT,phase,"S",f,schedule,as_orders(days,book["S"],-1))]}
    if phase=="validation" or selected["S"]:
        low={d:x*.72 for d,x in book["S"].items()}
        results["S"].append(study.ledger(OUT,phase,"S72REF",f,schedule,as_orders(days,low,-1)))
    detail=[]
    if any(selected.values()):
        daily.OUT=PRE
        pack=daily.get_panel()
        for side,variants in selected.items():
            for k in variants:
                w=long_scores(pack,days,book[side]) if side=="L" else short_scores(pack,days,book[side],.72 if k=="CONV72" else 1.)
                sign=1 if side=="L" else -1
                label=side+"_"+k
                results[side].append(study.ledger(OUT,phase,label,f,schedule,as_orders(days,w,sign)))
                detail.extend((d,label,n,float(v)) for d,p in w.items() for n,v in p.items())
    save(OUT/(phase+"_weights.parquet"),lambda p:pd.DataFrame(detail,columns=["date","arm","symbol","target"]).to_parquet(p,index=False))
    pure.finish(OUT,phase,results)


def extension():
    # The seven independently archived P6 rosters start one week before the six added decisions.
    # All accounts enter that warmup from cash before comparing the six weeks.
    execution=EXTRA/"execution.parquet"
    assert sha(execution)==pure.read(EXTRA/"execution.json")["frame"]
    orders=EXTRA/"orders.parquet"
    assert sha(orders)==pure.read(EXTRA/"complete.json")["files"][orders.name]
    f=pd.read_parquet(execution)
    schedule=f[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date")
    days=pd.DatetimeIndex(schedule.date)
    assert len(days)==7 and days[-1]==pd.Timestamp("2026-11-20")
    book=targets(pd.read_parquet(orders,filters=[("side","=","short")]),.1)
    daily.OUT=PRE
    pack=quotes.extended_panel(DATA/"hfq.parquet",days[-1],daily.get_panel())
    weights=short_scores(pack,days,book,1.)
    specs={"P6":book,"P6_72":{d:g*.72 for d,g in book.items()},"CONV100":weights,"CONV72":{d:g*.72 for d,g in weights.items()}}
    pairs=[study.ledger(OUT,"extra",k,f,schedule,as_orders(days,v,-1)) for k,v in specs.items()]
    w=pd.concat([a for a,_ in pairs],ignore_index=True)
    e=pd.concat([b for _,b in pairs],ignore_index=True)
    stats=[]
    for (a,fee),g in w.groupby(["arm","fee"]):
        g=g[g.date.ne(days[0])]
        stats.append(dict(arm=a,fee=int(fee),weeks=len(g),compound=(1+g.net).prod()-1,
                          mean_bps=g.net.mean()*1e4,gross_bps=g.gross_ret.mean()*1e4,
                          trade_bps=g.trading_cost.mean()*1e4,borrow_bps=g.borrow_cost.mean()*1e4))
    for k,d in (("extra_weeks.parquet",w),("extra_events.parquet",e)):
        save(OUT/k,lambda p:d.to_parquet(p,index=False))
    pure.dump(OUT/"extra.json",dict(metrics=stats,files={n:sha(OUT/n) for n in ("extra_weeks.parquet","extra_events.parquet")}))


def preflight():
    assert pure.read(LONG/"complete.json")["accepted"]["L"]=="L_NEAR40"
    assert pure.read(SHORT/"complete.json")["accepted"]["S"]=="S_DIRECT90"
    for path in (PRE,TAIL):
        f=pure.read(path/"fit.json")
        prefix="S_CONV_LIST_" if path==PRE else "TAIL_"
        for seed in (42,43):
            k=prefix+str(seed)
            assert sha(path/(k+".pt"))==f[k]["weights"]
    for ph in ("validation","test"):
        z=roster(ph)
        assert all(len(f)==20 for f in z["L"].values())
        assert all(len(f)==10 for f in z["S"].values())
    pure.dump(OUT/"fit.json",dict(long=sha(LONG/"complete.json"),short=sha(SHORT/"complete.json"),
                                 rules={"L":["TAIL40"],"S":["CONV100","CONV72"]},no_direction_decision=True))


def publish():
    src=ROOT/"scripts"
    sources=[src/n for n in ("hybrid_book_benchmark.py","pure_sleeve_study.py","run_pure_tail_long_execution.py",
                             "run_pure_backbone_extension.py","run_pure_long_persistence.py","run_pure_long_net_training.py",
                             "run_pure_backbone_execution.py","run_pure_daily_backbone.py","run_cross_rank_expert.py")]
    sources.append(ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py")
    inputs=[DATA/"hfq.parquet",*[EXTRA/n for n in ("complete.json","execution.json","execution.parquet","orders.parquet")],
            *[PRE/n for n in ("panel.npz","data.json","fit.json","S_CONV_LIST_42.pt","S_CONV_LIST_43.pt")],
            *[TAIL/n for n in ("fit.json","TAIL_42.pt","TAIL_43.pt")],LONG/"complete.json",SHORT/"complete.json"]
    for ph in ("validation","test"):
        inputs.extend([bench.BENCH/n for n in (ph+".json",ph+"_orders.parquet")])
    stages={"preflight":["fit.json"],"validation":["selection.json","validation_weights.parquet"],
            "history":["complete.json","test_metrics.csv"],"extension":["extra.json","extra_weeks.parquet"]}
    study.publish("pure_hybrid_rosters","a001",Path(__file__),ROOT/"docs/research_20261204_pure_hybrid_rosters_protocol.md",
                  sources,inputs,stages,prerequisite=["pure_tail_long_execution_a001_history","pure_backbone_execution_a002_history",
                                                     "p6_reference_extension_a002_replay","hybrid_benchmark_a001_test"])


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    a=sys.argv[1]
    if a in ("publish","preflight","extension"):
        {"publish":publish,"preflight":preflight,"extension":extension}[a]()
    else:
        evaluate("test" if a=="history" else a)

