"""Combine desired names across different trained architectures within each side."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_constituent_tail as tail
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
FAMILIES={
    "finance_faithful":["research_P4_F0_s42_a1","research_P5_F0_s42_a1"],
    "group_fox":["research_FOX_F0_s42_a1"],
    "model_extensions":["research_P4GROUP_F0_s42_a1","research_BDIFF2_F0_s42_a1"],
    "m6_history":["M6FROZEN_e8_ensemble","M6ADALN_e8_ensemble"],
    "kit_transfer_seed":["KITWEEK_e8_ensemble","KITDAILY_e8_ensemble","KITCANDLE_e8_ensemble"],
    "p6_tail":["research_P6TAIL_F0_s42_a1"],
    "industry_cluster_moe":["research_IC2_FFN64_L4_F0_s42_a1"],
    "grouped_ffn_ap_single_seed":["research_APGATE_FFN4_L4_F0_s42_a1"]}
KINDS=("HALF","WEIGHT","TOP")
FIELDS=["net","gross_ret","turnover","trading_cost","borrow_cost","long_w","short_w"]


def report(family):
    return ROOT/"outputs"/(family+"_v1")/("report_2" if family=="m6_history" else "report")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,allow_nan=False,indent=2),encoding="utf8"))


def source(family,phase,side):
    names=FAMILIES[family];sgn,cap,book=(1,20,"L20") if side=="L" else (-1,10,"S10")
    filters=[("phase","=",phase),("book","=",book),("portfolio","in",names),("trade_bps","=",10),
             ("missing_penalty","=",0.),("borrow_annual","=",.0835),("coverage_scope","=","full_calendar")]
    f=pd.read_parquet(report(family)/"trade_events.parquet",columns=["date","portfolio","symbol","side","desired"],filters=filters)
    assert not f.duplicated(["date","portfolio","symbol"]).any() and (f.side==sgn).all() and np.allclose(f.desired,1/cap)
    return {(d,m):g.set_index("symbol").desired.to_dict() for (d,m),g in f.groupby(["date","portfolio"])}


def combine(ref,books,cap):
    gross=sum(ref.values())
    votes={};average={}
    for group in books:
        unit=1/(len(books)*len(group))
        for book in group:
            for name,w in book.items():
                votes[name]=votes.get(name,0.)+unit
                average[name]=average.get(name,0.)+unit*w
    if not ref:
        return {k:{} for k in KINDS},votes
    total=sum(average.values())
    half=({n:.5*(ref.get(n,0.)+gross*average.get(n,0.)/total) for n in sorted(set(ref)|set(average))}
          if total else ref.copy())
    tilted={n:w*(1+votes.get(n,0.)) for n,w in ref.items()}
    factor=gross/sum(tilted.values());tilted={n:w*factor for n,w in tilted.items()}
    names=sorted(set(votes)|set(ref),key=lambda n:(-round((len(books)*votes.get(n,0.)+int(n in ref))/(len(books)+1),12),-ref.get(n,0.),n))
    top={n:gross/cap for n in names[:cap]}
    return dict(HALF=half,WEIGHT=tilted,TOP=top),votes


def preflight():
    s,v=combine({"A":.4,"B":.4},[[{"A":.5,"C":.5},{"B":.5,"C":.5}],[{"A":.5,"B":.5}]],2)
    np.testing.assert_allclose([v["A"],v["B"],v["C"]],[.75,.75,.5])
    assert set(s["TOP"])=={"A","B"}
    assert all(np.isclose(sum(w.values()),.8) for w in s.values())
    empty,_=combine({},[[{"X":1.}]],1);assert not any(empty.values())
    dump("fit.json",dict(families=FAMILIES,hierarchical_votes=True,side_budget=True))


def original_week(family,member,side,phase):
    filt=[("phase","=",phase),("book","=","L20" if side=="L" else "S10"),("portfolio","=",member),
          ("missing_penalty","=",0.),("coverage_scope","=","full_calendar")]
    f=pd.read_parquet(report(family)/"weekly.parquet",columns=["date","trade_bps","borrow_annual",*FIELDS],filters=filt)
    return f[(f.trade_bps.eq(10)&f.borrow_annual.eq(.0835))|(f.trade_bps.eq(30)&f.borrow_annual.eq(.12))].rename(columns={"trade_bps":"fee"})


def reference(side,phase):
    if side=="L":
        return pd.read_parquet(tail.LONG,filters=[("phase","=",phase),("arm","=","PAIR_REPLACE_full"),("book","=","L20")]).rename(columns={"trade_bps":"fee"})
    return pd.read_parquet(tail.PARENT/f"{phase}_weeks.parquet",filters=[("arm","=","S_CASH80")])


def check(replay,ref):
    w=replay.set_index(["date","fee"])[FIELDS]
    assert w.index.is_unique
    np.testing.assert_allclose(w,ref.set_index(["date","fee"]).loc[w.index,FIELDS],atol=1e-12,rtol=0)


def controls():
    phase="validation";signal=study.calendar(phase)
    frame,schedule,_=study.phase_inputs(phase,signal)
    summary=[];counts=[]
    for side,sign in (("L",1),("S",-1)):
        ref=reference(side,phase)
        nets={fee:{"REFERENCE":ref.loc[ref.fee.eq(fee)].set_index("date").net} for fee in (10,30)}
        for family,members in FAMILIES.items():
            raw=source(family,phase,side)
            for member in members:
                orders={d:{(sign,n):v for n,v in raw.get((d,member),{}).items()} for d in signal.index}
                key=family+"_"+member
                rw,_=study.ledger(OUT,phase,key,frame,schedule,orders)
                check(rw,original_week(family,member,side,phase))
                for fee in (10,30):
                    nets[fee][key]=rw[rw.fee.eq(fee)].set_index("date").net
                counts.append(dict(family=family,side=side,member=member,weeks=len(signal)))
        for fee,series in nets.items():
            w=pd.DataFrame(series).sort_index()
            adverse=w.REFERENCE.nsmallest(int(np.ceil(.10*len(w)))).index
            for a in w:
                for b in w:
                    summary.append(dict(side=side,fee=fee,first=a,second=b,correlation=w[a].corr(w[b]),
                                        first_tail_bps=w.loc[adverse,a].mean()*1e4))
    save(OUT/"validation_diversity.csv",lambda p:pd.DataFrame(summary).to_csv(p,index=False))
    dump("controls.json",dict(checks=counts,fields=FIELDS,rows=len(summary)))


def evaluate(phase):
    signal=study.calendar(phase)
    if phase=="validation":sides={"L":KINDS,"S":KINDS}
    else:
        lock=json.loads((OUT/"pure_lock.json").read_text());assert sha(OUT/"validation_metrics.csv")==lock["metrics"]
        sides={s:[a.split("_")[1]] for s,a in lock["sides"].items()}
    arms=["BASE",*[a for s,ks in sides.items() for a in (s,*[s+"_"+k for k in ks])]]
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    orders={a:{} for a in arms};votes=[];overlaps=[]
    for d,z in signal.items():
        key,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((d,key),[])[:cap]}
    if "S" in sides:
        short=pd.read_parquet(tail.PARENT/f"{phase}_events.parquet",filters=[("arm","=","S_CASH80")],columns=["date","symbol","desired"])
        short_by_day={d:g.set_index("symbol").desired.to_dict() for d,g in short.groupby("date")}
    for side,kinds in sides.items():
        sign,cap=(1,20) if side=="L" else (-1,10)
        raw={family:source(family,phase,side) for family in FAMILIES}
        for d in signal.index:
            ref={n:1/20 for n in experts[d,"long"]} if side=="L" else short_by_day.get(d,{})
            books=[[raw[f].get((d,m),{}) for m in ms] for f,ms in FAMILIES.items()]
            plans,score=combine(ref,books,cap)
            for a,targets in [(side,ref),*[(side+"_"+k,plans[k]) for k in kinds]]:
                orders[a][d]={(sign,n):v for n,v in targets.items()}
            votes.extend(dict(date=d,side=side,symbol=n,vote=v,reference=ref.get(n,0.)) for n,v in score.items())
            for (f,ms),group in zip(FAMILIES.items(),books):
                for m,g in zip(ms,group):
                    union=set(g)|set(ref)
                    overlaps.append(dict(date=d,side=side,family=f,member=m,jaccard=len(set(g)&set(ref))/len(union) if union else None))
    save(OUT/f"{phase}_votes.parquet",lambda p:pd.DataFrame(votes).to_parquet(p,index=False))
    save(OUT/f"{phase}_overlap.csv",lambda p:pd.DataFrame(overlaps).to_csv(p,index=False))
    pairs=[]
    for a in arms:
        result=study.ledger(OUT,phase,a,frame,schedule,orders[a])
        if a in sides:check(result[0],reference(a,phase))
        pairs.append(result)
    study.finish(OUT,phase,arms,pairs,lambda t,a:False,lambda t,a:False)
    path=OUT/f"{phase}_metrics.csv";t=pd.read_csv(path,dtype={"period":str})
    ann=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    w=pd.concat([p[0] for p in pairs]);stats=[];winners={}
    import rank_risk_parent as metrics
    for s,ks in sides.items():
        ok=[s+"_"+k for k in ks if tail.characteristic.pure_gate(t,s+"_"+k,s)]
        if ok:winners[s]=max(ok,key=lambda a:(ann.loc[a]-ann.loc[s]).min())
        for fee in (10,30):
            by=w[w.fee.eq(fee)].pivot(index="date",columns="arm",values="net")
            for k in ks:
                a=s+"_"+k;stats.append(dict(arm=a,fee=fee,**metrics.paired(by[a].to_numpy(),by[s].to_numpy())))
    pp=OUT/f"{phase}_pure_pairs.csv";save(pp,lambda p:pd.DataFrame(stats).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=winners,metrics=sha(path),pairs=sha(pp)))


def publish(attempt):
    src=ROOT/"outputs/constituent_tail_v1/a002/source"
    deps=[src/n for n in ("run_constituent_tail.py","run_characteristic_books.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]
    files=[tail.LONG,prior.M6,tail.PARENT/"pure_history.json",
           *(report(f)/n for f in FAMILIES for n in ("trade_events.parquet","weekly.parquet"))]
    for p in ("validation","test"):
        files.extend([tail.PARENT/f"{p}_events.parquet",tail.PARENT/f"{p}_weeks.parquet",prior.PAIR/p/"full_L20.parquet"])
    study.publish("architecture_ballots",attempt,Path(__file__),ROOT/"docs/research_20261203_architecture_ballots_protocol.md",
                  deps,files,{"preflight":["fit.json"],"controls":["controls.json","validation_diversity.csv"],
                              "validation":["selection.json","pure_lock.json"],"history":["complete.json","pure_history.json"]},
                  prerequisite="constituent_tail_a002_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"controls":controls,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
