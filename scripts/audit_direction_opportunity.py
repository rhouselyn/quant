"""Explain the timing return of the actual locked books using published weekly accounts."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
PURE=ROOT/"outputs/p6_muon_linear_seeds_v1/report/weekly.parquet"
INDEX=ROOT/"outputs/market_bar_inputs_v1/sources/399317.json"


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def market():
    j=json.loads(INDEX.read_bytes())["data"];assert str(j["indexCode"])=="399317"
    f=pd.DataFrame(j["data"],columns=j["item"]);f.index=pd.to_datetime(f.timestamp)
    assert f.index.is_unique
    return pd.to_numeric(f.open).sort_index()


def preflight():
    direction=np.array([1.,0.]);l=np.array([.03,-.04]);s=np.array([-.01,.05]);c=.001
    delta=(direction-.5)*(l-s+c)
    np.testing.assert_allclose(delta,direction*l+(1-direction)*(s-c)-.5*(l+s-c))
    dump("ready.json",dict(identity=True,index=sha(INDEX),pure=sha(PURE)))


def audit(phase):
    signal=study.calendar(phase);d=signal.index
    f=pd.read_parquet(PURE,filters=[("phase","=",phase),("arm","=","P6_MUON_SQRELU_linear"),("ensemble","=",True)])
    base=pd.read_parquet(study.REFERENCE/f"{phase}_weeks.parquet",filters=[("arm","=","top_equal")])
    idx=market();rows=[];summary=[];err=0.
    for fee in (10,30):
        l,s=[f[f.book.eq(k)&f.trade_bps.eq(fee)].set_index("date").loc[d] for k in ("L20","S10")]
        b=base[base.fee.eq(fee)].set_index("date").loc[d]
        np.testing.assert_array_equal(l.entry_at,s.entry_at);np.testing.assert_array_equal(l.exit_at,s.exit_at)
        u=pd.DataFrame(index=d);u["date"]=d;u["fee"]=fee;u["active"]=signal.notna()
        u["long_action"]=(signal>0).astype(float).where(u.active)
        a=u.long_action;u["gross_long"]=l.gross_ret;u["gross_short"]=s.gross_ret;u["borrow_short"]=s.borrow_cost
        gross=a*l.gross_ret+(1-a)*s.gross_ret;borrow=(1-a)*s.borrow_cost
        for value,target in ((gross.fillna(0),b.gross_ret),(borrow.fillna(0),b.borrow_cost)):
            err=max(err,float((value-target).abs().max()));np.testing.assert_allclose(value,target,atol=1e-12,rtol=0)
        u["gap"]=l.gross_ret-s.gross_ret+s.borrow_cost
        u["timing"]=(a-.5)*u.gap;u["transaction_cost"]=b.trading_cost
        u["hit"]=(a.eq(1)==u.gap.ge(0)).where(u.active)
        begin=pd.DatetimeIndex(l.entry_at).tz_localize(None).normalize();end=pd.DatetimeIndex(l.exit_at).tz_localize(None).normalize()
        u["market"]=idx.reindex(end).to_numpy()/idx.reindex(begin).to_numpy()-1
        u["market_gap"]=(l.long_w+s.short_w)*u.market
        u["other_gap"]=u.gap-u.market_gap-u.borrow_short
        u["market_timing"]=(a-.5)*u.market_gap;u["other_timing"]=(a-.5)*u.other_gap;u["carry_timing"]=(a-.5)*u.borrow_short
        q=u.loc[u.active];largest=q.gap.abs().nlargest(int(np.ceil(.1*len(q)))).index;u["big"]=u.index.isin(largest)
        for tag,g in (("ALL",q),("TOP10",q.loc[largest]),("REST",q.drop(largest))):
            obs=g.dropna(subset=["market"]);aa=obs.long_action.eq(1)
            ones=g.hit.astype(bool)
            summary.append(dict(phase=phase,fee=fee,subset=tag,weeks=len(g),long_weeks=int(g.long_action.sum()),
                       winning=int(ones.sum()),accuracy=float(ones.mean()),weighted_hit=g.loc[ones].gap.abs().sum()/g.gap.abs().sum(),
                       mean_abs_gap_bps=g.gap.abs().mean()*1e4,timing_bps=g.timing.mean()*1e4,total_timing_bps=g.timing.sum()*1e4,
                       market_weeks=len(obs),market_hits=int((aa==obs.market.ge(0)).sum()),market_gap_agree=int((obs.gap.ge(0)==obs.market.ge(0)).sum()),
                       market_timing_bps=obs.market_timing.mean()*1e4,other_timing_bps=obs.other_timing.mean()*1e4,
                       carry_timing_bps=obs.carry_timing.mean()*1e4,covered_timing_bps=obs.timing.mean()*1e4,
                       base_trading_bps=g.transaction_cost.mean()*1e4))
        rows.append(u.reset_index(drop=True))
    detail=OUT/f"{phase}_details.parquet";totals=OUT/f"{phase}_summary.csv"
    save(detail,lambda p:pd.concat(rows,ignore_index=True).to_parquet(p,index=False))
    save(totals,lambda p:pd.DataFrame(summary).to_csv(p,index=False))
    result=dict(phase=phase,weeks=len(d),no_signal=int(signal.isna().sum()),max_base_error=err,
                files={detail.name:sha(detail),totals.name:sha(totals)},pure=sha(PURE),index=sha(INDEX))
    if phase=="test":result["validation"]=sha(OUT/"validation.json")
    dump("validation.json" if phase=="validation" else "complete.json",result)


def publish(attempt):
    src=ROOT/"outputs/side_experts_v1/a001/source"
    study.publish("direction_opportunity",attempt,Path(__file__),ROOT/"docs/research_20261203_direction_opportunity_protocol.md",
                  [src/"run_cross_rank_expert.py"],[PURE,INDEX],{"preflight":["ready.json"],
                  "validation":["validation.json","validation_details.parquet"],"history":["complete.json","test_summary.csv"]})


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"validation":lambda:audit("validation"),"history":lambda:audit("test")}[sys.argv[1]]()
