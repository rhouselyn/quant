"""Check the 301-week pure accounts and price each new fill against the extended tape."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_cross_rank_expert import sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/pair43_extension_v1/a001"
DEST=ROOT/"docs/evidence/20261204_pair43_extension/acceptance.json"


def main():
    complete=json.loads((OUT/"complete.json").read_text(encoding="utf8"))
    assert all(sha(OUT/n)==h for n,h in complete["files"].items())
    e=pd.read_parquet(OUT/"events.parquet")
    w=pd.read_parquet(OUT/"weeks.parquet").sort_values(["ranking","fee","date"])
    assert e.side.eq(1).all() and np.allclose(e.desired,.05)
    tape_path=ROOT/"outputs/p6_reference_extension_v1/a002/execution.parquet"
    tape=pd.read_parquet(tape_path)
    t=e[e.date.ge("2026-10-30")].merge(tape,on=["date","symbol"],validate="many_to_one")
    assert len(t)==160 and t.long_entry.equals(t.filled.gt(0))
    np.testing.assert_allclose(t.asset_r,t.long_r.where(t.long_entry),equal_nan=True,rtol=0,atol=1e-12)
    highest=0.
    rows=[]
    for ranking,g in e.groupby("ranking"):
        fill=g.pivot(index="date",columns="symbol",values="filled").fillna(0.).sort_index()
        asset=g.pivot(index="date",columns="symbol",values="asset_r").reindex_like(fill).fillna(0.)
        for fee in (10,30):
            s=w[w.ranking.eq(ranking)&w.fee.eq(fee)].set_index("date")
            assert len(s)==301 and s.index.equals(fill.index)
            prior=(fill*(1+asset)).div(1+s.net,axis=0).shift(1,fill_value=0)
            turnover=(fill-prior).abs().sum(1)
            gross=(fill*asset).sum(1)
            vals=pd.DataFrame(dict(net=gross-turnover*fee/1e4,gross_ret=gross,turnover=turnover,
                                   long_w=fill.sum(1),short_w=0.,trading_cost=turnover*fee/1e4,borrow_cost=0.))
            error=np.max(np.abs(vals.to_numpy()-s[vals.columns].to_numpy()))
            assert error<1e-12
            highest=max(highest,error)
            for k,last in (("new4",4),("next6",6)):
                v=s.tail(last)
                rows.append(dict(ranking=ranking,fee=fee,period=k,compound=float((1+v.net).prod()-1),
                                 bps=v.net.mean()*1e4,week_returns=dict(zip(v.index.strftime("%Y-%m-%d"),v.net.to_list()))))
    doc=dict(verified_weeks=len(w),new_price_checks=len(t),max_abs_error=float(highest),inputs=complete["files"],
             execution_sha=sha(tape_path),metrics=rows)
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.write_text(json.dumps(doc,indent=2,allow_nan=False),encoding="utf8")
    for r in rows:
        print(r["ranking"],r["fee"],r["period"],round(r["compound"]*100,4),round(r["bps"],3))


if __name__=="__main__":
    main()
