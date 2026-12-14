"""Verify market-open labels and disjoint stock membership from the original daily packets."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_cross_rank_expert import sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/pure_external_stocks_v1/a001"
DEST=ROOT/"docs/evidence/20261204_pure_external_stocks/input_audit.json"


def main():
    meta=json.loads((OUT/"data.json").read_text(encoding="utf8"))
    path=OUT/"panel.npz"
    assert sha(path)==meta["panel"]
    with np.load(path) as f:
        y,ok,x,local,names,days=(f[k] for k in ("y","ok","x","local","symbols","days"))
    d=pd.read_parquet(ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet",columns=["date","symbol","volume"])
    np.testing.assert_array_equal(local,np.isin(names,d.symbol.unique()))
    days=pd.DatetimeIndex(days)
    assert not ok[days>=pd.Timestamp("2018")][:,~local].any()
    dates=pd.DatetimeIndex(d.loc[d.volume.gt(0),"date"].unique()).sort_values()
    rng=np.random.default_rng(42)
    checks=0
    error=np.zeros(3)
    for mask in (local,~local):
        eligible=np.where(mask & (ok&np.isfinite(y)).any(0))[0]
        for j in rng.choice(eligible,size=24,replace=False):
            p=ROOT/"data/sw_full_1893/raw_2004"/(names[j]+".parquet")
            tape=pd.read_parquet(p).set_index("date").sort_index()
            choices=np.where(ok[:,j]&np.isfinite(y[:,j]))[0]
            for i in rng.choice(choices,size=min(24,len(choices)),replace=False):
                friday=days[i]
                last=dates.get_indexer([friday],method="pad")[0]
                a=dates[dates>friday][0]
                b=dates[dates>friday+pd.Timedelta(days=7)][0]
                assert a<b<pd.Timestamp("2018")
                t=tape.loc[[dates[last-1],dates[last],a,b]]
                assert t.volume.gt(0).all() and t[["open","high","low","close"]].gt(0).all().all()
                expected=[100*(t.open.iloc[-1]/t.open.iloc[-2]-1),100*(t.close.iloc[1]/t.close.iloc[0]-1),
                          100*(t.high.iloc[1]/t.low.iloc[1]-1)]
                actual=[y[i,j],x[i,j,0],x[i,j,6]]
                delta=abs(np.asarray(actual)-expected)
                error=np.maximum(error,delta)
                np.testing.assert_allclose(actual,expected,rtol=2e-7,atol=2e-6)
                checks+=1
    end=dates.searchsorted(days+pd.Timedelta(days=7),side="right")
    late=(end>=len(dates))|(dates[np.minimum(end,len(dates)-1)]>=pd.Timestamp("2018"))
    assert np.isnan(y[late]).all()
    result=dict(source_panel=sha(path),disjoint=True,post_2017_outside_absent=True,post_2017_label_absent=True,
                sampled_stock_weeks=checks,largest_errors_pp=error.tolist(),counts=meta["stock_weeks"])
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(result)


if __name__=="__main__":
    main()
