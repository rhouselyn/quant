"""Reconstruct a research batch's two cost ledgers directly from stock fills."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def audit(batch):
    complete=json.loads((batch/"complete.json").read_text())
    files=complete.get("files") or complete["hashes"]
    for name,h in files.items():
        assert digest(batch/name)==h,name
    count=0
    worst=0.
    for phase in ("validation","test"):
        weekly=pd.read_parquet(batch/f"{phase}_weeks.parquet")
        events=pd.read_parquet(batch/f"{phase}_events.parquet")
        assert not weekly.duplicated(["arm","fee","date"]).any()
        assert not events.duplicated(["arm","date","side","symbol"]).any()
        schedule=pd.DatetimeIndex(sorted(weekly.date.unique()))
        assert len(schedule)==(153 if phase=="validation" else 295)
        for (arm,fee),rows in weekly.groupby(["arm","fee"]):
            inventory={d:x for d,x in events[events.arm.eq(arm)].groupby("date")}
            prev={}
            np.testing.assert_array_equal(rows.date,schedule)
            for day in rows.itertuples():
                current={};asset={}
                for item in inventory.get(day.date,events.iloc[:0]).itertuples():
                    assert item.desired>0 and item.filled in (0.,item.desired)
                    if item.filled>0:
                        key=(item.side,item.symbol)
                        current[key]=item.filled
                        asset[key]=item.asset_r if np.isfinite(item.asset_r) else 0.
                gross=sum(k[0]*v*asset[k] for k,v in current.items())
                turnover=sum(abs(current.get(k,0.)-prev.get(k,0.)) for k in set(current)|set(prev))
                long=sum(v for k,v in current.items() if k[0]==1)
                short=sum(v for k,v in current.items() if k[0]==-1)
                assert long+short<=1+1e-12
                borrow=short*{10:.0835,30:.12}[fee]*(day.exit_at-day.entry_at).total_seconds()/86400/365
                cost=turnover*fee/10000
                net=gross-borrow-cost
                error=max(abs(a-b) for a,b in zip((net,gross,turnover,borrow,cost,long,short),
                          (day.net,day.gross_ret,day.turnover,day.borrow_cost,day.trading_cost,day.long_w,day.short_w)))
                assert error<1e-12,(phase,arm,day.date,error)
                worst=max(worst,error);count+=1
                prev={k:v*(1+asset[k])/(1+net) for k,v in current.items()}
    return dict(weekly_rows=count,max_abs_error=worst,manifest_sha=digest(batch/"manifest.json"),
                complete_sha=digest(batch/"complete.json"),selection=json.loads((batch/"selection.json").read_text()),result=complete)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("batch",type=Path);p.add_argument("report",type=Path)
    args=p.parse_args();value=audit(args.batch)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8")
    print(value["weekly_rows"],value["max_abs_error"])
