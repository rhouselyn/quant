"""Separate gross selection, trading, borrowing and nominal size on the extra pure weeks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_weekly_event_batch import digest

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"docs/evidence/20261204_pure_recent_deltas/acceptance.json"
FILES={
    "long":("pure_tail_long_extension_v1/a002","L","L_NEAR40",6,1.),
    "short":("pure_backbone_extension_v1/a001","S","S_DIRECT90",2,.9)
}
COLS=["gross_ret","trading_cost","borrow_cost","net"]


def scale_orders(week,events,gross_factor,fee):
    previous={}
    rows=[]
    for d,r in week.iterrows():
        g=events.get(d,[])
        w={v.symbol:v.filled*gross_factor for v in g if v.filled>0}
        asset={v.symbol:v.asset_r if np.isfinite(v.asset_r) else 0. for v in g if v.filled>0}
        side=int(g[0].side) if len(g) else -1
        turnover=sum(abs(w.get(k,0.)-previous.get(k,0.)) for k in sorted(w.keys()|previous.keys()))
        gross=side*sum(w[k]*asset[k] for k in w)
        borrow=(.0835 if fee==10 else .12)*(r.exit_at-r.entry_at).total_seconds()/86400/365*sum(w.values()) if side==-1 else 0.
        tc=turnover*fee/10000
        cash=gross-tc-borrow
        previous={k:v*(1+asset[k])/(1+cash) for k,v in w.items()}
        rows.append((gross,tc,borrow,cash))
    return pd.DataFrame(rows,columns=COLS,index=week.index)


def main():
    sources={}
    results=[]
    maxerr=0.
    for side,(folder,original,candidate,n,scale) in FILES.items():
        batch=ROOT/"outputs"/folder
        h=json.loads((batch/"complete.json").read_text(encoding="utf8"))["files"]
        files={k:digest(batch/k) for k in ("weeks.parquet","events.parquet")}
        assert all(h[k]==v for k,v in files.items())
        sources[side]=files
        weeks=pd.read_parquet(batch/"weeks.parquet")
        event=pd.read_parquet(batch/"events.parquet")
        labels={arm:{d:list(p.itertuples()) for d,p in event[event.arm.eq(arm)].groupby("date")}
                for arm in (original,candidate)}
        for fee in (10,30):
            v=weeks[weeks.fee.eq(fee)]
            a,b=[v[v.arm.eq(k)].set_index("date").sort_index() for k in (original,candidate)]
            assert a.index.equals(b.index)
            for k,f in ((original,a),(candidate,b)):
                replay=scale_orders(f,labels[k],1.,fee)
                delta=np.abs(replay-f[COLS]).to_numpy().max().item()
                maxerr=max(maxerr,delta)
                assert delta<1e-12
            matched=scale_orders(a,labels[original],scale,fee)
            for label,g in (("original",a),("matched",matched),("candidate",b)):
                last=g.tail(n)
                results.append(dict(side=side,fee=fee,group=label,n=n,compound=float((1+last.net).prod()-1),
                                    gross_bps=float(last.gross_ret.mean()*1e4),
                                    transaction_bps=float(last.trading_cost.mean()*1e4),
                                    borrow_bps=float(last.borrow_cost.mean()*1e4),
                                    net_bps=float(last.net.mean()*1e4),
                                    weekly_net=dict(zip(last.index.strftime("%Y-%m-%d"),last.net.to_list()))))
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.write_text(json.dumps(dict(sources=sources,independent_max_error=maxerr,measures=results),indent=2),encoding="utf8")
    print(pd.DataFrame(results).drop(columns="weekly_net").round(4).to_string(index=False))


if __name__=="__main__":
    main()

