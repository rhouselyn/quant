"""Independently reprice the original short inventory at the candidate's 90% budget."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from audit_weekly_event_batch import digest

ROOT=Path(__file__).resolve().parents[1]
BATCH=ROOT/"outputs/pure_backbone_execution_v1/a002"
DEST=ROOT/"docs/evidence/20261204_pure_backbone_execution/cash_control.json"


def metrics(r, first, last):
    nav=np.r_[1.,np.cumprod(1+r)]
    years=(last-first).total_seconds()/86400/365.2425
    return dict(cagr=np.expm1(np.log1p(r).sum()/years), bps=r.mean()*1e4,
                drawdown=np.max(1-nav/np.maximum.accumulate(nav)),sharpe=r.mean()/r.std(ddof=1)*np.sqrt(52))


def reprice(base, events, fee, scale):
    remaining={}
    net=[]
    for d,row in base.iterrows():
        filled={n:w*scale for n,w in events.get(d,{}).items() if w>0}
        positions={n:w for (n,r),w in filled.items()}
        asset={n:r for n,r in filled}
        turnover=sum(abs(positions.get(n,0.)-remaining.get(n,0.)) for n in sorted(positions.keys()|remaining.keys()))
        gross=-sum(positions[n]*asset[n] for n in positions)
        loan=sum(positions.values())*(row.exit_at-row.entry_at).total_seconds()/86400/365*(.0835 if fee==10 else .12)
        value=gross-turnover*fee/10000-loan
        remaining={n:w*(1+asset[n])/(1+value) for n,w in positions.items()}
        net.append(value)
    return np.array(net)


def main():
    comp=json.loads((BATCH/"complete.json").read_text())
    for k,h in comp["files"].items():
        assert digest(BATCH/k)==h
    trace=[]
    for ph in ("validation","test"):
        w=pd.read_parquet(BATCH/(ph+"_weeks.parquet"))
        f=pd.read_parquet(BATCH/(ph+"_events.parquet"),filters=[("arm","=","S")])
        e={d:dict(zip(zip(g.symbol,g.asset_r.fillna(0.)),g.filled)) for d,g in f.groupby("date")}
        for fee in (10,30):
            q=w[w.arm.eq("S")&w.fee.eq(fee)].set_index("date").sort_index()
            r0=reprice(q,e,fee,1.)
            np.testing.assert_allclose(r0,q.net,atol=1e-12,rtol=0)
            r9=reprice(q,e,fee,.9)
            a=w[w.arm.eq("S_DIRECT90")&w.fee.eq(fee)].set_index("date")
            assert set(a.index)==set(q.index)
            a=a.loc[q.index]
            for name, use in (("all",np.ones(len(q),dtype=bool)),("through2025",q.index.year<=2025)):
                z=q[use]; a_ = a.loc[z.index]
                dates=(z.entry_at.min(),z.exit_at.max())
                delta=a_.net.to_numpy()-r9[use]
                trace.append(dict(phase=ph,fee=fee,period=name,baseline=metrics(r0[use],*dates),
                                  matched_cash=metrics(r9[use],*dates),candidate=metrics(a_.net.to_numpy(),*dates),
                                  alpha_increment_bps=delta.mean()*1e4))
    dest=DEST
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(trace,indent=2,allow_nan=False),encoding="utf8")
    print(pd.json_normalize([r for r in trace if r["period"]=="all"]).round(4).to_string(index=False))


if __name__=="__main__":
    main()

