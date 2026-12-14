"""Find side-specific historical accounts with matching weeks, turnover and borrow charges."""
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
OUTPUTS=ROOT/"outputs"
DEST=ROOT/"docs/evidence/20261204_pure_archive_screen/coverage.json"
DIMS="""phase split edition arm signal rule variant dataset family seed book strategy tag mode policy encoder decoder
expert source candidate experiment run run_id action name long_slots long_n short_n signal_mode portfolio exposure cap
quota account method model head stage version selection budget missing_penalty coverage_scope epoch aggregation lookback
horizon side signal_source temperature mix epochs number group formulation long_model short_model combination roster""".split()


def metrics(v,start,end):
    x=np.r_[1.,np.cumprod(1+v)]
    years=(end-start).total_seconds()/86400/365.2425
    return np.array([np.expm1(np.log1p(v).sum()/years),v.mean()*1e4,(1-x/np.maximum.accumulate(x)).max(),
                     v.mean()/max(1e-12,v.std(ddof=1))*np.sqrt(52)])


def inputs():
    pats=("*/weekly.parquet","*/report*/weekly.parquet","*/a[0-9][0-9][0-9]/*_weeks.parquet")
    paths=set(p for k in pats for p in OUTPUTS.glob(k))
    # The study concerns the inventory available before the pure-account research began.
    extra={"payoff_gate_v1","pure_swap_network_v1","pure_style_transformer_v1","pure_external_stocks_v1",
           "pure_checkpoint_members_v1","pure_short_signals_v1","pure_landmark_ranker_v1","pair43_extension_v1"}
    return sorted(p for p in paths if p.relative_to(OUTPUTS).parts[0] not in extra)


def verified(g,t,fee):
    if not np.array_equal(t.index,g.index):
        return False
    if {"entry_at","exit_at"}.issubset(g):
        for c in ("entry_at","exit_at"):
            if not np.array_equal(pd.to_datetime(g[c],utc=True).array.asi8,pd.to_datetime(t[c],utc=True).array.asi8):
                return False
    fraction=(t.exit_at-t.entry_at).dt.total_seconds()/86400/365
    borrow=.0835 if fee==10 else .12
    if any(not np.allclose(g[c].dropna(),borrow) for c in ("borrow","borrow_annual") if c in g):
        return False
    return (np.allclose(g.trading_cost,g.turnover*fee/1e4,rtol=0,atol=1e-10) and
            np.allclose(g.borrow_cost,g.short_w*borrow*fraction,rtol=0,atol=1e-10) and
            np.isfinite(g.net).all() and g.net.min()>-1)


def main():
    ref={}
    baseline={}
    for ph in ("validation","test"):
        t=pd.read_parquet(OUTPUTS/f"announcement_drift_v1/a001/{ph}_weeks.parquet")
        for side in ("L","S"):
            for f in (10,30):
                q=t[t.arm.eq(side)&t.fee.eq(f)].sort_values("date").set_index("date")
                ref[ph,side,f]=q
                baseline[ph,side,f]=metrics(q.net.to_numpy(),q.entry_at.min(),q.exit_at.max())
    accounts=defaultdict(dict)
    freq=Counter()
    sources={}
    for p in inputs():
        cols=pq.ParquetFile(p).schema.names
        fee=next((k for k in ("trade_bps","fee","cost_bps") if k in cols),None)
        required={"net","date","long_w","short_w","turnover","trading_cost","borrow_cost"}
        if fee is None or not required.issubset(cols):
            continue
        label=p.relative_to(ROOT).as_posix()
        ids=[k for k in DIMS if k in cols]
        extra=[k for k in ("borrow","borrow_annual","entry_at","exit_at") if k in cols]
        d=pd.read_parquet(p,columns=[*sorted(required),fee,*ids,*extra])
        d["date"]=pd.to_datetime(d.date,errors="coerce")
        d[fee]=pd.to_numeric(d[fee],errors="coerce")
        sources[label]={"rows":len(d),"has_entry_exit_time":{"entry_at","exit_at"}.issubset(d)}
        for ph in ("validation","test"):
            days=ref[ph,"L",10].index
            a=d[d.date.isin(days)&d[fee].isin((10,30))]
            if a.date.nunique()!=len(days):
                continue
            for key,g in (a.groupby(ids,dropna=False,sort=False) if ids else [((),a)]):
                if g.duplicated([fee,"date"]).any():
                    freq["ambiguous_groups"]+=1
                    continue
                if len(g)!=2*len(days):
                    continue
                side="L" if abs(g.short_w).max()<1e-12 and g.long_w.max()>0 else "S" if abs(g.long_w).max()<1e-12 and g.short_w.max()>0 else None
                if side is None:
                    continue
                by={}
                sig=hashlib.sha256()
                for cost in (10,30):
                    q=g[g[fee].eq(cost)].set_index("date").sort_index()
                    t=ref[ph,side,cost]
                    if not verified(q,t,cost):
                        break
                    v=q.net.to_numpy()
                    by[cost]=metrics(v,t.entry_at.min(),t.exit_at.max())
                    sig.update(v.round(10).tobytes())
                if len(by)==2:
                    if not isinstance(key,tuple):
                        key=(key,)
                    spec=tuple((n,"period" if n in ("phase","split") and str(x) in ("test","history","validation") else str(x)) for n,x in zip(ids,key))
                    family=label.replace("validation_weeks.parquet","phase_weeks.parquet").replace("test_weeks.parquet","phase_weeks.parquet")
                    accounts[ph,side][family,spec]=(by,sig.hexdigest())
    coverage={}
    winners={}
    for s in ("L","S"):
        for ph in ("validation","test"):
            x=accounts[ph,s]
            coverage[ph+"_"+s]=dict(raw=len(x),unique=len({k[1] for k in x.values()}))
        passing=[]
        for key,(val,h) in accounts["validation",s].items():
            if key not in accounts["test",s] or "oracle" in str(key).lower():
                continue
            hist=accounts["test",s][key][0]
            gates=[all(((by[c]-baseline[ph,s,c])*[1,1,-1,1]>1e-8).all() for c in (10,30)) for ph,by in (("validation",val),("test",hist))]
            if all(gates):
                passing.append(dict(source=key[0],spec=dict(key[1]),validation={c:v.tolist() for c,v in val.items()},
                                    history={c:v.tolist() for c,v in hist.items()},validation_returns_sha=h))
        winners[s]=passing
    result=dict(coverage=coverage,matching_both=winners,ambiguous=freq["ambiguous_groups"],eligible_files=len(sources),sources=sources)
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(coverage,{s:len(w) for s,w in winners.items()},len(sources))


if __name__=="__main__":
    main()
