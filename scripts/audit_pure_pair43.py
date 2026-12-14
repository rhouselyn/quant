"""Recreate the 43rd seed's pure-long portfolio and the five-seed control from stock ranks."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import weekly_policy_study as study
from run_cross_rank_expert import sha

ROOT=study.ROOT
PAIR=ROOT/"outputs/rank_ensemble_v1"
SINGLE=ROOT/"outputs/rolling_anchor_seeds_v1/seed43/report"
BASE=ROOT/"outputs/announcement_drift_v1/a001"
OUT=ROOT/"docs/evidence/20261204_pure_pair43"
os.environ.setdefault("QUANT_PROJECT_ROOT",str(ROOT))
sys.path.insert(0,str(ROOT/"outputs/rank_risk_v1/a005/source"))
import rank_risk_parent as stats


def rebuild(phase,rank):
    path=PAIR/"PAIR_REPLACE"/phase/"ranks.parquet"
    ranks=pd.read_parquet(path,filters=[("mode","=","full"),("side","=","long"),("long_n","=",0)],columns=["date","symbol",rank])
    names=ranks.sort_values(["date",rank,"symbol"]).groupby("date",sort=False).head(20)
    tape=study.ORDERS/phase/study.TAG/"L20.parquet"
    cols=["date","symbol","long_entry","long_r","entry_at","exit_at"]
    selected=names.merge(pd.read_parquet(tape,columns=cols),on=["date","symbol"],validate="one_to_one")
    selected["filled"]=.05*selected.long_entry
    selected["desired"]=.05
    selected["gross"]=selected.filled*selected.long_r.fillna(0.)
    ledgers=[]
    for fee in (10,30):
        previous={}
        for day,g in selected.groupby("date",sort=True):
            h=g[g.long_entry].set_index("symbol").long_r.fillna(0.).to_dict()
            gross=g.gross.sum()
            turn=sum(abs((.05 if s in h else 0.)-previous.get(s,0.)) for s in sorted(set(previous)|set(h)))
            net=gross-turn*fee/1e4
            previous={s:.05*(1+v)/(1+net) for s,v in h.items()}
            ledgers.append(dict(date=day,fee=fee,net=net,gross_ret=gross,turnover=turn,trading_cost=turn*fee/1e4,
                                entry_at=g.entry_at.iloc[0],exit_at=g.exit_at.iloc[0],long_w=.05*len(h),short_w=0.,borrow_cost=0.))
    return pd.DataFrame(ledgers),selected


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    all_weeks,all_events,records=[],[],[]
    source,errors={},{}
    archive={}
    for k,src in (("rank_43",SINGLE),("mean_rank",PAIR/"report")):
        path=src/"weekly.parquet"
        archive[k]=pd.read_parquet(path,filters=[("arm","=","PAIR_REPLACE_full"),("book","=","L20")])
        source[str(path.relative_to(ROOT))]=sha(path)
    for ph in ("validation","test"):
        base_path=BASE/f"{ph}_weeks.parquet"
        control=pd.read_parquet(base_path,filters=[("arm","=","L")])
        for p in (base_path,study.ORDERS/ph/study.TAG/"L20.parquet",PAIR/"PAIR_REPLACE"/ph/"ranks.parquet"):
            source[str(p.relative_to(ROOT))]=sha(p)
        common=sorted(control.date.unique())
        frames={}
        for k in archive:
            w,e=rebuild(ph,k)
            a=archive[k].query("phase==@ph").rename(columns={"trade_bps":"fee"}).set_index(["fee","date"]).sort_index()
            w=w.set_index(["fee","date"]).sort_index()
            assert w.index.equals(a.index)
            cols=["net","gross_ret","turnover","long_w","short_w","borrow_cost","trading_cost"]
            diff=np.abs(w[cols]-a[cols]).max()
            assert diff.max()<1e-11
            errors[ph+"_"+k]=diff.to_dict()
            if k=="mean_rank":
                c=control.set_index(["fee","date"]).sort_index()
                np.testing.assert_allclose(w.loc[c.index,cols],c[cols],atol=1e-12,rtol=0)
            frames[k]=w.reset_index()
            all_weeks.append(frames[k].assign(phase=ph,ranking=k))
            all_events.append(e.assign(phase=ph,ranking=k))
        for fee in (10,30):
            a,b=[f[f.fee.eq(fee)].set_index("date").sort_index() for f in (frames["rank_43"],frames["mean_rank"])]
            subsets={"common":common,**{str(y):[i for i in common if i.year==y] for y in sorted({i.year for i in common})}}
            if ph=="test":
                subsets["through2025"]=[i for i in common if i.year<=2025]
                subsets["next2"]=list(a.index.difference(common))
            for period,idx in subsets.items():
                z,c=a.loc[idx],b.loc[idx]
                row=dict(phase=ph,fee=fee,period=period,weeks=len(z),first=str(z.index[0].date()),last=str(z.index[-1].date()))
                for which,f in (("seed",z),("five",c)):
                    row[which]=dict(bps=f.net.mean()*1e4,**stats.independently_calculated(f))
                if len(z)>=16:
                    row["paired"]=stats.paired(z.net.to_numpy(),c.net.to_numpy())
                    delta=(z.net-c.net).sort_values()
                    row["drop_best3_bps"]=delta.iloc[:-3].mean()*1e4
                records.append(row)
    outputs={}
    for name,frames in (("weeks",all_weeks),("events",all_events)):
        p=OUT/(name+".parquet")
        pd.concat(frames,ignore_index=True).to_parquet(p,index=False)
        outputs[p.name]=sha(p)
    receipt=dict(inputs=source,outputs=outputs,max_errors=errors,summary=records)
    (OUT/"acceptance.json").write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding="utf8")
    for r in records:
        if r["period"] in ("common","through2025","next2"):
            print(r["phase"],r["period"],r["fee"],r["weeks"],r["seed"]["cumulative"],r["five"]["cumulative"],r.get("paired",{}).get("mean_lo_bps"),r.get("paired",{}).get("mean_hi_bps"))


if __name__=="__main__":
    main()
