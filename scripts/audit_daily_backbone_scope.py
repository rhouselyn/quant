"""Measure the daily model's gross ranking separation in and out of incumbent inventories."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

import run_pure_daily_backbone as model
from run_cross_rank_expert import sha

ROOT=model.ROOT
BATCH=ROOT/"outputs/pure_daily_backbone_v1/a001"
DEST=ROOT/"docs/evidence/20261204_pure_daily_backbone/rank_scope.json"


def main():
    os.environ.setdefault("QUANT_PROJECT_ROOT",str(ROOT))
    sys.path.insert(0,str(BATCH/"source"))
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    model.OUT=BATCH
    panel=model.get_panel()
    source=BATCH/"validation_events.parquet"
    base=pd.read_parquet(source,filters=[("arm","in",["L","S"])])
    days=pd.DatetimeIndex(sorted(base.date.unique()))
    tape,_,names=model.study.phase_inputs("validation",pd.Series(0.,index=days))
    detail=[]
    for side,sgn,word in (("L",1,"long"),("S",-1,"short")):
        pred=model.infer(panel,days,side,["CONV_LIST"])
        inventory={d:set(g.symbol) for d,g in base[base.arm.eq(side)].groupby("date")}
        for d,g in tape.groupby("date"):
            pool=names.get((d,word),[])
            rank=pred[d]["CONV_LIST"].sum(1).rename("score")
            f=g[g.symbol.isin(pool)].set_index("symbol").join(rank).dropna(subset=["score"])
            f["payoff"]=sgn*f[word+"_r"].where(f[word+"_entry"],0).fillna(0.)
            inside=f.index.isin(inventory.get(d,[]))
            for cohort,use in (("incumbent",inside),("other",~inside)):
                b=f[use].sort_values(["score","symbol"])
                if len(b)<6:
                    continue
                n=len(b)//3
                diff=b.payoff.iloc[-n:].mean()-b.payoff.iloc[:n].mean()
                detail.append((d,side,cohort,len(b),diff*1e4,b.payoff.corr(b.score,method="spearman")))
    out=pd.DataFrame(detail,columns=["date","side","group","stocks","tercile_gap_bps","spearman"])
    p=DEST.parent/"rank_scope.parquet"
    out.to_parquet(p,index=False)
    stats=(out.groupby(["side","group"]).agg(weeks=("date","size"),stocks=("stocks","mean"),
                       tercile_gap_bps=("tercile_gap_bps","mean"),spearman=("spearman","mean")).reset_index())
    receipt=dict(scores="CONV_LIST",orders=sha(source),weekly=sha(p),results=stats.to_dict("records"))
    DEST.write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding="utf8")
    print(stats.to_string(index=False))


if __name__=="__main__":
    main()

