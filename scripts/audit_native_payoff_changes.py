"""Re-encode every single deletion and compare both the monetary forecast and the recorded stock identity."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_weekly_event_batch import audit

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/native_payoff_margin_v1/a001"
DEST=ROOT/"docs/evidence/20261203_native_payoff_margin/acceptance.json"


def main():
    import os
    os.environ["QUANT_PROJECT_ROOT"]=str(ROOT)
    sys.path.insert(0,str(OUT/"source"))
    import rank_risk_parent as p
    receipt=audit(OUT)
    fit=json.loads((OUT/"fit.json").read_text())["actual"]
    basis=np.asarray(fit["keep"],bool)
    signals=pd.read_csv(OUT/"validation_signals.csv",parse_dates=["date"]).set_index("date")
    detail=pd.read_parquet(OUT/"validation_influence.parquet")
    tokens=[];scores=[]
    for s in (42,43,44):
        raw=ROOT/"outputs/direction_head_v1/a001"/f"val_{s}.pt"
        tokens.append(torch.load(raw,weights_only=True,map_location="cpu").numpy().astype(float))
        name="features.npz" if s==42 else f"features_s{s}.npz"
        with np.load(ROOT/"outputs/directional_2018"/name) as f:
            ix=pd.DatetimeIndex(f["dates"]).get_indexer(signals.index)
            assert min(ix)>=0
            if scores:
                np.testing.assert_array_equal(f["symbols"],names)
                np.testing.assert_array_equal(f["available"][ix],mask)
            names,mask=f["symbols"],f["available"][ix]
            scores.append(p.standard_scores(f["score"][ix],mask))
    groups=p.groups_for(dict(available=mask,symbols=names,score=np.mean(scores,0)),signals.index)
    maxerr=0.; checked=0
    for d,(l,s) in zip(signals.index,groups):
        for side,ids in (("long",l[:40]),("short",s[:10])):
            z=detail[(detail.date==d)&(detail.side==side)]
            np.testing.assert_array_equal(z.symbol,names[ids])
    for j in range(50):
        blocks=[]
        for z in tokens:
            left,right=z[:,:40],z[:,40:]
            if j<40:
                left=np.delete(left,j,axis=1)
            else:
                right=np.delete(right,j-40,axis=1)
            blocks.extend([left.mean(1),right.mean(1)])
        x=np.column_stack(blocks)[:,basis]
        value=fit["MEAN"][0]+((x-fit["center"])/fit["scale"])@fit["MEAN"][1]
        side="long" if j<40 else "short"
        n=40 if j<40 else 10
        recorded=detail[detail.side==side].leave_one_change.to_numpy().reshape(-1,n)[:,j if j<40 else j-40]
        err=max(abs((value-signals.actual.to_numpy())-recorded))
        assert err<1e-12
        maxerr=max(maxerr,err);checked+=len(value)
    receipt["influence"]=dict(reencoded=checked,max_error=float(maxerr),stock_ids=len(detail))
    DEST.parent.mkdir(parents=True,exist_ok=True)
    tmp=DEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(DEST)
    print(receipt["weekly_rows"],receipt["max_abs_error"],receipt["influence"])


if __name__=="__main__":
    main()
