"""Verify the saved per-stock estimates, expert identities and both portfolio predictions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from audit_weekly_event_batch import audit


def main():
    root = Path(__file__).resolve().parents[1]
    out = root/"outputs/factor_codebook_v1/a001"
    import os
    os.environ["QUANT_PROJECT_ROOT"] = str(root)
    sys.path.insert(0,str(out/"source"))
    import run_factor_codebook as original
    receipt = audit(out)
    fit = original.bench.read(out/"fit.json")
    largest = 0.
    count = 0
    phases = ["validation","test"] if (out/"test_stocks.parquet").exists() else ["validation"]
    with torch.no_grad():
        for phase in phases:
            weeks = pd.read_parquet(out/f"{phase}_weeks.parquet")
            days = pd.DatetimeIndex(weeks.date.unique()).sort_values()
            snap = original.prior.STANDARD/("validation" if phase=="validation" else "history")
            x,live,syms,m,_ = original.panel(snap,days)
            meta = pd.read_parquet(out/f"{phase}_signals.parquet").set_index(["arm","date"])
            picks = pd.read_parquet(out/f"{phase}_stocks.parquet")
            for arm,g in picks.groupby("arm"):
                mode = arm.split("_")[0]
                net = original.FactorExperts().eval()
                net.load_state_dict(torch.load(out/(mode+".pt"),weights_only=True)["net"])
                z = torch.tensor(np.clip((m-fit[mode]["center"])/fit[mode]["scale"],-4,4),dtype=torch.float32)
                for day,stocks in g.groupby("date"):
                    i = days.get_loc(day)
                    h = net.path(x[i:i+1])[0]
                    dot = F.normalize(h,dim=-1)@F.normalize(net.codes,dim=-1).T
                    weight = (2*dot/.35).softmax(-1)
                    if mode!="SOFT":
                        weight = F.one_hot(dot.argmax(-1),8).float()
                    a = weight[live[i]].mean(0)
                    common = net.market(torch.cat([z[i],a])).item()
                    stock = (weight*net.factor(h)).sum(-1)
                    value = (stock-stock[live[i]].mean()).numpy()+common
                    ix = syms.get_indexer(stocks.symbol)
                    assert min(ix)>=0
                    np.testing.assert_array_equal(dot.argmax(-1).numpy()[ix],stocks.expert)
                    err = float(abs(stocks.return_pct-value[ix]).max())
                    largest = max(err,largest)
                    actual = meta.loc[arm,day]
                    l = stocks[stocks.side.eq(1)].return_pct.mean()
                    s = -stocks[stocks.side.eq(-1)].return_pct.mean()-actual.borrow_pct
                    np.testing.assert_allclose([l,s],[actual.long_pct,actual.short_pct],atol=1e-12,rtol=0)
                    assert (1 if l>=s else -1)==actual.side
                    np.testing.assert_allclose(a.numpy(),actual[[f"share{k}" for k in range(8)]].to_numpy(float),atol=2e-6)
                    count += len(stocks)
    assert largest<1e-4
    receipt.update(stock_forecasts=count,max_stock_error_pct_points=largest,phase_checks=phases)
    dest = root/"docs/evidence/20261204_factor_codebook/acceptance.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(count,largest,receipt["weekly_rows"],receipt["max_abs_error"])


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
