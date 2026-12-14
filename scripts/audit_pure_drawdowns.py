"""Decompose pure-account drawdowns against equal weight in the eligible stock pool."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_hybrid_drawdown import digest
import weekly_policy_study as study

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"outputs/announcement_drift_v1/a001"
OUT = ROOT/"docs/evidence/20261204_pure_drawdowns"


def pool_returns(phase,side):
    r = "long" if side=="L" else "short"
    cols = ["date","symbol","score_long","score_short","amount","short_ok",r+"_entry",r+"_r"]
    p = study.ORDERS/phase/study.TAG/"L20.parquet"
    f = pd.read_parquet(p,columns=cols)
    f = f[np.isfinite(f.score_long)&np.isfinite(f.score_short)].copy()
    if side=="S":
        liquid = f.amount.where(f.amount.gt(0)).groupby(f.date).rank(pct=True).gt(.6)
        f = f[liquid & f.short_ok].copy()
    f = f[f[r+"_entry"]].copy()
    return f.assign(value=f[r+"_r"].fillna(0.)).groupby("date").value.mean()


def run():
    calendar,records,hashes = [],[],{}
    receipt = json.loads((BASE/"complete.json").read_text(encoding="utf8"))
    for phase in ("validation","test"):
        sources = [BASE/f"{phase}_{k}.parquet" for k in ("weeks","events")]
        for p in sources:
            assert digest(p)==receipt["files"][p.name]
        shares,orders = [pd.read_parquet(p) for p in sources]
        ref = study.ORDERS/phase/study.TAG/"L20.parquet"
        hashes[phase]={p.name:digest(p) for p in [*sources,ref]}
        for side in ("L","S"):
            sign = 1 if side=="L" else -1
            pool = pool_returns(phase,side)
            e = orders[orders.arm.eq(side)].copy()
            e["gross"] = e.asset_r.fillna(0.)*e.filled*sign
            e["adverse"] = e.gross.clip(upper=0.)
            e["favorable"] = e.gross.clip(lower=0.)
            e["large_loss"] = e.gross.where(e.asset_r*sign<-.10,0.)
            x = e.groupby("date")[["gross","favorable","adverse","large_loss","filled"]].sum()
            for fee,book in shares[shares.arm.eq(side)].groupby("fee"):
                w = book.set_index("date").sort_index().join(x).fillna({c:0. for c in x})
                assert pool.reindex(w.index[w.filled.gt(0)]).notna().all()
                w["pool"] = sign*w.filled*pool.reindex(w.index).fillna(0.)
                w["selection"] = w.gross-w.pool
                np.testing.assert_allclose(w.gross,w.gross_ret,atol=1e-12)
                np.testing.assert_allclose(w.net,w.pool+w.selection-w.trading_cost-w.borrow_cost,atol=1e-12)
                nav=np.r_[1.,np.cumprod(1+w.net)]
                dd=1-nav/np.maximum.accumulate(nav)
                end=int(dd.argmax())
                start=int(nav[:end+1].argmax())
                window=w.iloc[start:end]
                for label,z in (("all",w),("drawdown",window)):
                    row=dict(phase=phase,side=side,fee=int(fee),period=label,weeks=len(z),
                             first=str(z.index[0].date()),last=str(z.index[-1].date()),
                             exposure=z.filled.mean(),max_drawdown=dd[end],worst_week=str(z.net.idxmin().date()))
                    for col in ("net","pool","selection","trading_cost","borrow_cost","favorable","adverse","large_loss"):
                        row[col+"_bps"]=z[col].mean()*1e4
                    records.append(row)
                calendar.append(w.assign(phase=phase,in_drawdown=w.index.isin(window.index)).reset_index())
    OUT.mkdir(parents=True,exist_ok=True)
    dest = OUT/"weeks.parquet"
    pd.concat(calendar,ignore_index=True).to_parquet(dest,index=False)
    (OUT/"acceptance.json").write_text(json.dumps(dict(inputs=hashes,weekly=digest(dest),summary=records),indent=2,allow_nan=False),encoding="utf8")
    view=pd.DataFrame(records)
    print(view[["phase","side","fee","period","weeks","net_bps","pool_bps","selection_bps","trading_cost_bps","borrow_cost_bps","large_loss_bps"]].round(2).to_string(index=False))


if __name__=="__main__":
    run()
