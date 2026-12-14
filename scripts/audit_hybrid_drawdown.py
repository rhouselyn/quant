"""Measure realized drawdowns and the observable size exposure of their actual stock fills."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"outputs/hybrid_benchmark_v1/a001"
RAW = ROOT/"data/akshare_580_daily/daily_raw/daily.parquet"
DEST = ROOT/"docs/evidence/20261204_hybrid_drawdown"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    d = pd.read_parquet(RAW,columns=["date","symbol","close","outstanding_share","volume"])
    d = d[d.volume.gt(0)&d.close.gt(0)&d.outstanding_share.gt(0)].copy()
    d["cap"] = d.close*d.outstanding_share
    d["rank"] = d.groupby("date").cap.rank(pct=True)
    quotes = pd.DatetimeIndex(d.date.unique()).sort_values()
    days,summary = [],[]
    for phase in ("validation","test"):
        w = pd.read_parquet(BASE/f"{phase}_weeks.parquet")
        e = pd.read_parquet(BASE/f"{phase}_events.parquet")
        last = quotes[quotes.searchsorted(e.date,side="right")-1]
        f = e.assign(quote=last).merge(d[["date","symbol","rank"]].rename(columns={"date":"quote"}),on=["quote","symbol"],how="left",validate="many_to_one")
        f = f[f.filled.gt(0)].copy()
        f["gross"] = f.side*f.filled*f.asset_r.fillna(0)
        f["small"] = f.filled*f["rank"].le(.2)
        f["large"] = f.filled*f["rank"].gt(.8)
        f["ranksum"] = f.filled*f["rank"].fillna(0)
        f["known"] = f.filled*f["rank"].notna()
        f["small_pnl"] = f.gross*f["rank"].le(.2)
        daily = f.groupby("date")[["gross","small","large","ranksum","known","small_pnl"]].sum().reindex(sorted(w.date.unique())).fillna(0.)
        for fee,block in w.groupby("fee"):
            block = block.set_index("date").sort_index().join(daily)
            np.testing.assert_allclose(block.gross,block.gross_ret,atol=1e-12)
            nav = np.r_[1.,np.cumprod(1+block.net)]
            dd = 1-nav/np.maximum.accumulate(nav)
            t = int(np.argmax(dd))
            h = int(np.argmax(nav[:t+1]))
            sl = block.iloc[h:t]
            for label,g in (("peak_to_trough",sl),("all_long",block[block.long_w.gt(0)])):
                summary.append(dict(phase=phase,fee=int(fee),period=label,weeks=len(g),first=str(g.index[0].date()),last=str(g.index[-1].date()),
                                    account_dd=dd[t],long_weeks=int(g.long_w.gt(0).sum()),short_weeks=int(g.short_w.gt(0).sum()),
                                    cap_percentile=g.ranksum.sum()/g.known.sum(),known_weight=g.known.sum()/(g.long_w+g.short_w).sum(),
                                    small_weight=g.small.sum()/g.known.sum(),large_weight=g.large.sum()/g.known.sum(),
                                    gross_week_bps=g.gross.mean()*1e4,small_gross_week_bps=g.small_pnl.mean()*1e4))
            days.append(block.assign(phase=phase,fee=fee,drawdown_window=block.index.isin(sl.index)).reset_index())
    DEST.mkdir(parents=True,exist_ok=True)
    pd.concat(days,ignore_index=True).to_parquet(DEST/"weeks.parquet",index=False)
    receipt = dict(source_sha=digest(RAW),weekly_sha=digest(DEST/"weeks.parquet"),summary=summary)
    (DEST/"acceptance.json").write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding="utf8")
    print(pd.DataFrame(summary).query("fee==10")[["phase","period","weeks","long_weeks","short_weeks","small_weight","large_weight","cap_percentile","known_weight"]].round(3).to_string(index=False))


if __name__=="__main__":
    main()
