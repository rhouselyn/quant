"""Rebuild the four weekly bars and path features from the original daily packets, then check three encoder bridges."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/legacy_extension_v1/a001"
SOURCE=ROOT/"outputs/weekly_extension_v1/a001"
DEST=ROOT/"docs/evidence/20261203_legacy_extension/acceptance.json"
COLS=["open","high","low","close","volume","amount","d_on","d_in","dfront","d_onn","d_back","d_mon"]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    meta=json.loads((OUT/"complete.json").read_text())
    archive=json.loads((SOURCE/"acquisition.json").read_text())["tables"]
    digests={(r["symbol"],r["kind"]):r["sha256"] for r in archive}
    ds=pd.date_range("2026-10-30",periods=4,freq="W-FRI")
    observed=pd.read_parquet(OUT/"panel/weekly.parquet",columns=["date","symbol",*COLS],filters=[("date","in",ds.tolist())]).set_index(["date","symbol"])
    maxerr=np.zeros(len(COLS));count=0
    for n in sorted(observed.index.get_level_values("symbol").unique()):
        parts={}
        for kind in ("hfq","raw"):
            p=SOURCE/"observations"/f"{n}_{kind}.parquet"
            assert sha(p)==digests[n,kind]
            parts[kind]=pd.read_parquet(p).sort_values("date").set_index("date")
        f=parts["hfq"].copy()
        for c in ("amount","volume"):
            f[c]=parts["raw"][c].combine_first(f[c])
        f["r"]=np.log(f.close)-np.log(f.close.shift())
        f["on"]=np.log(f.open)-np.log(f.close.shift())
        f["intraday"]=np.log(f.close)-np.log(f.open)
        for day in ds:
            g=f[(f.index>day-pd.Timedelta(days=7))&(f.index<=day)]
            assert len(g) and g.r.notna().all()
            h=len(g)//2
            v=np.array([g.open.iloc[0],g.high.max(),g.low.min(),g.close.iloc[-1],g.volume.sum(),g.amount.sum(),
                        g.on.sum(),g.intraday.sum(),g.r.iloc[:h].sum()-g.r.iloc[len(g)-h:].sum(),g.on.min(),
                        g.amount.tail(2).sum()/g.amount.sum(),g.r.iloc[0]])
            expected=observed.loc[(day,n),COLS].to_numpy(float)
            np.testing.assert_allclose(v,expected,rtol=1e-12,atol=1e-12,equal_nan=True)
            maxerr=np.maximum(maxerr,np.nan_to_num(abs(v-expected)))
            count+=1
    reports=[]
    for item in meta["encoders"]:
        seed=item["seed"]
        p=OUT/f"s{seed}.npz"
        assert sha(p)==item["sha256"]
        old=ROOT/"outputs/directional_2018"/("features.npz" if seed==42 else f"features_s{seed}.npz")
        with np.load(p) as now,np.load(old) as prior:
            days=pd.DatetimeIndex(now["dates"])
            ids=pd.DatetimeIndex(prior["dates"]).get_indexer(days[:3])
            np.testing.assert_array_equal(days[3:],ds)
            np.testing.assert_array_equal(now["symbols"],prior["symbols"])
            np.testing.assert_array_equal(now["available"][:3],prior["available"][ids])
            err={}
            for k in ("z","score"):
                a=now[k][:3];b=prior[k][ids]
                np.testing.assert_allclose(a,b,rtol=1e-4,atol=2e-5,equal_nan=True)
                err[k]=float(np.nanmax(abs(a-b)))
            reports.append(dict(seed=seed,errors=err))
    result=dict(new_stock_weeks=count,packet_count=len(digests),fields=COLS,maximum_absolute_errors=dict(zip(COLS,maxerr)),
                source=sha(SOURCE/"acquisition.json"),complete=sha(OUT/"complete.json"),bridges=reports,
                old_stock_weeks=meta["panel"]["stock_weeks"],old_market_weeks=meta["panel"]["market_weeks"])
    assert count==4*580
    DEST.parent.mkdir(parents=True,exist_ok=True)
    tmp=DEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(DEST)
    print(count,len(reports),dict(zip(COLS,maxerr)))


if __name__=="__main__":
    main()
