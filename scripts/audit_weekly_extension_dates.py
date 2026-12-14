"""Verify four newly matured labels against individual provider packets, without scoring a portfolio."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/weekly_extension_v1/a001"
DOC=ROOT/"docs/evidence/20261203_weekly_extension/acceptance.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def valid_quotes(table):
    q=table.set_index("date")
    fields=q[["open","close","high","low","volume","amount"]]
    ok=np.isfinite(fields).all(1)&fields.iloc[:,:4].gt(0).all(1)&q.volume.gt(0)&q.amount.ge(0)
    ok &= q.low.le(q.open)&q.low.le(q.close)&q.high.ge(q.open)&q.high.ge(q.close)
    return q.loc[ok,"open"]


def main():
    receipt=json.loads((OUT/"acquisition.json").read_text())["tables"]
    batches={(r["symbol"],r["kind"]):r for r in receipt}
    assert len(batches)==1160
    anchors=pd.to_datetime(["2026-10-30","2026-11-06","2026-11-13","2026-11-20"])
    opens=pd.to_datetime(["2026-11-02","2026-11-09","2026-11-16","2026-11-23","2026-11-30"])
    f=pd.read_parquet(OUT/"snapshot/labels.parquet",filters=[("date","in",anchors)])
    assert len(f)==2320 and f.symbol.nunique()==580
    counts=np.zeros(4,dtype=int)
    maxerr=0.
    reasons={}
    for s,g in f.groupby("symbol"):
        values={}
        for kind in ("raw","hfq"):
            path=OUT/"observations"/(s+"_"+kind+".parquet")
            assert sha(path)==batches[s,kind]["sha256"]
            values[kind]=valid_quotes(pd.read_parquet(path)).reindex(opens)
        valid=values["raw"].notna()&values["hfq"].notna()
        q=values["hfq"].where(valid).to_numpy()
        g=g.set_index("date").loc[anchors]
        ok=np.isfinite(q[1:])&np.isfinite(q[:-1])
        np.testing.assert_array_equal(ok,g.valid)
        expected=np.log(q[1:]/q[:-1])
        np.testing.assert_allclose(expected,g.ret,rtol=0,atol=1e-12,equal_nan=True)
        if ok.any():
            maxerr=max(maxerr,float(np.nanmax(abs(expected-g.ret.to_numpy()))))
        counts+=ok
        for j in range(4):
            assert g.entry_at.iloc[j]==opens[j].tz_localize("Asia/Shanghai")+pd.Timedelta(hours=9,minutes=30)
            assert g.exit_at.iloc[j]==opens[j+1].tz_localize("Asia/Shanghai")+pd.Timedelta(hours=9,minutes=30)
            if ok[j]:
                assert g.label_available_at.iloc[j]==opens[j+1].tz_localize("Asia/Shanghai")+pd.Timedelta(hours=18)
            else:
                reason="no_entry_open" if not np.isfinite(q[j]) else "no_exit_open"
                assert g.censor_reason.iloc[j]==reason and pd.isna(g.label_available_at.iloc[j])
                reasons[reason]=reasons.get(reason,0)+1
    data=dict(packet_hashes=len(batches),symbols=f.symbol.nunique(),labels=len(f),valid_by_week=dict(zip(anchors.strftime("%Y-%m-%d"),counts.tolist())),
              missing_reasons=reasons,max_abs_log_return_error=maxerr,receipt_sha=sha(OUT/"acquisition.json"),
              snapshot_sha=sha(OUT/"snapshot/manifest.json"),complete_sha=sha(OUT/"complete.json"),code_sha=sha(Path(__file__)))
    DOC.parent.mkdir(exist_ok=True,parents=True)
    DOC.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    print(data["labels"],data["valid_by_week"],maxerr)


if __name__=="__main__":
    main()
