"""Rebuild funding observations, candidate decisions and accounting checks from the archived sources."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_weekly_event_batch import audit

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT/"outputs/funding_curve_v1/a001"
EVIDENCE = ROOT/"docs/evidence/20261203_funding_curve"


def main():
    receipt = audit(BATCH)
    meta = json.loads((BATCH/"build.json").read_text())
    fit = json.loads((BATCH/"fit.json").read_text())
    source = []
    for name,expected in meta["packets"].items():
        raw = (BATCH/"raw"/(name+".json")).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==expected
        data = json.loads(raw)
        assert len(data["records"])==data["data"]["totalCount"]
        for r in data["records"]:
            d = pd.Timestamp(r["showDateCN"])
            assert d.strftime("%Y-%m")==name
            source.append([d,*[float(r[k]) for k in ("ON","1W","1M","3M")]])
    f = pd.DataFrame(source,columns=["date","ON","1W","1M","3M"]).set_index("date").sort_index()
    assert f.index.is_unique
    pd.testing.assert_frame_equal(f,pd.read_parquet(BATCH/"shibor.parquet"),check_exact=True)
    market = pd.DatetimeIndex(pd.read_parquet(ROOT/"data/ashare_v2/calendar/sina_trade_dates.parquet").trade_date)
    tr = pd.read_csv(BATCH/"validation_signals.csv",parse_dates=["date","quote"])
    previous = []
    largest = 0.
    anchor = ROOT/"outputs/announcement_drift_v1/a001/validation_weeks.parquet"
    books = pd.read_parquet(anchor,filters=[("fee","=",10),("arm","in",["L","S"])])
    outcomes = books.pivot(index="date",columns="arm",values="net").sort_index()
    exits = books[books.arm.eq("L")].set_index("date").exit_at.reindex(outcomes.index)
    dims = ["overnight_deviation","overnight_change","week_on","month_week","quarter_month","front_change"]
    for d,group in tr.sort_values("date").groupby("date"):
        exchange_day = market[market<=d].max()
        history = f[f.index<exchange_day]
        last,old = history.iloc[-1],history.iloc[-6]
        assert group.quote.eq(history.index[-1]).all() and group.quote.lt(exchange_day).all()
        a = pd.Series([last.ON-history.ON.tail(63).median(),last.ON-old.ON,last["1W"]-last.ON,
                       last["1M"]-last["1W"],last["3M"]-last["1M"],last["1W"]-last.ON-old["1W"]+old.ON],index=dims)
        z = ((a-pd.Series(fit["scale"]["center"]))/pd.Series(fit["scale"]["spread"])).clip(-4,4)
        x = np.r_[1.,z[dims],np.maximum(z[dims],0.)]
        now = d.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15)
        for row in group.itertuples():
            mode = row.arm
            cols = dims[:2] if mode=="LEVEL" else dims[2:] if mode=="SHAPE" else dims
            v = np.r_[1.,z[cols],np.maximum(z[cols],0.)]
            b = np.asarray(fit["models"].get(mode,fit["models"]["JOINT"]))
            if mode=="ADAPT":
                usable = [(dt,xx) for dt,xx in previous if exits.loc[dt]<now][-104:]
                assert len(usable)==row.training
                if len(usable)>=26:
                    dates,matrix = zip(*usable)
                    mat = np.stack(matrix)
                    y = (outcomes.L-outcomes.S).reindex(dates).to_numpy()*100.
                    weights = .5**(np.arange(len(y)-1,-1,-1)/52)
                    weights /= weights.sum()
                    adjust = np.linalg.solve(mat.T@(weights[:,None]*mat)+.3*np.eye(len(b)),
                                             mat.T@(weights*np.clip(y-mat@b,-5,5)))
                    b = b+adjust
            predicted = v@b
            np.testing.assert_allclose(json.loads(row.terms),v*b,rtol=0,atol=1e-10)
            assert row.share==(.5 if mode=="HALF" else float(predicted>=0))
            largest = max(largest,abs(row.value-predicted))
        previous.append((d,x))
    assert largest<1e-10
    receipt["funding"] = dict(months=len(meta["packets"]),observations=len(f),signal_rows=len(tr),
                              weeks=len(previous),largest_forecast_error=largest)
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    dest = EVIDENCE/"acceptance.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding="utf8")
    temp.replace(dest)
    print(receipt["weekly_rows"],receipt["max_abs_error"],receipt["funding"])


if __name__=="__main__":
    main()
