"""Replay long-only sizing changes with both original side-matched controls."""
import hashlib
import json

import numpy as np
import pandas as pd

from gross_side_attribution import BASE, OUT as PARENT, ROOT, metrics, replay, verified

OUT = ROOT / "outputs/gross_long_dynamic_v1/a001"
SOURCE_HASH = "fa84412298f184f24500849914bf1b9bcd73bc396761ef49d7968a6650f66768"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(frame, years, **labels):
    rows = []
    for book, values in frame.items():
        r = values.to_numpy()
        rows.append(dict(**labels, book=book, n=len(r), period_return=np.expm1(np.log1p(r).sum()),
                         **metrics(r, years)))
    return rows


def main():
    source = PARENT / "weeks.parquet"
    assert digest(source)==SOURCE_HASH
    parent = pd.read_parquet(source).query("arm=='WEEK_CURRENT'")
    events = verified(BASE, "test.json", "test_events.parquet")
    clock = verified(BASE, "test.json", "test_weeks.parquet").query("fee==30").set_index("date")
    clock["days"] = (clock.exit_at-clock.entry_at).dt.total_seconds()/86400
    assert not events.duplicated(["date","side","symbol"]).any()
    orders = {date: {(x.side,x.symbol):(x.filled, x.asset_r if np.isfinite(x.asset_r) else 0.)
                     for x in g.itertuples() if x.filled>0} for date,g in events.groupby("date")}
    weeks, results, intervals = [], [], []
    max_error = 0.
    for (split,fee),g in parent.groupby(["split","fee"]):
        dynamic = g.query("policy=='dynamic'").set_index("date").sort_index()
        fixed = g.query("policy=='side'").set_index("date").sort_index()
        dates = dynamic.index
        assert dates.is_unique and dates.equals(fixed.index) and dynamic.sign.equals(fixed.sign)
        long = dynamic.sign.eq(1)
        assert set(dynamic.sign)=={-1,1} and fixed.loc[~long,"multiplier"].nunique()==1
        hybrid_size = dynamic.multiplier.where(long, fixed.multiplier)
        returns = pd.DataFrame(index=dates)
        labels = dict(split=split,fee=fee)
        for book,size in (("F",fixed.multiplier),("H",hybrid_size),("D",dynamic.multiplier)):
            net,turn,gross = replay(dates,orders,size,clock,fee)
            if book=="H":
                np.testing.assert_allclose(gross,dynamic.gross.where(long,fixed.gross),rtol=0,atol=1e-12)
            else:
                ref = fixed if book=="F" else dynamic
                err = np.abs(np.array([net,turn,gross]).T-ref[["net","turnover","gross"]].to_numpy()).max()
                assert err<1e-12
                max_error=max(max_error,err)
            returns[book]=net
            weeks.append(pd.DataFrame(dict(date=dates,**labels,book=book,side=dynamic.sign,
                                           multiplier=size,gross=gross,turnover=turn,net=net)))
        assert np.isfinite(returns).all().all()
        cal=clock.loc[dates]
        def span_days(c):
            return (c.exit_at.max()-c.entry_at.min()).total_seconds()/86400

        full_days=span_days(cal)
        results.extend(summarize(returns,full_days/365.2425,**labels,sample="full",group="all",k=0))
        for year, annual in returns.groupby(dates.year):
            results.extend(summarize(annual,span_days(cal.loc[annual.index])/365.2425,
                                     **labels,sample="year",group=str(year),k=0))
        n=len(returns)
        starts=np.random.default_rng(42).integers(0,n-7,(5000,(n+7)//8))
        ids=(starts[:,:,None]+np.arange(8)).reshape(5000,-1)[:,:n]
        for a,b in (("H","F"),("H","D"),("D","F")):
            delta=(returns[a]-returns[b])*10000
            lo,hi=np.quantile(delta.to_numpy()[ids].mean(1),[.025,.975])
            intervals.append(dict(**labels,pair=a+b,mean_bp=delta.mean(),lo=lo,hi=hi))
            ranked=delta.sort_values(ascending=False,kind="stable")
            for k in (1,3,5,10):
                removed=ranked.index[:k]
                years=(full_days-cal.loc[removed,"days"].sum())/365.2425
                results.extend(summarize(returns.drop(removed),years,**labels,sample="trim",group=a+b,k=k,
                                         removed_dates=" ".join(removed.strftime("%Y-%m-%d"))))
    OUT.mkdir(parents=True,exist_ok=False)
    pd.concat(weeks,ignore_index=True).to_parquet(OUT/"weeks.parquet",index=False)
    pd.DataFrame(results).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(intervals).to_csv(OUT/"paired.csv",index=False)
    files=[source,BASE/"test_events.parquet",BASE/"test_weeks.parquet",ROOT/"scripts/gross_long_dynamic.py",
           ROOT/"scripts/gross_side_attribution.py",ROOT/"docs/research_20261212_gross_long_dynamic_protocol.md",
           OUT/"weeks.parquet",OUT/"metrics.csv",OUT/"paired.csv"]
    receipt=dict(max_bridge_error=max_error,files={str(p.relative_to(ROOT)):digest(p) for p in files})
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
