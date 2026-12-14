"""Decompose frozen gross-controller returns using side-matched exposure."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "outputs/gross_real_path_v1/a001"
BASE = ROOT / "outputs/hybrid_benchmark_v1/a001"
OUT = ROOT / "outputs/gross_side_attribution_v1/a001"
ARMS = ("WEEK_CURRENT", "PATH_CURRENT", "WEEK_MEMORY", "PATH_MEMORY")


def verified(directory, receipt, name):
    expected = json.loads((directory / receipt).read_text(encoding="utf8"))["files"][name]
    path = directory / name
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    return pd.read_parquet(path)


def replay(dates, orders, multipliers, calendar, fee):
    previous = {}
    result = []
    for date, size in zip(dates, multipliers):
        assets = orders[date]
        held = {key: weight * size for key, (weight, _) in assets.items()}
        gross = sum(k[0] * weight * assets[k][1] for k, weight in held.items())
        turnover = sum(abs(held.get(k, 0.) - previous.get(k, 0.)) for k in held.keys() | previous.keys())
        shorts = sum(weight for k, weight in held.items() if k[0] < 0)
        net = gross - turnover * fee / 10000 - shorts * (.12 if fee == 30 else .0835) * calendar.at[date,"days"] / 365
        previous = {k: weight * (1 + assets[k][1]) / (1 + net) for k, weight in held.items()}
        result.append((net, turnover, sum(held.values())))
    return np.array(result).T


def metrics(net, years):
    levels = np.r_[1., np.cumprod(1 + net)]
    return dict(cagr=np.expm1(np.log1p(net).sum()/years),
                sharpe=np.sqrt(52)*net.mean()/net.std(ddof=1),
                mdd=(1-levels/np.maximum.accumulate(levels)).max(),
                weekly_bp=10000*net.mean())


def main():
    original = verified(PARENT,"complete.json","weeks.parquet")
    events = verified(BASE,"test.json","test_events.parquet")
    clock = verified(BASE,"test.json","test_weeks.parquet").query("fee==30").set_index("date")
    clock["days"] = (clock.exit_at-clock.entry_at).dt.total_seconds()/86400
    assert not events.duplicated(["date","side","symbol"]).any()
    orders = {day:{(v.side,v.symbol):(v.filled, v.asset_r if np.isfinite(v.asset_r) else 0.)
                   for v in rows.itertuples() if v.filled>0} for day,rows in events.groupby("date")}
    results, contrasts, weeks = [], [], []
    max_error = 0.
    for (split,fee),group in original.groupby(["split","fee"]):
        for arm in ARMS:
            dynamic = group[group.arm.eq(arm)].set_index("date").sort_index()
            uniform = group[group.arm.eq(arm+"_MATCH")].set_index("date").loc[dynamic.index]
            dates = dynamic.index
            years = (clock.loc[dates].exit_at.max()-clock.loc[dates].entry_at.min()).total_seconds()/(86400*365.2425)
            mass = np.array([sum(w for w,_ in orders[d].values()) for d in dates])
            signs = dynamic.side.to_numpy()
            assert np.all(np.isin(signs,[-1,1]))
            scales = {s:dynamic.gross[signs==s].sum()/mass[signs==s].sum() for s in (-1,1)}
            sizes = dict(uniform=uniform.multiplier,side=np.where(signs>0,scales[1],scales[-1]),dynamic=dynamic.multiplier)
            nets = {}
            for policy,size in sizes.items():
                net,turn,exposure = replay(dates,orders,size,clock,fee)
                if policy in ("dynamic","uniform"):
                    ref = dynamic if policy=="dynamic" else uniform
                    err = np.max(np.abs(np.array([net,turn,exposure]).T-ref[["net","turnover","gross"]].to_numpy()))
                    assert err<1e-12
                    max_error=max(max_error,err)
                else:
                    for s in scales:
                        np.testing.assert_allclose(exposure[signs==s].mean(),dynamic.gross[signs==s].mean(),rtol=0,atol=1e-12)
                nets[policy]=net
                results.append(dict(split=split,fee=fee,arm=arm,policy=policy,
                                    long_exposure=exposure[signs>0].mean(),short_exposure=exposure[signs<0].mean(),
                                    long_multiplier=scales[1],short_multiplier=scales[-1],**metrics(net,years)))
                weeks.append(pd.DataFrame(dict(date=dates,split=split,fee=fee,arm=arm,policy=policy,
                                               sign=signs,multiplier=size,net=net,turnover=turn,gross=exposure)))
            n=len(dates)
            starts=np.random.default_rng(42).integers(0,n-7,(5000,(n+7)//8))
            ids=(starts[:,:,None]+np.arange(8)).reshape(5000,-1)[:,:n]
            for label,a,b in (("direction","side","uniform"),("timing","dynamic","side"),("total","dynamic","uniform")):
                delta=(nets[a]-nets[b])*1e4
                lo,hi=np.quantile(delta[ids].mean(1),[.025,.975])
                contrasts.append(dict(split=split,fee=fee,arm=arm,effect=label,bp=delta.mean(),lo=lo,hi=hi,
                                      long_bp=delta[signs>0].sum()/n,short_bp=delta[signs<0].sum()/n))
    OUT.mkdir(parents=True,exist_ok=False)
    pd.concat(weeks,ignore_index=True).to_parquet(OUT/"weeks.parquet",index=False)
    pd.DataFrame(results).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(contrasts).to_csv(OUT/"attribution.csv",index=False)
    print(len(results),"books; maximum parent bridge error",max_error)


if __name__=="__main__":
    main()
