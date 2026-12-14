"""Reconcile existing portfolio returns to market, industry, stock and cost contributions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/evidence/20261203_portfolio_exposures"
PROTOCOL = ROOT/"docs/research_20261203_portfolio_exposures_protocol.md"
UNIVERSE = ROOT/"data/sw_580_observed_features_2000_fri_path30/universe.csv"
ORDERS = ROOT/"outputs/p6_muon_linear_seeds_v1/orders"
MODELS = [("BASE","winner_portfolios","a001","BASE"),("BREADTH","breadth_payoffs","a003","MEAN"),
          ("CALENDAR","calendar_payoffs","a001","YEARS"),("SPECIALISTS","side_specialist_blends","a003","AVG"),
          ("HORIZON","horizon_votes","a001","HALVES"),("MARGIN","margin_flows","a001","FINANCE"),
          ("CONTEXT","winner_portfolios","a001","CONTEXT"),("LONG","announcement_drift","a001","L"),
          ("SHORT","announcement_drift","a001","S")]
PARTS = ["market","industry","stock","trade","borrow"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def quotes(phase,industry):
    path = ORDERS/phase/"P6_MUON_SQRELU_linear/L20.parquet"
    f = pd.read_parquet(path,columns=["date","symbol","score_long","score_short","long_entry","long_r"])
    ds = pd.DatetimeIndex(f.date.unique()).sort_values()
    f = f[np.isfinite(f.score_long)&np.isfinite(f.score_short)].copy()
    f["sector"] = f.symbol.map(industry)
    assert f.sector.notna().all()
    f["quote"] = f.long_r.where(f.long_entry&np.isfinite(f.long_r),0.)
    market = f.groupby("date").quote.mean().reindex(ds).fillna(0.).rename("reference")
    sectors = f.groupby(["date","sector"]).quote.mean().rename("sector_reference")
    return market,sectors,path


def calculate(w,e,market,sectors,industry):
    w = w.set_index("date").sort_index()
    e = e[e.filled.gt(0)].copy()
    e["sector"] = e.symbol.map(industry)
    assert e.sector.notna().all()
    e = e.join(market,on="date",validate="many_to_one").join(sectors,on=["date","sector"],validate="many_to_one")
    assert e.reference.notna().all()
    e["sector_reference"] = e.sector_reference.fillna(e.reference)
    e["exposure"] = e.side*e.filled
    e["industry"] = e.exposure*(e.sector_reference-e.reference)
    e["stock"] = e.exposure*(e.asset_r.fillna(0.)-e.sector_reference)
    z = e.groupby("date")[["exposure","industry","stock"]].sum().reindex(w.index).fillna(0.)
    z["reference"] = market.reindex(w.index)
    assert z.reference.notna().all()
    z["market"] = z.exposure*z.reference
    z["trade"],z["borrow"],z["net"] = -w.trading_cost,-w.borrow_cost,w.net
    net_error = (w.net-z[PARTS].sum(1)).abs().max()
    gross_error = (w.gross_ret-z[["market","industry","stock"]].sum(1)).abs().max()
    exposure_error = (w.long_w-w.short_w-z.exposure).abs().max()
    assert max(net_error,gross_error,exposure_error)<1e-12
    return z.reset_index(),max(net_error,gross_error,exposure_error)


def summarize(w):
    idx = ["phase","fee","name"]
    rows = []
    for (phase,fee),f in w.groupby(["phase","fee"]):
        base = f[f.name=="BASE"].set_index("date").sort_index()
        n = len(base)
        assert n=={"validation":153,"test":295}[phase]
        sample = np.random.default_rng(42).integers(0,n-7,size=(2000,(n+7)//8))
        ix = (sample[:,:,None]+np.arange(8)).reshape(2000,-1)[:,:n]
        for name,g in f.groupby("name"):
            g = g.set_index("date").sort_index()
            assert g.index.equals(base.index)
            row = dict(phase=phase,fee=fee,name=name,weeks=n,mean_exposure=float(g.exposure.mean()))
            drift = lambda v:v.exposure.mean()*v.reference.mean()
            row["market_constant_bp"] = drift(g)*10000
            row["market_covariance_bp"] = (g.market.mean()-drift(g))*10000
            row["delta_constant_bp"] = (drift(g)-drift(base))*10000
            row["delta_covariance_bp"] = ((g.market-base.market).mean()-(drift(g)-drift(base)))*10000
            for part in [*PARTS,"net"]:
                delta = (g[part]-base[part]).to_numpy()*10000
                row[part+"_bp"] = g[part].mean()*10000
                row["delta_"+part+"_bp"] = delta.mean()
                lo,hi = np.quantile(delta[ix].mean(1),[.025,.975])
                row[part+"_lo_bp"],row[part+"_hi_bp"] = lo,hi
            np.testing.assert_allclose(row["delta_market_bp"],row["delta_covariance_bp"]+row["delta_constant_bp"],atol=1e-10)
            rows.append(row)
    return pd.DataFrame(rows).sort_values(idx)


def main():
    industry = pd.read_csv(UNIVERSE).set_index("symbol").industry_id
    assert len(industry)==580 and industry.index.is_unique
    files = {str(p.relative_to(ROOT)):sha(p) for p in (PROTOCOL,Path(__file__).resolve(),UNIVERSE)}
    results,errors = [],[]
    for phase in ("validation","test"):
        market,sectors,path = quotes(phase,industry)
        files[str(path.relative_to(ROOT))]=sha(path)
        for name,family,attempt,arm in MODELS:
            folder = ROOT/"outputs"/(family+"_v1")/attempt
            control = json.loads((folder/"complete.json").read_text(encoding="utf8"))
            for suffix in ("weeks","events"):
                p = folder/f"{phase}_{suffix}.parquet"
                h = sha(p)
                assert h==control["files"][p.name]
                files[str(p.relative_to(ROOT))]=h
            w,e = [pd.read_parquet(folder/f"{phase}_{k}.parquet",filters=[("arm","=",arm)]) for k in ("weeks","events")]
            assert set(w.fee)=={10,30}
            for fee,g in w.groupby("fee"):
                z,error = calculate(g,e,market,sectors,industry)
                results.append(z.assign(fee=fee,name=name,phase=phase))
                errors.append(float(error))
    weekly = pd.concat(results,ignore_index=True)
    summary = summarize(weekly)
    assert len(weekly)==(153+295)*2*9 and len(summary)==36
    OUT.mkdir(parents=True,exist_ok=True)
    for name,f in (("weekly",weekly),("components",summary)):
        path = OUT/(name+".csv")
        tmp = path.with_suffix(".tmp")
        f.to_csv(tmp,index=False)
        tmp.replace(path)
    receipt = OUT/"acceptance.json"
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(weeks=len(weekly),accounts=9,max_abs_error=max(errors),sources=files,
                                   outputs={k:sha(OUT/k) for k in ("weekly.csv","components.csv")}),indent=2),encoding="utf8")
    tmp.replace(receipt)
    print("account-cost-weeks",len(weekly),"max error",max(errors))


if __name__=="__main__":
    main()
