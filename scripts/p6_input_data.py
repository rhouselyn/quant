"""Build additive P6 context columns without changing original samples or labels."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
TRAIN = ROOT/"outputs/dataset_v2/snapshots/BQ_F0_r2"
STANDARD = ROOT/"outputs/dataset_v2/standard_v1/snapshots"
CONTEXT = ROOT/"outputs/market_bar_v1/a001/context.parquet"
OLD = "market_ret1 market_ret4 market_ret12 market_vol20 breadth activity".split()
MARKET = [f"bar_{n}" for n in "ret1 ret2 ret5 ret10 ret20 ret60 oc hl close_pos vol5 vol20 vol60 mom5 mom20 mom60 vlog vchg volume_z5 volume_z20 volume_z60 range5 range20 range60 amount_z20 d_on d_in dfront d_onn d_back d_mon".split()]
EXTRA = ["sector_rel5","sector_known","relative1","relative5","relative20","relative_known","market_beta","beta_known"]
ARMS = {"M30":0,"SECTOR":2,"RELATIVE":6,"BETA":8}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
    temp.replace(path)


def augment(panel,universe,external):
    panel=panel.copy()
    dates=pd.DatetimeIndex(sorted(panel.date.unique()))
    symbols=pd.Index(sorted(panel.symbol.unique()))
    ret=panel.pivot(index="date",columns="symbol",values="ret1").reindex(index=dates,columns=symbols)
    observed=panel.pivot(index="date",columns="symbol",values="observed").reindex_like(ret).fillna(False)
    simple=np.expm1(ret).where(observed)
    ids=universe.set_index("symbol").loc[symbols].industry_id
    avg=simple.T.groupby(ids.to_numpy()).mean().T
    count=simple.T.groupby(ids.to_numpy()).count().T
    # Match the original stock factors, whose horizons count observed market bars.
    log=np.log1p(avg.where(count.ge(5))).loc[observed.any(axis=1)]
    sector={h:log.rolling(h,min_periods=h).sum().reindex(dates,method="ffill").loc[:,ids].set_axis(symbols,axis=1)
            for h in (1,5,20)}
    market=external.reindex(dates)[MARKET]
    m1=np.expm1(market.bar_ret1)
    same=simple.notna().mul(m1,axis=0).where(simple.notna())
    def avg52(x):
        return x.rolling(52,min_periods=26).mean()
    paired=simple.where(same.notna())
    mx,my=avg52(same),avg52(paired)
    variance=avg52(same*same)-mx*mx
    beta=((avg52(paired*same)-my*mx)/variance.where(variance>1.e-12)).clip(-1,4)
    values={"sector_rel5":sector[5].sub(market.bar_ret5,axis=0)}
    values["sector_known"]=values["sector_rel5"].notna().astype(float)
    for h in (1,5,20):
        stock=panel.pivot(index="date",columns="symbol",values="ret"+str(h)).reindex_like(ret)
        values["relative"+str(h)]=stock-sector[h]
    values["relative_known"]=sum(values["relative"+str(h)].notna().astype(int) for h in (1,5,20)).eq(3).astype(float)
    values["market_beta"],values["beta_known"]=beta,beta.notna().astype(float)
    index=pd.MultiIndex.from_frame(panel[["date","symbol"]])
    for name in EXTRA:
        values[name].index.name="date";values[name].columns.name="symbol"
        panel[name]=values[name].stack(dropna=False).reindex(index).fillna(0.).to_numpy()
    assert np.isfinite(panel[EXTRA]).all().all()
    extra=market.fillna(0.).assign(bar_known=market.notna().all(axis=1).astype(float))
    assert np.isfinite(extra).all().all()
    return panel,extra


def build(out):
    paths={}
    external=pd.read_parquet(CONTEXT)
    external=external[MARKET]
    coverage=[]
    for phase,source in (("train",TRAIN),("validation",STANDARD/"validation"),("history",STANDARD/"history")):
        target=out/"data"/phase
        target.mkdir(parents=True,exist_ok=True)
        original=json.loads((source/"manifest.json").read_text("utf8"))
        for name,digest in original["files"].items():
            assert sha(source/name)==digest
        panel=pd.read_parquet(source/"weekly.parquet")
        u=pd.read_csv(source/"universe.csv")
        new,market=augment(panel,u,external)
        pd.testing.assert_frame_equal(new[panel.columns],panel)
        if phase=="train":
            cutoff=pd.Timestamp("2014-12-26")
            prefix,submarket=augment(panel[panel.date.le(cutoff)],u,external.loc[:cutoff])
            pd.testing.assert_frame_equal(new[new.date.le(cutoff)].reset_index(drop=True),prefix.reset_index(drop=True))
            pd.testing.assert_frame_equal(market.loc[:cutoff],submarket)
        new.to_parquet(target/"weekly.parquet",index=False)
        old=pd.read_csv(source/"market_features.csv",parse_dates=["date"]).set_index("date")
        result=old.join(market)
        pd.testing.assert_frame_equal(result[old.columns],old)
        result.rename_axis("date").to_csv(target/"market_features.csv")
        for name in ("labels.parquet","sessions.parquet","universe.csv"):
            shutil.copy2(source/name,target/name)
            assert sha(target/name)==original["files"][name]
        copied=dict(original,files={name:sha(target/name) for name in original["files"]},
                    parent_manifest_sha=sha(source/"manifest.json"),context_sources={str(CONTEXT):sha(CONTEXT)},
                    context_quality="latest history, static retrospective industry within original 580 pool",
                    builder_sha256=sha(Path(__file__)),features=original["features"]+EXTRA)
        copied["snapshot_id"]=hashlib.sha256(json.dumps(copied,sort_keys=True).encode()).hexdigest()
        write(target/"manifest.json",copied)
        paths[phase]=str(target)
        coverage.append(dict(phase=phase,rows=len(new),**{name:float(new[name].mean()) for name in
                                                     ("sector_known","relative_known","beta_known")}))
    pd.DataFrame(coverage).to_csv(out/"input_coverage.csv",index=False)
    write(out/"data_complete.json",dict(paths=paths,causal_prefix=True,source=sha(CONTEXT)))
