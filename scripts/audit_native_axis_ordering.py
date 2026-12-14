"""Check whether a common shift can explain the changed sign of the native direction head."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT/"docs/evidence/20261203_native_roster_shift/members.csv"
PAIRS = ROOT/"outputs/matched_opportunities_v1/a001/validation_pairs.parquet"
OUT = ROOT/"docs/evidence/20261203_native_axis_ordering"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def auc(scores,outcomes):
    rank = rankdata(scores,axis=-1)
    hits = outcomes>0
    n = hits.sum(axis=-1)
    return ((rank*hits).sum(axis=-1)-n*(n+1)/2)/(n*(hits.shape[-1]-n))


def summarize(g,ix):
    y = g.oracle_gap.to_numpy()
    result = {}
    for key in ("original","both"):
        x = g[key].to_numpy()
        order = np.argsort(x,kind="stable")
        n = len(x)//3
        lo,hi = y[order[:n]].mean(),y[order[-n:]].mean()
        result[key] = dict(auc=float(auc(x,y)),spearman=float(spearmanr(x,y).statistic),
                           bottom_bps=lo*1e4,top_bps=hi*1e4,spread_bps=(hi-lo)*1e4)
    draws = auc(g.both.to_numpy()[ix],y[ix])-auc(g.original.to_numpy()[ix],y[ix])
    assert np.isfinite(draws).all()
    result["auc_change_interval"] = np.quantile(draws,[.025,.975]).tolist()
    result["original_vs_new_rank"] = float(spearmanr(g.original,g.both).statistic)
    result["realized_long_won"] = int((y>0).sum())
    return result


def main():
    scores = pd.read_csv(SCORES,parse_dates=["date"])
    pairs = pd.read_parquet(PAIRS,columns=["date","seed","slot","oracle_gap"])
    assert pairs.groupby(["date","seed"]).slot.nunique().eq(20).all() and pairs.oracle_gap.notna().all()
    y = pairs.groupby(["date","seed"]).oracle_gap.mean()
    f = scores.set_index(["date","seed"])[["original","both"]].join(y,how="left",validate="one_to_one").reset_index()
    assert f.oracle_gap.notna().all() and len(f)==369 and f.groupby("date").seed.nunique().eq(3).all()
    n = f.date.nunique()
    rng = np.random.default_rng(42)
    ix = (rng.integers(0,n-7,size=(5000,int(np.ceil(n/8))))[...,None]+np.arange(8)).reshape(5000,-1)[:,:n]
    assert abs(auc(np.array([0.,1.,1.]),np.array([-1.,1.,-1.]))-.75)<1e-12
    groups = {str(s):g.sort_values("date") for s,g in f.groupby("seed")}
    groups["ensemble"] = f.groupby("date")[["original","both","oracle_gap"]].mean()
    res = {k:summarize(g,ix) for k,g in groups.items()}
    OUT.mkdir(exist_ok=True,parents=True)
    detail = OUT/"weekly.csv"
    f.to_csv(detail,index=False)
    payload=dict(weeks=n,rows=len(f),groups=res,inputs={str(p.relative_to(ROOT)):digest(p) for p in [SCORES,PAIRS,detail,Path(__file__)]})
    (OUT/"acceptance.json").write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf8")
    print(res["ensemble"])


if __name__=="__main__":
    main()
