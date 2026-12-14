"""Decompose the frozen logit change using validation input tokens and no returns."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT/"outputs/bce_old_roster_vectors_v1"
PARENT = ROOT/"outputs/self_priced_accounts_v1/a001"
OUT = ROOT/"docs/evidence/20261203_native_roster_shift"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def axes(cp,means):
    state = cp["state"]
    def linear(t,name):
        return F.linear(t,state[name+".weight"],state[name+".bias"])
    def norm(t,name):
        return F.layer_norm(t,(32,),state[name+".weight"],state[name+".bias"])
    t = torch.as_tensor(means,dtype=torch.float32)
    z = norm(linear((t-cp["mu"])/cp["sd"],"proj"),"norm")
    z = norm(z+linear(F.gelu(linear(z,"ffn.0")),"ffn.2"),"final_norm")
    return (z*state["output.weight"].view(1,2,32)).sum(-1).numpy().astype(float)


def main():
    ds = pd.DatetimeIndex(pd.to_datetime(json.loads((ARCH/"dates.json").read_text())["validation"]))
    assert len(ds)==123 and ds.is_unique
    old = pd.read_csv(ARCH/"common_baskets.csv",parse_dates=["date"]).query("phase=='validation' and variant==-1").set_index("date").loc[ds]
    new = pd.read_parquet(PARENT/"validation_accounts.parquet",filters=[("arm","=","RAW")])
    books = pd.read_parquet(PARENT/"validation_books.parquet")
    ns = {(d,s,k):set(g.symbol) for (d,s,k),g in books.groupby(["date","seed","side"])}
    rows = []
    files = [ARCH/"common_baskets.csv",ARCH/"dates.json",PARENT/"validation_accounts.parquet",PARENT/"validation_books.parquet"]
    for seed in (42,43,44):
        arr = ARCH/f"old_s{seed}_data.npz"
        head = ROOT/f"outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt"
        files.extend([arr,head])
        cp = torch.load(head,weights_only=True)
        bias = cp["state"]["output.bias"].item()
        with np.load(arr) as archive:
            x = archive["vx"]
        def pooled(n):
            return np.stack([x[:,:n].mean(1,dtype=float),x[:,40:].mean(1,dtype=float)],axis=1)
        a40,a20 = axes(cp,pooled(40)),axes(cp,pooled(20))
        n = new[new.seed.eq(seed)].set_index("date").loc[ds]
        np.testing.assert_allclose(n.bias,bias,rtol=0,atol=1e-12)
        np.testing.assert_allclose(a40[:,1],a20[:,1],rtol=0,atol=2e-6)
        for i,d in enumerate(ds):
            ls,ss = old.longs.iloc[i].split("|"),old.shorts.iloc[i].split("|")
            nl,nsh = ns.get((d,seed,"long"),set()),ns.get((d,seed,"short"),set())
            assert len(ls)==40 and len(ss)==10
            ol,os = a40[i]
            bl,bs = n.long_axis.iloc[i],n.short_axis.iloc[i]
            rows.append(dict(date=d,seed=seed,original=ol+os+bias,cut_old20=a20[i,0]+os+bias,
                             own_long=bl+os+bias,own_short=ol+bs+bias,both=bl+bs+bias,
                             size=a20[i,0]-ol,rerank=bl-a20[i,0],eligibility_and_rank=bs-os,
                             long_common=len(set(ls[:20])&nl),short_common=len(set(ss)&nsh),long_n=len(nl),short_n=len(nsh)))
    f = pd.DataFrame(rows)
    err = abs(f.original+f["size"]+f.rerank+f.eligibility_and_rank-f.both).max()
    assert err<1e-12
    cols = ["original","cut_old20","own_long","own_short","both"]
    avg = f.groupby("date")[cols].mean()
    path = ROOT/"outputs/rank_risk_v1/a005/validation_calendar.csv"
    files.append(path)
    ref = pd.read_csv(path,parse_dates=["date"]).set_index("date").loc[ds,"logit"]
    bridge = abs(avg.original.to_numpy()-ref.to_numpy()).max()
    assert bridge<2e-6
    def summary(x):
        return {k:dict(short=int((x[k]<=0).sum()),long=int((x[k]>0).sum()),
                       changed_from_old=int(((x[k]>0)!=(x.original>0)).sum())) for k in cols}
    OUT.mkdir(parents=True,exist_ok=True)
    detail = OUT/"members.csv"
    f.to_csv(detail,index=False)
    result = dict(weeks=len(ds),members=len(f),token_bridge=bridge,decomposition_error=err,individual=summary(f),
                  ensemble=summary(avg),means=f[["size","rerank","eligibility_and_rank","long_common","short_common","long_n","short_n"]].mean().to_dict(),
                  files={str(p.relative_to(ROOT)):sha(p) for p in [*files,detail,Path(__file__)]})
    (OUT/"acceptance.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(result["ensemble"],result["means"])


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
