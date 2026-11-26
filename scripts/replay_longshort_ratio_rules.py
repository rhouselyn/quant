"""Compare fixed, discrete, and soft long/short budgets on frozen B0 baskets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from replay_longshort_prediction import (
    CATALOG, ROOT, SPEC, STANDARD, TAPE, make_rows, metrics, paired, phase_proxy,
    publish, replay, score_members, score_pair, snapshot,
)
from replay_industry_tails import leg_contributions

OUT=ROOT/"outputs"
HEADS=("mean16","mean64","binary16","binary64")


def market_fit(train,cutoff,losses):
    assert len(train)>=40 and train.market_mature.lt(cutoff).all()
    scaler=StandardScaler().fit(np.stack(train.x))
    x=torch.tensor(scaler.transform(np.stack(train.x)),dtype=torch.float32)
    y=torch.tensor(np.where(train.market>0,1.,-1.),dtype=torch.float32)
    scale=max(float(np.sqrt(np.mean(train.spread**2))),1e-6)
    torch.manual_seed(42)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    for epoch in range(1,13):
        for idx in torch.randperm(len(x)).split(64):
            loss=F.softplus(-y[idx]*model(x[idx]).squeeze(-1)).mean()
            assert torch.isfinite(loss)
            optim.zero_grad()
            loss.backward()
            optim.step()
        with torch.no_grad():
            losses.append(dict(cutoff=cutoff,epoch=epoch,weeks=len(train),
                               loss=float(F.softplus(-y*model(x).squeeze(-1)).mean())))
    assert model[-1].weight.count_nonzero()>0
    return scaler,scale,model.eval()


def share_from_signal(x,rule):
    if rule=="step20":
        return pd.Series(.5+.05*np.where(x>.002,1,np.where(x<-.002,-1,0)),index=x.index)
    temp={"soft02":.02,"soft05":.05}[rule]
    return (.5+.25*(expit(x/temp)-.5)).clip(.45,.55).fillna(.5)


def main(out):
    demo=pd.Series([-.01,0.,.01,np.nan])
    assert share_from_signal(demo,"step20").tolist()==[.45,.5,.55,.5]
    for rule in ("soft02","soft05"):
        assert share_from_signal(demo,rule).between(.45,.55).all()
        assert share_from_signal(demo,rule).iloc[3]==.5
    val,hist=[STANDARD/"snapshots"/p for p in ("validation","history")]
    phases=("validation","test")
    manifests=[snapshot(d) for d in (val,hist)]
    proxies=[phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
             for d,m,p in zip((val,hist),manifests,phases)]
    r=next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    paths=[Path(r[k]) for k in ("run","validation_scores","lock","test_scores")]
    members,_=score_members([(*paths,r)],*manifests,TAPE,proxies[0][2])
    lock,scores=next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3] and lock["short_epochs"]==[6,7,8]
    cfg=yaml.safe_load((paths[0]/"config.yaml").read_text(encoding="utf-8"))
    parents={k:OUT/d/"report" for k,d in [("direct","longshort_prediction_v1"),("twohead","longshort_two_heads_v1")]}
    prev={k:pd.read_csv(p/"predictions.csv",parse_dates=["date"]) for k,p in parents.items()}
    archive=pd.read_parquet(parents["direct"]/"weekly.parquet").query("arm=='baseline'")
    train,final=None,None
    stats,pairs,weekly,signals,losses=[],[],[],[],[]
    for phase,directory,(frame,schedule,_) in zip(phases,(val,hist),proxies):
        dates=pd.DatetimeIndex(schedule.date)
        assert len(dates)==(153 if phase=="validation" else 297)
        source=score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        rows,_=make_rows(directory,paths[0],cfg,source)
        market=source.loc[np.isfinite(source.score_long)&np.isfinite(source.score_short)].groupby("date").long_r
        # Hold the basket denominator fixed, matching the zero-valued missing mark proxy.
        rows["market_coverage"]=rows.date.map(market.count()/market.size())
        rows["market"]=rows.date.map(market.sum()/market.size()).where(rows.market_coverage.ge(.95))
        rows["market_mature"]=rows.date.map(schedule.set_index("date").label_available_at)
        rows=rows.set_index("date")
        shape=rows[["L","S","spread","short_n"]]
        current=pd.DataFrame(index=dates)
        for family,f in prev.items():
            past=f.loc[f.phase.eq(phase)].set_index("date").reindex(dates)
            np.testing.assert_allclose(past[shape.columns],shape,atol=1e-12,rtol=0,equal_nan=True)
            current=current.join(past[list(HEADS)].add_prefix(family+"_"))
        if phase=="validation":
            train=rows.dropna(subset=["market","spread","mature_at","market_mature"])
        fitted,fit_at=None,-13
        market_signal,probability,rolling=[],[],[]
        for i,(day,g) in enumerate(rows.iterrows()):
            available=train.loc[train.mature_at.lt(g.decision_at)&train.market_mature.lt(g.decision_at)]
            if i-fit_at>=13 and (phase=="validation" or fitted is None) and len(available)>=40:
                fitted=market_fit(available,g.decision_at,losses)
                fit_at=i
                print(f"{phase}: market classifier fit {day.date()}, {len(available)} mature weeks",flush=True)
            z=np.nan
            amp=0.
            if fitted is not None:
                scaler,amp,model=fitted
                with torch.no_grad():
                    z=float(model(torch.tensor(scaler.transform(g.x[None]),dtype=torch.float32)).item())
            p=expit(z)
            market_signal.append((2*p-1)*amp)
            probability.append(p)
            rolling.append(available.spread.mean() if len(available)>=40 else np.nan)
        if phase=="test":
            final=fitted
        current["market64"]=market_signal
        current["rolling_spread"]=rolling
        valid=current.notna().all(axis=1)
        assert valid.sum()>=16
        signals.append(current.assign(market_p=probability,phase=phase,spread=rows.spread,market=rows.market,
                                      market_coverage=rows.market_coverage,short_n=rows.short_n,date=dates))
        configs={f"fixed{int(p*100)}":pd.Series(p,index=dates) for p in (.45,.50,.55)}
        configs.update({f"{head}_{rule}":share_from_signal(current[head],rule)
                        for head in current for rule in ("soft02","soft05","step20")})
        for fee,borrow in ((10,.0835),(30,.12)):
            books={}
            for arm,share in configs.items():
                book,events=replay(source,dates,SPEC,cost_bps=fee,borrow_ann=borrow,long_share_by_date=share)
                flags=events[["date","side","symbol"]].assign(filled=events.filled.gt(0))
                book=book.set_index("date")
                if arm=="fixed50":
                    old=archive.query("phase==@phase and trade_bps==@fee").set_index("date")
                    np.testing.assert_allclose(book.net,old.loc[dates].net,atol=1e-12,rtol=0)
                (lg,lt),(sg,st)=leg_contributions(book,events)
                book["long_net"]=lg-lt*fee/1e4
                book["short_net"]=sg-st*fee/1e4-book.borrow_cost
                np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
                if not books:
                    baseflags=flags
                else:
                    pd.testing.assert_frame_equal(flags,baseflags)
                case=dict(phase=phase,trade_bps=fee,borrow=borrow,arm=arm)
                book["long_target"]=share
                books[arm]=book
                weekly.append(book.assign(**case).reset_index())
                for scope,subset in [("all",dates),("joint_active",dates[valid])]:
                    selection=book.loc[subset]
                    stats.append(dict(**case,scope=scope,**metrics(selection.reset_index()),
                                      long_bps=selection.long_net.mean()*1e4,short_bps=selection.short_net.mean()*1e4,
                                      mean_long_target=selection.long_target.mean()))
            for arm,book in books.items():
                controls=[c for c in ("fixed45","fixed50","fixed55") if c!=arm]
                if arm.endswith("_step20"):
                    controls.append(arm.removesuffix("_step20")+"_soft02")
                for scope,subset in [("all",dates),("joint_active",dates[valid])]:
                    for control in controls:
                        pairs.append(dict(phase=phase,trade_bps=fee,arm=arm,scope=scope,control=control,
                                          **paired(book.loc[subset].net.to_numpy(),books[control].loc[subset].net.to_numpy())))
        print(f"{phase}: {len(dates)} weeks, {int(valid.sum())} jointly active weeks",flush=True)

    def save(stage):
        for name,rows in [("metrics",stats),("paired",pairs),("market_loss",losses)]:
            pd.DataFrame(rows).to_csv(stage/f"{name}.csv",index=False)
        pd.concat(weekly,ignore_index=True).to_parquet(stage/"weekly.parquet",index=False)
        pd.concat(signals,ignore_index=True).to_parquet(stage/"signals.parquet",index=False)
        scaler,scale,model=final
        torch.save(dict(model=model.state_dict(),scale=scale,center=torch.tensor(scaler.mean_),
                        std=torch.tensor(scaler.scale_)),stage/"market_head.pt")
    publish(out,save)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main(args.out.resolve())
