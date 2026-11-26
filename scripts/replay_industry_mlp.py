"""Fit industry heads to the mean of frozen B0 embeddings in selected sleeves."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
import yaml

from replay_industry_allocation import (
    CATALOG, RISK, ROOT, SPEC, STANDARD, TAPE, metrics, paired, phase_proxy,
    pick_targets, publish, replay, score_members, score_pair, snapshot, tilt,
)
from quant_mvp.financial_return import build_model
from quant_mvp.hierarchy_data import arrays
from r1111_common import sha256


@torch.inference_mode()
def pooled(directory, run, cfg, source):
    preprocessing = json.loads((run/"preprocessing.json").read_text(encoding="utf-8"))
    cfg = dict(cfg, cache_path=str(directory/"weekly.parquet"), market_path=str(directory/"market_features.csv"),
               universe_path=str(directory/"universe.csv"), scores_only=True, frozen_preprocessing=preprocessing)
    data = arrays(cfg)
    model = build_model(cfg, data[8], data[9]).eval()
    model.load_state_dict(torch.load(run/"epoch_3.pt", map_location="cpu", weights_only=True), strict=True)
    model.requires_grad_(False)
    features, available = data[0], data[4]
    dates, symbols = pd.DatetimeIndex(data[6]), pd.Index(data[7])
    universe = pd.read_csv(directory/"universe.csv").set_index("symbol").industry_id
    rows, intended = [], {}
    for day, frame in source.groupby("date"):
        intended[day] = pick_targets(frame,*SPEC)
        names = [s for _,s in intended[day]]
        assert len(names)==20
        t = dates.get_loc(day)
        indices = symbols.get_indexer(names)
        assert (indices>=0).all() and available[t,indices].all() and t>=cfg["lookback"]-1
        window = features[t-cfg["lookback"]+1:t+1]
        vector = model.encode(torch.from_numpy(window[:,indices].transpose(1,0,2)[None]))[0].numpy()
        if not rows:
            all_vectors = model.encode(torch.from_numpy(window.transpose(1,0,2)[None]))[0].numpy()
            np.testing.assert_allclose(vector, all_vectors[indices], atol=1e-5, rtol=1e-5)
        observed = frame.set_index("symbol").loc[names]
        valid = observed.long_r.notna().all() and observed.label_available_at.notna().all()
        returns = observed.long_r.groupby(universe).mean() - observed.long_r.mean() if valid else {}
        maturity = observed.label_available_at.max() if valid else pd.NaT
        if valid:
            assert maturity > observed.decision_at.iloc[0]
        sector = universe.loc[names].to_numpy()
        for g in np.unique(sector):
            embedding = vector[sector==g].mean(axis=0)
            assert np.isfinite(embedding).all()
            rows.append(dict(date=day, decision_at=observed.decision_at.iloc[0], group=g, mature_at=maturity,
                             outcome=returns.get(g,np.nan), embedding=embedding))
    return pd.DataFrame(rows), intended, universe


def fit(rows, cutoff, loss_rows, width):
    assert rows.date.nunique()>=40 and rows.mature_at.lt(cutoff).all()
    torch.manual_seed(42)
    n = rows.groupby("date").date.transform("size")
    w = (1/n).to_numpy()
    w /= w.mean()
    raw = np.stack(rows.embedding)
    scaler = StandardScaler().fit(raw, sample_weight=w)
    x = scaler.transform(raw)
    y = rows.outcome.to_numpy()
    scale = max(float(np.sqrt(np.average(y**2,weights=w))),1e-6)
    y = y/scale
    ridge = Ridge(alpha=40).fit(x,y,sample_weight=w)
    mlp = nn.Sequential(nn.Linear(x.shape[1],width), nn.GELU(), nn.Linear(width,1))
    nn.init.zeros_(mlp[-1].weight)
    nn.init.zeros_(mlp[-1].bias)
    optim = torch.optim.AdamW(mlp.parameters(),lr=.001,weight_decay=.01)
    xt, yt, wt = (torch.from_numpy(v.astype(np.float32)) for v in (x,y,w))
    for epoch in range(1,13):
        mlp.train()
        for idx in torch.randperm(len(xt)).split(64):
            error = mlp(xt[idx]).squeeze(-1)-yt[idx]
            loss = (error.square()*wt[idx]).mean()
            assert torch.isfinite(loss)
            optim.zero_grad()
            loss.backward()
            optim.step()
        mlp.eval()
        with torch.no_grad():
            loss = ((mlp(xt).squeeze(-1)-yt).square()*wt).mean()
        loss_rows.append(dict(cutoff=cutoff,epoch=epoch,train_weeks=rows.date.nunique(),train_mse=float(loss)*scale**2))
    assert torch.count_nonzero(mlp[-1].weight)>0
    return scaler,scale,ridge,mlp


def main(out, width):
    val,hist = [STANDARD/"snapshots"/s for s in ("validation","history")]
    phases = ("validation","test")
    manifests = [snapshot(d) for d in (val,hist)]
    proxies = [phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
               for d,m,p in zip((val,hist),manifests,phases)]
    r = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    spec = [Path(r[k]) for k in ("run","validation_scores","lock","test_scores")]
    members,_ = score_members([(*spec,r)],*manifests,TAPE,proxies[0][2])
    run = spec[0]
    cfg = yaml.safe_load((run/"config.yaml").read_text(encoding="utf-8"))
    lock,scores = next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3] and cfg["train_end"]==939
    risk = pd.read_parquet(RISK, columns=["date","symbol","ewma"]).set_index(["date","symbol"]).ewma
    archive = pd.read_parquet(ROOT/"outputs/industry_allocation_v1/report/weekly.parquet")
    loss_rows, forecast, weekly, stats, comparisons = [], [], [], [], []
    train, final = None, None
    for phase,directory,(frame,schedule,_) in zip(phases,(val,hist),proxies):
        dates = pd.DatetimeIndex(schedule.date)
        assert len(dates)==(153 if phase=="validation" else 297)
        source = score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        rows,intended,universe = pooled(directory,run,cfg,source)
        print(f"{phase}: extracted {len(rows)} industry embeddings, {len(dates)} weeks",flush=True)
        if phase=="validation":
            train = rows.dropna(subset=["outcome","mature_at"])
        models, fitted_at, targets = None,-13,{}
        for i,(day,current) in enumerate(rows.groupby("date")):
            current = current.set_index("group")
            cutoff = current.decision_at.iloc[0]
            matured = train.loc[train.mature_at.lt(cutoff)]
            if i-fitted_at>=13 and (phase=="validation" or models is None) and matured.date.nunique()>=40:
                models = fit(matured,cutoff,loss_rows,width)
                fitted_at = i
                print(f"{phase}: fit through {cutoff.date()}, {matured.date.nunique()} matured weeks",flush=True)
            values = pd.DataFrame(np.nan,index=current.index,columns=["ridge","mlp"])
            if models is not None:
                scaler,scale,ridge,mlp = models
                x = scaler.transform(np.stack(current.embedding))
                values["ridge"] = scale*ridge.predict(x)
                with torch.no_grad():
                    values["mlp"] = scale*mlp(torch.from_numpy(x.astype(np.float32))).squeeze(-1).numpy()
            forecast.append(values.assign(phase=phase,date=day,outcome=current.outcome).reset_index())
            names = [s for _,s in intended[day]]
            groups = universe.loc[names]
            q0 = groups.value_counts().sort_index()/20
            ewma = risk.loc[day].reindex(names).groupby(groups).agg(lambda a:a.mean(skipna=False))
            anchor = tilt(q0,-np.log(ewma.where(ewma.gt(0))),1.)
            weights = {"risk":anchor, **{arm:tilt(anchor,values[arm].reindex(q0.index),.02) for arm in values}}
            targets[day] = {}
            for arm,q in weights.items():
                delta = q-q0
                q = q0 + delta*min(1.,.05/max(delta.abs().max(),1e-12))
                targets[day][arm] = {key:w*q[groups[key[1]]]/q0[groups[key[1]]] for key,w in intended[day].items()}
        if phase=="test":
            final = models
        for fee in (10,30):
            books = {}
            for arm in ("b0","risk","ridge","mlp"):
                book,events = replay(source,dates,SPEC,cost_bps=fee,reweight=None if arm=="b0" else
                                     lambda day,_:targets[day][arm])
                current_fills = events[["date","symbol"]].assign(present=events.filled.gt(0))
                if arm in ("b0","risk"):
                    old = archive.query("phase==@phase and arm==@arm and trade_bps==@fee and missing_penalty==0")
                    np.testing.assert_allclose(book.net,old.set_index("date").loc[dates].net,atol=1e-12,rtol=0)
                if arm=="b0":
                    fills = current_fills
                else:
                    pd.testing.assert_frame_equal(fills,current_fills)
                case = dict(phase=phase,arm=arm,trade_bps=fee)
                stats.append(dict(**case,**metrics(book)))
                weekly.append(book.assign(**case))
                for control in books:
                    comparisons.append(dict(**case,control=control,**paired(book.net.to_numpy(),books[control].net.to_numpy())))
                books[arm] = book
    assert final is not None and len(forecast)==450

    def save(stage):
        for name,data in [("metrics",stats),("paired",comparisons),("training_loss",loss_rows)]:
            pd.DataFrame(data).to_csv(stage/f"{name}.csv",index=False)
        pd.concat(weekly).to_parquet(stage/"weekly.parquet",index=False)
        pd.concat(forecast).to_parquet(stage/"forecasts.parquet",index=False)
        scaler,scale,ridge,mlp = final
        torch.save(dict(state=mlp.state_dict(), scale=scale, center=torch.tensor(scaler.mean_),
                        std=torch.tensor(scaler.scale_), ridge_weight=torch.tensor(ridge.coef_),
                        ridge_bias=float(ridge.intercept_), encoder_sha256=sha256(run/"epoch_3.pt")),stage/"frozen_heads.pt")
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--width",type=int,choices=(16,64),default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main(args.out.resolve(),args.width)
