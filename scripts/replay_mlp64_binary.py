"""Paired MLP64 regression and binary direction industry overlays."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
import torch.nn.functional as F
import yaml

from replay_industry_mlp import CATALOG, RISK, ROOT, SPEC, STANDARD, TAPE, metrics, paired, phase_proxy
from replay_industry_mlp import pooled, publish, replay, score_members, score_pair, snapshot, tilt
from r1111_common import sha256


def fit(rows, cutoff, losses):
    assert rows.date.nunique() >= 40 and rows.mature_at.lt(cutoff).all()
    weight = 1 / rows.groupby("date").date.transform("size").to_numpy()
    weight /= weight.mean()
    raw = np.stack(rows.embedding)
    scaler = StandardScaler().fit(raw, sample_weight=weight)
    x = torch.tensor(scaler.transform(raw), dtype=torch.float32)
    wt = torch.tensor(weight, dtype=torch.float32)
    models, scales = {}, {}
    for target in ("absolute", "relative"):
        values = rows[target].to_numpy()
        scales[target] = max(float(np.sqrt(np.average(values**2, weights=weight))), 1e-6)
        signs = torch.tensor(np.where(values > 0, 1., -1.), dtype=torch.float32)
        assert len(torch.unique(signs)) == 2
        torch.manual_seed(42)
        model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        for epoch in range(1, 13):
            for idx in torch.randperm(len(x)).split(64):
                logits = model(x[idx]).squeeze(-1)
                loss = (F.softplus(-signs[idx]*logits)*wt[idx]).mean()
                assert torch.isfinite(loss)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                loss = (F.softplus(-signs*model(x).squeeze(-1))*wt).mean()
            losses.append(dict(cutoff=cutoff, target=target, epoch=epoch,
                               weeks=rows.date.nunique(), logloss=float(loss)))
        model.eval()
        assert torch.count_nonzero(model[-1].weight)>0
        models[target] = model
    return scaler, models, scales


def main(out):
    val, hist = [STANDARD/"snapshots"/s for s in ("validation", "history")]
    phases = ("validation", "test")
    manifests = [snapshot(d) for d in (val,hist)]
    proxies = [phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
               for d,m,p in zip((val,hist),manifests,phases)]
    record = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    paths = [Path(record[k]) for k in ("run","validation_scores","lock","test_scores")]
    members,_ = score_members([(*paths,record)],*manifests,TAPE,proxies[0][2])
    lock,scores = next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3]
    run = paths[0]
    cfg = yaml.safe_load((run/"config.yaml").read_text(encoding="utf-8"))
    risk = pd.read_parquet(RISK,columns=["date","symbol","ewma"]).set_index(["date","symbol"]).ewma
    old = ROOT/"outputs/industry_mlp_width64_v1/report"
    old_predictions = pd.read_parquet(old/"forecasts.parquet").rename(columns={"mlp":"regression"})
    old_weekly = pd.read_parquet(old/"weekly.parquet")
    outputs, comparisons, forecasts, losses, stats = [], [], [], [], []
    train, final = None, None
    arms = ["risk","reg_T0.02","reg_T0.05","absolute_T0.02","absolute_T0.05",
            "relative_T0.02","relative_T0.05"]
    for phase,directory,(frame,schedule,_) in zip(phases,(val,hist),proxies):
        dates = pd.DatetimeIndex(schedule.date)
        assert len(dates)==(153 if phase=="validation" else 297)
        source = score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        rows,intended,universe = pooled(directory,run,cfg,source)
        idx = ["date","group"]
        existing = old_predictions.loc[old_predictions.phase.eq(phase),idx+["regression","outcome"]]
        rows = rows.merge(existing,on=idx,validate="one_to_one",suffixes=("","_old"))
        np.testing.assert_allclose(rows.outcome,rows.outcome_old,equal_nan=True,atol=1e-12,rtol=0)
        selected = source.set_index(["date","symbol"]).long_r
        absolute = {}
        for day, basket in intended.items():
            names = [symbol for _,symbol in basket]
            values = selected.loc[day].reindex(names)
            if values.notna().all():
                absolute.update({(day,int(group)):float(value) for group,value
                                 in values.groupby(universe.loc[names]).mean().items()})
        keys = pd.MultiIndex.from_frame(rows[idx])
        rows["absolute"] = pd.Series(absolute).reindex(keys).to_numpy()
        rows["relative"] = rows.outcome
        assert rows.absolute.notna().equals(rows.relative.notna())
        if phase=="validation":
            train = rows.dropna(subset=["absolute","relative","mature_at"])
        current_model,fitted_at,targets = None,-13,{}
        for i,(day,current) in enumerate(rows.groupby("date")):
            current = current.set_index("group")
            cutoff = current.decision_at.iloc[0]
            matured = train.loc[train.mature_at.lt(cutoff)]
            if i-fitted_at>=13 and (phase=="validation" or current_model is None) and matured.date.nunique()>=40:
                current_model = fit(matured,cutoff,losses)
                fitted_at = i
                print(f"{phase}: fit {cutoff.date()} with {matured.date.nunique()} weeks",flush=True)
            values = pd.DataFrame(index=current.index)
            values["reg"] = current.regression
            for target in ("absolute","relative"):
                values[f"{target}_p"] = np.nan
                values[target] = np.nan
                if current_model:
                    scaler, models, scales = current_model
                    x = torch.tensor(scaler.transform(np.stack(current.embedding)),dtype=torch.float32)
                    with torch.no_grad():
                        probability = torch.sigmoid(models[target](x)).squeeze(-1).numpy()
                    values[f"{target}_p"] = probability
                    values[target] = (2*probability-1)*scales[target]
            forecasts.append(values.assign(phase=phase,date=day,absolute_y=current.absolute,
                                           relative_y=current.relative).reset_index())
            names = [s for _,s in intended[day]]
            groups = universe.loc[names]
            q0 = groups.value_counts().sort_index()/20
            ewma = risk.loc[day].reindex(names).groupby(groups).agg(lambda a:a.mean(skipna=False))
            anchor = tilt(q0,-np.log(ewma.where(ewma.gt(0))),1.)
            weights = {"risk":anchor}
            for target in ("reg","absolute","relative"):
                for temp in (.02,.05):
                    weights[f"{target}_T{temp}"] = tilt(anchor,values[target].reindex(q0.index),temp)
            targets[day] = {}
            for arm,q in weights.items():
                delta = q-q0
                q = q0+delta*min(1.,.05/max(delta.abs().max(),1e-12))
                targets[day][arm] = {key:w*q[groups[key[1]]]/q0[groups[key[1]]] for key,w in intended[day].items()}
        if phase=="test":
            final = current_model
        for fee in (10,30):
            books = {}
            for arm in ["b0",*arms]:
                book,events = replay(source,dates,SPEC,cost_bps=fee,reweight=None if arm=="b0" else
                                     lambda day,_:targets[day][arm])
                keys = events[["date","symbol"]].assign(filled=events.filled.gt(0))
                if arm=="b0":
                    fills = keys
                else:
                    pd.testing.assert_frame_equal(fills,keys)
                if arm in ("b0","risk","reg_T0.02"):
                    original = {"reg_T0.02":"mlp"}.get(arm,arm)
                    expected = old_weekly.query("phase==@phase and arm==@original and trade_bps==@fee")
                    np.testing.assert_allclose(book.net,expected.set_index("date").loc[dates].net,atol=1e-12,rtol=0)
                case = dict(phase=phase,arm=arm,trade_bps=fee)
                stats.append(dict(**case,**metrics(book)))
                outputs.append(book.assign(**case))
                books[arm] = book
            for candidate,control in combinations(books,2):
                comparisons.append(dict(phase=phase,trade_bps=fee,arm=control,control=candidate,
                                        **paired(books[control].net.to_numpy(),books[candidate].net.to_numpy())))
        print(f"{phase}: {len(dates)} weeks completed",flush=True)
    predictions = pd.concat(forecasts,ignore_index=True)
    accuracy = []
    for (phase,day), group in predictions.groupby(["phase","date"]):
        for target in ("absolute","relative"):
            valid = group[[f"{target}_p",f"{target}_y"]].dropna()
            if valid.empty:
                continue
            p = valid[f"{target}_p"].clip(1e-7,1-1e-7)
            y = (valid[f"{target}_y"]>0).astype(float)
            accuracy.append(dict(phase=phase,date=day,target=target,n=len(y),brier=float(((p-y)**2).mean()),
                                 logloss=float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()),
                                 hit=float(((p>=.5)==y).mean()),rate=float(y.mean())))
    assert final is not None
    def save(stage):
        for name,data in [("metrics",stats),("paired",comparisons),("loss",losses),("classification",accuracy)]:
            pd.DataFrame(data).to_csv(stage/f"{name}.csv",index=False)
        pd.concat(outputs).to_parquet(stage/"weekly.parquet",index=False)
        predictions.to_parquet(stage/"forecasts.parquet",index=False)
        scaler,models,scales = final
        torch.save(dict(states={k:v.state_dict() for k,v in models.items()},scales=scales,
                        center=torch.tensor(scaler.mean_),std=torch.tensor(scaler.scale_),
                        encoder_sha256=sha256(run/"epoch_3.pt")),stage/"binary_heads.pt")
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main(args.out.resolve())
