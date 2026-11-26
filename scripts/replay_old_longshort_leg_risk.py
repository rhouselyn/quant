"""Use separate downside forecasts to size each BCE-selected leg."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from attention_followup import replay
from directional_three_seed import SEEDS, cache_path
from eval_dataset_experiments import metrics, publish
from replay_kit_risk import paired, tail_mean
from replay_old_longshort_softmax_temperature import COSTS, SIGNALS, ROOT, legacy_inputs


SOFT = ROOT/"outputs/old_longshort_softmax_full_v1/report"
CAPS = np.arange(25,501,5)


def leg_targets(data,baskets,indices):
    rows = []
    for i in indices:
        long,short = baskets[i]
        assert len(long)==40 and len(short)==10
        ids = np.r_[long,short]
        y = data["y"][i,ids]
        good = data["valid"][i,ids] & np.isfinite(y)
        if not good.all():
            rows.append([np.nan,np.nan])
            continue
        r = np.expm1(y)
        rows.append([max(0.,-r[:40].mean()),max(0.,r[40:].mean())])
    return np.array(rows,dtype=np.float32)


def design(encoded,baskets,indices):
    return np.stack([np.concatenate([encoded[i,names].mean(axis=0) for names in baskets[i]])
                     for i in indices])


def risk_loss(expected,target):
    return (expected-target*expected.log()).mean()


def fit_seed(encoded, baskets, data, train, seed):
    inner = train[int(.8*len(train)):]
    fit = train[train<inner[0]-2]
    assert len(inner)>80 and len(fit)>300 and fit[-1]+2<inner[0]
    x = design(encoded,baskets,fit)
    center,spread = x.mean(0),x.std(0)+1e-6
    assert x.shape[1]==256
    x = torch.from_numpy((x-center)/spread)
    v = torch.from_numpy((design(encoded,baskets,inner)-center)/spread)
    a,b = [leg_targets(data,baskets,ix) for ix in (fit,inner)]
    target_scale = a.mean(0)
    assert (target_scale>0).all() and np.isfinite(a).all() and np.isfinite(b).all()
    y,u = torch.from_numpy(a/target_scale),torch.from_numpy(b/target_scale)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(256,16),nn.GELU(),nn.Linear(16,2),nn.Softplus())
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    best, trace = np.inf,[]
    for step in range(1,61):
        loss = risk_loss(model(x).clamp_min(1e-6),y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            valid = float(risk_loss(model(v).clamp_min(1e-6),u))
        assert np.isfinite(valid)
        trace.append(dict(seed=seed,step=step,fit_loss=float(loss.detach()),inner_loss=valid))
        if valid<best:
            best, best_step, state = valid,step,copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    record = dict(seed=seed,steps=best_step,fit_weeks=len(fit),inner_weeks=len(inner),loss=best)
    print(json.dumps(record),flush=True)
    return model.eval(),center,spread,target_scale,record,trace


def gross_for(risk,cap):
    assert np.isfinite(risk).all() and (risk>0).all()
    return np.minimum(1.,cap/1e4/risk)


def main(out):
    data,dates,baskets,_,complete,train = legacy_inputs()
    assert len(train)==473 and complete[train].all() and dates[train[-1]]<pd.Timestamp("2018-01-01")
    soft_temp = json.loads((SOFT/"selection.json").read_text(encoding="utf-8"))["chosen_temperature"]
    assert np.isclose(soft_temp,.0419151,atol=1e-8,rtol=0)
    members,records,traces = [],[],[]
    for seed in SEEDS:
        with np.load(cache_path(seed)) as cache:
            encoded = cache["z"]
        model,center,spread,scale,record,trace = fit_seed(encoded,baskets,data,train,seed)
        members.append((encoded,model,center,spread,scale))
        records.append(record)
        traces.extend(trace)

    def save(stage):
        selection = None
        tables,diffs,weeks,predictions,diagnostics = [],[],[],[],[]
        for split in ("val","test"):
            signal = pd.read_parquet(SIGNALS,filters=[("split","=",split)])
            archive = pd.read_parquet(SOFT/"weekly.parquet",filters=[("split","=",split)])
            indices = dates.get_indexer(signal.date)
            assert len(indices)==(133 if split=="val" else 283) and (np.diff(indices)>0).all() and (indices>=0).all()
            z = signal.freeze_projection.to_numpy(dtype=float)
            direction = (z>0).astype(float)
            raw = []
            with torch.inference_mode():
                for encoded,model,center,spread,scale in members:
                    x = (design(encoded,baskets,indices)-center)/spread
                    raw.append(model(torch.from_numpy(x)).numpy()*scale)
            predictions_legs = np.mean(raw,axis=0)
            active = np.where(direction>0,predictions_legs[:,0],predictions_legs[:,1])
            assert np.isfinite(active).all() and (active>0).all()
            if split=="val":
                scan = []
                for fee,borrow in COSTS:
                    old = archive.query("trade_bps==@fee and arm=='full_switch'")
                    baseline = metrics(old)
                    for cap in CAPS:
                        gross = gross_for(active,cap)
                        book = replay(data,dates,baskets,indices,direction,"risk_grid",gross=gross,
                                      cost_bps=fee,borrow_ann=borrow)
                        r = metrics(book)
                        scan.append(dict(cap_bps=cap,trade_bps=fee,mean_bps=r["mean_bps"],
                                         max_drawdown=r["max_drawdown"],
                                         drawdown_improvement=baseline["max_drawdown"]-r["max_drawdown"]))
                grid = pd.DataFrame(scan)
                mean = grid.groupby("cap_bps").mean_bps.mean()
                improvement = grid.groupby("cap_bps").drawdown_improvement.min()
                feasible = improvement.ge(.01)
                criterion = "one_percentage_point_each"
                if not feasible.any():
                    feasible = improvement.gt(1e-10)
                    criterion = "strict_reduction_each"
                if feasible.any():
                    scores = mean[feasible]
                    cap = int(scores[scores.ge(scores.max()-1e-8)].index.max())
                else:
                    cap = None
                    criterion = "full_switch"
                gross = gross_for(active,cap) if cap is not None else np.ones(len(active))
                selection = dict(cap_bps=cap,criterion=criterion,feasible_points=int(feasible.sum()),
                                 validation_mean_gross=float(gross.mean()))
                (stage/"selection.json").write_text(json.dumps(selection,indent=2)+"\n",encoding="utf-8")
                grid.to_csv(stage/"validation_grid.csv",index=False)
                print(json.dumps(selection),flush=True)
            else:
                cap = selection["cap_bps"]
                gross = gross_for(active,cap) if cap is not None else np.ones(len(active))
            assert ((gross>=0)&(gross<=1)).all() and selection is not None
            actual = leg_targets(data,baskets,indices)
            for i,leg in enumerate(("long","short")):
                good = np.isfinite(actual[:,i])
                y,p = actual[good,i],predictions_legs[good,i]
                ref = np.mean([member[-1][i] for member in members])
                diagnostics.append(dict(split=split,leg=leg,weeks=int(good.sum()),
                                        predicted_bps=float(p.mean()*1e4),actual_bps=float(y.mean()*1e4),
                                        mae_bps=float(np.abs(y-p).mean()*1e4),
                                        fixed_mae_bps=float(np.abs(y-ref).mean()*1e4),
                                        loss_difference=float(np.mean(p-ref-y*np.log(p/ref))),
                                        rank_ic=pd.Series(y).corr(pd.Series(p),method="spearman")))
            predictions.append(pd.DataFrame(dict(split=split,date=signal.date,logit=z,
                                                downside_long=predictions_legs[:,0],downside_short=predictions_legs[:,1],
                                                realized_downside_long=actual[:,0],realized_downside_short=actual[:,1],
                                                target_gross=gross)))
            for fee,borrow in COSTS:
                books = {}
                for arm,share,scales in (
                    ("full_switch",direction,None),("softmax",expit(z/soft_temp),None),
                    ("risk_cap",direction,gross),
                    ("fixed_gross",direction,np.full(len(indices),selection["validation_mean_gross"])),
                ):
                    book = replay(data,dates,baskets,indices,share,arm,gross=scales,cost_bps=fee,
                                  borrow_ann=borrow,attribution=True)
                    np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
                    if arm in ("full_switch","softmax"):
                        old_arm = arm if arm=="full_switch" else f"softmax_{soft_temp:g}"
                        old = archive.query("arm==@old_arm and trade_bps==@fee").reset_index(drop=True)
                        cols = ["date","net","long_net","short_net","turnover"]
                        pd.testing.assert_frame_equal(book[cols],old[cols],check_exact=False,atol=1e-14,rtol=0)
                    else:
                        assert (book.long_weight[direction==0]==0).all()
                        assert (book.short_weight[direction==1]==0).all()
                        np.testing.assert_allclose(book.long_weight+book.short_weight,scales,atol=1e-12,rtol=0)
                    case = dict(split=split,trade_bps=fee,arm=arm)
                    tables.append(dict(**case,**metrics(book),tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                                       long_bps=book.long_net.mean()*1e4,short_bps=book.short_net.mean()*1e4,
                                       mean_gross=(book.long_weight+book.short_weight).mean()))
                    weeks.append(book.assign(**case))
                    books[arm] = book
                for ref in ("full_switch","softmax","fixed_gross"):
                    diffs.append(dict(split=split,trade_bps=fee,control=ref,**paired(
                        books["risk_cap"].net.to_numpy(),books[ref].net.to_numpy())))
        for name,rows in (("metrics",tables),("paired",diffs),("training_loss",traces),
                          ("checkpoints",records),("prediction_quality",diagnostics)):
            pd.DataFrame(rows).to_csv(stage/f"{name}.csv",index=False)
        pd.concat(predictions,ignore_index=True).to_parquet(stage/"predictions.parquet",index=False)
        week = pd.concat(weeks,ignore_index=True)
        assert len(week)==416*2*4 and not week.duplicated(["split","date","trade_bps","arm"]).any()
        week.to_parquet(stage/"weekly.parquet",index=False)
        torch.save([dict(state=model.state_dict(),center=torch.from_numpy(center),spread=torch.from_numpy(spread),
                         target_scale=torch.from_numpy(scale)) for _,model,center,spread,scale in members],stage/"risk_heads.pt")
        print("both fee scenarios and baseline books verified",flush=True)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main(args.out.resolve())
