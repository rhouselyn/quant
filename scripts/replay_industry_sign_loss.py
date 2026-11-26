"""Compare magnitude-weighted BCE and a conditional-magnitude likelihood."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from dataset_allocation import SEEDS, fit_head
from replay_industry_freeze10 import IndustryPool, prepare_fit
from replay_industry_full_sign import cross_section, pick_signed, replay_arms
from replay_longshort_prediction import (
    CATALOG, ROOT, STANDARD, TAPE, phase_proxy, publish, score_members, score_pair, snapshot,
)


MODES = ("weighted_bce", "direction_magnitude")
PARENT = ROOT/"outputs/industry_full_sign_v1/report"


class MagnitudePool(IndustryPool):
    def __init__(self):
        super().__init__()
        old = self.output
        self.output = nn.Linear(old.in_features,3)
        with torch.no_grad():
            self.output.weight.zero_()
            self.output.bias.zero_()
            self.output.weight[0].copy_(old.weight[0])
            self.output.bias[0].copy_(old.bias[0])


def magnitude_loss(output, target, *, weight):
    up = target>0
    means = F.softplus(output[:,1:]).clamp_min(1e-5)
    magnitude = torch.where(up,means[:,0],means[:,1])
    nll = F.binary_cross_entropy_with_logits(output[:,0], up.to(target.dtype), reduction="none")
    return ((nll+magnitude.log()+target.abs()/magnitude)*weight).mean()


def fit_losses(mature, cutoff, traces, selections):
    x, mask, train, inner, center, scale, weights = prepare_fit(mature,cutoff)
    values = mature.industry_return.to_numpy()
    assert (values[train]>0).any() and (values[train]<0).any()
    magnitude_scale = float(np.average(np.abs(values[train]),weights=weights[train]))
    assert magnitude_scale>0
    market_weights = torch.from_numpy(weights)
    weighted = np.zeros_like(weights)
    for ids in (train,inner):
        w = weights[ids]*np.abs(values[ids])
        assert w.mean()>0
        weighted[ids] = w/w.mean()
    model_specs = [
        ("weighted_bce", IndustryPool, (values>0).astype(np.float32), torch.from_numpy(weighted),
         F.binary_cross_entropy_with_logits),
        ("direction_magnitude", MagnitudePool, (values/magnitude_scale).astype(np.float32), market_weights,
         magnitude_loss),
    ]
    models = {}
    for name, factory, labels, sample_weight, loss_fn in model_specs:
        nets = []
        for seed in SEEDS:
            _, state, selection, trace = fit_head(
                x, mask, train, inner, labels, np.zeros(len(x),dtype=bool), seed=seed, freeze=True,
                model_factory=factory, sample_weight=sample_weight, loss_fn=loss_fn)
            net = factory().eval()
            net.load_state_dict(state)
            nets.append(net)
            traces.extend((cutoff,name,seed,*row) for row in trace)
            selection["selection_loss"] = selection.pop("selection_bce")
            selections.append(dict(cutoff=cutoff,arm=name,fit_weeks=mature.iloc[train].date.nunique(),
                                   inner_weeks=mature.iloc[inner].date.nunique(), **selection))
        models[name] = nets
    return center,scale,magnitude_scale,models


def forecast_losses(rows, train, phase, traces, selections):
    prediction = rows.drop(columns="x").copy()
    for name in (*MODES,"magnitude_p_up","magnitude_up","magnitude_down"):
        prediction[name] = np.nan
    fitted, last_fit = None,-13
    for i,(day,group) in enumerate(rows.groupby("date")):
        cutoff = group.decision_at.iloc[0]
        if i-last_fit>=13 and (phase=="validation" or fitted is None):
            mature = train.loc[train.mature_at.lt(cutoff)]
            if mature.date.nunique()>=40:
                fitted = fit_losses(mature,cutoff,traces,selections)
                last_fit = i
                print(f"{phase}: both loss variants fitted at {day.date()}, {mature.date.nunique()} mature weeks",
                      flush=True)
        if fitted is None:
            continue
        center,scale,magnitude_scale,models = fitted
        x = torch.from_numpy((np.stack(group.x)-center)/scale)
        with torch.inference_mode():
            weight_logits = torch.stack([net(x,None) for net in models["weighted_bce"]])
            output = torch.stack([net(x,None) for net in models["direction_magnitude"]])
            p = output[:,:,0].sigmoid()
            up,down = (F.softplus(output[:,:,1:]).clamp_min(1e-5)*magnitude_scale).unbind(dim=2)
            signal = p*up-(1-p)*down
            prediction.loc[group.index,"weighted_bce"] = weight_logits.mean(0).numpy()
            prediction.loc[group.index,"direction_magnitude"] = signal.mean(0).numpy()
            for key, value in (("magnitude_p_up",p),("magnitude_up",up),("magnitude_down",down)):
                prediction.loc[group.index,key] = value.mean(0).numpy()
    return prediction,fitted


def build_targets(source, prediction):
    targets = {arm:{} for arm in ("b0","freeze10",*MODES,*(f"matched_{k}" for k in MODES))}
    for day, frame in source.groupby("date"):
        scores = prediction.loc[prediction.date.eq(day)].set_index("group")
        groups = frame.set_index("symbol").group
        base = pick_signed(frame)
        targets["b0"][day] = base
        for arm in ("freeze10",*MODES):
            signal = scores[arm]-(.5 if arm=="freeze10" else 0.)
            sign = np.sign(signal.dropna())
            selected = pick_signed(frame,sign) if len(sign) else base
            assert not len(sign) or all(sign.loc[groups.loc[s]]==side for side,s in selected)
            targets[arm][day] = selected
            if arm in MODES:
                caps = tuple(sum(side==s for side,_ in selected) for s in (1,-1))
                matched = pick_signed(frame,caps=caps)
                assert tuple(sum(side==s for side,_ in matched) for s in (1,-1))==caps
                targets[f"matched_{arm}"][day] = matched
    return targets


def main(out, device):
    phases = ("validation","test")
    dirs = [STANDARD/"snapshots"/p for p in ("validation","history")]
    manifests = [snapshot(d) for d in dirs]
    proxies = [phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
               for d,m,p in zip(dirs,manifests,phases)]
    member = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    paths = [Path(member[k]) for k in ("run","validation_scores","lock","test_scores")]
    members, _ = score_members([(*paths,member)],*manifests,TAPE,proxies[0][2])
    lock, scores = next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3] and lock["short_epochs"]==[6,7,8]
    cfg = yaml.safe_load((paths[0]/"config.yaml").read_text(encoding="utf-8"))
    archive = pd.read_parquet(PARENT/"predictions.parquet").set_index(["phase","date","group"])
    parent = pd.read_parquet(PARENT/"weekly.parquet").query("arm=='freeze10'")
    train, final = None,None
    tables, diffs, traces, selections, weekly, predictions, quality = [],[],[],[],[],[],[]
    for phase, directory, (frame,schedule,_) in zip(phases,dirs,proxies):
        source = score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        source["group"] = source.symbol.map(pd.read_csv(directory/"universe.csv").set_index("symbol").industry_id)
        rows = cross_section(directory,paths[0],cfg,source,schedule,device)
        assert rows.date.nunique()==(153 if phase=="validation" else 297)
        info = ["industry_return","names","observed","decision_at","mature_at"]
        key = pd.MultiIndex.from_frame(rows[["date","group"]])
        old = archive.loc[phase].loc[key]
        pd.testing.assert_frame_equal(rows.set_index(["date","group"])[info],old[info])
        covered = rows.observed.div(rows.names).ge(.95)
        if phase=="validation":
            train = rows.loc[covered].copy()
        print(f"{phase}: reconstructed {len(rows)} industry-weeks on {device}",flush=True)
        prediction,final = forecast_losses(rows,train,phase,traces,selections)
        prediction["freeze10"] = old.freeze10.to_numpy()
        predictions.append(prediction.assign(phase=phase,label_valid=covered))
        for arm in ("freeze10",*MODES):
            score = prediction[arm]-(.5 if arm=="freeze10" else 0.)
            valid = covered & score.notna()
            assert valid.equals(covered & prediction.freeze10.notna())
            actual = rows.loc[valid,"industry_return"]
            correct = score[valid].gt(0).eq(actual.gt(0))
            quality.append(dict(phase=phase,arm=arm,weeks=rows.loc[valid,"date"].nunique(),count=int(valid.sum()),
                                accuracy=correct.mean(),magnitude_accuracy=np.average(correct,weights=actual.abs()),
                                up_prediction_rate=score[valid].gt(0).mean()))
        targets = build_targets(source,prediction)
        start = len(weekly)
        replay_arms(source,schedule,phase,targets,weekly,tables,diffs,
                    comparisons={arm:("b0","freeze10",f"matched_{arm}") for arm in MODES})
        observed = pd.concat(weekly[start:],ignore_index=True).query("arm=='freeze10'").sort_values(["trade_bps","date"])
        cols = ["date","trade_bps","net","long_net","short_net","turnover"]
        expected = parent.loc[parent.phase.eq(phase)].sort_values(["trade_bps","date"])
        pd.testing.assert_frame_equal(observed[cols].reset_index(drop=True),expected[cols].reset_index(drop=True))

    def save(stage):
        for name,rows in (("metrics",tables),("paired",diffs),("selection",selections),("classification",quality)):
            pd.DataFrame(rows).to_csv(stage/f"{name}.csv",index=False)
        pd.DataFrame(traces,columns=["cutoff","arm","seed","step","train_loss","inner_loss"]).to_csv(
            stage/"training_loss.csv",index=False)
        book = pd.concat(weekly,ignore_index=True)
        assert len(book)==5400 and not book.duplicated(["phase","date","arm","trade_bps"]).any()
        book.to_parquet(stage/"weekly.parquet",index=False)
        pd.concat(predictions,ignore_index=True).to_parquet(stage/"predictions.parquet",index=False)
        center,scale,magnitude_scale,models = final
        torch.save(dict(center=torch.from_numpy(center),scale=torch.from_numpy(scale),magnitude_scale=magnitude_scale,
                        heads={mode:[net.state_dict() for net in nets] for mode,nets in models.items()}),stage/"heads.pt")
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main(args.out.resolve(),torch.device(args.device))
