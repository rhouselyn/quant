"""Fit and score rank-reduced nonlinear direction heads from frozen teacher activations."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import qr
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

import run_affine_projection as affine
import run_gaussian_direction as model
import weekly_policy_study as study
from run_cross_rank_expert import sha

ARMS = ("R0","R32")
PREVIOUS = study.ROOT/"outputs/basket_likelihood_v1/a002"


def teacher(seed):
    path = study.ROOT/f"outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt"
    cp = torch.load(path,weights_only=True)
    state = {k:v.numpy().astype(float) for k,v in cp["state"].items()}
    w = state["proj.weight"]/cp["sd"].numpy()
    data = dict(projection=w.tolist(),intercept=(state["proj.bias"]-w@cp["mu"].numpy()).tolist(),
                first_weight=state["norm.weight"].tolist(),first_bias=state["norm.bias"].tolist(),
                last_weight=state["final_norm.weight"].tolist(),last_bias=state["final_norm.bias"].tolist(),
                readout=state["output.weight"].reshape(2,32).tolist(),output_bias=state["output.bias"].item())
    return data,state


def hands(x,i,data):
    return affine.bottleneck(x[:,258*i:258*(i+1)].reshape(-1,2,129),data)


def preflight():
    assert model.read(PREVIOUS/"complete.json")["historical_pass"] is False
    x,_ = model.arrays("validation")
    actual = []
    for i,seed in enumerate(model.SEEDS):
        data,state = teacher(seed)
        u = affine.teacher_hidden(hands(x,i,data),state)
        actual.append(affine.contribution(u,data).sum(-1)+data["output_bias"])
    reference = study.calendar("validation").dropna().to_numpy()
    signal = np.mean(actual,axis=0)
    np.testing.assert_allclose(signal,reference,atol=2e-5,rtol=0)
    np.testing.assert_array_equal(signal>0,reference>0)
    model.dump("ready.json",dict(teacher_directions=len(reference),max_logit_error=float(np.max(abs(signal-reference)))))


def train():
    x,_ = model.arrays("train")
    fits = {arm:{} for arm in ARMS}
    errors = {}
    for i,seed in enumerate(model.SEEDS):
        data,state = teacher(seed)
        h = hands(x,i,data).reshape(-1,32)
        design = affine.append_one(h)
        z = h@state["ffn.0.weight"].T + state["ffn.0.bias"]
        g = z*ndtr(z)
        u = h + g@state["ffn.2.weight"].T + state["ffn.2.bias"]
        residual = g-design@np.linalg.lstsq(design,g,rcond=None)[0]
        _,_,priority = qr(residual,pivoting=True,mode="economic")
        for arm,n in (("R0",0),("R32",32)):
            cols = priority[:n]
            mat = np.column_stack([design,g[:,cols]])
            coef = np.linalg.lstsq(mat,u,rcond=None)[0]
            e = mat@coef-u
            np.testing.assert_allclose(mat.T@e/len(h),0.,atol=1e-9,rtol=0)
            fits[arm][str(seed)] = dict(**data,hidden=state["ffn.0.weight"][cols].tolist(),
                                         bias=state["ffn.0.bias"][cols].tolist(),coef=coef.tolist())
            errors[f"{arm}_{seed}"] = dict(indices=cols.tolist(),rmse=float(np.mean(e**2)**.5),
                                            intermediate_parameters=32*n+n+coef.size)
    model.dump("fit.json",fits)
    model.dump("train_errors.json",errors)


def scores(fit,x,arm):
    members = []
    for i,seed in enumerate(model.SEEDS):
        data = fit[arm][str(seed)]
        h = hands(x,i,data)
        design = affine.append_one(h)
        if data["bias"]:
            z = h@np.asarray(data["hidden"]).T + data["bias"]
            design = np.concatenate([design,z*ndtr(z)],axis=-1)
        u = design @ data["coef"]
        members.append(affine.contribution(u,data).sum(-1)+data["output_bias"])
    return np.mean(members,axis=0)


def evaluate(phase):
    model.evaluate(phase,targets=ARMS,score_provider=scores,paired_hypotheses=True,strict=True)
    if phase=="test" and not model.read(model.OUT/"selection.json")["selected"]:
        return
    table = pd.read_csv(model.OUT/f"{phase}_signals.csv").dropna()
    model.dump(f"{phase}_errors.json", {a:dict(changed=int((table[a].gt(0)!=table.BASE.gt(0)).sum()),
               rmse=float(np.mean((table[a]-table.BASE)**2)**.5)) for a in ARMS if a in table})


def publish(attempt):
    inputs = [PREVIOUS/"complete.json",model.ROSTER/"dates.json",*[model.ROSTER/f"old_s{s}_data.npz" for s in model.SEEDS],
              *[model.PRIOR/f"val_{s}.pt" for s in model.SEEDS],
              *[study.ROOT/f"outputs/bce_resample_low_grid_v1/fixed_5_{s}.pt" for s in model.SEEDS]]
    deps = [Path(model.__file__),Path(affine.__file__),model.PRIOR/"source/rank_risk_parent.py",
            study.ROOT/"scripts/run_cross_rank_expert.py"]
    study.publish("rank_reduced_heads",attempt,Path(__file__),study.ROOT/"docs/research_20261203_rank_reduced_heads_protocol.md",
                  deps,inputs,{"preflight":["ready.json"],"train":["fit.json","train_errors.json"],
                  "validation":["selection.json","validation_metrics.csv","validation_weeks.parquet","validation_errors.json"],
                  "history":["complete.json"]},prerequisite="basket_likelihood_a002_history")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1]=="publish":
            publish(sys.argv[2])
        else:
            {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),
             "history":lambda:evaluate("test")}[sys.argv[1]]()
