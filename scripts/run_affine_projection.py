"""Distill the frozen plain heads into affine maps by orthogonal projection."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

import run_gaussian_direction as model
import weekly_policy_study as study
from run_cross_rank_expert import sha

GROWTH = study.ROOT/"outputs/log_growth_v1/a001"
WIDTH = study.ROOT/"outputs/bce_width_only_v1"
TRANSFER = study.ROOT/"outputs/p6_linear_bce48_transfer_v1/frozen_signals.csv"
ARMS = ("SCALAR", "NORMALIZED", "PLAIN")


def teacher_file(seed):
    return study.ROOT/f"outputs/bce_learning_curve_v1/N473_W32_B100_plain_f10_s{seed}.pt"


def normalized(x, weight, bias):
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + 1e-5) * weight + bias


def append_one(x):
    return np.concatenate((x, np.ones((*x.shape[:-1], 1))), axis=-1)


def bottleneck(raw, data):
    projected = raw @ np.asarray(data["projection"]).T + data["intercept"]
    return normalized(projected, data["first_weight"], data["first_bias"])


def teacher_hidden(h, state):
    u = h @ state["ffn.0.weight"].T + state["ffn.0.bias"]
    return h + (u * ndtr(u)) @ state["ffn.2.weight"].T + state["ffn.2.bias"]


def contribution(u, data):
    v = normalized(u, data["last_weight"], data["last_bias"])
    return np.sum(v * data["readout"], axis=-1)


def load_teacher(seed):
    cp = torch.load(teacher_file(seed), weights_only=True, map_location="cpu")
    state = {k:v.numpy().astype(float) for k,v in cp["state"].items()}
    proj = state["proj.weight"]/cp["sd"].numpy()
    data = dict(projection=proj, intercept=state["proj.bias"]-proj @ cp["mu"].numpy(),
                first_weight=state["norm.weight"], first_bias=state["norm.bias"],
                last_weight=state["final_norm.weight"], last_bias=state["final_norm.bias"],
                readout=state["output.weight"].reshape(2,32), output_bias=state["output.bias"].item())
    return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in data.items()}, state


def fit_heads():
    x,_ = model.arrays("train")
    result,errors = {},{}
    for i,seed in enumerate(model.SEEDS):
        data,state = load_teacher(seed)
        h = bottleneck(x[:,258*i:258*(i+1)].reshape(-1,2,129), data)
        design = append_one(h)
        u = teacher_hidden(h,state)
        q = contribution(u,data)
        scalar = np.stack([np.linalg.lstsq(design[:,s],q[:,s],rcond=None)[0] for s in (0,1)])
        a = design.reshape(-1,33)
        affine = np.linalg.lstsq(a,u.reshape(-1,32),rcond=None)[0]
        for d,e in [(a,a@affine-u.reshape(-1,32)),
                    *[(design[:,s],design[:,s]@scalar[s]-q[:,s]) for s in (0,1)]]:
            np.testing.assert_allclose(d.T@e/len(d), 0., atol=1e-9, rtol=0)
        errors[str(seed)] = dict(scalar_rmse=float(np.sqrt(np.mean((np.sum(design*scalar,axis=-1)-q)**2))),
                                 vector_rmse=float(np.sqrt(np.mean((a@affine-u.reshape(-1,32))**2))))
        result[str(seed)] = dict(**data, scalar=scalar.tolist(), affine=affine.tolist())
    model.dump("train_errors.json",errors)
    model.dump("fit.json",result)


def scores(fits,x,arm):
    members = []
    for i,seed in enumerate(model.SEEDS):
        data = fits[str(seed)]
        h = bottleneck(x[:,258*i:258*(i+1)].reshape(-1,2,129),data)
        design = append_one(h)
        if arm=="SCALAR":
            q = np.sum(design*data["scalar"],axis=-1)
        elif arm=="NORMALIZED":
            q = contribution(design @ data["affine"],data)
        elif arm=="PLAIN":
            _,state = load_teacher(seed)
            q = contribution(teacher_hidden(h,state),data)
        else:
            raise ValueError(arm)
        members.append(q.sum(axis=-1)+data["output_bias"])
    return np.mean(members,axis=0)


def check_teacher(phase, x, fits):
    days = study.calendar(phase).dropna().index
    source = WIDTH/"validation_logits.csv" if phase=="validation" else TRANSFER
    column = "W32_plain" if phase=="validation" else "controlled32_plain"
    ref = pd.read_csv(source,parse_dates=["date"]).set_index("date")[column]
    actual = pd.Series(scores(fits,x,"PLAIN"),index=days).loc[ref.index]
    np.testing.assert_allclose(actual, ref, atol=2e-5,rtol=0)
    np.testing.assert_array_equal(actual>0,ref>0)


def preflight():
    inventory = pd.read_csv(WIDTH/"reuse_inventory.csv")
    fits = {}
    for seed in model.SEEDS:
        row = inventory.query("width==32 & seed==@seed & suffix=='plain'").iloc[0]
        assert sha(teacher_file(seed)) == row.sha256
        fits[str(seed)],_ = load_teacher(seed)
    x,_ = model.arrays("validation")
    check_teacher("validation",x,fits)
    model.dump("ready.json",dict(teacher_validation_matches=True, seeds=list(model.SEEDS)))


def run(stage):
    receipt = model.read(GROWTH/"history_receipt.json")
    if not receipt["skipped"]:
        assert sha(GROWTH/"complete.json") == receipt["files"]["complete.json"]
    if receipt["skipped"] or model.read(GROWTH/"complete.json").get("historical_pass",False):
        model.dump(stage+"_receipt.json",dict(skipped=True, growth=sha(GROWTH/"history_receipt.json")))
        return
    if stage=="preflight":
        preflight()
        files = ["ready.json"]
    elif stage=="train":
        fit_heads()
        files = ["fit.json","train_errors.json"]
    elif stage in ("validation","history"):
        phase = "validation" if stage=="validation" else "test"
        run_phase = phase=="validation" or bool(model.read(model.OUT/"selection.json")["selected"])
        model.evaluate(phase,targets=ARMS,score_provider=scores,controls=("PLAIN",))
        files = ["selection.json" if phase=="validation" else "complete.json"]
        if run_phase:
            means,_ = model.arrays(phase)
            fits = model.read(model.OUT/"fit.json")
            check_teacher(phase,means,fits)
            teacher = scores(fits,means,"PLAIN")
            table = pd.read_csv(model.OUT/f"{phase}_signals.csv").dropna()
            diagnostics = {}
            for arm in set(table.columns).intersection(("SCALAR","NORMALIZED")):
                v = table[arm].to_numpy()
                diagnostics[arm] = dict(rmse=float(np.mean((v-teacher)**2)**.5),
                                        changed_vs_plain=int(((v>0)!=(teacher>0)).sum()))
            model.dump(f"{phase}_comparison.json",diagnostics)
            files += [f"{phase}_{n}" for n in ("comparison.json","weeks.parquet","metrics.csv","signals.csv")]
    else:
        raise ValueError(stage)
    model.dump(stage+"_receipt.json",dict(skipped=False, growth=sha(GROWTH/"history_receipt.json"),
                                          files={f:sha(model.OUT/f) for f in files}))


def publish(attempt):
    inputs = [GROWTH/"jobs.json",GROWTH/"manifest.json",WIDTH/"reuse_inventory.csv",WIDTH/"validation_logits.csv",
              TRANSFER,model.ROSTER/"dates.json",*[teacher_file(s) for s in model.SEEDS],
              *[model.ROSTER/f"old_s{s}_data.npz" for s in model.SEEDS],
              *[model.PRIOR/f"val_{s}.pt" for s in model.SEEDS]]
    deps = [Path(model.__file__),model.PRIOR/"source/rank_risk_parent.py",study.ROOT/"scripts/run_cross_rank_expert.py"]
    stages = ("preflight","train","validation","history")
    study.publish("affine_projection",attempt,Path(__file__),
                  study.ROOT/"docs/research_20261203_affine_projection_protocol.md",deps,inputs,
                  {s:[s+"_receipt.json"] for s in stages},prerequisite="log_growth_a001_history")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1]=="publish":
            publish(sys.argv[2])
        else:
            run(sys.argv[1])
