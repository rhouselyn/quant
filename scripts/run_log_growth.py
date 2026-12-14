"""Test conditional arithmetic versus log-wealth advantage with matched basket sizes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_gaussian_direction as model
import weekly_policy_study as study
from run_cross_rank_expert import sha

PRIOR = study.ROOT / "outputs/gaussian_direction_v1/a001"
COST = study.ROOT / "outputs/gaussian_cost_v1/a001"
CACHE = study.ROOT / "outputs/directional_2018/features.npz"
ROSTERS = model.ROSTER / "common_baskets.csv"
TARGETS = ("LOG20", "LOG40", "GAP20", "MEAN")


def labels():
    table = pd.read_csv(ROSTERS)
    train = table.loc[(table.phase == "train") & (table.variant == -1)]
    np.testing.assert_array_equal(train.date, model.read(model.ROSTER/"dates.json")["train"])
    with np.load(CACHE) as cache:
        rows = pd.Index(pd.to_datetime(cache["dates"])).get_indexer(pd.to_datetime(train.date))
        symbols = pd.Index(cache["symbols"])
        assert min(rows) >= 0 and symbols.is_unique
        stock_returns, valid = cache["y"], cache["valid"]
        def outcomes(names, count):
            ids = np.stack([symbols.get_indexer(v.split("|")) for v in names])
            assert ids.shape == (473,count) and ids.min() >= 0 and valid[rows[:,None], ids].all()
            simple = np.expm1(stock_returns[rows[:,None], ids])
            assert np.isfinite(simple).all()
            return simple
        long = outcomes(train.longs,40)
        short = -outcomes(train.shorts,10).mean(1) - .08/52
    with np.load(model.ROSTER/"old_s42_data.npz") as archive:
        original = archive["y"].astype(float)
    np.testing.assert_allclose(long.mean(1)-short, original, atol=1e-7,rtol=0)
    a = long[:,:20].mean(1).astype(float)
    b = long.mean(1).astype(float)
    s = short.astype(float)
    assert min(a.min(), b.min(), s.min()) > -1
    return dict(LOG20=np.log1p(a)-np.log1p(s), LOG40=np.log1p(b)-np.log1p(s), GAP20=a-s, MEAN=original)


def prior_passed():
    complete = model.read(COST / "complete.json")
    assert complete["selection"] == sha(COST / "selection.json")
    choice = model.read(COST / "selection.json")["selected"]
    if choice is None:
        assert complete["historical_weeks_scored"] == 0 and complete["validation_pass"] is False
        return False
    assert choice == "COST" and complete["historical_weeks_scored"] == 295
    return complete["historical_pass"]


def run(stage):
    if prior_passed():
        model.dump(stage + "_receipt.json", dict(skipped=True, cost_result=sha(COST/"complete.json")))
        return
    if stage == "preflight":
        targets = labels()
        assert all(v.shape==(473,) and np.isfinite(v).all() for v in targets.values())
        products = []
    elif stage == "train":
        x, original = model.arrays("train")
        targets = labels()
        np.testing.assert_array_equal(original, targets["MEAN"])
        fits = {k:model.solve(x, targets[k]) for k in TARGETS if k != "MEAN"}
        assert sha(PRIOR/"fit.json") == model.read(PRIOR/"selection.json")["fit"]
        fits["MEAN"] = model.read(PRIOR/"fit.json")
        model.dump("fit.json", fits)
        products = ["fit.json"]
    elif stage in ("validation", "history"):
        phase = "validation" if stage == "validation" else "test"
        model.evaluate(phase, targets=TARGETS)
        if phase=="validation":
            w = pd.read_parquet(model.OUT/"validation_weeks.parquet").query("arm=='MEAN'")
            base = pd.read_parquet(PRIOR/"validation_weeks.parquet").query("arm=='MEAN'")
            pd.testing.assert_frame_equal(w.reset_index(drop=True),base.reset_index(drop=True),check_exact=True)
        products = ["selection.json" if phase=="validation" else "complete.json"]
        if phase=="validation" or model.read(model.OUT/"selection.json")["selected"]:
            products += [f"{phase}_{name}" for name in ("weeks.parquet","signals.csv","metrics.csv")]
    else:
        raise ValueError(stage)
    model.dump(stage + "_receipt.json", dict(skipped=False, cost_result=sha(COST/"complete.json"),
                                             files={p:sha(model.OUT/p) for p in products}))


def publish(attempt):
    inputs = [CACHE, ROSTERS, PRIOR/"fit.json", PRIOR/"selection.json", PRIOR/"validation_weeks.parquet",
              COST/"jobs.json", COST/"manifest.json", model.ROSTER/"dates.json"]
    inputs += [model.ROSTER/f"old_s{s}_data.npz" for s in model.SEEDS]
    inputs += [model.PRIOR/f"val_{s}.pt" for s in model.SEEDS]
    deps = [Path(model.__file__), model.PRIOR/"source/rank_risk_parent.py",
            study.ROOT/"scripts/run_cross_rank_expert.py"]
    stages = ("preflight","train","validation","history")
    study.publish("log_growth", attempt, Path(__file__), study.ROOT /
                  "docs/research_20261203_log_growth_protocol.md", deps, inputs,
                  {stage:[stage+"_receipt.json"] for stage in stages}, prerequisite="gaussian_cost_a001_history")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1] == "publish":
            publish(sys.argv[2])
        else:
            run(sys.argv[1])
