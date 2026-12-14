"""Apply the frozen tail model and turnover projection to the formal P6 long names."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_pure_long_net_training as tail
import run_pure_long_persistence as stocknet
import weekly_policy_study as study
from run_cross_rank_expert import save, sha
from run_frozen_sleeve_transfer import checked
from run_long_sleeve_steps import LONG, PREVIOUS, replay_books
from run_pure_backbone_execution import project

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "outputs/pure_long_net_training_v1/a001"
ARMS = ("BASE", "TAIL", "BUFFER", "BOTH")
EDGES = [("BASE", arm) for arm in ARMS[1:]] + [("TAIL", "BOTH")]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def predictors():
    nets = []
    for seed in tail.SEEDS:
        key = f"TAIL_{seed}"
        path = MODEL / (key + ".pt")
        assert sha(path) == read(MODEL / "fit.json")[key]["weights"]
        net = stocknet.Retainer().eval()
        net.load_state_dict(torch.load(path, weights_only=True)["net"])
        nets.append(net)
    return nets


@torch.inference_mode()
def score(b, panel, day_index, symbols, nets):
    ids = symbols.get_indexer(b.index)
    assert (ids >= 0).all() and day_index + tail.OFFSETS.min() >= 0
    x = torch.from_numpy(panel[(day_index + tail.OFFSETS)[:, None], ids].transpose(1, 0, 2).copy())
    known = (x[:, :, -1].mean(1) >= .75) & x[:, -1, -1].bool()
    result = b.copy()
    if known.sum() >= 2:
        v = torch.stack([net(x[known])[:, 0] for net in nets]).mean(0)
        shares = tail.weights(v).double().numpy()
        idx = np.flatnonzero(known.numpy())
        result.iloc[idx] = shares / shares.sum() * b.iloc[idx].sum()
    return result, known.numpy()


def preflight():
    panel = stocknet.get_cache()
    days = pd.DatetimeIndex(panel["dates"])
    symbols = pd.Index(panel["names"])
    nets = predictors()
    receipts = {}
    for phase, size in (("validation", 153), ("test", 295)):
        signal = study.calendar(phase)
        assert len(signal) == size
        ranks = pd.read_parquet(study.ORDERS / phase / study.TAG / "ranks.parquet",
                                filters=[("long_n", "=", 0), ("side", "=", "long")])
        groups = ranks.sort_values(["date", "mean_rank", "symbol"]).groupby("date")
        bridge = pd.read_parquet(checked(LONG, f"{phase}_orders.parquet"), filters=[("rule", "=", "NEAR40")])
        bridge = bridge[bridge.date.eq(signal.index[0])].set_index("symbol").sort_index()
        previous_equal = previous_both = pd.Series(dtype=float)
        trace = []
        for d in signal.index:
            i = days.searchsorted(d, side="right") - 1
            assert days[i] <= d and (i == len(days)-1 or days[i+1] > d)
            if d == signal.index[0]:
                proposal, _ = score(bridge.base, panel["x"], i, symbols, nets)
                np.testing.assert_allclose(proposal, bridge.proposed, rtol=0, atol=5e-8)
            names = groups.get_group(d).symbol.head(20)
            b = pd.Series(.05, index=names.sort_values())
            assert len(b) == 20 and b.index.is_unique
            t, known = score(b, panel["x"], i, symbols, nets)
            equal = project(b, b, previous_equal, .40)
            # With equal starting weights the unique equal-target optimum is b.
            # Use its exact representation after checking the numerical solution.
            np.testing.assert_allclose(equal, b, rtol=0, atol=2e-14)
            h = project(b, t, previous_both, .40)
            previous_equal, previous_both = b, h
            assert t.gt(0).all() and h.gt(0).all() and abs(t.sum()-b.sum()) < 1e-12
            trace.append(pd.DataFrame(dict(date=d, symbol=b.index, known=known,
                                           BASE=b.values, TAIL=t.values, BUFFER=b.values, BOTH=h.values)))
        target = OUT / f"{phase}_targets.parquet"
        save(target, lambda p: pd.concat(trace, ignore_index=True).to_parquet(p, index=False))
        receipts[target.name] = sha(target)
    save(OUT / "ready.json", lambda p: p.write_text(json.dumps(receipts), encoding="utf8"))


def evaluate(phase):
    signal = study.calendar(phase)
    path = OUT / f"{phase}_targets.parquet"
    assert sha(path) == read(OUT / "ready.json")[path.name]
    weights = pd.read_parquet(path).set_index(["date", "symbol"])
    base = pd.read_parquet(checked(PREVIOUS, f"{phase}_orders.parquet"), filters=[("arm", "=", "BASE")])
    books = {a: {d: {} for d in signal.index} for a in ARMS}
    for day, g in base.groupby("date"):
        if signal[day] > 0:
            assert g.side.eq(1).all() and set(g.symbol) == set(weights.loc[day].index)
            assert np.array_equal(g.desired, weights.loc[day].loc[g.symbol, "BASE"])
        else:
            assert signal[day] <= 0 and g.side.eq(-1).all()
        for row in g.itertuples():
            for arm in ARMS:
                target = weights.at[(day, row.symbol), arm] if row.side > 0 else row.desired
                books[arm][day][row.side, row.symbol] = target
    replay_books(phase, signal, books, OUT, EDGES, {"BASE": "BASE", "BUFFER": "BASE"})


def publish():
    deps = [LONG / "source" / name for name in (
        "run_pure_long_net_training.py", "run_pure_long_persistence.py", "run_pure_daily_backbone.py",
        "run_pure_backbone_execution.py", "rank_risk_parent.py", "run_cross_rank_expert.py", "pure_sleeve_study.py")]
    deps += [PREVIOUS / "source/run_frozen_sleeve_transfer.py", Path(__file__).with_name("run_long_sleeve_steps.py")]
    files = [MODEL / f for f in ("fit.json", "TAIL_42.pt", "TAIL_43.pt")]
    files += [tail.BASE / "panel.npz", tail.BASE / "data.json", PREVIOUS / "complete.json", LONG / "complete.json"]
    products = {"preflight": ["ready.json", "validation_targets.parquet", "test_targets.parquet"]}
    for phase, stage in (("validation", "validation"), ("test", "history")):
        files += [checked(LONG, f"{phase}_orders.parquet"), checked(PREVIOUS, f"{phase}_orders.parquet"),
                  checked(PREVIOUS, f"{phase}_weekly.parquet")]
        products[stage] = [f"{phase}_{s}" for s in ("orders.parquet", "weekly.parquet", "metrics.csv", "steps.csv")]
    products["history"].append("complete.json")
    study.publish("p6_long_weights", "a001", Path(__file__), ROOT / "docs/research_20261212_p6_long_weights_protocol.md",
                  deps, files, products, prerequisite="long_sleeve_steps_a001_history")


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    {"preflight": preflight, "publish": publish, "validation": lambda: evaluate("validation"),
     "history": lambda: evaluate("test")}[sys.argv[1]]()
