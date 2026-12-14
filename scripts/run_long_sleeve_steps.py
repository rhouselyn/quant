"""Replay the frozen long-roster, tail-weight and turnover-buffer ablations."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import weekly_policy_study as study
from run_cross_rank_expert import save, sha
from run_frozen_sleeve_transfer import checked
from run_pure_backbone_execution import project

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
PREVIOUS = ROOT / "outputs/frozen_sleeve_transfer_v1/a001"
LONG = ROOT / "outputs/pure_tail_long_execution_v1/a001"
ARMS = ("BASE", "ROSTER", "TAIL", "BOUNDS", "FULL", "BUFFER_ONLY")
EDGES = [*zip(ARMS[:4], ARMS[1:5]), ("ROSTER", "BUFFER_ONLY"), ("BUFFER_ONLY", "FULL"), ("BASE", "FULL")]
FIELDS = ["gross_ret", "turnover", "trading_cost", "borrow_cost", "net", "long_w", "short_w"]


def inputs(phase):
    signal = study.calendar(phase)
    old = pd.read_parquet(checked(PREVIOUS, f"{phase}_orders.parquet"), filters=[("arm", "=", "BASE")])
    original = {d: {} for d in signal.index}
    for e in old.itertuples():
        assert e.side == (1 if signal[e.date] > 0 else -1) and pd.notna(signal[e.date])
        original[e.date][(e.side,e.symbol)] = e.desired
    trace = pd.read_parquet(checked(LONG, f"{phase}_orders.parquet"), filters=[("rule", "=", "NEAR40")])
    assert pd.DatetimeIndex(trace.date.unique()).sort_values().equals(signal.index)
    books = {arm: original.copy() for arm in ARMS}
    last_equal = pd.Series(dtype=float)
    last_full = pd.Series(dtype=float)
    for date, rows in trace.groupby("date", sort=True):
        rows = rows.set_index("symbol").sort_index()
        b, t = rows.base, rows.proposed
        assert len(b) == 20 and b.index.is_unique and t.gt(0).all()
        np.testing.assert_allclose(b, .05, atol=1e-14, rtol=0)
        np.testing.assert_allclose(t.sum(), 1., atol=1e-12, rtol=0)
        bounds = project(b, t, last_full, 0.)
        last_full = project(b, t, last_full, .40)
        last_equal = project(b, b, last_equal, .40)
        np.testing.assert_allclose(last_full, rows.target, rtol=0, atol=1e-12)
        if signal[date] > 0:
            for arm, weights in zip(ARMS[1:], (b, t, bounds, rows.target, last_equal)):
                books[arm][date] = {(1, s): w for s, w in weights.items()}
    return signal, books


def preflight():
    out = {}
    for phase in ("validation", "test"):
        signal, books = inputs(phase)
        out[phase] = {a: sum(map(len, plan.values())) for a, plan in books.items()}
        for d in signal.index:
            if pd.isna(signal[d]) or signal[d] <= 0:
                assert all(plan[d] == books["BASE"][d] for plan in books.values())
    save(OUT/"ready.json", lambda p: p.write_text(json.dumps(out), encoding="utf8"))


def evaluate(phase):
    signal, books = inputs(phase)
    replay_books(phase, signal, books, OUT, EDGES, {"BASE": "BASE", "FULL": "LONG"})


def replay_books(phase, signal, books, out, edges, controls):
    import rank_risk_parent as parent
    frame, schedule, _ = study.phase_inputs(phase, signal)
    control = pd.read_parquet(checked(PREVIOUS, f"{phase}_weekly.parquet")).set_index(["arm","fee","date"])
    weeks, orders, metrics = [], [], []
    for arm, plan in books.items():
        w, e = study.ledger(out, phase, arm, frame, schedule, plan)
        if arm in controls:
            ref = control.loc[controls[arm]].sort_index()
            got = w.set_index(["fee","date"]).sort_index()
            pd.testing.assert_index_equal(got.index, ref.index)
            np.testing.assert_allclose(got[FIELDS], ref[FIELDS], atol=1e-12, rtol=0)
        weeks.append(w)
        orders.append(e)
        for fee, group in w.groupby("fee"):
            result = parent.independently_calculated(group)
            metrics.append(dict(arm=arm, fee=fee, cagr=result["cagr"], mean_bps=group.net.mean()*10000,
                                max_drawdown=result["max_drawdown"]))
    w = pd.concat(weeks, ignore_index=True)
    e = pd.concat(orders, ignore_index=True)
    t = pd.DataFrame(metrics)
    baseline = t[t.arm.eq("BASE")].set_index("fee")
    for metric in ("cagr","mean_bps","max_drawdown"):
        ref = t.fee.map(baseline[metric])
        t[metric+"_pass"] = t[metric].le(ref) if metric == "max_drawdown" else t[metric].ge(ref)
    t["pass_all"] = t.filter(regex="_pass$").all(axis=1)
    steps = []
    for fee, tab in w.groupby("fee"):
        paths = tab.set_index(["arm","date"]).sort_index()
        for old, new in edges:
            a, b = paths.loc[new], paths.loc[old]
            change = (a[FIELDS]-b[FIELDS]).mean()*10000
            paired = parent.paired(a.net.to_numpy(), b.net.to_numpy())
            gross, trade, borrow = change.gross_ret, -change.trading_cost, -change.borrow_cost
            np.testing.assert_allclose(gross+trade+borrow, change.net, rtol=0, atol=1e-10)
            steps.append(dict(fee=fee, old=old, new=new, gross=gross, trade_saving=trade,
                              borrow_saving=borrow, net=change.net, ci_low=paired["mean_lo_bps"],
                              ci_high=paired["mean_hi_bps"]))
    for name, data in (("weekly", w), ("orders", e)):
        save(out/f"{phase}_{name}.parquet", lambda p: data.to_parquet(p,index=False))
    for name, data in (("metrics", t), ("steps", pd.DataFrame(steps))):
        save(out/f"{phase}_{name}.csv", lambda p: data.to_csv(p,index=False))
    if phase == "test":
        both = pd.concat([pd.read_csv(out/"validation_metrics.csv"),t])
        result = dict(qualified=both.groupby("arm").pass_all.all().drop("BASE").to_dict(),
                      files={p.name:sha(p) for p in out.iterdir() if p.suffix in (".csv",".parquet")})
        save(out/"complete.json",lambda p:p.write_text(json.dumps(result,indent=2),encoding="utf8"))


def publish():
    src = LONG/"source"
    deps = [src/name for name in ("rank_risk_parent.py","run_cross_rank_expert.py","pure_sleeve_study.py",
                                   "run_pure_backbone_execution.py","run_pure_daily_backbone.py")]
    deps.append(PREVIOUS/"source/run_frozen_sleeve_transfer.py")
    files = [PREVIOUS/"complete.json", LONG/"complete.json"]
    products = {"preflight": ["ready.json"]}
    for phase, stage in (("validation", "validation"), ("test", "history")):
        files.extend([checked(LONG,f"{phase}_orders.parquet"),checked(PREVIOUS,f"{phase}_orders.parquet"),
                      checked(PREVIOUS,f"{phase}_weekly.parquet")])
        products[stage] = [f"{phase}_{k}" for k in ("weekly.parquet","orders.parquet","metrics.csv","steps.csv")]
    products["history"].append("complete.json")
    study.publish("long_sleeve_steps", "a001", Path(__file__), ROOT/"docs/research_20261212_long_sleeve_steps_protocol.md",
                  deps,files,products,prerequisite="frozen_sleeve_transfer_a001_history")


if __name__ == "__main__":
    {"preflight":preflight,"publish":publish,"validation":lambda:evaluate("validation"),
     "history":lambda:evaluate("test")}[sys.argv[1]]()
