"""Replay two locked standalone sleeves under the registered P6 fixed_5 direction."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
REGISTERED = ROOT / "outputs/fixed_short_specialists_v1/a001"
LONG = ROOT / "outputs/pure_tail_long_execution_v1/a001"
SHORT = ROOT / "outputs/pure_backbone_execution_v1/a002"
ARMS = {"BASE": (False, False), "LONG": (True, False),
        "SHORT": (False, True), "BOTH": (True, True)}
KEY = ["date", "side", "symbol"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(name, data):
    save(OUT / name, lambda path: path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8"))


def checked(root, name):
    path = root / name
    assert sha(path) == read(root / "complete.json")["files"][name], path
    return path


def sources(phase):
    signal = study.calendar(phase)
    frozen = pd.read_csv(checked(REGISTERED, f"{phase}_directions.csv"), parse_dates=["date"])
    base = frozen[frozen.arm.eq("BASE")].set_index("date")
    np.testing.assert_array_equal(base.index, signal.index)
    np.testing.assert_allclose(base.direction, signal, rtol=0, atol=1e-12, equal_nan=True)
    book = {}
    for root, arm, suffix in ((REGISTERED, "BASE", "orders"), (LONG, "L_NEAR40", "events"),
                              (SHORT, "S_DIRECT90", "events")):
        events = pd.read_parquet(checked(root, f"{phase}_{suffix}.parquet"), filters=[("arm", "=", arm)])
        weeks = pd.read_parquet(checked(root, f"{phase}_weeks.parquet"), filters=[("arm", "=", arm), ("fee", "=", 10)])
        np.testing.assert_array_equal(weeks.date, signal.index)
        count = events.groupby("date").size().reindex(signal.index, fill_value=0)
        np.testing.assert_array_equal(count, weeks.intended_n)
        assert not events.duplicated(KEY).any() and events.desired.gt(0).all()
        if root != REGISTERED:
            sign, cap = (1, 1.) if root == LONG else (-1, .72)
            assert events.side.eq(sign).all() and events.groupby("date").desired.sum().le(cap + 1e-12).all()
        book[arm] = events
    return signal, book


def route(signal, book, arm):
    use_long, use_short = ARMS[arm]
    selected = []
    for side, dates, source in ((1, signal[signal.gt(0)].index, "L_NEAR40" if use_long else "BASE"),
                                (-1, signal[signal.le(0)].index, "S_DIRECT90" if use_short else "BASE")):
        source_events = book[source]
        selected.append(source_events[source_events.date.isin(dates) & source_events.side.eq(side)])
    return pd.concat(selected, ignore_index=True).assign(arm=arm)


def preflight():
    assert read(LONG / "complete.json")["accepted"]["L"] == "L_NEAR40"
    assert read(SHORT / "complete.json")["accepted"]["S"] == "S_DIRECT90"
    receipts = {}
    for phase, n in (("validation", 153), ("test", 295)):
        signal, book = sources(phase)
        assert len(signal) == n
        receipts[phase] = {arm: len(route(signal, book, arm)) for arm in ARMS}
        assert receipts[phase]["BASE"] == len(book["BASE"])
    write("ready.json", receipts)


def evaluate(phase):
    import rank_risk_parent as parent

    signal, books = sources(phase)
    frame, schedule, _ = study.phase_inputs(phase, signal)
    weekly, fills, metrics = [], [], []
    for arm in ARMS:
        expected = route(signal, books, arm)
        targets = {d: {} for d in signal.index}
        for row in expected.itertuples():
            targets[row.date][(row.side, row.symbol)] = row.desired
        weeks, events = study.ledger(OUT, phase, arm, frame, schedule, targets)
        pd.testing.assert_frame_equal(events.set_index(KEY).sort_index().sort_index(axis=1),
                                      expected.set_index(KEY).sort_index().sort_index(axis=1), check_exact=True)
        weekly.append(weeks)
        fills.append(events)
        for fee, group in weeks.groupby("fee"):
            m = parent.independently_calculated(group)
            metrics.append(dict(arm=arm, fee=fee, cagr=m["cagr"], mean_bps=group.net.mean()*10000,
                                max_drawdown=m["max_drawdown"]))
    for name, frames in (("weekly", weekly), ("orders", fills)):
        save(OUT/f"{phase}_{name}.parquet", lambda path: pd.concat(frames, ignore_index=True).to_parquet(path,index=False))
    t = pd.DataFrame(metrics)
    baseline = t[t.arm.eq("BASE")].set_index("fee")
    for key in ("cagr", "mean_bps", "max_drawdown"):
        delta = t[key] - t.fee.map(baseline[key])
        t[key+"_pass"] = delta.le(0) if key == "max_drawdown" else delta.ge(0)
    t["pass_all"] = t.filter(regex="_pass$").all(axis=1)
    save(OUT/f"{phase}_metrics.csv", lambda p: t.to_csv(p, index=False))
    if phase == "test":
        both = pd.concat([pd.read_csv(OUT/"validation_metrics.csv"), t])
        gates = both.groupby("arm").pass_all.all().drop("BASE").to_dict()
        write("complete.json", dict(qualified=gates, files={p.name:sha(p) for p in OUT.iterdir()
                                    if p.suffix in (".csv", ".parquet")}))


def publish():
    deps = [ROOT/"scripts/run_cross_rank_expert.py", study.REFERENCE/"source/rank_risk_parent.py"]
    files = [root/"complete.json" for root in (REGISTERED,LONG,SHORT)]
    for phase in ("validation", "test"):
        files.append(checked(REGISTERED, f"{phase}_directions.csv"))
        for root, suffix in ((REGISTERED, "orders"), (LONG, "events"), (SHORT, "events")):
            files.extend(checked(root, f"{phase}_{k}.parquet") for k in (suffix, "weeks"))
    products = {"preflight":["ready.json"]}
    for phase, stage in (("validation", "validation"), ("test", "history")):
        products[stage] = [f"{phase}_metrics.csv", f"{phase}_orders.parquet", f"{phase}_weekly.parquet"]
    products["history"].append("complete.json")
    study.publish("frozen_sleeve_transfer","a001",Path(__file__),
                  ROOT/"docs/research_20261212_frozen_sleeve_transfer_protocol.md",deps,files,products,
                  prerequisite=["fixed_short_specialists_audit_a001","pure_tail_long_execution_a001_history",
                                "pure_backbone_execution_a002_history"])


if __name__ == "__main__":
    {"publish":publish, "preflight":preflight, "validation":lambda: evaluate("validation"),
     "history":lambda: evaluate("test")}[sys.argv[1]]()
