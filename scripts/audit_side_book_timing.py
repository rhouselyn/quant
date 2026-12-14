"""Decompose the two previously released strategies on paired execution calendars."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
HUBER = ROOT / "outputs/breadth_payoffs_v1/a003"
CALENDAR = ROOT / "outputs/calendar_payoffs_v1/a001"
MEASURES = ("net", "gross_ret", "trading_cost", "borrow_cost", "turnover")
ARMS = ("BASE", "BOOK_ONLY", "H_TIMING", "H_FULL", "C_TIMING", "C_FULL")


def dump(name, value):
    save(OUT / name, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def shares(phase, index):
    huber = pd.read_csv(HUBER / f"{phase}_decisions.csv", parse_dates=["date"])
    h = huber.query("arm=='MEAN'").set_index("date").side
    c = pd.read_csv(CALENDAR / f"{phase}_shares.csv", parse_dates=["date"]).set_index("date").YEARS
    for series in (h, c):
        np.testing.assert_array_equal(series.index, index)
    assert h.isin(["long", "short"]).all() and c.between(0, 1).all()
    return h.eq("long").astype(float), c


def decompose(base, book, timing, full):
    roster = ((book - base) + (full - timing)) / 2
    routing = ((timing - base) + (full - book)) / 2
    np.testing.assert_allclose(roster + routing, full - base, rtol=0, atol=2e-15)
    return roster, routing, full - timing - book + base


def preflight():
    np.testing.assert_allclose(decompose(1., 3., 6., 10.), [3., 6., 2.])
    for parent, arm in ((HUBER, "MEAN"), (CALENDAR, "YEARS")):
        meta = json.loads((parent / "complete.json").read_text())
        assert meta["selected"] == arm
        for phase in ("validation", "test"):
            for suffix in ("weeks.parquet", "decisions.csv" if arm == "MEAN" else "shares.csv"):
                filename = f"{phase}_{suffix}"
                assert sha(parent / filename) == meta["files"][filename]
    dump("ready.json", dict(parents=["MEAN", "YEARS"]))
    dump("selection.json", dict(selected=None, scope="attribution of already released strategies"))


def evaluate(phase):
    import rank_risk_parent as metrics
    signal = study.calendar(phase)
    h, c = shares(phase, signal.index)
    frame, schedule, p6, experts = prior.baskets(phase, signal)
    orders = {arm: {} for arm in ARMS}
    for day, z in signal.items():
        baseline = np.nan if pd.isna(z) else float(z > 0)
        for arm, long_share, roster in zip(ARMS, (baseline, baseline, h[day], h[day], c[day], c[day]),
                                           (p6, experts, p6, experts, p6, experts)):
            targets = {}
            if np.isfinite(long_share):
                for side, sign, cap, weight in (("long", 1, 20, long_share), ("short", -1, 10, 1-long_share)):
                    if weight:
                        targets.update({(sign, s): weight/cap for s in roster.get((day, side), [])[:cap]})
            orders[arm][day] = targets
    replay = [study.ledger(OUT, phase, arm, frame, schedule, orders[arm]) for arm in ARMS]
    weekly = pd.concat([w for w, _ in replay], ignore_index=True)
    events = pd.concat([e for _, e in replay], ignore_index=True)
    for prefix, parent, arm in (("H", HUBER, "MEAN"), ("C", CALENDAR, "YEARS")):
        reference = pd.read_parquet(parent / f"{phase}_weeks.parquet").query("arm==@arm")
        full = weekly[weekly.arm.eq(prefix+"_FULL")]
        cols = [*MEASURES, "long_w", "short_w"]
        pd.testing.assert_frame_equal(full.set_index(["date","fee"])[cols].sort_index(),
                                      reference.set_index(["date","fee"])[cols].sort_index(), atol=1e-12, rtol=0)
    items, summary = [], []
    for fee, w in weekly.groupby("fee"):
        for prefix in ("H", "C"):
            cols = ["BASE", "BOOK_ONLY", prefix+"_TIMING", prefix+"_FULL"]
            for measure in MEASURES:
                pivot = w.pivot(index="date", columns="arm", values=measure)[cols]
                b, t, i = decompose(*[pivot[k] for k in cols])
                data = pd.DataFrame(dict(book=b, timing=t, interaction=i)).reset_index()
                items.append(data.assign(fee=fee, candidate=prefix, measure=measure))
                for period, group in [("all", data), *data.groupby(data.date.dt.year)]:
                    row = dict(fee=fee, candidate=prefix, measure=measure, period=period, weeks=len(group))
                    for key in ("book", "timing", "interaction"):
                        values = group[key].to_numpy()
                        row[key] = float(values.mean()*1e4)
                        if measure=="net" and period=="all":
                            ci = metrics.paired(values, np.zeros(len(values)))
                            row[key+"_lo"] = ci["mean_lo_bps"]
                            row[key+"_hi"] = ci["mean_hi_bps"]
                    summary.append(row)
    for name, data in (("weeks", weekly), ("events", events), ("contributions", pd.concat(items))):
        save(OUT/f"{phase}_{name}.parquet", lambda p: data.to_parquet(p, index=False))
    save(OUT/f"{phase}_summary.csv", lambda p: pd.DataFrame(summary).to_csv(p, index=False))
    if phase == "test":
        files = [*OUT.glob("*.parquet"), *OUT.glob("*.csv"), OUT/"selection.json", OUT/"ready.json"]
        dump("complete.json", dict(selected=None, scope="diagnostic", files={p.name:sha(p) for p in files}))


def publish(attempt):
    source = CALENDAR/"source"
    inputs = [prior.M6, *(prior.PAIR/p/"full_L20.parquet" for p in ("validation", "test"))]
    for parent, suffix in ((CALENDAR, "shares"), (HUBER, "decisions")):
        inputs.append(parent/"complete.json")
        for phase in ("validation", "test"):
            inputs.extend([parent/f"{phase}_{suffix}.csv", parent/f"{phase}_weeks.parquet"])
    study.publish("side_book_attribution", attempt, Path(__file__),
                  ROOT/"docs/research_20261203_side_book_attribution_protocol.md",
                  [source/n for n in ("run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  inputs, {"preflight":["ready.json","selection.json"],"validation":["validation_summary.csv"],
                           "history":["test_summary.csv","complete.json"]}, prerequisite="calendar_payoffs_a001_history")


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        {"preflight": preflight, "validation": lambda: evaluate("validation"),
         "history": lambda: evaluate("test")}[sys.argv[1]]()
