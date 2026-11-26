"""Compare matching fee-aware and fee-blind long/short allocations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from kit_transfer_data import load_source
from replay_kit_risk import tail_mean
from replay_longshort_prediction import (
    CATALOG, ROOT, SPEC, STANDARD, TAPE, metrics, paired, phase_proxy, pick_targets,
    publish, replay, score_members, score_pair, snapshot,
)
from replay_longshort_ratio_rules import share_from_signal


HEADS = ("twohead_mean16", "twohead_binary64")
RULES = ("step20", "soft02", "soft05")
FIXED = ("fixed50", "fixed55")
PARENT = ROOT / "outputs/longshort_ratio_rules_v1/report"
LOW, HIGH, PENALTY = .45, .55, .05


def objective(p, signal, base, slope, trade, borrow):
    turnover = np.abs(base + np.asarray(p)[..., None] * slope).sum(axis=-1)
    return -(p-.5)*signal + PENALTY*(p-.5)**2 + trade*turnover + borrow*(1-p)


def optimal_share(signal, base, slope, trade, borrow, *, low=LOW, high=HIGH):
    if trade == 0:
        return float(np.clip(.5 + (signal + borrow)/(2*PENALTY), low, high))
    knots = -base[slope != 0] / slope[slope != 0]
    edges = np.unique(np.clip(np.r_[low, knots, high], low, high))
    mid = (edges[:-1] + edges[1:]) / 2
    turnover_slope = np.sign(base + mid[:, None] * slope) @ slope
    stationary = .5 + (signal + borrow - trade*turnover_slope)/(2*PENALTY)
    candidates = np.r_[edges, np.clip(stationary, edges[:-1], edges[1:])]
    return float(candidates[np.argmin(objective(candidates, signal, base, slope, trade, borrow))])


def check_solver():
    grid = np.linspace(LOW, HIGH, 2001)
    slope = np.array([1., -1., 0.])
    for old in (.45, .49, .5, .55):
        base = np.array([-old, old, -.02])
        for signal in (-.04, -.002, 0., .002, .04):
            for trade, borrow in ((0., 0.), (.003, .001)):
                p = optimal_share(signal, base, slope, trade, borrow)
                assert LOW <= p <= HIGH
                assert objective(p, signal, base, slope, trade, borrow) <= (
                    objective(grid, signal, base, slope, trade, borrow).min() + 1e-12)
    assert np.isclose(optimal_share(.002, np.array([-.5, .5, 0]), slope, .003, .001), .5)
    assert optimal_share(.002, np.zeros(3), slope, 0., 0.) > .5


def run_optimized(source, dates, planned, signal, opening, close, fee, borrow, include_cost):
    previous = None
    diagnostics = []

    def targets(g, *_):
        nonlocal previous
        day = g.date.iloc[0]
        keys, names, side, unit, filled, mark, entry, borrow_days = planned[day]
        prior = np.zeros(len(keys))
        if include_cost and previous is not None:
            old_entry, old_keys, old_names, old_side, old_weight = previous
            assert old_entry <= mark
            relatives = (close.loc[mark, old_names] / opening.loc[old_entry, old_names]).to_numpy()
            # shortcut: unavailable decision marks are flat, upgrade with the execution tape.
            relatives = np.where(np.isfinite(relatives), relatives, 1.)
            marked = old_weight * relatives
            nav = 1. + old_side @ (marked - old_weight)
            assert nav > 0
            prior = pd.Series(marked/nav, index=old_keys).reindex(keys, fill_value=0.).to_numpy()
        base = np.where(side < 0, unit, 0.) - prior
        slope = side * unit
        trade = fee/1e4 if include_cost else 0.
        loan = borrow * borrow_days/365 * unit[side < 0].sum() if include_cost else 0.
        d = signal.loc[day]
        p = optimal_share(d, base, slope, trade, loan) if np.isfinite(d) else .5
        weights = unit * np.where(side > 0, p, 1-p)
        previous = (entry, [k for k, f in zip(keys, filled) if f],
                    names[filled], side[filled], weights[filled])
        diagnostics.append((day, p, int(np.isfinite(d))))
        return dict(zip(keys, weights))

    book, events = replay(source, dates, SPEC, cost_bps=fee, borrow_ann=borrow, target_picker=targets)
    stats = pd.DataFrame(diagnostics, columns=["date", "long_target", "has_signal"])
    return book.merge(stats, on="date", validate="one_to_one"), events


def planned_orders(source, directory, opening, close):
    sessions = pd.read_parquet(directory/"sessions.parquet").set_index("date")
    planned = {}
    for day, g in source.groupby("date"):
        keys = list(pick_targets(g, *SPEC))
        side = np.array([s for s, _ in keys])
        names = np.array([symbol for _, symbol in keys])
        holdings = g.set_index("symbol").loc[names]
        filled = np.where(side > 0, holdings.long_entry, holdings.short_entry).astype(bool)
        session = sessions.loc[day]
        mark = pd.Timestamp(session.last_session)
        entry = pd.Timestamp(session.entry_date)
        assert mark in close.index and entry in opening.index
        mark_time = (mark + pd.Timedelta(hours=15)).tz_localize("Asia/Shanghai")
        assert mark_time <= session.decision_at < session.entry_at
        planned[day] = (keys, names, side, np.where(side > 0, 1/SPEC[0], 1/SPEC[1]),
                        filled, mark, entry, g.borrow_days.iloc[0])
    return planned


def main(out):
    check_solver()
    forecast = pd.read_parquet(PARENT/"signals.parquet")
    archive = pd.read_parquet(PARENT/"weekly.parquet")
    daily, _, _, _ = load_source()
    close = daily.pivot(index="date", columns="symbol", values="close")
    opening = daily.pivot(index="date", columns="symbol", values="open")
    del daily
    directories = [STANDARD/"snapshots"/p for p in ("validation", "history")]
    phases = ("validation", "test")
    manifests = [snapshot(d) for d in directories]
    proxies = [phase_proxy(d, m, TAPE, TAPE.with_name("eligibility.parquet"), phase=p)
               for d, m, p in zip(directories, manifests, phases)]
    member = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    paths = [Path(member[k]) for k in ("run", "validation_scores", "lock", "test_scores")]
    members, _ = score_members([(*paths, member)], *manifests, TAPE, proxies[0][2])
    lock, scores = next(iter(members.values()))
    assert lock["long_epochs"] == [1, 2, 3] and lock["short_epochs"] == [6, 7, 8]
    weekly, table, differences = [], [], []
    for phase, directory, (frame, schedule, _) in zip(phases, directories, proxies):
        dates = pd.DatetimeIndex(schedule.date)
        assert len(dates) == (153 if phase=="validation" else 297)
        predictions = forecast.loc[forecast.phase.eq(phase)].set_index("date")[list(HEADS)]
        pd.testing.assert_index_equal(predictions.index, dates)
        source = score_pair(frame, scores[phase]["long"], scores[phase]["short"], schedule)
        planned = planned_orders(source, directory, opening, close)
        controls = {f"fixed{p}": pd.Series(p/100, index=dates) for p in (50, 55)}
        controls.update({f"{head}_{rule}": share_from_signal(predictions[head], rule)
                         for head in HEADS for rule in RULES})
        for fee, borrow in ((10, .0835), (30, .12)):
            books = {}
            for arm, share in controls.items():
                book, events = replay(source, dates, SPEC, cost_bps=fee, borrow_ann=borrow,
                                      long_share_by_date=share)
                book["long_target"] = share.to_numpy()
                old = archive.query("phase==@phase and arm==@arm and trade_bps==@fee")
                np.testing.assert_allclose(book[["net", "turnover", "long_target"]],
                                           old[["net", "turnover", "long_target"]], atol=1e-12, rtol=0)
                flags = events[["date", "side", "symbol"]].assign(filled=events.filled.gt(0))
                if not books:
                    baseflags = flags
                pd.testing.assert_frame_equal(flags, baseflags)
                books[arm] = book
            for head in HEADS:
                for mode in ("fee", "free"):
                    book, events = run_optimized(source, dates, planned, predictions[head], opening,
                                                 close, fee, borrow, mode=="fee")
                    flags = events[["date", "side", "symbol"]].assign(filled=events.filled.gt(0))
                    pd.testing.assert_frame_equal(flags, baseflags)
                    assert book.long_target.between(LOW, HIGH).all()
                    assert book.loc[book.has_signal.eq(0), "long_target"].eq(.5).all()
                    books[f"{head}_{mode}"] = book
            for arm, book in books.items():
                np.testing.assert_allclose(book.net, book.gross_ret-book.trading_cost-book.borrow_cost,
                                           atol=1e-12, rtol=0)
                case = dict(phase=phase, trade_bps=fee, borrow=borrow, arm=arm)
                weekly.append(book.assign(**case))
                table.append(dict(**case, **metrics(book), tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                                  mean_long_target=book.long_target.mean()))
                if arm not in FIXED:
                    head, mode = arm.rsplit("_", 1)
                    refs = [*FIXED]
                    if mode == "fee":
                        refs += [f"{head}_{r}" for r in ("free", *RULES)]
                else:
                    refs = ["fixed50"] if arm == "fixed55" else []
                for ref in refs:
                    differences.append(dict(**case, control=ref,
                                            **paired(book.net.to_numpy(), books[ref].net.to_numpy())))
            print(f"{phase}: {len(dates)} weeks, {fee} bp, {len(books)} arms verified", flush=True)

    def save(stage):
        book = pd.concat(weekly, ignore_index=True)
        assert len(book) == 10800 and not book.duplicated(["phase", "trade_bps", "arm", "date"]).any()
        book.to_parquet(stage/"weekly.parquet", index=False)
        pd.DataFrame(table).to_csv(stage/"metrics.csv", index=False)
        pd.DataFrame(differences).to_csv(stage/"paired.csv", index=False)

    publish(out, save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    with threadpool_limits(limits=4):
        main(parser.parse_args().out.resolve())
