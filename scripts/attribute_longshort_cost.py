"""Attribute the saved long/short replay and replay its short sleeve on cash."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay_industry_tails import leg_contributions
from replay_kit_risk import tail_mean
from replay_longshort_prediction import (
    CATALOG, ROOT, SPEC, STANDARD, TAPE, paired, phase_proxy, pick_targets, publish,
    score_members, score_pair, snapshot,
)


def short_cash_book(weights, returns, trading_rate, borrow):
    last = np.zeros(weights.shape[1])
    net = []
    for weight, asset_return, loan in zip(weights, returns, borrow):
        pnl = -weight @ asset_return - trading_rate*np.abs(weight-last).sum() - loan
        assert np.isfinite(pnl) and pnl > -1.
        net.append(pnl)
        last = weight*(1+asset_return)/(1+pnl)
    return net


def main(out):
    archived = pd.read_parquet(ROOT/"outputs/longshort_cost_v1/report/weekly.parquet")
    dirs = [STANDARD/"snapshots"/p for p in ("validation", "history")]
    phases = ("validation", "test")
    manifests = [snapshot(d) for d in dirs]
    proxies = [phase_proxy(d, m, TAPE, TAPE.with_name("eligibility.parquet"), phase=p)
               for d, m, p in zip(dirs, manifests, phases)]
    member = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    paths = [Path(member[k]) for k in ("run", "validation_scores", "lock", "test_scores")]
    members, _ = score_members([(*paths, member)], *manifests, TAPE, proxies[0][2])
    _, scores = next(iter(members.values()))
    weekly, stats, differences = [], [], []
    for phase, (frame, schedule, _) in zip(phases, proxies):
        source = score_pair(frame, scores[phase]["long"], scores[phase]["short"], schedule)
        rows = []
        for day, group in source.groupby("date"):
            quotes = group.set_index("symbol")
            for side, symbol in pick_targets(group, *SPEC):
                quote = quotes.loc[symbol]
                prefix = "long" if side == 1 else "short"
                rows.append((day, side, symbol, bool(quote[prefix+"_entry"]), quote[prefix+"_r"]))
        flags = pd.DataFrame(rows, columns=["date", "side", "symbol", "filled", "asset_r"])
        dates = pd.DatetimeIndex(schedule.date)
        arms = {}
        for (fee, arm), book in archived.loc[archived.phase.eq(phase)].groupby(["trade_bps", "arm"]):
            book = book.set_index("date")
            pd.testing.assert_index_equal(book.index, dates)
            p = flags.date.map(book.long_target)
            events = flags.assign(filled=flags.filled * np.where(flags.side.eq(1), p/SPEC[0], (1-p)/SPEC[1]))
            (lg, lt), (sg, st) = leg_contributions(book, events)
            trade = fee/1e4
            weeks = book.assign(long_gross=lg, short_gross=sg, long_trade=lt*trade, short_trade=st*trade,
                                long_net=lg-lt*trade, short_net=sg-st*trade-book.borrow_cost)
            for calc, known in ((lg+sg, book.gross_ret), (lt+st, book.turnover),
                                (weeks.long_net+weeks.short_net, book.net)):
                np.testing.assert_allclose(calc, known, atol=1e-12, rtol=0)
            shorts = events.loc[events.side.eq(-1) & events.filled.gt(0)]
            w = shorts.pivot(index="date", columns="symbol", values="filled").reindex(dates).fillna(0.)
            r = shorts.pivot(index="date", columns="symbol", values="asset_r").reindex_like(w).fillna(0.)
            np.testing.assert_allclose(w.sum(axis=1), book.short_w, atol=1e-12, rtol=0)
            weeks["short_cash_net"] = short_cash_book(w.to_numpy(), r.to_numpy(), trade, book.borrow_cost)
            weekly.append(weeks.reset_index())
            arms[fee, arm] = weeks
            case = dict(phase=phase, trade_bps=fee, arm=arm)
            stats.append(dict(**case, **{f"{col}_bps": weeks[col].mean()*1e4 for col in
                              ("long_gross", "short_gross", "long_trade", "short_trade", "borrow_cost",
                               "long_net", "short_net", "short_cash_net", "net")},
                              **{f"{col}_tail10_bps": tail_mean(weeks[col].to_numpy())*1e4 for col in
                                 ("long_net", "short_net", "short_cash_net")}))
        for (fee, arm), weeks in arms.items():
            if not arm.endswith("_fee"):
                continue
            for control in ("fixed50", "fixed55", arm.removesuffix("_fee")+"_free"):
                for col in ("long_net", "short_net", "short_cash_net"):
                    differences.append(dict(phase=phase, trade_bps=fee, arm=arm, control=control, leg=col,
                                            **paired(weeks[col].to_numpy(), arms[fee, control][col].to_numpy())))
        print(f"{phase}: {len(dates)} weeks, {len(arms)} arm-fee combinations reconciled", flush=True)

    def save(stage):
        book = pd.concat(weekly, ignore_index=True)
        assert len(book) == len(archived) and not book.duplicated(["phase", "trade_bps", "arm", "date"]).any()
        book.to_parquet(stage/"weekly.parquet", index=False)
        pd.DataFrame(stats).to_csv(stage/"metrics.csv", index=False)
        pd.DataFrame(differences).to_csv(stage/"paired.csv", index=False)

    assert np.allclose(short_cash_book(np.array([[.5], [0.]]), np.zeros((2, 1)), .01, [0., 0.]),
                       [-.005, -.005/.995])
    publish(out, save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out.resolve())
