"""Compare paired continuous long/short heads with hidden widths 16 and 32."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits

from attribute_longshort_cost import short_cash_book
from replay_industry_tails import leg_contributions
from replay_longshort_cost import load_source, planned_orders, run_optimized, tail_mean
from replay_longshort_prediction import (
    CATALOG, ROOT, STANDARD, TAPE, make_rows, metrics, paired, phase_proxy,
    publish, score_members, score_pair, snapshot,
)
from replay_longshort_two_heads import fit


def main(out):
    widths = (16, 32)
    phases = ("validation", "test")
    dirs = [STANDARD/"snapshots"/d for d in ("validation", "history")]
    manifests = [snapshot(d) for d in dirs]
    proxies = [phase_proxy(d, m, TAPE, TAPE.with_name("eligibility.parquet"), phase=p)
               for d, m, p in zip(dirs, manifests, phases)]
    member = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    paths = [Path(member[k]) for k in ("run", "validation_scores", "lock", "test_scores")]
    members, _ = score_members([(*paths, member)], *manifests, TAPE, proxies[0][2])
    lock, scores = next(iter(members.values()))
    assert lock["long_epochs"] == [1, 2, 3] and lock["short_epochs"] == [6, 7, 8]
    cfg = yaml.safe_load((paths[0]/"config.yaml").read_text(encoding="utf-8"))
    old_forecast = pd.read_csv(ROOT/"outputs/longshort_two_heads_v1/report/predictions.csv", parse_dates=["date"])
    archive = pd.read_parquet(ROOT/"outputs/longshort_cost_attribution_v1/report/weekly.parquet")
    daily, _, _, _ = load_source()
    opening = daily.pivot(index="date", columns="symbol", values="open")
    close = daily.pivot(index="date", columns="symbol", values="close")
    del daily
    diagnostics, losses, forecasts, weekly, stats, diffs = [], [], [], [], [], []
    train, final = None, None
    for phase, directory, (frame, schedule, _) in zip(phases, dirs, proxies):
        dates = pd.DatetimeIndex(schedule.date)
        source = score_pair(frame, scores[phase]["long"], scores[phase]["short"], schedule)
        rows, _ = make_rows(directory, paths[0], cfg, source)
        if phase == "validation":
            train = rows.dropna(subset=["spread", "mature_at"])
        fitted_at, current = -13, None
        pred = pd.DataFrame(index=dates)
        for i, row in rows.iterrows():
            mature = train.loc[train.mature_at.lt(row.decision_at)]
            if i-fitted_at >= 13 and (phase=="validation" or current is None) and len(mature)>=40:
                current = fit(mature, row.decision_at, losses, widths=widths, families=("mean",),
                              batch_reference_width=16)
                fitted_at = i
                assert sum(p.numel() for p in current[2]["mean32"].parameters()) == 16578
                print(f"{phase}: fitted MLP16 and MLP32 at {row.date.date()} with {len(mature)} mature weeks",
                      flush=True)
            if current is not None:
                scaler, _, models = current
                x = torch.tensor(scaler.transform(row.x[None]), dtype=torch.float32)
                with torch.no_grad():
                    for name, model in models.items():
                        l, s = model.leg_values(x).squeeze(0).numpy()
                        pred.loc[row.date, [name+"_L", name+"_S", name]] = [l, s, l-s]
        if phase == "test":
            final = current
        old = old_forecast.loc[old_forecast.phase.eq(phase)].set_index("date")
        actual = rows.set_index("date")[["L", "S", "spread", "short_n"]]
        pd.testing.assert_index_equal(old.index, dates)
        np.testing.assert_allclose(actual, old[actual.columns], atol=1e-12, rtol=0, equal_nan=True)
        np.testing.assert_allclose(pred[["mean16", "mean16_L", "mean16_S"]],
                                   old[["mean16", "mean16_L", "mean16_S"]],
                                   atol=3e-9, rtol=1e-6, equal_nan=True)
        assert pred.mean16.notna().equals(pred.mean32.notna())
        forecasts.append(actual.join(pred).assign(phase=phase).reset_index())
        for width in widths:
            for target, col in [("L", "_L"), ("S", "_S"), ("spread", "")]:
                predicted = pred[f"mean{width}{col}"]
                valid = predicted.notna() & actual[target].notna()
                error = predicted[valid]-actual.loc[valid,target]
                diagnostics.append(dict(phase=phase,width=width,target=target,weeks=int(valid.sum()),
                                        rmse_bps=float(np.sqrt(np.mean(error**2))*1e4)))
        planned = planned_orders(source, directory, opening, close)
        for fee, borrow in ((10,.0835), (30,.12)):
            books = {}
            for width in widths:
                book, events = run_optimized(source, dates, planned, pred[f"mean{width}"],
                                             opening, close, fee, borrow, True)
                flags = events[["date","side","symbol"]].assign(filled=events.filled.gt(0))
                if width == 16:
                    base_flags = flags
                pd.testing.assert_frame_equal(flags, base_flags)
                book = book.set_index("date")
                (lg, lt), (sg, st) = leg_contributions(book, events)
                trade = fee/1e4
                book["long_net"] = lg-lt*trade
                book["short_net"] = sg-st*trade-book.borrow_cost
                np.testing.assert_allclose(book.long_net+book.short_net, book.net, atol=1e-12, rtol=0)
                shorts = events.loc[events.side.eq(-1) & events.filled.gt(0)]
                w = shorts.pivot(index="date", columns="symbol", values="filled").reindex(dates).fillna(0.)
                r = shorts.pivot(index="date", columns="symbol", values="asset_r").reindex_like(w).fillna(0.)
                book["short_cash_net"] = short_cash_book(w.to_numpy(), r.to_numpy(), trade, book.borrow_cost)
                if width == 16:
                    previous = archive.query("phase==@phase and trade_bps==@fee and arm=='twohead_mean16_fee'").set_index("date")
                    cols = ["net", "long_target", "long_net", "short_net", "short_cash_net", "turnover"]
                    pd.testing.assert_index_equal(previous.index, book.index)
                    np.testing.assert_allclose(book[cols], previous[cols], atol=1e-7, rtol=0)
                case = dict(phase=phase, trade_bps=fee, width=width)
                books[width] = book
                weekly.append(book.assign(**case).reset_index())
                for col in ("net", "long_net", "short_net", "short_cash_net"):
                    stats.append(dict(**case, leg=col, mean_bps=book[col].mean()*1e4,
                                      tail10_bps=tail_mean(book[col].to_numpy())*1e4,
                                      mean_turnover=book.turnover.mean(), mean_long_target=book.long_target.mean()))
            for col in ("net", "long_net", "short_net", "short_cash_net"):
                diffs.append(dict(phase=phase, trade_bps=fee, leg=col,
                                  **paired(books[32][col].to_numpy(), books[16][col].to_numpy())))
        print(f"{phase}: {len(dates)} weeks, both widths verified at both cost levels", flush=True)

    def save(stage):
        for name, records in (("metrics",stats), ("paired",diffs), ("forecast_metrics",diagnostics),
                              ("training_loss",losses)):
            pd.DataFrame(records).to_csv(stage/f"{name}.csv", index=False)
        pd.concat(forecasts, ignore_index=True).to_parquet(stage/"predictions.parquet", index=False)
        book = pd.concat(weekly, ignore_index=True)
        assert len(book)==1800 and not book.duplicated(["phase","trade_bps","width","date"]).any()
        book.to_parquet(stage/"weekly.parquet", index=False)
        scaler, scale, models = final
        torch.save(dict(states={k:m.state_dict() for k,m in models.items()}, scale=scale,
                        mean=torch.tensor(scaler.mean_), std=torch.tensor(scaler.scale_)), stage/"heads.pt")
    publish(out, save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main(parser.parse_args().out.resolve())
