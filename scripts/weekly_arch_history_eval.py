"""History recheck (runbook §8.3): replay the frozen, locked scores on the
full cache and report the increments vs B0 for the CS short leg and the
B0-long/CS-short route.  Reporting only — no gate decides anything here.

Also produces the one-snapshot-lagged short list as a stress attach read.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_weekly_architecture import (BOOKS, attach_short_eligibility, build_proxy_panel,
                                      perf_summary, read_short_snapshots, replay, zscore)
from r1111_common import paired_stats, write_json, yearly_table

R = ROOT / "outputs" / "weekly_architecture_v1"
FULL = "data/sw_580_observed_features_2000_fri_path30"
WINDOWS = {42: [2, 3, 4], 43: [1, 2, 3], 44: [5, 6, 7]}


def load_fused(arm):
    frames = []
    for seed, window in WINDOWS.items():
        scores = pd.read_parquet(R / "eval" / f"history_{arm}_s{seed}" / "history_scores.parquet")
        scores["date"] = pd.to_datetime(scores["date"])
        sub = scores[scores.epoch.isin(window)].copy()
        sub["score"] = sub.groupby(["epoch", "date"])["score"].transform(zscore)
        frame = sub.groupby(["date", "symbol"], as_index=False)["score"].mean()
        frame["score"] = frame.groupby("date")["score"].transform(zscore)
        frames.append(frame)
    indexed = [f.set_index(["date", "symbol"]).score.sort_index() for f in frames]
    for s in indexed[1:]:
        assert s.index.equals(indexed[0].index) and s.notna().equals(indexed[0].notna())
    combined = pd.concat(indexed, axis=1).mean(axis=1).rename("score").reset_index()
    combined["score"] = combined.groupby("date")["score"].transform(zscore)
    return combined


def main():
    panel = pd.read_parquet(Path(FULL) / "weekly.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    calendar = pd.DatetimeIndex(sorted(panel.date.unique()))
    print(f"full cache: {len(calendar)} anchors {calendar[0].date()}..{calendar[-1].date()}", flush=True)
    first = pd.Timestamp("2021-01-08")
    start = int(calendar.get_loc(first))
    end_at = calendar[-1] + pd.Timedelta(days=1)
    by_venue = read_short_snapshots(end_at)
    print("snapshots:", {k: (str(min(v).date()), str(max(v).date()), len(v)) for k, v in by_venue.items()}, flush=True)
    proxy = attach_short_eligibility(build_proxy_panel(panel), by_venue)
    lagged = attach_short_eligibility(build_proxy_panel(panel), by_venue, lag_one=True)
    proxy["date"] = pd.to_datetime(proxy["date"])
    lagged["date"] = pd.to_datetime(lagged["date"])
    days = calendar[start:len(calendar) - 2]       # decisions whose exit week is matured
    print(f"history decision weeks: {len(days)} {days[0].date()}..{days[-1].date()}", flush=True)

    b0 = load_fused("B0")
    cs = load_fused("CS")
    lg = b0.rename(columns={"score": "score_long"})[["date", "symbol", "score_long"]]
    sh_cs = cs.rename(columns={"score": "score_short"})[["date", "symbol", "score_short"]]
    sh_b0 = b0.rename(columns={"score": "score_short"})[["date", "symbol", "score_short"]]
    lg_cs = cs.rename(columns={"score": "score_long"})[["date", "symbol", "score_long"]]

    def merge(base, long_frame, short_frame):
        m = long_frame.merge(short_frame, on=["date", "symbol"], validate="one_to_one")
        return base.merge(m, on=["date", "symbol"], how="left", validate="one_to_one")

    cells = {"AB": merge(proxy, lg, sh_cs), "B0/B0": merge(proxy, lg, sh_b0),
             "CS/CS": merge(proxy, lg_cs, sh_cs)}
    lag_ab = merge(lagged, lg, sh_cs)
    lag_b0 = merge(lagged, lg, sh_b0)

    report, weekly, years = {}, [], []
    for book in ("LS50", "S10", "L20"):
        nets = {}
        for name, frame in cells.items():
            wk, events = replay(frame, days, BOOKS[book], cost_bps=10.0)
            nets[name] = wk.set_index("date").net.reindex(days)
            if book in ("LS50", "S10"):
                st, _ = replay(frame, days, BOOKS[book], cost_bps=30.0)
                nets[name + "@30"] = st.set_index("date").net.reindex(days)
            years.extend(yearly_table(wk.net, wk.exit_week, book, name, control_id="B0",
                                      phase="history", cost_scenario="10bps",
                                      seed_or_ensemble="3seed"))
        net = pd.DataFrame(nets)
        cell_report = {}
        for cand in ("AB", "CS/CS"):
            diff = net[cand].to_numpy() - net["B0/B0"].to_numpy()
            stats = paired_stats(net[cand].to_numpy(), net["B0/B0"].to_numpy(),
                                 dates=list(net.index), label=f"history|{book}|{cand}")
            stress = (net[cand + "@30"].mean() - net["B0/B0@30"].mean()) * 1e4 \
                if cand + "@30" in net else None
            cell_report[cand] = dict(
                paired=stats, perf=perf_summary(net[cand].to_numpy()),
                perf_b0=perf_summary(net["B0/B0"].to_numpy()),
                halves_bps=[float(h.mean() * 1e4) for h in np.array_split(diff, 2)],
                stress30_delta_bps=stress,
                by_year_bps=stats.get("by_year_bps"))
        # lagged-list stress for the short-dependent accounts
        if book in ("S10", "LS50"):
            for cand, frame_lag in (("AB", lag_ab),):
                wk, _ = replay(frame_lag, days, BOOKS[book], cost_bps=10.0)
                wk0, _ = replay(lag_b0, days, BOOKS[book], cost_bps=10.0)
                cell_report["lagged_list_" + cand] = dict(
                    mean_delta_bps=float((wk.net.mean() - wk0.net.mean()) * 1e4),
                    perf=perf_summary(wk.net.to_numpy()))
        report[book] = cell_report
        for name in cells:
            weekly.append(pd.DataFrame(dict(book=book, cell=name, date=net.index,
                                            net=net[name].to_numpy())))
        print(f"== {book}", flush=True)
        for cand in ("AB", "CS/CS"):
            c = cell_report[cand]
            stress = c['stress30_delta_bps']
            stress_text = "n/a" if stress is None else f"{stress:+.1f}"
            print(f"   {cand}: delta={c['paired']['mean_bps']:+.1f}bp t={c['paired']['nw_t']:+.2f} "
                  f"halves={[round(h,1) for h in c['halves_bps']]} total={c['perf']['total']*100:+.1f}% "
                  f"sharpe={c['perf']['sharpe']:.2f} mdd={c['perf']['max_drawdown']*100:.1f}% "
                  f"stress30Δ={stress_text}", flush=True)
    pd.concat(weekly, ignore_index=True).to_parquet(R / "eval" / "history_weekly.parquet", index=False)
    pd.DataFrame(years).to_csv(R / "eval" / "history_yearly.csv", index=False)
    write_json(R / "eval" / "history_comparisons.json", dict(
        first_anchor=str(first.date()), last_scored_anchor=str(days[-1].date()),
        n_weeks=int(len(days)), cost="10bps main, 30bps stress, borrow 8%/yr",
        fusion="locked 3-seed fused scores, no re-selection",
        books=report))
    print("history recheck ->", R / "eval" / "history_comparisons.json")


if __name__ == "__main__":
    main()
