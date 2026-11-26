"""Route combination for the CS arm (runbook §7.1.3/§7.2).

CS improves only the short account, so the deployable book keeps the matched
B0 long leg and routes the short leg to CS.  Every cell is replayed on the
same proxy panel, calendar and seed windows: B0/B0 (control), AB = B0 long +
CS short (candidate), CS/B0 (CS long + B0 short), CS/CS (CS alone).  Three
seeds are fused per parent BEFORE routing (same seeds both legs).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_weekly_architecture import (BOOKS, DEV_CUT, DEV_YEAR, attach_short_eligibility,
                                      build_proxy_panel, evaluation_dates, load_scores,
                                      perf_summary, read_short_snapshots, replay,
                                      replay_dates, zscore)
from r1111_common import paired_stats, write_json

R = ROOT / "outputs/weekly_architecture_v1"
WINDOWS = [[2, 3, 4], [1, 2, 3], [5, 6, 7]]
SEEDS = (42, 43, 44)


def fused(arm):
    return load_scores([R / "runs" / f"{arm}_s{s}" for s in SEEDS], WINDOWS, R / "dev_data")


def main():
    out = R / "eval" / "route_B0long_CSshort_3seed"
    out.mkdir(parents=True, exist_ok=True)
    b0 = fused("B0")
    cs = fused("CS")
    for frame, name in ((b0, "B0"), (cs, "CS")):
        assert not frame.duplicated(["date", "symbol"]).any(), name
    by_venue = read_short_snapshots(DEV_CUT)
    panel = pd.read_parquet(R / "dev_data" / "weekly.parquet")
    proxy = attach_short_eligibility(build_proxy_panel(panel), by_venue)
    proxy["date"] = pd.to_datetime(proxy["date"])
    days = pd.DatetimeIndex(sorted(replay_dates(evaluation_dates(R / "dev_data"))))
    dev_days = pd.DatetimeIndex([d for d in days if d.year == DEV_YEAR])

    lg = b0.rename(columns={"score": "score_long"})[["date", "symbol", "score_long"]]
    sh_cs = cs.rename(columns={"score": "score_short"})[["date", "symbol", "score_short"]]
    sh_b0 = b0.rename(columns={"score": "score_short"})[["date", "symbol", "score_short"]]
    lg_cs = cs.rename(columns={"score": "score_long"})[["date", "symbol", "score_long"]]

    def frame(long_frame, short_frame):
        m = long_frame.merge(short_frame, on=["date", "symbol"], validate="one_to_one")
        return proxy.merge(m, on=["date", "symbol"], how="left", validate="one_to_one")

    cells = {"AB": frame(lg, sh_cs),           # B0 long + CS short (deployment)
             "B0/B0": frame(lg, sh_b0),        # control
             "CS/B0": frame(lg_cs, sh_b0),     # CS long + B0 short
             "CS/CS": frame(lg_cs, sh_cs)}     # CS alone
    for name, f in cells.items():
        n = int(np.isfinite(f.score_long).sum())
        print(f"{name}: finite long scores {n}", flush=True)

    report, weekly = {}, []
    for book in ("LS50", "S10", "L20"):
        nets = {}
        for name, f in cells.items():
            wk, _ = replay(f, days, BOOKS[book], cost_bps=10.0)
            nets[name] = wk.set_index("date").net.reindex(days)
            if book in ("LS50", "S10"):
                stress, _ = replay(f, days, BOOKS[book], cost_bps=30.0)
                nets[name + "@30"] = stress.set_index("date").net.reindex(days)
        net = pd.DataFrame(nets)
        dev = net[net.index.isin(dev_days)]
        comparison = {}
        for cand in ("AB", "CS/B0", "CS/CS"):
            diff = dev[cand].to_numpy() - dev["B0/B0"].to_numpy()
            stats = paired_stats(dev[cand].to_numpy(), dev["B0/B0"].to_numpy(),
                                 dates=list(dev.index), label=f"route|{book}|{cand}-B0")
            halves = [float(h.mean() * 1e4) for h in np.array_split(diff, 2)]
            perf = perf_summary(dev[cand].to_numpy())
            ctrl_perf = perf_summary(dev["B0/B0"].to_numpy())
            stress = (dev[f"{cand}@30"].mean() - dev["B0/B0@30"].mean()) * 1e4 \
                if f"{cand}@30" in dev else None
            comparison[cand] = dict(
                paired=stats, half_means_bps=halves, perf=perf, perf_b0=ctrl_perf,
                mdd_delta=perf["max_drawdown"] - ctrl_perf["max_drawdown"],
                stress30_delta_bps=stress,
                gate=dict(mean_ge_5=bool(stats["mean_bps"] >= 5.0),
                          halves_positive=bool(halves[0] > 0 and halves[1] > 0),
                          mdd_within_2pp=bool(perf["max_drawdown"] <= ctrl_perf["max_drawdown"] + .02),
                          drop_max_positive=bool(stats.get("drop_max_week_bps", np.nan) > 0),
                          stress30_nonneg=bool(stress is not None and stress >= 0)))
            comparison[cand]["gate"]["passed"] = all(comparison[cand]["gate"].values())
        # AB vs the stronger single-leg parent on this account: CS/CS and CS/B0
        for parent in ("CS/CS", "CS/B0"):
            diff = dev["AB"].to_numpy() - dev[parent].to_numpy()
            comparison[f"AB-{parent}"] = dict(
                mean_bps=float(diff.mean() * 1e4),
                nw_t=float(paired_stats(dev["AB"].to_numpy(), dev[parent].to_numpy(),
                                        label=f"{parent}")["nw_t"]),
                half_means_bps=[float(h.mean() * 1e4) for h in np.array_split(diff, 2)])
        report[book] = dict(cells=comparison,
                            n_weeks=int(len(dev)),
                            b0_perf=perf_summary(dev["B0/B0"].to_numpy()))
        for name in cells:
            weekly.append(pd.DataFrame(dict(book=book, cell=name, date=dev.index,
                                            net=dev[name].to_numpy())))
        print(f"== {book}: " + " | ".join(
            f"{c} {comparison[c]['paired']['mean_bps']:+.1f}bp t={comparison[c]['paired']['nw_t']:+.2f} "
            f"gate={comparison[c]['gate']['passed']}" for c in ("AB", "CS/B0", "CS/CS")), flush=True)
    pd.concat(weekly, ignore_index=True).to_parquet(out / "route_weekly.parquet", index=False)
    write_json(out / "route_report.json", dict(
        route="long leg B0 3-seed fused, short leg CS 3-seed fused",
        seeds=list(SEEDS), windows=WINDOWS, cost="10bps main / 30bps stress, borrow 8%/yr",
        phase="dev 2020 decision weeks (books run from 2018)", books=report))
    print("route report ->", out / "route_report.json")


if __name__ == "__main__":
    main()
