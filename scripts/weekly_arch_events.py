"""Emit trade_events / weekly_paired for the promoted route (dev + history)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from eval_weekly_architecture import (BOOKS, DEV_CUT, attach_short_eligibility, build_proxy_panel,
                                      evaluation_dates, load_scores, read_short_snapshots, replay,
                                      replay_dates)
R = ROOT / "outputs/weekly_architecture_v1"
W = [[2,3,4],[1,2,3],[5,6,7]]

def fused(arm, prefix="runs"):
    return load_scores([R/prefix/f"{arm}_s{s}" for s in (42,43,44)], W, R/"dev_data")

def frame(proxy, long_s, short_s):
    lg = long_s.rename(columns={"score":"score_long"})[["date","symbol","score_long"]]
    sh = short_s.rename(columns={"score":"score_short"})[["date","symbol","score_short"]]
    return proxy.merge(lg.merge(sh, on=["date","symbol"], validate="one_to_one"),
                       on=["date","symbol"], how="left", validate="one_to_one")

# dev
b0, cs = fused("B0"), fused("CS")
panel = pd.read_parquet(R/"dev_data/weekly.parquet")
proxy = attach_short_eligibility(build_proxy_panel(panel), read_short_snapshots(DEV_CUT))
proxy["date"] = pd.to_datetime(proxy["date"])
days = pd.DatetimeIndex(sorted(replay_dates(evaluation_dates(R/"dev_data"))))
out = R/"eval/route_B0long_CSshort_3seed"; out.mkdir(parents=True, exist_ok=True)
wk, ev = [], []
for cell, (l, s) in (("AB", (b0, cs)), ("B0/B0", (b0, b0))):
    f = frame(proxy, l, s)
    for book in ("LS50","S10","L20"):
        w, e = replay(f, days, BOOKS[book], cost_bps=10.0)
        wk.append(w.assign(cell=cell, book=book, cost_bps=10))
        ev.append(e.assign(cell=cell, book=book, cost_bps=10))
        if book in ("LS50","S10"):
            w, e = replay(f, days, BOOKS[book], cost_bps=30.0)
            wk.append(w.assign(cell=cell, book=book, cost_bps=30))
            ev.append(e.assign(cell=cell, book=book, cost_bps=30))
pd.concat(wk, ignore_index=True).to_parquet(out/"weekly_paired.parquet", index=False)
pd.concat(ev, ignore_index=True).to_parquet(out/"trade_events.parquet", index=False)
print("dev route events:", len(pd.concat(ev)), flush=True)

# history
hist = pd.read_parquet(R/"eval/history_weekly.parquet")
full = pd.read_parquet("data/sw_580_observed_features_2000_fri_path30/weekly.parquet")
full["date"] = pd.to_datetime(full["date"])
cal = pd.DatetimeIndex(sorted(full.date.unique()))
start = int(cal.get_loc(pd.Timestamp("2021-01-08")))
hdays = cal[start:len(cal)-2]
proxy2 = attach_short_eligibility(build_proxy_panel(full),
                                  read_short_snapshots(cal[-1] + pd.Timedelta(days=1)))
proxy2["date"] = pd.to_datetime(proxy2["date"])
def hist_fused(arm):
    frames = []
    for seed, win in zip((42,43,44), W):
        s = pd.read_parquet(R/"eval"/f"history_{arm}_s{seed}"/"history_scores.parquet")
        s["date"] = pd.to_datetime(s["date"])
        sub = s[s.epoch.isin(win)].copy()
        from eval_weekly_architecture import zscore
        sub["score"] = sub.groupby(["epoch","date"])["score"].transform(zscore)
        f = sub.groupby(["date","symbol"], as_index=False)["score"].mean()
        f["score"] = f.groupby("date")["score"].transform(zscore)
        frames.append(f)
    idx = [f.set_index(["date","symbol"]).score.sort_index() for f in frames]
    c = pd.concat(idx, axis=1).mean(axis=1).rename("score").reset_index()
    c["score"] = c.groupby("date")["score"].transform(zscore)
    return c
hb, hc = hist_fused("B0"), hist_fused("CS")
wk, ev = [], []
for cell, (l, s) in (("AB", (hb, hc)), ("B0/B0", (hb, hb))):
    f = frame(proxy2, l, s)
    for book in ("LS50","S10","L20"):
        w, e = replay(f, hdays, BOOKS[book], cost_bps=10.0)
        wk.append(w.assign(cell=cell, book=book, cost_bps=10))
        ev.append(e.assign(cell=cell, book=book, cost_bps=10))
hout = R/"eval/history_route"
hout.mkdir(parents=True, exist_ok=True)
pd.concat(wk, ignore_index=True).to_parquet(hout/"weekly_paired.parquet", index=False)
pd.concat(ev, ignore_index=True).to_parquet(hout/"trade_events.parquet", index=False)
print("history route events:", len(pd.concat(ev)), flush=True)
