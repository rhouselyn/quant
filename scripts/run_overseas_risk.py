"""Test if US option-implied risk changes the payoff of domestic breadth."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import run_breadth_payoffs as breadth
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
RAW = ROOT / "outputs/overseas_risk_inputs_v1"
SERIES = ("VIX", "VVIX", "OVX")
MODELS = ("LOCAL", "GLOBAL", "ADD", "STATE")


def dump(name, obj):
    save(OUT / name, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8"))


def fetch():
    import requests
    RAW.mkdir(parents=True, exist_ok=True)
    record = RAW / "sources.json"
    if record.exists():
        for item in json.loads(record.read_text())["files"]:
            assert sha(RAW / item["name"]) == item["sha256"]
        return
    items = []
    for name in SERIES:
        url = f"https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv"
        path = RAW / (name + ".csv")
        if not path.exists():
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            assert response.content.startswith(b"DATE,")
            save(path, lambda p: p.write_bytes(response.content))
        f = read_series(name)
        assert f.index.min().year <= 2009 and f.index.max() >= pd.Timestamp("2026-10-08")
        items.append(dict(name=path.name, url=url, sha256=sha(path), rows=len(f),
                          first=str(f.index.min().date()), last=str(f.index.max().date())))
    save(record, lambda p: p.write_text(json.dumps(dict(files=items, recorded=datetime.now(timezone.utc).isoformat()),
                                                   indent=2), encoding="utf8"))


def read_series(name):
    f = pd.read_csv(RAW / (name + ".csv"))
    dates = pd.to_datetime(f.DATE, format="%m/%d/%Y")
    values = pd.to_numeric(f["CLOSE" if name == "VIX" else name], errors="coerce")
    s = pd.Series(values.to_numpy(), index=dates).dropna().sort_index()
    assert s.index.is_unique and (s > 0).all()
    return s


def external(days):
    frames, origins = [], {}
    cutoff = days - pd.Timedelta(days=1)
    for name in SERIES:
        s = np.log(read_series(name))
        f = pd.DataFrame({name: s, name + "_change": s.diff(5),
                          name + "_relative": s - s.rolling(63, min_periods=63).median()})
        idx = f.index.get_indexer(cutoff, method="pad", tolerance=pd.Timedelta(days=6))
        valid = idx >= 0
        a = f.iloc[np.maximum(idx, 0)].set_axis(days)
        a.loc[~valid] = np.nan
        origins[name] = pd.Series(f.index[np.maximum(idx, 0)], index=days).where(valid)
        assert (origins[name][valid] < days[valid]).all()
        frames.append(a)
    return pd.concat(frames, axis=1), pd.DataFrame(origins)


def matrix(local, foreign, scale, mode):
    frame = local if mode == "LOCAL" else (foreign if mode == "GLOBAL" else local.join(foreign))
    x = breadth.design(frame, scale)
    if mode == "STATE":
        risk = x[:, frame.columns.get_loc("VIX_relative")]
        x = torch.cat((x, x[:, :len(local.columns)] * risk[:, None]), dim=1)
    return x


def scaling(f):
    lo, med, hi = np.percentile(f, [25, 50, 75], axis=0)
    return dict(median=med.tolist(), scale=np.maximum(hi - lo, 1e-6).tolist())


def preflight():
    for i in json.loads((RAW / "sources.json").read_text())["files"]:
        assert sha(RAW / i["name"]) == i["sha256"]
    days = pd.date_range("2016-03-01", periods=8)
    a, dates = external(days)
    pd.testing.assert_frame_equal(a.iloc[:5], external(days[:5])[0])
    assert dates.notna().all().all()
    local = pd.DataFrame({"local": np.arange(len(days))}, index=days)
    for m in MODELS:
        f = local if m == "LOCAL" else (a if m == "GLOBAL" else local.join(a))
        x = matrix(local, a, scaling(f), m)
        y = torch.ones((len(x), 4, 3)) * .3
        first = breadth.train_net(x,y,"MEAN",OUT / f"smoke_{m}.pt",7)
        resume = OUT / f"resume_{m}.pt"
        breadth.train_net(x,y,"MEAN",resume,3)
        second = breadth.train_net(x,y,"MEAN",resume,7)
        assert all(torch.equal(v,second.state_dict()[k]) for k,v in first.state_dict().items())
    dump("ready.json", dict(prior_us_session=True, stages=list(MODELS), resume=True))


def train():
    local, _, y = breadth.panel(breadth.daily(end="2017-12-31"), True)
    f, _ = external(local.index)
    use = local.notna().all(axis=1) & f.notna().all(axis=1) & np.isfinite(y).all(axis=(1,2))
    local, f, y = local[use], f[use], torch.tensor(y[use], dtype=torch.float32)
    assert len(local) > 1700
    fit = {}
    for mode in MODELS:
        joined = local if mode == "LOCAL" else (f if mode == "GLOBAL" else local.join(f))
        scale = scaling(joined)
        x = matrix(local, f, scale, mode)
        path = OUT / (mode + ".pt")
        breadth.train_net(x, y, "MEAN", path, 200)
        fit[mode] = dict(scaling=scale, features=list(joined), columns=x.shape[1], sha256=sha(path))
    dump("fit.json", dict(models=fit, dates=len(local), first=str(local.index[0].date()), last=str(local.index[-1].date())))


def evaluate(phase):
    signal = study.calendar(phase)
    arms = (["BASE", *MODELS] if phase == "validation" else study.phase_arms(OUT, phase, MODELS))
    frame, schedule, original, experts = prior.baskets(phase, signal)
    orders = {arm: {} for arm in arms}
    for day, z in signal.items():
        side, cap, sign = ("long", 20, 1) if z > 0 else ("short", 10, -1)
        orders["BASE"][day] = {} if pd.isna(z) else {(sign,s): 1/cap for s in original.get((day,side),[])[:cap]}
    records = []
    if len(arms) > 1:
        f, groups, _ = breadth.panel(breadth.daily(signal.index.min()-pd.Timedelta(days=120),signal.index.max()), False)
        idx = f.index.get_indexer(signal.index, method="pad")
        assert (idx >= 0).all()
        local, groups = f.iloc[idx].set_axis(signal.index), groups.iloc[idx].set_axis(signal.index)
        foreign, origins = external(signal.index)
        fit = json.loads((OUT / "fit.json").read_text())["models"]
        days = frame.groupby("date").borrow_days.first()
        for mode in arms[1:]:
            m = fit[mode]
            x = matrix(local, foreign, m["scaling"], mode)
            path = OUT / (mode + ".pt")
            assert sha(path) == m["sha256"]
            net = nn.Linear(m["columns"],4)
            net.load_state_dict(torch.load(path, weights_only=True)["net"])
            with torch.no_grad():
                pred = net(x).numpy().astype(float) / 100
            for i, day in enumerate(signal.index):
                values, holdings = {}, {}
                for side, cap, sign in (("long",20,1),("short",10,-1)):
                    names = experts[day, side]
                    k = groups.loc[day].reindex(names).fillna(-1).to_numpy(int)
                    r = np.where(k >= 0, pred[i, np.maximum(k,0)], pred[i].mean())
                    values[side] = (sign * r.sum() - (len(names)*.0835*days[day]/365 if sign < 0 else 0)) / cap
                    holdings[side] = {(sign,s): 1/cap for s in names}
                selected = "long" if values["long"] >= values["short"] else "short"
                orders[mode][day] = holdings[selected]
                records.append(dict(date=day,model=mode,side=selected,**values,**origins.loc[day].to_dict()))
    save(OUT / f"{phase}_forecasts.csv", lambda p: pd.DataFrame(records).to_csv(p,index=False))
    pairs = [study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a: breadth.better(t,a,"BASE"),lambda t,a: breadth.better(t,a,"BASE"))


def publish(attempt):
    src = ROOT / "outputs/breadth_payoffs_v1/a003/source"
    paths = [RAW / "sources.json", *(RAW / (name + ".csv") for name in SERIES), breadth.DAILY, prior.M6,
             *(prior.PAIR / p / "full_L20.parquet" for p in ("validation","test"))]
    study.publish("overseas_risk",attempt,Path(__file__),ROOT / "docs/research_20261203_overseas_risk_protocol.md",
                  [src / n for n in ("run_breadth_payoffs.py","run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")],
                  paths,{"preflight":["ready.json"],"train":["fit.json", *(m+".pt" for m in MODELS)],
                         "validation":["selection.json","validation_metrics.csv"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite="side_experts_a001_history")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"fetch":fetch,"train":train,"validation":lambda:evaluate("validation"),
         "history":lambda:evaluate("test")}[sys.argv[1]]()
