"""Train multiscale stock encoders on the original 580 stocks and evaluate each side."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import pure_sleeve_study as pure
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
QUOTES = ROOT / "data/akshare_580_daily/daily_hfq/daily.parquet"
LABELS = ROOT / "outputs/dataset_v2/snapshots/BQ_F0_r2/labels.parquet"
RANKS = ROOT / "outputs/rank_ensemble_v1/PAIR_REPLACE"
PAIR43 = ROOT / "docs/evidence/20261204_pure_pair43/weeks.parquet"
CUTOFF = pd.Timestamp("2018-01-01", tz="Asia/Shanghai")
WINDOW = 32
SCALES = (2, 4, 8)
MODELS = ("DENSE_HUBER", "DENSE_LIST", "CONV_HUBER", "CONV_LIST")
POLICIES = ("TILT", "HALF", "DIRECT")
RULES = tuple(m + "_" + p for m in MODELS for p in POLICIES)
SEEDS = (42, 43)
STEPS = 360
SAVE_EVERY = 60


def input_channels(close, opened, high, low, volume, amount):
    close = close.where(volume.gt(0) & close.gt(0))
    opened = opened.where(close.notna() & opened.gt(0))
    daily = close.pct_change(fill_method=None)
    relvolume = np.log(volume.where(volume.gt(0)) / volume.where(volume.gt(0)).rolling(20, min_periods=10).median())
    liquid = amount.where(close.notna() & amount.gt(0)).rank(axis=1, pct=True) * 2 - 1
    return np.stack([100 * daily, 100 * (opened / close.shift() - 1), 100 * (close / opened - 1),
                     100 * (high / low.where(low.gt(0)) - 1), relvolume, liquid], axis=-1)


def build():
    f = pd.read_parquet(QUOTES, columns=["date", "symbol", "open", "high", "low", "close", "volume", "amount"],
                        filters=[("date", "<=", pd.Timestamp("2026-10-09"))])
    f = f[f.volume.gt(0)]
    columns = [f.pivot(index="date", columns="symbol", values=k).sort_index()
               for k in ("close", "open", "high", "low", "volume", "amount")]
    dates, names = columns[0].index, columns[0].columns
    assert len(names) == 580
    x = input_channels(*columns)
    train = x[dates < CUTOFF.tz_localize(None)]
    lo, med, hi = np.nanpercentile(train.reshape(-1, x.shape[-1]), [25, 50, 75], axis=0)
    x = np.clip((x - med) / np.maximum(hi - lo, .05), -6, 6)
    observed = np.isfinite(x).all(-1)
    x = np.concatenate([np.where(np.isfinite(x), x, 0.), observed[..., None]], axis=-1).astype("float32")
    f = pd.read_parquet(LABELS, columns=["date", "symbol", "valid", "ret", "entry_at", "exit_at", "label_available_at"])
    mask = f.valid & f.entry_at.lt(f.exit_at) & f.exit_at.le(f.label_available_at) & f.label_available_at.lt(CUTOFF)
    g = f[mask]
    labels = (g.pivot(index="date", columns="symbol", values="ret").reindex(columns=names))
    pos = dates.searchsorted(labels.index, side="right") - 1
    dates_good = (pos >= WINDOW-1)
    labels = labels.iloc[dates_good]
    pos = pos[dates_good]
    y = 100 * np.expm1(labels.to_numpy())
    liq = columns[-1].rolling(5, min_periods=3).sum().rank(axis=1, pct=True).to_numpy()
    path = OUT / "panel.npz"

    def write(temp):
        with temp.open("wb") as handle:
            np.savez_compressed(handle, x=x, names=np.array(names, dtype="U16"), dates=dates.to_numpy(),
                                y=y.astype("float32"), position=pos, liquidity=liq[pos].astype("float32"))

    save(path, write)
    pure.dump(OUT / "data.json", dict(sha=sha(path), session_days=len(dates), symbols=len(names),
                                    label_dates=len(labels), label_rows=int(labels.notna().sum().sum()),
                                    first=str(labels.index.min().date()), last=str(labels.index.max().date()),
                                    latest_label_clock=g.label_available_at.max().isoformat()))


def get_panel():
    path = OUT / "panel.npz"
    assert sha(path) == pure.read(OUT / "data.json")["sha"]
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


class CausalConv(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)

    def forward(self, x):
        return x + F.gelu(self.conv(F.pad(x, (self.pad, 0))))


class DailyBackbone(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.architecture = architecture
        width = 24
        self.patch = nn.Linear(4 * 7, width)
        self.positions = nn.Parameter(torch.zeros(8, width))
        if architecture == "CONV":
            self.temporal = nn.ModuleList(nn.Sequential(CausalConv(width, 1), CausalConv(width, max(1, k//4))) for k in SCALES)
            self.outputs = nn.ModuleList(nn.Linear(width, 2) for _ in SCALES)
        else:
            self.temporal = nn.ModuleList(nn.Sequential(nn.Flatten(1), nn.Linear(k*width, width), nn.GELU(),
                                                        nn.Linear(width, width), nn.GELU()) for k in SCALES)
            self.outputs = nn.ModuleList(nn.Linear(width, 2) for _ in SCALES)

    def forward(self, x):
        z = F.gelu(self.patch(x.reshape(len(x), 8, 28))) + self.positions
        pieces = []
        for k, temporal, out in zip(SCALES, self.temporal, self.outputs):
            recent = z[:, -k:]
            mix = temporal(recent.transpose(1, 2))[..., -1] if self.architecture == "CONV" else temporal(recent)
            estimates = out(mix)
            # A signed expected return and a positive expected adverse excess in each horizon.
            pieces.append(torch.stack([estimates[:, 0], F.softplus(estimates[:, 1])], dim=-1) / len(SCALES))
        return torch.stack(pieces, dim=1)


def training_examples(d, side):
    sign = 1 if side == "L" else -1
    y = np.clip(d["y"] * sign, -40, 40)
    allowed = np.isfinite(y)
    if side == "S":
        allowed &= d["liquidity"] > .60
    examples = []
    offsets = np.arange(1-WINDOW, 1)
    for i, day in enumerate(d["position"]):
        known = d["x"][day + offsets, :, -1].mean(0) >= .75
        names = np.flatnonzero(allowed[i] & known & d["x"][day, :, -1].astype(bool))
        if len(names) >= 48:
            observed = y[i, names]
            examples.append((day, names, observed, observed.mean()))
    assert len(examples) > 450
    return examples


def loss_for(parts, y, center, mode):
    expected, excess = parts.sum(2).unbind(-1)
    tail = F.relu(-y - 5.)
    loss = F.huber_loss(expected, y-center, delta=3.) + .35*F.huber_loss(excess, tail, delta=2.5)
    if mode == "LIST":
        realized = y - .5*tail
        target = F.softmax((realized.clamp(-18., 18.))/2.5, dim=1)
        forecast = F.log_softmax((expected-.5*excess)/2.5, dim=1)
        loss = loss - 2.*(target*forecast).sum(1).mean()
    return loss


def training_step(net, optimizer, examples, d, style, seed, step):
    rng = np.random.default_rng(seed*10000+step)
    samples = [examples[i] for i in rng.integers(len(examples), size=4)]
    pairs = [rng.choice(len(a[1]), size=48, replace=False) for a in samples]
    offsets = np.arange(1-WINDOW, 1)
    features = [d["x"][(t+offsets)[:, None], names[ix]].transpose(1, 0, 2)
                for (t, names, _, _), ix in zip(samples, pairs)]
    x = torch.from_numpy(np.concatenate(features))
    y = torch.from_numpy(np.stack([a[2][ix] for a, ix in zip(samples, pairs)]))
    center = torch.tensor([a[3] for a in samples], dtype=y.dtype)[:, None]
    loss = loss_for(net(x).reshape(4, 48, len(SCALES), 2), y, center, style)
    assert torch.isfinite(loss)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 2.)
    optimizer.step()
    return float(loss.detach())


def train(key):
    side, arch, objective, seed = key.split("_")
    seed = int(seed)
    d = get_panel()
    cases = training_examples(d, side)
    torch.manual_seed(seed)
    net = DailyBackbone(arch)
    opt = torch.optim.AdamW(net.parameters(), lr=.0014, weight_decay=.02)
    path = OUT / (key + ".pt")
    start = 0
    if path.exists():
        state = torch.load(path, weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
    for step in range(start, STEPS):
        loss = training_step(net, opt, cases, d, objective, seed, step)
        if (step+1) % SAVE_EVERY == 0:
            save(path, lambda p: torch.save(dict(net=net.state_dict(), optimizer=opt.state_dict(), step=step+1), p))
            print(key, step+1, loss, flush=True)
    pure.dump(OUT/(key+".json"), dict(weights=sha(path), weeks=len(cases), steps=STEPS,
                                    training_candidates=sum(len(a[1]) for a in cases),
                                    parameters=sum(p.numel() for p in net.parameters())))


def infer(d, days, side, keys):
    date_index = pd.DatetimeIndex(d["dates"])
    positions = date_index.searchsorted(days, side="right") - 1
    assert min(positions) >= WINDOW-1 and (days-date_index[positions]).days.max() <= 10
    out = {}
    offsets = np.arange(1-WINDOW, 1)
    meta = pure.read(OUT/"fit.json")
    nets = {}
    for k in keys:
        nets[k] = []
        for seed in SEEDS:
            name = f"{side}_{k}_{seed}"
            ck = OUT/(name+".pt")
            assert sha(ck) == meta[name]["weights"]
            net = DailyBackbone(k.split("_")[0]).eval()
            net.load_state_dict(torch.load(ck, weights_only=True)["net"])
            nets[k].append(net)
    with torch.inference_mode():
        for day, i in zip(days, positions):
            arr = torch.from_numpy(d["x"][i+offsets].transpose(1, 0, 2).copy())
            ok = (arr[:, :, -1].mean(1) >= .75) & arr[:, -1, -1].bool()
            names = d["names"][ok.numpy()]
            out[day] = {}
            for k, models in nets.items():
                parts = torch.stack([m(arr[ok]) for m in models]).mean(0).numpy()
                contributions = parts[:, :, 0]-.5*parts[:, :, 1]
                out[day][k] = pd.DataFrame(contributions, index=names, columns=["days8", "days16", "days32"])
    return out


def long_reference(phase, days, frame, schedule):
    f = pd.read_parquet(RANKS/phase/"ranks.parquet",
                        columns=["date","symbol","rank_43"], filters=[("mode","=","full"),("side","=","long"),("long_n","=",0)])
    rows = f.sort_values(["date","rank_43","symbol"]).groupby("date").head(20)
    plans = {d:{(1,s):.05 for s in g.symbol} for d,g in rows.groupby("date") if d in days}
    ref = study.ledger(OUT, phase, "L", frame, schedule, plans)
    previous = pd.read_parquet(PAIR43, filters=[("phase","=",phase),("ranking","=","rank_43")]).set_index(["fee","date"])
    observed = ref[0].set_index(["fee","date"]).net
    np.testing.assert_allclose(observed, previous.loc[observed.index,"net"], rtol=0, atol=1e-12)
    return ref


def choose(policy, base, scores, pool, cap):
    if policy == "TILT":
        w = base.copy()
        q = scores.reindex(base.index).dropna()
        if len(q) > 1:
            rank = (q.rank() - 1) / (len(q) - 1) * 2 - 1
            z = base.loc[q.index] * (1 + .5 * rank)
            w.loc[q.index] = z * base.loc[q.index].sum() / z.sum()
        return w
    selected = scores.reindex(sorted(pool)).dropna().sort_values(ascending=False, kind="stable").head(cap)
    proposed = pd.Series(base.sum()/cap, index=selected.index, dtype=float)
    return proposed if policy == "DIRECT" else base.add(proposed, fill_value=0.) * .5


def evaluate(phase):
    rules = pure.requested(OUT, phase, RULES)
    short = pure.incumbent(phase, "S")
    days = pd.DatetimeIndex(short[0].date.unique()).sort_values()
    frame, schedule, candidates = study.phase_inputs(phase, pd.Series(0., index=days))
    ref = {"L": long_reference(phase, days, frame, schedule), "S": short}
    accounts = {s:[v] for s,v in ref.items()}
    trace = []
    if any(rules.values()):
        data = get_panel()
        for s, names in rules.items():
            if not names:
                continue
            sign, cap, word = (1,20,"long") if s=="L" else (-1,10,"short")
            weight = {d:g.set_index("symbol").desired for d,g in ref[s][1].groupby("date")}
            decoded = {n:n.rsplit("_", 1) for n in names}
            predictions = infer(data, days, s, sorted({v[0] for v in decoded.values()}))
            for rule, (k, policy) in decoded.items():
                orders = {}
                for day in days:
                    original = weight.get(day, pd.Series(dtype=float))
                    parts = predictions[day][k]
                    score = parts.sum(1)
                    w = choose(policy, original, score, candidates.get((day,word), []), cap)
                    assert (w >= 0).all() and w.sum() <= original.sum()+1e-12
                    orders[day] = {(sign,n):v for n,v in w.items() if v>0}
                    for n,v in w.items():
                        if v>0:
                            subs = parts.loc[n].tolist() if n in parts.index else [np.nan]*len(SCALES)
                            trace.append((day,s,rule,n,original.get(n,0.),v,*subs))
                accounts[s].append(study.ledger(OUT, phase, s+"_"+rule, frame, schedule, orders))
    save(OUT/(phase+"_contributions.parquet"), lambda p:pd.DataFrame(trace, columns=[
        "date","side","arm","symbol","base_weight","weight","days8","days16","days32"]).to_parquet(p,index=False))
    pure.finish(OUT, phase, accounts)


def preflight():
    torch.manual_seed(42)
    passed = []
    for k in MODELS:
        arch, objective = k.split("_")
        net = DailyBackbone(arch)
        opt = torch.optim.AdamW(net.parameters(), lr=.0014)
        x, y = torch.randn(24, WINDOW, 7), torch.randn(2, 12)
        parts = net(x).reshape(2,12,3,2)
        l = loss_for(parts,y,y.mean(1,keepdim=True),objective)
        l.backward()
        opt.step()
        path = OUT/"resume_smoke.pt"
        save(path,lambda p:torch.save(dict(net=net.state_dict(),opt=opt.state_dict()),p))
        state = torch.load(path,weights_only=True)
        twin = DailyBackbone(arch)
        twin.load_state_dict(state["net"])
        twinopt = torch.optim.AdamW(twin.parameters(),lr=.0014)
        twinopt.load_state_dict(state["opt"])
        for model, optimizer in ((net,opt),(twin,twinopt)):
            optimizer.zero_grad()
            loss_for(model(x).reshape(2,12,3,2),y,y.mean(1,keepdim=True),objective).backward()
            optimizer.step()
        torch.testing.assert_close(net(x),twin(x),atol=0,rtol=0)
        # The 8-day branch must never use older data.
        changed=x.clone()
        changed[:,:24]+=15
        torch.testing.assert_close(net(x)[:,0],net(changed)[:,0],atol=0,rtol=0)
        passed.append(k)
    pure.dump(OUT/"ready.json",dict(modes=passed,checkpoint_resume_exact=True,short_window_isolated=True))


def keys():
    return [f"{s}_{k}_{n}" for s in ("L","S") for k in MODELS for n in SEEDS]


def publish():
    configs = [ROOT/"scripts"/n for n in ("pure_sleeve_study.py","run_cross_rank_expert.py")]
    configs.append(ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py")
    files = [QUOTES,LABELS,PAIR43,*pure.inputs(),*[RANKS/p/"ranks.parquet" for p in ("validation","test")]]
    steps = {"preflight":["ready.json"],"build":["data.json","panel.npz"]}
    steps.update({k:[k+".pt",k+".json"] for k in keys()})
    steps.update(lock=["fit.json"],validation=["selection.json","validation_contributions.parquet"],
                 history=["complete.json","test_metrics.csv"])
    study.publish("pure_daily_backbone","a001",Path(__file__),ROOT/"docs/research_20261204_pure_daily_backbone_protocol.md",
                  configs,files,steps,prerequisite="pair43_extension_a001_replay")


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    action = sys.argv[1]
    if action in ("preflight","build","publish"):
        {"preflight":preflight,"build":build,"publish":publish}[action]()
    elif action == "lock":
        pure.dump(OUT/"fit.json",{k:pure.read(OUT/(k+".json")) for k in keys()})
    elif action in ("validation","history"):
        evaluate("validation" if action=="validation" else "test")
    else:
        train(action)

