"""Train the native IO curve model and run its matched and expanded books."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from io_native_data import DAYS, MONEYNESS, NAMES, candidate_data, chain_grid, features_and_pnl, surface_samples
from io_weekly_data import FEATURES
from io_weekly_fit import action_list, hedge, scale
from r1111_common import ROOT, sha256, write_json
from run_io_weekly import CAPITAL, COSTS, MULTIPLIER, TICK, TEMPLATES, es, replay, summarize

PARENT = ROOT / "outputs/io_weekly_v1"
OUT = ROOT / "outputs/io_native_v1"
Q = ["q10", "q50", "q90"]
LABELS = {"IO-only", "fixed_bull", "fixed_bear", "fixed_straddle", "stock", "cash_reserve", "fixed"}
ARMS = ("native_fixed", "native_grid_fixed", "native_grid_open")


class OptionModel(nn.Module):
    def __init__(self, nodes, context, attributes):
        super().__init__()
        self.projection = nn.Linear(nodes, 16)
        self.history = nn.GRU(16, 16, batch_first=True)
        self.market = nn.Sequential(nn.Linear(16 + context, 16), nn.Tanh())
        self.iv = nn.Linear(16, nodes // 2)
        self.direction = nn.Linear(16, 3)
        self.pnl = nn.Sequential(nn.Linear(16 + attributes, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, windows, features, candidates):
        _, hidden = self.history(self.projection(windows).tanh())
        market = self.market(torch.cat([hidden[0], features], dim=-1))
        q = self.direction(market)
        q = torch.stack([q[:, 1] - F.softplus(q[:, 0]), q[:, 1],
                         q[:, 1] + F.softplus(q[:, 2])], dim=-1)
        state = market[:, None, :].expand(-1, candidates.shape[1], -1)
        values = self.pnl(torch.cat([state, candidates], dim=-1)).squeeze(-1)
        return q, self.iv(market), values


def mask_normalize(values, train, shared=True):
    source = values[train]
    if shared:
        source = source.reshape(-1, source.shape[-1])
    center, width = scale(source)
    z = np.clip((values - center) / width, -8, 8)
    finite = np.isfinite(z)
    return np.concatenate([np.nan_to_num(z), finite], axis=-1), (center, width)


def scaled_target(values, train, common=False):
    source = values[train]
    location, unit = scale(source.ravel() if common else source)
    return (values - location) / unit, (location, unit)


def masked(loss, mask):
    by_date = (loss * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    return by_date.sum() / mask.any(-1).sum().clamp(min=1)


def learn(x, y, train, dest):
    torch.manual_seed(42)
    normalized = [mask_normalize(v, train) for v in x]
    tensors = [torch.tensor(v, dtype=torch.float32) for v, _ in normalized]
    ys = [scaled_target(v, train, common=i == 2) for i, v in enumerate(y)]
    labels = [torch.tensor(val[train], dtype=torch.float32) for val, _ in ys]
    mask = [val.isfinite() for val in labels]
    target = [val.nan_to_num() for val in labels]
    model = OptionModel(*[v.shape[-1] for v in tensors])
    opt = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.02)
    levels = torch.tensor([.1, .5, .9])
    sliced = [v[train] for v in tensors]
    for _ in range(160):
        opt.zero_grad()
        q, iv, pnl = model(*sliced)
        e = target[0] - q
        a = masked(torch.maximum(levels * e, (levels - 1) * e).mean(-1, keepdim=True), mask[0])
        b = masked(F.smooth_l1_loss(iv, target[1], reduction="none"), mask[1])
        c = masked(F.smooth_l1_loss(pnl, target[2], reduction="none"), mask[2])
        loss = (a + b + c) / 3
        loss.backward()
        opt.step()
    with torch.no_grad():
        forecasts = tuple(v.numpy() * unit + loc for v, (_, (loc, unit)) in
                          zip(model(*[t[dest] for t in tensors]), ys))
    valid = all(np.isfinite(v).all() for v in forecasts)
    if not valid or (np.diff(forecasts[0], axis=1) < 0).any():
        raise ValueError("invalid native predictions")
    return forecasts, dict(state=model.state_dict(), features=[stat for _, stat in normalized],
                           targets=[stat for _, stat in ys])


def train_native(weeks, arrays, out):
    input_public = np.c_[weeks[FEATURES].to_numpy(), arrays["candidates"][:, :4, -1]]
    train = (weeks.phase.eq("train") & weeks.mature).to_numpy()
    ids = np.flatnonzero(train)
    runs = {}
    for name, subset in [("native_fixed", 4), ("native_grid", len(NAMES))]:
        x = [arrays["window"], input_public, arrays["candidates"][:, :subset]]
        y = [weeks.index_r.to_numpy()[:, None], arrays["target"], arrays["pnl"][:, :subset]]
        (q, iv, pnl), checkpoint = learn(x, y, train, slice(None))
        torch.save(checkpoint, out / f"{name}.pt")
        forecast = pd.DataFrame(np.c_[q, pnl], columns=Q + list(NAMES[:subset]))
        residuals = []
        for split in range(52, len(ids), 13):
            dest = ids[split:split + 13]
            prefix = train & weeks.exit.lt(weeks.date.at[dest[0]]).to_numpy()
            (p, _, a), _ = learn(x, y, prefix, dest)
            diff = np.c_[y[0][dest, 0] - p[:, 1], y[2][dest] - a]
            residuals.append(pd.DataFrame(diff, columns=["index_r", *NAMES[:subset]], index=dest))
        error = pd.concat(residuals)
        assert len(error) == 101
        forecast.assign(date=weeks.date).to_parquet(out / f"{name}_forecasts.parquet", index=False)
        error.assign(date=weeks.date).to_parquet(out / f"{name}_oof.parquet")
        print(f"{name} trained: {train.sum()} weeks and {len(error)} OOF weeks", flush=True)
        runs[name] = forecast, iv, error
    return runs


def passive_replay(weeks, signals, error, tape, scenario, families, expanded):
    if not expanded:
        return action_list(weeks, signals, error, tape, scenario, families)
    fee, ticks = COSTS[scenario]
    names = [name for name in NAMES if name.split("_")[0] in families]
    scores = []
    for row in weeks.itertuples():
        observed = error[weeks.loc[error.index, "exit"].lt(row.date)]
        values = {"cash": 0.}
        for name in names:
            leg = tape[row.date, name]
            if not 0 < leg.signal_debit <= .03 * CAPITAL:
                continue
            errors = observed[name].dropna().to_numpy()
            if len(errors) < 20:
                continue
            cost = 2 * len(TEMPLATES[name.split("_")[0]]) * (fee + ticks * TICK * MULTIPLIER)
            expected = signals.at[row.Index, name] * row.last_index * MULTIPLIER - cost
            values[name] = expected - .25 * es(expected + errors * row.last_index * MULTIPLIER)
        scores.append(max(values, key=values.get))
    return scores


def hedge_selector(signals, error, tape):
    names = [name for name in NAMES if name.split("_")[0] == "protect"]
    bank = {name: error[["index_r", name]].dropna() for name in names}

    def choose(row, nav, budget):
        p = signals.iloc[row.model_index]
        if not (row.beta > .25 and p.q10 < -.025):
            return None
        best, gain = None, 0.
        for name in names:
            option = tape[row.date, name]
            if not 0 < option.signal_debit <= min(budget, .05 * nav):
                continue
            residual = bank[name].loc[bank[name].index < row.model_index]
            if len(residual) < 20:
                continue
            equity = row.beta * .95 * (p.q50 + residual.index_r.to_numpy())
            put = ((p[name] + residual[name].to_numpy()) * row.last_index * MULTIPLIER - row.option_cost) / nav
            benefit = es(equity) - es(equity + put)
            if benefit > gain:
                best, gain = option, benefit
        return best
    return choose


def evaluate(weeks, candidates, runs, out):
    base = pd.read_parquet(PARENT / "model_weekly.parquet")
    parent_forecast = pd.read_parquet(PARENT / "forecasts.parquet").query("model=='IO-only'").set_index("row")
    parent_error = pd.read_parquet(PARENT / "oof_residuals.parquet").query("model=='IO-only'").set_index("row")
    book = pd.read_parquet(PARENT / "hedge_calendar.parquet")
    results = [base[base.policy.isin(LABELS)].copy()]
    for scenario, (fee, ticks) in COSTS.items():
        tape = {(r.date, r.template): r for r in candidates[candidates.scenario.eq(scenario)].itertuples()}
        for task, families in [("direction", ("bull", "bear")), ("volatility", ("straddle",))]:
            acts = action_list(weeks, parent_forecast, parent_error, tape, scenario, families)
            bridge = replay(weeks, tape, acts)
            observed = base.query("policy=='IO-only' and task==@task and scenario==@scenario").reset_index(drop=True)
            pd.testing.assert_frame_equal(bridge[["date", "action", "net"]], observed[["date", "action", "net"]])
            for label in ARMS:
                pred, _, errors = runs["native_fixed" if label == ARMS[0] else "native_grid"]
                acts = passive_replay(weeks, pred, errors, tape, scenario, families, label == ARMS[2])
                results.append(replay(weeks, tape, acts).assign(task=task, policy=label, scenario=scenario))
        for phase in ("validation", "historical"):
            sample = book[book.mature & book.phase.eq(phase)].assign(option_cost=2 * (fee + ticks * TICK * MULTIPLIER))
            bridge = hedge(sample, tape, parent_forecast, parent_error, mode="model")
            observed = base.query("policy=='IO-only' and task=='protection' and scenario==@scenario and phase==@phase")
            pd.testing.assert_frame_equal(bridge[["date", "action", "net"]],
                                          observed[["date", "action", "net"]].reset_index(drop=True))
            for label in ARMS:
                pred, _, errors = runs["native_fixed" if label == ARMS[0] else "native_grid"]
                select = hedge_selector(pred, errors, tape) if label == ARMS[2] else None
                result = hedge(sample, tape, pred, errors, mode="model", select=select)
                results.append(result.assign(task="protection", policy=label, scenario=scenario))
    frame = pd.concat(results, ignore_index=True)
    frame.to_parquet(out / "weekly.parquet", index=False)
    executions = frame.loc[frame.premium.gt(0)].merge(
        candidates[["date", "scenario", "template", "symbols", "signs", "signal_debit", "actual_exit"]],
        left_on=["date", "scenario", "action"], right_on=["date", "scenario", "template"],
        how="left", validate="many_to_one")
    assert executions.symbols.notna().all()
    executions.to_parquet(out / "selected_contracts.parquet", index=False)
    tables = pd.concat([summarize(g).assign(task=task) for task, g in frame.groupby("task")])
    upside = frame[frame.stock_net.gt(0)].groupby(["phase", "scenario", "policy", "task"]).agg(
        actual=("net", "mean"), stock=("stock_net", "mean"))
    tables.merge((upside.actual / upside.stock).rename("upside_capture"), on=["phase", "scenario", "policy", "task"],
                 how="left").to_csv(out / "metrics.csv", index=False)
    compare(frame).to_csv(out / "paired.csv", index=False)


def compare(frame):
    rng = np.random.default_rng(42)
    result = []
    for key, sample in frame[frame.mature & frame.phase.ne("train")].groupby(["phase", "scenario", "task"]):
        values = sample.pivot(index="date", columns="policy", values="net")
        for name, ref in [(ARMS[0], "IO-only"), (ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]),
                          (ARMS[2], "IO-only")]:
            n = len(values)
            starts = rng.integers(n, size=(4000, int(np.ceil(n / 4)), 1))
            ids = ((starts + np.arange(4)) % n).reshape(4000, -1)[:, :n]
            delta = (values[name] - values[ref]).to_numpy()
            low, high = np.quantile(delta[ids].mean(-1), [.025, .975])
            result.append((*key, name, ref, n, delta.mean(), low, high, es(values[name]) - es(values[ref])))
    return pd.DataFrame(result, columns=["phase", "scenario", "task", "model", "reference", "weeks",
                                         "delta", "lo", "hi", "es_delta"])


def iv_diagnostics(weeks, arrays, runs, candidates, out):
    target = arrays["target"]
    parent = pd.read_parquet(PARENT / "forecasts.parquet").query("model=='IO-only'").set_index("row").reindex(weeks.index)
    delta = parent.iv_future.to_numpy()[:, None]
    slope = -parent.skew_future.to_numpy()[:, None] * (MONEYNESS / .10)
    old = np.tile(delta + slope, (1, len(DAYS)))
    predictions = {"persistence": np.zeros_like(target), "IO-only_extrapolated": old,
                   **{name: run[1] for name, run in runs.items()}}
    records = []
    for name, p in predictions.items():
        for phase in ("validation", "historical"):
            for i, (days, k) in enumerate((d, m) for d in DAYS for m in MONEYNESS):
                valid = weeks.mature & weeks.phase.eq(phase) & np.isfinite(target[:, i])
                yhat, y = p[valid, i], target[valid, i]
                records.append((name, phase, days, k, valid.sum(), np.abs(yhat - y).mean(),
                                (np.sign(yhat) != np.sign(y)).mean()))
    pd.DataFrame(records, columns=["model", "phase", "days", "log_moneyness", "coverage", "mae", "sign_error"]
                 ).to_csv(out / "iv_metrics.csv", index=False)
    table = pd.MultiIndex.from_product([weeks.date, DAYS, MONEYNESS], names=["date", "days", "log_moneyness"])
    current = arrays["window"][:, -1]
    levels = {f"{name}_iv": (current + values).ravel() for name, values in predictions.items()}
    pd.DataFrame({k: v.ravel() for k, v in dict(current_iv=current, observed_change=target, **predictions).items()},
                 index=table).assign(observed_iv=(current + target).ravel(), **levels).reset_index().to_parquet(
        out / "iv_predictions.parquet", index=False)
    payoff = []
    for name, p in {"IO-only": parent, **{name: run[0] for name, run in runs.items()}}.items():
        px = p.reindex(weeks.index)
        for template in (n for n in NAMES if n in px.columns):
            family = template.split("_")[0]
            mark = px[template].to_numpy() * weeks.last_index.to_numpy() * MULTIPLIER
            quote = weeks[["date", "phase", "mature"]].assign(model=name, predicted_gross=mark)
            market = candidates[candidates.template.eq(template) & candidates.symbols.notna()]
            priced = quote.merge(market[["date", "scenario", "template", "symbols", "lots", "pnl"]],
                                 on="date", validate="one_to_many")
            roundtrip = priced.scenario.map({key: 2 * len(TEMPLATES[family]) * (fee + ticks * TICK * MULTIPLIER)
                                             for key, (fee, ticks) in COSTS.items()})
            payoff.append(priced.assign(predicted_net=priced.predicted_gross - roundtrip,
                                        actual_net=priced.pnl.where(priced.lots.eq(1))))
    pd.concat(payoff).drop(columns="pnl").to_parquet(out / "strategy_predictions.parquet", index=False)


def data(weeks, out):
    chain = pd.read_parquet(PARENT / "chain.parquet")
    dates = pd.DatetimeIndex(sorted(chain.trade_date.unique()))
    lattice = chain_grid(pd.read_parquet(PARENT / "iv_points.parquet"), dates)
    window, target = surface_samples(weeks, dates, lattice)
    candidates = candidate_data(PARENT, out, weeks, chain, dates)
    x, pnl = features_and_pnl(weeks, chain, candidates)
    np.savez(out / "arrays.npz", window=window, target=target, candidates=x, pnl=pnl)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["data", "fit", "all"], default="all")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    weeks = pd.read_parquet(PARENT / "weeks.parquet")
    assert weeks[weeks.mature].groupby("phase").size().to_dict() == {"train": 153, "validation": 152, "historical": 43}
    if args.stage in {"all", "data"}:
        data(weeks, OUT)
    if args.stage in {"all", "fit"}:
        arrays = np.load(OUT / "arrays.npz")
        candidates = pd.read_parquet(OUT / "candidates.parquet")
        runs = train_native(weeks, arrays, OUT)
        files = [PARENT / f"{name}.parquet" for name in ["chain", "iv_points", "weeks", "trade_templates",
                                                          "model_weekly", "forecasts", "oof_residuals", "hedge_calendar"]]
        files.extend([OUT / n for n in ("native_grid.pt", "native_fixed.pt", "candidates.parquet", "arrays.npz")])
        files.extend([ROOT / "scripts" / name for name in ["run_io_native.py", "io_native_data.py", "io_weekly_fit.py",
                                                           "run_io_weekly.py"]])
        write_json(OUT / "lock.json", {"seed": 42, "steps": 160,
                                      "files": {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}})
        evaluate(weeks, candidates, runs, OUT)
        iv_diagnostics(weeks, arrays, runs, candidates, OUT)
        print("native IO evaluation complete", flush=True)


if __name__ == "__main__":
    main()
