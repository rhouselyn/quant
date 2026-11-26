"""Fit matched IO models and replay the direction, volatility and protection decisions."""

import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn import functional as F

from io_weekly_data import FEATURES
from r1111_common import ROOT, sha256, write_json
from run_io_weekly import CAPITAL, COSTS, MULTIPLIER, TICK, TEMPLATES, BOOK, es, replay, summarize

PARENTS = {
    "B0": ROOT / "outputs/dataset_v2/standard_v1/scores/research_B0_F0_s42_a1",
    "P6": ROOT / "outputs/group_fox_v1/scores/research_P6_F0_s42_a1",
}
TASKS = ["index_r", "index_var", "iv_future", "skew_future", *TEMPLATES]
FORECASTS = ["q10", "q50", "q90", *TASKS[1:]]
GROUPS = {"ridge": None, "IO-only": None, "IO+B0": "B0", "IO+P6": "P6"}


def stock_inputs(weeks, book):
    common = weeks[["date", "entry", "exit"]].copy()
    common = pd.merge_asof(common, book, on="date", direction="backward", tolerance=pd.Timedelta(days=14))
    return common[["level", "dispersion", "risk"]].to_numpy(float)


def parent_summaries(parent):
    directory = PARENTS[parent]
    frames = []
    files = {}
    for section in ("validation", "test"):
        path = directory / f"{section}.parquet"
        info = json.loads(path.with_suffix(".json").read_text())
        actual = sha256(path)
        if info["scores_sha256"] != actual or "8" not in info["checkpoint_sha256"]:
            raise ValueError(f"parent score provenance mismatch {path}")
        files[str(path.relative_to(ROOT))] = actual
        cols = ["date", "score"] + (["scale_log", "available"] if parent == "P6" else [])
        values = pd.read_parquet(path, columns=cols, filters=[("epoch", "=", 8)])
        if parent == "P6":
            values = values[values.available]
        frames.append(values)
    scores = pd.concat(frames, ignore_index=True).dropna(subset=["score"])
    scores["date"] = pd.to_datetime(scores.date)
    # Stored dates denote the original Friday timestamp, including holiday weeks.
    grouped = scores.groupby("date")
    state = grouped.score.agg(level="mean", dispersion="std")
    state["risk"] = grouped.scale_log.mean() if parent == "P6" else grouped.score.apply(
        lambda series: float(series.gt(0).mean()))
    return state.reset_index(), files


def scale(values):
    with np.errstate(invalid="ignore"):
        center = np.nanmedian(values, axis=0)
        spread = np.nanstd(values, axis=0)
    return np.nan_to_num(center), np.where(np.isfinite(spread) & (spread > 1e-9), spread, 1.)


def train_predict(x, y, future, ridge=False):
    center, spread = scale(x)
    x = np.clip((x - center) / spread, -8, 8)
    future = np.clip((future - center) / spread, -8, 8)
    # A missing value is represented by the train-prefix median, plus an explicit mask.
    x, future = [np.c_[np.nan_to_num(a), ~np.isfinite(a)] for a in (x, future)]
    location, units = scale(y)
    units[1] = max(location[1], 1e-6)
    location[1] = 0.
    y = (y - location) / units
    if ridge:
        result = {}
        for i, name in enumerate(TASKS):
            known = np.isfinite(y[:, i])
            target = y[known, i]
            if name == "index_var":
                target = np.log(np.maximum(target, 1e-6))
            model = Ridge(alpha=20).fit(x[known], target)
            prediction = model.predict(future)
            if i == 0:
                shifts = np.quantile(target - model.predict(x[known]), [.1, .5, .9])
                for q, shift in zip(FORECASTS[:3], shifts):
                    result[q] = (prediction + shift) * units[i] + location[i]
            else:
                if i == 1:
                    prediction = np.exp(prediction.clip(-8, 8))
                result[name] = prediction * units[i] + location[i]
        return pd.DataFrame(result), None

    torch.manual_seed(42)
    x, target, future = [torch.as_tensor(a, dtype=torch.float32) for a in (x, y, future)]
    mask = target.isfinite()
    target = target.nan_to_num()
    model = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, len(FORECASTS)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.02)
    levels = torch.tensor([.1, .5, .9])

    def heads(output):
        midpoint = output[:, 1]
        qs = torch.stack([midpoint - F.softplus(output[:, 0]), midpoint,
                          midpoint + F.softplus(output[:, 2])], dim=1)
        return qs, output[:, 3].clamp(-8, 8)

    for _ in range(160):
        optimizer.zero_grad()
        output = model(x)
        qs, logvar = heads(output)
        error = target[:, :1] - qs
        directional = torch.maximum(levels * error, (levels - 1) * error).mean(dim=1)
        variance = target[:, 1] * (-logvar).exp() + logvar
        linear = F.smooth_l1_loss(output[:, 4:], target[:, 2:], reduction="none")
        losses = torch.cat([directional[:, None], variance[:, None], linear], dim=1)
        loss = ((losses * mask).sum(dim=0) / mask.sum(dim=0).clamp(min=1)).mean()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        raw = model(future)
        qs, logvar = heads(raw)
        result = torch.cat([qs, logvar.exp()[:, None], raw[:, 4:]], dim=1).numpy()
    result = result * units[[0, 0, *range(len(TASKS))]] + location[[0, 0, *range(len(TASKS))]]
    assert np.isfinite(result).all() and (np.diff(result[:, :3], axis=1) >= 0).all()
    return pd.DataFrame(result, columns=FORECASTS), dict(state=model.state_dict(), center=center, spread=spread,
                                                        location=location, units=units)


def forecast_all(weeks, targets, features, states, out):
    train = weeks.phase.eq("train") & weeks.mature
    train_rows = np.where(train)[0]
    forecasts, residuals = {}, {}
    for group, source in GROUPS.items():
        state = states[source] if source else np.zeros((len(weeks), 3))
        state_missing = ~np.isfinite(state).all(axis=1)
        x = np.c_[features, state]
        pred, weights = train_predict(x[train], targets[train], x, group == "ridge")
        if source:
            pred.loc[state_missing] = forecasts["IO-only"].loc[state_missing]
        forecasts[group] = pred
        forecasts[group]["stock_fallback"] = state_missing
        if weights:
            torch.save(weights, out / f"head_{group.replace('+', '_')}.pt")
        rows = []
        for start in range(52, len(train_rows), 13):
            dest = train_rows[start:start + 13]
            prefix = train & weeks.exit.lt(weeks.date.iat[dest[0]])
            oof, _ = train_predict(x[prefix], targets[prefix], x[dest], group == "ridge")
            errors = targets[dest] - oof[["q50", *TASKS[1:]]].to_numpy()
            rows.append(pd.DataFrame(errors, index=dest, columns=TASKS))
        residuals[group] = pd.concat(rows)
        print(f"{group} | {train.sum()} training weeks | {len(residuals[group])} OOF weeks", flush=True)
    return forecasts, residuals


def action_list(weeks, pred, residual, trades, scenario, templates):
    fee, ticks = COSTS[scenario]
    result = []
    forecasts = pred[list(templates)].to_numpy()
    errors = residual[list(templates)].dropna(how="all")
    for row, means in zip(weeks.itertuples(), forecasts):
        observed = errors.loc[weeks.loc[errors.index, "exit"].lt(row.date).to_numpy()]
        values = {"cash": 0.}
        for template, mean in zip(templates, means):
            trade = trades[row.date, template]
            if not np.isfinite(getattr(trade, "signal_debit", np.nan)) or not 0 < trade.signal_debit <= .03 * CAPITAL:
                continue
            column = observed[template].dropna().to_numpy()
            if len(column) < 20:
                continue
            # shortcut: estimate static legs at the registered costs, replace with contemporaneous bids and offers when present.
            cost = 2 * len(TEMPLATES[template]) * (fee + ticks * TICK * MULTIPLIER)
            pnl = (mean + column) * row.last_index * MULTIPLIER - cost
            values[template] = mean * row.last_index * MULTIPLIER - cost - .25 * es(pnl)
        result.append(max(values, key=values.get))
    return result


def hedge(weeks, trades, pred=None, residual=None, mode="fixed", select=None):
    nav = CAPITAL
    count = premium_used = 0
    detail = []
    for idx, row in enumerate(weeks.itertuples()):
        risk_cash = 0. if mode == "stock" else .05
        if idx % 13 == 0:
            budget = .05 * nav
            count = premium_used = 0
        trade = trades[row.date, "protect"]
        stock = row.stock_net
        if not np.isfinite(stock):
            raise ValueError("unmatched stock week inside hedge sample")
        action = False
        if select is not None:
            chosen = select(row, nav, budget - premium_used)
            if chosen is not None:
                trade, action = chosen, True
        elif mode == "fixed":
            action = idx % 2 == 0
        elif mode == "model" and np.isfinite(row.beta) and row.beta > .25:
            bank = residual[["index_r", "protect"]].dropna()
            lagged = bank.loc[bank.index < row.model_index]
            if len(lagged) >= 20:
                p = pred.iloc[row.model_index]
                book_scenario = row.beta * (p.q50 + lagged.index_r.to_numpy()) * (1 - risk_cash)
                # The aligned historical bank preserves the index/put relation.
                option_scenario = ((p.protect + lagged.protect.to_numpy()) * row.last_index * MULTIPLIER
                                   - row.option_cost) / nav
                action = es(book_scenario) - es(book_scenario + option_scenario) > 0 and p.q10 < -.025
        cost = premium = option_pnl = 0.
        status = "cash"
        if action and count < 6 and 0 < trade.signal_debit <= min(budget - premium_used, .05 * nav):
            status = trade.status
            if trade.lots and trade.entry_debit <= min(budget - premium_used, .05 * nav):
                if trade.status != "filled":
                    raise ValueError(f"delayed protection exit needs handoff to carry ledger on {row.date}")
                premium = trade.entry_debit
                count += 1
                premium_used += premium
                option_pnl = trade.pnl
                cost = trade.cost
        net = stock * (1 - risk_cash) + option_pnl / nav
        detail.append(dict(date=row.date, phase=row.phase, mature=True, nav=nav * (1 + net), net=net,
                           option_net=option_pnl / nav, cost=cost, premium=premium,
                           action=trade.template if action and select is not None else ("protect" if action else "cash"),
                           turnover=(premium + abs(trade.exit_cash)) / nav if premium else 0., status=status,
                           beta=row.beta, stock_net=stock))
        nav *= 1 + net
    return pd.DataFrame(detail)


def prediction_metrics(weeks, forecasts):
    rows = []
    for group, pred in forecasts.items():
        for phase, mask in weeks.groupby("phase").groups.items():
            ids = weeks.loc[mask].query("mature").index
            p, y = pred.loc[ids], weeks.loc[ids]
            err = y.index_r.to_numpy()[:, None] - p[["q10", "q50", "q90"]].to_numpy()
            tau = np.array([.1, .5, .9])
            rows.append(dict(model=group, phase=phase, weeks=len(ids),
                             sign_accuracy=p.q50.gt(0).eq(y.index_r.gt(0)).mean(),
                             pinball=np.maximum(tau * err, (tau - 1) * err).mean(),
                             interval_coverage=((y.index_r >= p.q10) & (y.index_r <= p.q90)).mean(),
                             variance_qlike=(y.index_var / p.index_var + np.log(p.index_var)).mean(),
                             iv_mae=(y.iv_future - p.iv_future).abs().mean(),
                             skew_mae=(y.skew_future - p.skew_future).abs().mean(),
                             stock_fallback=int(p.stock_fallback.sum())))
    return pd.DataFrame(rows)


def paired(frame):
    rng = np.random.default_rng(42)
    rows = []
    for (phase, scenario, task), group in frame.query("mature").groupby(["phase", "scenario", "task"]):
        wide = group.pivot(index="date", columns="policy", values="net")
        refs = {"direction": ["IO-only", "ridge", "fixed_bull", "fixed_bear"],
                "volatility": ["IO-only", "ridge", "fixed_straddle"],
                "protection": ["stock", "cash_reserve", "fixed", "IO-only"]}[task]
        for ref in refs:
            if ref not in wide:
                continue
            for name in GROUPS:
                if name not in wide or name == ref:
                    continue
                values = (wide[name] - wide[ref]).dropna().to_numpy()
                start = rng.integers(len(values), size=(4000, int(np.ceil(len(values) / 4)), 1))
                indices = ((start + np.arange(4)) % len(values)).reshape(4000, -1)[:, :len(values)]
                lo, hi = np.quantile(values[indices].mean(axis=1), [.025, .975])
                rows.append(dict(phase=phase, scenario=scenario, task=task, model=name, reference=ref,
                                 weeks=len(values), average=values.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def fit(out):
    torch.set_num_threads(1)
    weeks = pd.read_parquet(out / "weeks.parquet")
    trades = pd.read_parquet(out / "trade_templates.parquet")
    base = trades[trades.scenario.eq("base")]
    gross = base.loc[base.lots.eq(1)].pivot(index="date", columns="template", values="gross")
    target = weeks[TASKS[:4]].join(weeks[["date"]].join(gross, on="date")[list(TEMPLATES)]
                                  .div(weeks.last_index * MULTIPLIER, axis=0))
    moneyness = base.pivot(index="date", columns="template", values="signal_debit")
    quote_features = weeks[["date"]].join(moneyness, on="date")[list(TEMPLATES)].div(
        weeks.last_index * MULTIPLIER, axis=0)
    features = np.c_[weeks[FEATURES].to_numpy(), quote_features.to_numpy()]
    states, files = {}, {}
    for source in PARENTS:
        stock, hashes = parent_summaries(source)
        states[source] = stock_inputs(weeks, stock)
        files.update(hashes)
    forecasts, residuals = forecast_all(weeks, target.to_numpy(), features, states, out)
    pd.concat(forecasts, names=["model", "row"]).reset_index().assign(
        date=lambda rows: rows.row.map(weeks.date)).to_parquet(out / "forecasts.parquet", index=False)
    pd.concat(residuals, names=["model", "row"]).reset_index().assign(
        date=lambda rows: rows.row.map(weeks.date)).to_parquet(out / "oof_residuals.parquet", index=False)

    book = pd.read_parquet(out / "stock_book.parquet").rename(columns={"net": "stock_net"})
    book = weeks.reset_index(names="model_index").merge(book, on=["entry", "exit"], how="left", validate="one_to_one")
    matched = book.dropna(subset=["stock_net"]).copy()
    # Exit-day book outcomes enter beta only once the next decision can observe them.
    matched["raw_beta"] = (matched.stock_net.rolling(26, min_periods=20).cov(np.expm1(matched.index_r)) /
                           np.expm1(matched.index_r).rolling(26, min_periods=20).var())
    earned = matched[["exit", "raw_beta"]].rename(columns={"exit": "beta_known"})
    matched = pd.merge_asof(matched, earned, left_on="date", right_on="beta_known", allow_exact_matches=False)
    matched = matched.rename(columns={"raw_beta_y": "beta"})
    matched.to_parquet(out / "hedge_calendar.parquet", index=False)
    fixed = pd.read_parquet(out / "fixed_weekly.parquet").reset_index()
    runs = []
    for scenario, (fee, ticks) in COSTS.items():
        tape = {(r.date, r.template): r for r in trades[trades.scenario.eq(scenario)].itertuples()}
        for task, templates in [("direction", ("bull", "bear")), ("volatility", ("straddle",))]:
            runs.append(fixed[fixed.scenario.eq(scenario) & fixed.policy.isin(templates)].assign(
                task=task, policy=lambda data: "fixed_" + data.policy))
            for label, pred in forecasts.items():
                actions = action_list(weeks, pred, residuals[label], tape, scenario, templates)
                runs.append(replay(weeks, tape, actions).assign(task=task, policy=label, scenario=scenario))
        for phase in ("validation", "historical"):
            if phase == "historical" and not (out / "fit_lock.json").is_file():
                write_json(out / "fit_lock.json", dict(seed=42, steps=160, risk_aversion=.25,
                           protocols_sha256=sha256(ROOT / "docs/research_20261119_io_weekly_protocol.md"),
                           sources=files, input={path.name: sha256(path) for path in
                                                 [out / "weeks.parquet", out / "trade_templates.parquet", BOOK]},
                           checkpoints={path.name: sha256(path) for path in out.glob("head_*.pt")}))
            selection = matched[matched.mature & matched.phase.eq(phase)].assign(option_cost=2 * (fee + ticks * TICK * MULTIPLIER))
            for label in ["stock", "cash_reserve", "fixed", "IO-only", "IO+B0", "IO+P6"]:
                result = hedge(selection, tape, forecasts.get(label), residuals.get(label),
                               mode="model" if label in forecasts else label)
                runs.append(result.assign(scenario=scenario, policy=label, task="protection"))
    runs = pd.concat(runs, ignore_index=True)
    runs.to_parquet(out / "model_weekly.parquet", index=False)
    metrics = pd.concat([summarize(group).assign(task=task) for task, group in runs.groupby("task")])
    upside = runs.loc[runs.get("stock_net", pd.Series(dtype=float)).gt(0)].groupby(
        ["phase", "scenario", "policy", "task"]).agg(upside=("net", "mean"), stock_upside=("stock_net", "mean"))
    metrics = metrics.merge((upside.upside / upside.stock_upside).rename("upside_capture"),
                            on=["phase", "scenario", "policy", "task"], how="left")
    metrics.to_csv(out / "model_metrics.csv", index=False)
    paired(runs).to_csv(out / "paired.csv", index=False)
    prediction_metrics(weeks, forecasts).to_csv(out / "prediction_metrics.csv", index=False)
    print("Completed model forecasts, strategy and hedge ledgers", flush=True)
