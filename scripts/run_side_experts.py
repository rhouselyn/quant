"""Value two independently ranked portfolios under observable market scenarios."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import weekly_policy_study as study
from run_cross_rank_expert import FEATURES, save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "outputs/dataset_v2/snapshots/BQ_F0_r2"
STANDARD = ROOT / "outputs/dataset_v2/standard_v1/snapshots"
CONTEXT = ROOT / "outputs/market_bar_v1/a001/context.parquet"
PAIR = ROOT / "outputs/rank_ensemble_v1/PAIR_REPLACE"
M6 = ROOT / "outputs/m6_history_v1/report_2/trade_events.parquet"
CANDIDATES = ("P6_PROB", "EXPERT_PROB", "P6_VALUE", "EXPERT_VALUE")
DIAGNOSTICS = ("EXPERT_LONG", "EXPERT_SHORT", "EXPERT_HALF", "EXPERT_ORACLE")
KEY = ["date", "symbol"]


def dump(name, data):
    save(OUT / name, lambda p: p.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8"))


def stock_ranks(directory, days=None):
    f = pd.read_parquet(directory / "weekly.parquet", columns=KEY + FEATURES + ["observed"])
    f = f.loc[f.observed & (True if days is None else f.date.isin(days))].set_index(KEY).sort_index()
    assert f.index.is_unique
    return (2 * f[FEATURES].replace([np.inf, -np.inf], np.nan).groupby(level=0).rank(pct=True) - 1).fillna(0)


def market_inputs(days):
    f = pd.read_parquet(CONTEXT).filter(like="bar_").sort_index()
    assert len(f.columns) == 30 and f.index.is_unique
    return f.reindex(days, method="ffill", tolerance=pd.Timedelta(days=14))


def design(frame, scaling):
    z = np.clip((frame.to_numpy() - scaling["median"]) / scaling["scale"], -5, 5)
    return np.column_stack([z, np.maximum(z, 0)])


def fit_sign(x, y, weights):
    weights = weights / weights.mean()
    model = LogisticRegression(C=.1, solver="lbfgs", max_iter=1000, tol=1e-9)
    model.fit(x, y, sample_weight=weights)
    assert model.n_iter_[0] < 1000
    return dict(bias=model.intercept_.item(), coef=model.coef_[0].tolist(),
                prior=float(np.average(y.astype(float), weights=weights)))


def prob(x, head):
    raw = x @ head["coef"] + head["bias"]
    return np.where(np.isfinite(raw), 1 / (1 + np.exp(-np.clip(raw, -60, 60))), head["prior"])


def preflight():
    days = pd.DatetimeIndex(["2014-03-14", "2014-03-16"])
    raw = market_inputs(days)
    np.testing.assert_array_equal(raw.iloc[0], raw.iloc[1])
    x = np.tile([[-1., 2.], [0., 1.], [1., 0.], [0., 0.]], (3, 1))
    r = np.array([-2., 1., 3., -1.] * 3)
    head = fit_sign(x, r > 0, abs(r))
    assert head == fit_sign(x, r > 0, abs(r))
    np.testing.assert_allclose((2 * head["prior"] - 1) * abs(r).mean(), r.mean(), atol=1e-15)
    for phase in ("validation", "test"):
        assert (PAIR / phase / "full_L20.parquet").is_file()
    dump("ready.json", dict(deterministic_refit=True, weighted_probability_identity=True, past_index_only=True))


def train():
    y = pd.read_parquet(TRAIN / "labels.parquet")
    valid = (y.valid & np.isfinite(y.ret) & y.decision_at.lt(y.entry_at) & y.entry_at.lt(y.exit_at)
             & y.exit_at.le(y.label_available_at)
             & y.label_available_at.lt(pd.Timestamp("2018-01-01", tz="Asia/Shanghai")))
    y = y.loc[valid].set_index(KEY).sort_index()
    assert y.index.is_unique
    f = stock_ranks(TRAIN).join(np.expm1(y.ret).rename("asset"), how="inner")
    f = f.loc[f.asset.groupby(level=0).transform("size") >= 30]
    market = f.asset.groupby(level=0).mean()
    m = f.asset.groupby(level=0).transform("mean")
    slopes = []
    for regime in (m.le(0), m.gt(0)):
        rows = f.loc[regime]
        residual = rows.asset - m.loc[regime]
        n = rows.index.get_level_values(0).nunique()
        w = 1 / (n * rows.asset.groupby(level=0).transform("size").to_numpy())
        x = rows[FEATURES].to_numpy()
        slope = np.linalg.solve(x.T @ (w[:, None] * x) + .02 * np.eye(x.shape[1]), x.T @ (w * residual))
        slopes.append(slope.tolist())
    bars = market_inputs(market.index).dropna()
    obs = market.loc[bars.index].to_numpy()
    assert len(obs) >= 500 and len(f) > 100000 and np.isfinite(obs).all()
    lo, med, hi = np.percentile(bars, [25, 50, 75], axis=0)
    scaling = dict(median=med.tolist(), scale=np.where(hi - lo > 1e-8, hi - lo, 1.).tolist())
    x = design(bars, scaling)
    heads = {name: fit_sign(x, obs > 0, w) for name, w in (("PROB", np.ones(len(obs))), ("VALUE", abs(obs)))}
    dump("fit.json", dict(features=FEATURES, bars=list(bars), stock_weeks=len(market), stock_rows=len(f),
                          market_weeks=len(obs), market_start=str(bars.index.min().date()),
                          market_end=str(bars.index.max().date()), last_available=str(y.label_available_at.max()),
                          scaling=scaling, heads=heads, slopes=slopes, down=float(obs[obs <= 0].mean()),
                          up=float(obs[obs > 0].mean()), abs_mean=float(abs(obs).mean())))


def baskets(phase, signal):
    import rank_risk_parent as parent
    frame, schedule, original = study.phase_inputs(phase, signal)
    pair = pd.read_parquet(PAIR / phase / "full_L20.parquet")
    pair = pair[pair.date.isin(signal.index)]
    compare = ["entry_at", "exit_at", "long_entry", "short_entry", "short_ok", "long_r", "short_r"]
    pd.testing.assert_frame_equal(frame.set_index(KEY)[compare].sort_index(), pair.set_index(KEY)[compare].sort_index())
    long = {d: [s for _, s in parent.pick_targets(g, 20, 0, 1., 0.)] for d, g in pair.groupby("date")}
    # Only the desired, unfilled order is visible to the strategy.
    filters = [("phase", "=", phase), ("portfolio", "=", "M6FROZEN_e8_ensemble"), ("book", "=", "S10"),
               ("trade_bps", "=", 10), ("borrow_annual", "=", .0835), ("coverage_scope", "=", "full_calendar"),
               ("missing_penalty", "=", 0)]
    m6 = pd.read_parquet(M6, columns=KEY + ["desired", "side"], filters=filters)
    assert not m6.duplicated(KEY).any() and (m6.side.eq(-1) & m6.desired.eq(.1)).all()
    short = {d: list(g.symbol) for d, g in m6.groupby("date")}
    experts = {(d, side): books.get(d, []) for d in signal.index for side, books in (("long", long), ("short", short))}
    assert set(short).issubset(set(frame.date)) or phase == "test"
    assert len(short) >= 140 and all(len(v) == len(set(v)) and len(v) <= (20 if k[1] == "long" else 10) for k,v in experts.items())
    return frame, schedule, original, experts


def premium(values, names, p, n):
    # An unobserved Friday quote gets the market expectation with zero stock tilt.
    coeff = values.reindex(names).fillna(0).sum().to_numpy() / n
    return (1 - p) * coeff[0] + p * coeff[1]


def gate(table, arm):
    t = table.loc[table.period.eq("all")].set_index(["arm", "fee"])
    return bool((t.loc[arm].sharpe > t.loc["BASE"].sharpe).all() and (t.loc[arm].mean_delta_bps > 0).all())


def evaluate(phase):
    fit = json.loads((OUT / "fit.json").read_text())
    calendar = study.calendar(phase)
    arms = (["BASE", *CANDIDATES, *DIAGNOSTICS] if phase == "validation"
            else study.phase_arms(OUT, phase, CANDIDATES))
    frame, schedule, original, experts = baskets(phase, calendar)
    directory = STANDARD / ("validation" if phase == "validation" else "history")
    ranks = stock_ranks(directory, calendar.index)
    slopes = np.asarray(fit["slopes"])
    premiums = pd.DataFrame(ranks.to_numpy() @ slopes.T, index=ranks.index)
    bars = market_inputs(calendar.index)
    assert list(bars) == fit["bars"]
    x = design(bars, fit["scaling"])
    p, q = [prob(x, fit["heads"][h]) for h in ("PROB", "VALUE")]
    market = dict(PROB=(1 - p) * fit["down"] + p * fit["up"], VALUE=(2 * q - 1) * fit["abs_mean"])
    orders = {arm: {} for arm in arms}
    records = []
    for i, (day, g) in enumerate(frame.groupby("date", sort=True)):
        assert day == calendar.index[i] and g.borrow_days.nunique() == 1
        interest = float(g.borrow_days.iloc[0]) * .0835 / 365
        rows = g.set_index("symbol")
        values = premiums.xs(day) if day in premiums.index.get_level_values(0) else premiums.iloc[:0].droplevel(0)
        for arm in arms:
            books = original if arm.startswith("P6") or arm == "BASE" else experts
            ls, ss = books.get((day, "long"), [])[:20], books.get((day, "short"), [])[:10]
            if arm == "BASE":
                logit = calendar.loc[day]
                if pd.isna(logit):
                    orders[arm][day] = {}
                    continue
                share = float(logit > 0)
            elif arm in CANDIDATES:
                estimator = arm.split("_")[1]
                m = market[estimator][i]
                l = m * len(ls) / 20 + premium(values, ls, p[i], 20)
                s = -(m + interest) * len(ss) / 10 - premium(values, ss, p[i], 10)
                share = float(l >= s)
                records.append(dict(arm=arm, date=day, p_up=p[i], value_weighted_up=q[i], market=m,
                                    expected_long=l, expected_short=s, long_share=share))
            elif arm == "EXPERT_ORACLE":
                l = rows.loc[ls]
                s = rows.loc[ss]
                realized_long = l.long_r.where(l.long_entry, 0).fillna(0).sum() / 20
                realized_short = -(s.short_r.fillna(0) + interest).where(s.short_entry, 0).sum() / 10
                share = float(realized_long >= realized_short)
            else:
                share = {"EXPERT_LONG": 1., "EXPERT_SHORT": 0., "EXPERT_HALF": .5}[arm]
            orders[arm][day] = {(1, s): share / 20 for s in ls if share}
            orders[arm][day].update({(-1, s): (1 - share) / 10 for s in ss if share < 1})
    pairs = [study.ledger(OUT, phase, arm, frame, schedule, orders[arm]) for arm in arms]
    save(OUT / f"{phase}_predictions.csv", lambda path: pd.DataFrame(records).to_csv(path, index=False))
    study.finish(OUT, phase, arms, pairs, lambda t,a: a in CANDIDATES and gate(t,a), gate)


def publish(attempt):
    deps = ROOT / "outputs/residual_path_v1/a001/source"
    inputs = [TRAIN / "labels.parquet", TRAIN / "weekly.parquet", TRAIN / "manifest.json", CONTEXT, M6]
    for phase, folder in (("validation", "validation"), ("test", "history")):
        inputs.extend([PAIR / phase / "full_L20.parquet", STANDARD / folder / "weekly.parquet"])
    study.publish("side_experts", attempt, Path(__file__), ROOT / "docs/research_20261203_side_experts_protocol.md",
                  [deps / "rank_risk_parent.py", deps / "run_cross_rank_expert.py"], inputs,
                  {"preflight": ["ready.json"], "train": ["fit.json"], "validation": ["selection.json", "validation_weeks.parquet", "validation_predictions.csv"],
                   "history": ["complete.json", "test_metrics.csv"]}, prerequisite="market_bar_a001_history")


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        {"preflight": preflight, "train": train, "validation": lambda: evaluate("validation"),
         "history": lambda: evaluate("test")}[sys.argv[1]]()
