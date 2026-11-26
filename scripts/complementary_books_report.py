"""Replay locked baskets and report conditional returns, BCE and annual net P&L."""
import numpy as np
import pandas as pd
from scipy.special import expit

from complementary_books_data import OUT, ROOT, STANDARD, TRAIN, parquet
from complementary_books_models import FEE, SLOTS
from eval_dataset_experiments import metrics
from eval_weekly_architecture import pick_targets, replay

FEES = [(10, FEE), (30, .12)]


def targets_for(pair):
    return tuple(p[0][:k].tolist() for p, k in zip(pair, SLOTS))


def ledger(frame, schedule, targets, shares, fee, borrow, missing=0.):
    wanted = pd.DataFrame([(date, symbol) for date, pair in targets.items() for leg in pair for symbol in leg],
                          columns=["date", "symbol"])
    selected = frame.merge(wanted, on=["date", "symbol"], validate="one_to_one")
    empty_dates = schedule.loc[~schedule.date.isin(selected.date), "date"]
    selected = pd.concat([selected, frame.loc[frame.date.isin(empty_dates)].groupby("date").head(1)])

    def pick(day, long_n, short_n, long_share, short_share):
        long, short = targets[day.date.iloc[0]]
        return {(side, symbol): share / n for side, names, share, n in
                [(1, long, long_share, long_n), (-1, short, short_share, short_n)]
                for symbol in names if share > 0}

    week, events = replay(selected, schedule.date, (20, 10, .5, .5), fee, borrow,
                          missing_penalty=missing, long_share_by_date=shares, target_picker=pick)
    events = events.reindex(columns=["date", "side", "symbol", "asset_r", "filled"])
    ids = pd.Index(sorted(selected.symbol.unique()))
    for side, field in ((1, "long_net"), (-1, "short_net")):
        leg = events.loc[events.side.eq(side)]
        weight = leg.pivot(index="date", columns="symbol", values="filled").reindex(
            index=schedule.date, columns=ids).fillna(0.).to_numpy()
        asset = leg.pivot(index="date", columns="symbol", values="asset_r").reindex(
            index=schedule.date, columns=ids).fillna(-side * missing).to_numpy()
        prev = np.vstack([np.zeros(len(ids)), (weight * (1 + asset) / (1 + week.net.to_numpy()[:, None]))[:-1]])
        week[field] = side * (weight * asset).sum(1) - np.abs(weight - prev).sum(1) * fee / 10000
        if side == -1:
            week[field] -= week.borrow_cost
    np.testing.assert_allclose(week.long_net + week.short_net, week.net, atol=1e-12, rtol=0)
    return week.merge(schedule, on="date", validate="one_to_one")


def condition(long, short, common_long, common_short):
    result = dict(double_loss=int(np.sum((long < 0) & (short < 0))),
                  best_leg_q10=float(np.quantile(np.maximum(long, short), .10)))
    for side, weak, reward, fixed in (("long", short, long, common_short), ("short", long, short, common_long)):
        for name, mask in (("own_loss", weak < 0), ("own_tail20", weak <= np.quantile(weak, .20)),
                           ("common_tail", fixed)):
            chosen = reward[mask]
            result.update({f"{side}_{name}_weeks": len(chosen),
                           f"{side}_{name}_bp": chosen.mean() * 1e4 if len(chosen) else np.nan,
                           f"{side}_{name}_positive": (chosen > 0).mean() if len(chosen) else np.nan,
                           f"{side}_{name}_above_2pct": (chosen >= .02).mean() if len(chosen) else np.nan})
    return result


def forecast(gap, logit):
    mask = np.isfinite(gap) & np.isfinite(logit)
    y, x = gap[mask] > 0, logit[mask]
    if not len(x):
        return dict(label_weeks=0)
    p = expit(x)
    errors = ((x > 0) != y)
    return dict(label_weeks=len(x), accuracy=1 - errors.mean(), bce=(np.logaddexp(0, x) - y*x).mean(),
                brier=np.mean((p - y)**2), regret_bp=(np.abs(gap[mask]) * errors).mean() * 1e4,
                capture_bp=((np.asarray(x > 0, float) - .5) * gap[mask]).mean() * 1e4,
                predicted_long=(x > 0).mean())


def summary(week):
    m = metrics(week)
    return dict(weeks=len(week), net_pct=100 * np.expm1(np.log1p(week.net).sum()),
                cagr_pct=100 * m["cagr"], sharpe=m["sharpe"], max_drawdown=m["max_drawdown"],
                mean_bp=week.net.mean() * 1e4, tail10_bp=week.net.nsmallest(int(np.ceil(len(week)*.1))).mean()*1e4,
                turnover=week.turnover.mean(), trading_bp=week.trading_cost.mean()*1e4,
                borrow_bp=week.borrow_cost.mean()*1e4, long_bp=week.long_net.mean()*1e4,
                short_bp=week.short_net.mean()*1e4, fill=week.filled_n.sum()/max(week.intended_n.sum(), 1),
                blocked_exits=week.close_fallback.sum(), missing=week.missing.sum())


def paired(difference, mask=None, seed=42):
    n = len(difference)
    rng = np.random.default_rng(seed)
    idx = (rng.integers(0, n - 7, size=(10_000, int(np.ceil(n/8)), 1)) + np.arange(8))
    idx = idx.reshape(10_000, -1)[:, :n]
    vals = np.asarray(difference)[idx]
    if mask is not None:
        keep = np.asarray(mask)[idx]
        count = keep.sum(1)
        vals = vals[count > 0]
        means = np.where(keep[count > 0], vals, 0.).sum(1) / count[count > 0]
        observed = np.asarray(difference)[mask].mean()
    else:
        means, observed = vals.mean(1), np.mean(difference)
    low, high = np.quantile(means, [.025, .975])
    p = (1 + np.sum(np.abs(means - observed) >= abs(observed))) / (len(means) + 1)
    return dict(delta_bp=observed*1e4, low_bp=low*1e4, high_bp=high*1e4, p=p, empty_draws=10_000-len(means))


def original_reference(frame, schedule, logit):
    from replay_equal_weight_model_books import legacy_inputs, locked_history
    _, _, members = locked_history()
    d, dates, *_ = legacy_inputs()
    masks = frame.date.isin(schedule.date)
    originals = {}
    columns = ["score_long", "score_short"]
    old = pd.DataFrame(d["score"][dates.get_indexer(schedule.date)], index=schedule.date, columns=d["symbols"])
    old = old.stack().rename("score").reset_index().set_axis(["date", "symbol", "score"], axis=1)
    originals["old_scores"] = frame.loc[masks].merge(old, on=["date", "symbol"], how="left")
    for c in columns:
        originals["old_scores"][c] = originals["old_scores"].score
    for lock, scores in members.values():
        parent = lock["arm"]
        originals[parent] = frame.loc[masks].copy()
        for side in ("long", "short"):
            values = scores["test"][side][["date", "symbol", "score"]].rename(columns={"score": f"score_{side}"})
            originals[parent] = originals[parent].merge(values, on=["date", "symbol"], how="left")
    reference = pd.read_parquet(ROOT / "outputs/bce_final_audit_v1/calendar_weekly.parquet")
    collected = []
    for parent, source in originals.items():
        targets = {}
        for date, day in source.groupby("date"):
            holdings = pick_targets(day, 20, 10, .5, .5)
            targets[date] = tuple([s for sign, s in holdings if sign == side] for side in (1, -1))
        for signal, rule, shares in (("fixed50", "fixed50", np.full(len(schedule), .5)),
                                     ("fixed_5", "full", (logit["old_fixed5"].to_numpy() > 0).astype(float)),
                                     ("unaugmented", "full", (logit["old_plain"].to_numpy() > 0).astype(float))):
            for fee, borrow in FEES:
                w = ledger(frame, schedule, targets, dict(zip(schedule.date, shares)), fee, borrow)
                if parent != "B0":
                    expected = reference.loc[(reference.model == parent) & reference.long_slots.eq(20)
                                             & reference.arm.eq(signal) & reference.rule.eq(rule)
                                             & reference.fee.eq(fee)].sort_values("date")
                    for col in ("net", "long_net", "short_net", "trading_cost", "borrow_cost"):
                        np.testing.assert_allclose(w[col], expected[col], atol=1e-12, rtol=0)
                collected.append(w.assign(phase="test", parent=parent, arm="published", signal=signal,
                                          rule=rule, fee=fee, borrow=borrow, missing_penalty=0.))
    return collected


def build_report(phase_inputs, weak_threshold):
    signals, diagnostics, economy, bins, ledgers, regime, exposures = [], [], [], [], [], [], []
    vol = pd.read_csv(TRAIN / "market_features.csv", parse_dates=["date"])
    vol_boundary = vol.loc[vol.date.between("2010-01-01", "2013-12-20"), "market_vol20"].median()
    industry = pd.read_csv(TRAIN / "universe.csv").set_index("symbol").industry_l1.to_dict()
    for phase, frame, schedule, predictions in phase_inputs:
        market = frame.groupby("date").long_r.mean().reindex(schedule.date).to_numpy()
        snap = STANDARD / ("validation" if phase == "validation" else "history")
        forecast_market = pd.read_csv(snap / "market_features.csv", parse_dates=["date"]).set_index("date")
        vol_high = forecast_market.market_vol20.reindex(schedule.date).to_numpy() >= vol_boundary
        reference = predictions["B0", "D"]["proxy"]
        weak = [(reference[:, i] < 0) & (reference[:, i] <= weak_threshold[i]) for i in (0, 1)]
        for (parent, arm), model in predictions.items():
            print("Replaying", phase, parent, arm, flush=True)
            info = dict(phase=phase, parent=parent, arm=arm)
            gap = model["returns"][:, 0] - model["returns"][:, 1]
            y = pd.DataFrame(dict(date=schedule.date, long_label=model["returns"][:, 0],
                                  short_label=model["returns"][:, 1], long_proxy=model["proxy"][:, 0],
                                  short_proxy=model["proxy"][:, 1], common_long_weak=weak[0],
                                  common_short_weak=weak[1], market=market, **model["logits"], **info))
            signals.append(y)
            for name, estimates in model["logits"].items():
                diagnostics.append(dict(**info, signal=name, basis="nominal", **forecast(gap, estimates)))
                probs = expit(estimates)
                for i in range(5):
                    take = np.isfinite(gap) & (np.minimum((probs*5).astype(int), 4) == i)
                    if take.any():
                        bins.append(dict(**info, signal=name, bin=i, weeks=int(take.sum()),
                                         predicted=probs[take].mean(), observed=(gap[take] > 0).mean()))
            choices = [("fixed50", "fixed50", np.full(len(schedule), .5))]
            for name, estimates in model["logits"].items():
                if name == "constant_prob":
                    continue
                long = estimates > 0
                choices += [(name, "full", long.astype(float)), (name, "wide", np.where(long, .7, .4))]
            target = {d: targets_for(pair) for d, pair in zip(schedule.date, model["books"])}
            base = predictions[parent, "D"]["books"]
            for j, side in enumerate(("long", "short")):
                overlap = [len(set(target[d][j]) & set(targets_for(pair)[j])) / SLOTS[j]
                           for d, pair in zip(schedule.date, base)]
                exposures.append(dict(**info, side=side, field="mean_overlap_with_D", value=np.mean(overlap)))
                names = [s for pair in target.values() for s in pair[j]]
                counts = pd.Series([industry[s] for s in names], dtype="object").value_counts()
                exposures.extend(dict(**info, side=side, field=group,
                                      value=count/(SLOTS[j]*len(schedule))) for group, count in counts.items())
            for name, rule, share in choices:
                for fee, borrow in FEES:
                    stress = (0., .2) if name in ("fixed50", "plain", "fixed5", "old_fixed5") and rule != "wide" else (0.,)
                    for missing in stress:
                        w = ledger(frame, schedule, target, dict(zip(schedule.date, share)), fee, borrow, missing)
                        w = w.assign(**info, signal=name, rule=rule, fee=fee, borrow=borrow, missing_penalty=missing)
                        ledgers.append(w)
                        if name == "fixed50" and not missing:
                            l, s = w.long_net.to_numpy()*2, w.short_net.to_numpy()*2
                            economy.append(dict(**info, basis="net", fee=fee,
                                                **condition(l, s, *weak),
                                                long_beta=pd.Series(l).cov(pd.Series(market))/np.nanvar(market, ddof=1),
                                                short_beta=pd.Series(s).cov(pd.Series(market))/np.nanvar(market, ddof=1)))
                            if fee == 10:
                                for signal, estimates in model["logits"].items():
                                    diagnostics.append(dict(**info, signal=signal, basis="half_book_net10",
                                                            **forecast(l - s, estimates)))
                        if rule in ("fixed50", "full") and name in ("fixed50", "plain", "fixed5") and not missing:
                            for label, m in (("market_up", market > 0), ("market_down", market <= 0),
                                             ("high_vol", vol_high), ("low_vol", ~vol_high)):
                                regime.append(dict(**info, signal=name, fee=fee, market_state=label,
                                                   weeks=int(m.sum()), net_bp=w.net[m].mean()*1e4))
            economy.append(dict(**info, basis="nominal_proxy", fee=0, **condition(*model["proxy"].T, *weak)))
        if phase == "test":
            old = predictions["B0", "D"]["logits"]
            ledgers.extend(original_reference(frame, schedule, pd.DataFrame(old)))
    signals = pd.concat(signals, ignore_index=True)
    weekly = pd.concat(ledgers, ignore_index=True)
    keys = ["phase", "parent", "arm", "signal", "rule", "fee", "borrow", "missing_penalty"]
    assert not weekly.duplicated([*keys, "date"]).any()
    full, annual = [], []
    for k, w in weekly.groupby(keys, sort=False):
        info = dict(zip(keys, k))
        full.append(dict(**info, **summary(w)))
        for year, sub in w.groupby(w.date.dt.year):
            annual.append(dict(**info, year=year, **summary(sub)))
    econ = pd.DataFrame(economy)
    acc = pd.DataFrame(diagnostics)
    pairs = []
    for (phase, parent), rows in signals.groupby(["phase", "parent"]):
        a, m = [rows.loc[rows.arm.eq(x)] for x in ("A", "M")]
        for side, event in (("long", "common_short_weak"), ("short", "common_long_weak")):
            pairs.append(dict(phase=phase, parent=parent, contrast="A-M", measure=side,
                              **paired(a[f"{side}_proxy"].to_numpy() - m[f"{side}_proxy"].to_numpy(), a[event].to_numpy())))
        for candidate, control in (("A", "M"), ("B", "A"), ("C", "A"), ("M", "D")):
            for fee, _ in FEES:
                v = weekly.loc[(weekly.phase==phase) & (weekly.parent==parent) & weekly.fee.eq(fee)
                               & weekly.rule.eq("full") & weekly.signal.eq("fixed5") & weekly.missing_penalty.eq(0)]
                pairs.append(dict(phase=phase, parent=parent, contrast=f"{candidate}-{control}", measure=f"net{fee}",
                                  **paired(v.loc[v.arm.eq(candidate), "net"].to_numpy() - v.loc[v.arm.eq(control), "net"].to_numpy())))
        for arm, a in rows.groupby("arm"):
            for signal in ("fixed5", "fixed5_same_step"):
                v = weekly.loc[(weekly.phase==phase) & (weekly.parent==parent) & (weekly.arm==arm)
                               & weekly.rule.eq("full") & weekly.fee.eq(10) & weekly.missing_penalty.eq(0)]
                flip = (a[signal].to_numpy() > 0) != (a.plain.to_numpy() > 0)
                diff = v.loc[v.signal.eq(signal), "net"].to_numpy() - v.loc[v.signal.eq("plain"), "net"].to_numpy()
                pairs.append(dict(phase=phase, parent=parent, contrast=f"{arm}/{signal}-plain", measure="net10",
                                  flips=int(flip.sum()), flip_week_bp=diff[flip].sum()*1e4,
                                  **paired(diff)))
    pairs = pd.DataFrame(pairs)
    for phase in ("validation", "test"):
        use = pairs.phase.eq(phase) & pairs.contrast.isin(("B-A", "C-A")) & pairs.measure.eq("net10")
        idx = pairs.loc[use].sort_values("p").index
        pairs.loc[idx, "holm_p"] = np.minimum(1., np.maximum.accumulate(pairs.loc[idx, "p"] * np.arange(len(idx), 0, -1)))
    for name, value in (("complementarity", econ), ("forecast_metrics", acc), ("calibration", pd.DataFrame(bins)),
                        ("performance", pd.DataFrame(full)), ("yearly", pd.DataFrame(annual)), ("paired", pairs),
                        ("market_states", pd.DataFrame(regime)), ("exposures", pd.DataFrame(exposures))):
        value.to_csv(OUT / f"{name}.csv", index=False)
    parquet(OUT / "weekly.parquet", weekly)
    parquet(OUT / "predictions.parquet", signals)
    return econ, acc, pd.DataFrame(full), pd.DataFrame(annual), pairs
