"""Fit causal industry heads and replay fixed B0 long baskets."""
import argparse
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from replay_kit_risk import (PARENT, ROOT, SPEC, STANDARD, metrics, paired, phase_proxy,
                             pick_targets, publish, replay, score_members, score_pair, snapshot, tail_mean)

CATALOG = ROOT / "outputs/group_fox_v1/catalog.json"
RISK = PARENT / "risk_b0_candidates_v2/risk_rows.parquet"
TAPE = STANDARD.parent / "replay_inputs_full/raw_open.parquet"
EPOCHS = {"B0": [1, 2, 3], "P6": [6, 7, 8]}
FEATURES = ["ret5", "ret20", "ret60", "vol20", "vchg"]
REGRESSIONS = ["industry_ridge", "selected_ridge", "industry_plus_residual"]
CLASSIFIERS = ["absolute_logit", "relative_logit"]


def phase_rows(directory, source, forecasts, risk):
    universe = pd.read_csv(directory / "universe.csv").set_index("symbol").industry_id
    weekly = pd.read_parquet(directory / "weekly.parquet", columns=["date", "symbol", "observed", *FEATURES])
    weekly = weekly.loc[weekly.observed & weekly.date.isin(source.date.unique())].assign(
        group=lambda f: f.symbol.map(universe))
    history = weekly.groupby(["date", "group"])[FEATURES].mean()
    rows, targets = [], {}
    for day, g in source.groupby("date"):
        targets[day] = pick_targets(g, *SPEC)
        names = [symbol for _, symbol in targets[day]]
        assert len(names) == 20 and universe.reindex(names).notna().all()
        membership = universe.loc[names]
        frame = g.set_index("symbol")
        selected = frame.loc[names]
        selected_r = selected.long_r.groupby(membership).agg(lambda v: v.mean(skipna=False))
        full = frame.loc[np.isfinite(frame.score_long)]
        full_r = full.long_r.groupby(universe).agg(lambda v: v.mean(skipna=False))
        counts = membership.value_counts().sort_index()
        df = history.loc[day].reindex(counts.index).assign(
            date=day, decision_at=g.decision_at.iloc[0],
            mature_at=g.exit_at.iloc[0].normalize() + pd.Timedelta(hours=18),
            q0=counts / 20, n=counts, selected=selected_r, industry=full_r)
        phat = forecasts.loc[day]
        df["p6_industry"] = phat.groupby(universe).mean()
        df["p6_selected"] = phat.reindex(names).groupby(membership).agg(lambda v: v.mean(skipna=False))
        df["risk"] = risk.loc[day].reindex(names).groupby(membership).agg(lambda v: v.mean(skipna=False))
        for label in ("selected", "industry"):
            values = df[label]
            df[f"{label}_relative"] = values - (values * df.q0).sum(skipna=False)
        df["residual"] = df.selected - df.industry
        rows.append(df.rename_axis("group").reset_index())
    return pd.concat(rows, ignore_index=True), targets, universe


def predict(train, frame):
    out = pd.DataFrame(index=frame.index)
    for label, arm in [("industry", REGRESSIONS[0]), ("selected", REGRESSIONS[1]),
                       ("residual", REGRESSIONS[2]), ("selected", CLASSIFIERS[0]),
                       ("selected_relative", CLASSIFIERS[1])]:
        valid = train.dropna(subset=[label, *FEATURES])
        keep = frame[FEATURES].notna().all(axis=1)
        out[arm] = np.nan
        if valid.date.nunique() < 40 or not keep.any():
            continue
        cols = [*FEATURES, "n", "p6_selected"] if arm == REGRESSIONS[2] else FEATURES
        if arm == REGRESSIONS[2]:
            valid = valid.dropna(subset=cols)
            keep &= frame[cols].notna().all(axis=1)
            if valid.date.nunique() < 40 or not keep.any():
                continue
        norm = StandardScaler().fit(valid[cols])
        x = norm.transform(valid[cols])
        x_test = norm.transform(frame.loc[keep, cols])
        y = valid[label].to_numpy()
        weight = 1 / valid.groupby("date").date.transform("size").to_numpy()
        weight /= weight.mean()
        if arm in CLASSIFIERS:
            if np.unique(y > 0).size < 2:
                continue
            model = LogisticRegression(C=.1).fit(x, y > 0, sample_weight=weight)
            out.loc[keep, arm] = model.decision_function(x_test)
        else:
            out.loc[keep, arm] = Ridge(alpha=40).fit(x, y, sample_weight=weight).predict(x_test)
    out[REGRESSIONS[2]] += out[REGRESSIONS[0]]
    return out


def tilt(q, signal, temperature):
    valid = signal.notna()
    z = signal[valid].to_numpy()
    if len(z) < 2:
        return q.copy()
    base = q[valid].to_numpy()
    target = base * np.exp((z - z.max()) / temperature)
    delta = .25 * (target / target.sum() * base.sum() - base)
    factor = min(1., .05 / max(np.abs(delta).max(), 1e-12))
    return q.add(pd.Series(delta * factor, index=q[valid].index), fill_value=0)


def main(out, preflight):
    test = pd.Series([.05, .15, .8])
    np.testing.assert_allclose(tilt(test, pd.Series([1., 1., np.nan]), 1), test)
    biased = tilt(test, pd.Series([1., 0., np.nan]), .05)
    assert biased.iloc[0] > test.iloc[0] and np.isclose(biased.sum(), 1) and biased.iloc[2] == .8
    val, hist = [STANDARD / "snapshots" / part for part in ("validation", "history")]
    proxies = [phase_proxy(d, snapshot(d), TAPE, TAPE.with_name("eligibility.parquet"), phase=p)
               for d, p in [(val, "validation"), (hist, "test")]]
    records = [r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"] in EPOCHS]
    specs = [(*[Path(r[key]) for key in ("run", "validation_scores", "lock", "test_scores")], r) for r in records]
    members, hashes = score_members(specs, snapshot(val), snapshot(hist), TAPE, proxies[0][2])
    b0, p6 = [next((lock, scores) for lock, scores in members.values() if lock["arm"] == a) for a in EPOCHS]
    assert all(member[0]["long_epochs"] == EPOCHS[arm] for arm, member in zip(EPOCHS, [b0, p6]))
    risk = pd.read_parquet(RISK, columns=["date", "symbol", "ewma"]).set_index(["date", "symbol"]).ewma
    tables, contrasts, weeks, signals = [], [], [], []
    validation = None
    for directory, phase, (frame, schedule, _) in zip((val, hist), ("validation", "test"), proxies):
        dates = pd.DatetimeIndex(schedule.date)
        assert len(dates) == (153 if phase == "validation" else 297)
        source = score_pair(frame, b0[1][phase]["long"], b0[1][phase]["short"], schedule)
        distribution = p6[1][phase]["long"].dropna(subset=["score"])
        mu, std, w = [np.stack(distribution[k]) for k in ("component_mu", "component_std", "component_weight")]
        mu_simple = (np.expm1(mu + .5 * std**2) * w).sum(axis=1)
        forecasts = distribution.assign(simple=mu_simple).set_index(["date", "symbol"]).simple
        data, intended, industry = phase_rows(directory, source, forecasts, risk)
        if phase == "validation":
            validation = data.copy()
        preds, targets = [], {}
        logits = [] if phase == "validation" else validation_logits
        for day, current in data.groupby("date"):
            train = validation.loc[validation.mature_at.lt(current.decision_at.iloc[0])]
            pred = predict(train, current)
            for arm, label in zip(CLASSIFIERS, ("selected", "selected_relative")):
                # Fit temperature against earlier prequential forecasts; never the current label.
                past = pd.concat(logits) if logits else None
                temp = 1.
                if past is not None:
                    past = past.loc[past.mature_at.lt(current.decision_at.iloc[0])].dropna(subset=[arm, label])
                    if past.date.nunique() >= 20:
                        sign = np.where(past[label] > 0, 1, -1)
                        temp = min((1., 2., .5), key=lambda t: np.logaddexp(0, -sign * past[arm]/t).mean())
                pred[f"{arm}_p"] = expit(pred[arm]/temp)
                pred[f"{arm}_temperature"] = temp
                if arm == "relative_logit":
                    y = train[label].dropna()
                    if (y > 0).any() and (y < 0).any():
                        p = pred[f"{arm}_p"]
                        pred["relative_magnitude"] = p*y[y>0].mean() + (1-p)*y[y<0].mean()
            cur = current.join(pred)
            if phase == "validation":
                logits.append(cur[["date", "mature_at", "selected", "selected_relative", *CLASSIFIERS]])
            preds.append(cur)
            cur = cur.set_index("group")
            q0 = cur.q0
            risk_signal = -cur.risk.where(cur.risk.gt(0)).map(np.log)
            anchor = tilt(q0, risk_signal, 1.)
            arms = {"b0": q0, "risk": anchor}
            for signal in ["p6_industry", "p6_selected", *REGRESSIONS, "relative_magnitude"]:
                values = cur[signal] if signal in cur else pd.Series(np.nan, index=cur.index)
                for t in (.02, .05):
                    arms[f"{signal}_T{t}"] = tilt(anchor, values, t)
            for name in CLASSIFIERS:
                arms[name] = tilt(anchor, cur[f"{name}_p"], .2)
            for arm, q in arms.items():
                delta = q - q0
                arms[arm] = q0 + delta * min(1., .05 / max(delta.abs().max(), 1e-12))
            targets[day] = {arm:{key: weight * q.loc[industry[key[1]]] / q0.loc[industry[key[1]]]
                                 for key, weight in intended[day].items()} for arm,q in arms.items()}
        if phase == "validation":
            validation_logits = logits
        signals.append(pd.concat(preds).assign(phase=phase))
        for fee, penalty in [(10, 0.), (30, 0.), (10, .2)]:
            books, fills = {}, None
            for arm in next(iter(targets.values())):
                book, events = replay(source, dates, SPEC, cost_bps=fee, missing_penalty=penalty,
                                      reweight=lambda day, _: targets[day][arm])
                current_fills = events.filled.gt(0)
                if arm == "b0":
                    fills = current_fills
                    archived = pd.read_parquet(ROOT/"outputs/kit_risk_replay_v1/weekly.parquet")
                    expected = archived.loc[(archived.phase == phase) & (archived.arm == arm)
                                            & (archived.trade_bps == fee) & (archived.missing_penalty == penalty)]
                    np.testing.assert_allclose(book.net, expected.set_index("date").loc[dates].net, atol=1e-12, rtol=0)
                    base_events = events
                else:
                    pd.testing.assert_series_equal(fills, current_fills)
                    pd.testing.assert_frame_equal(base_events[["date", "symbol"]], events[["date", "symbol"]])
                bench = data.set_index(["date", "group"]).industry
                exposure = events.filled - base_events.filled
                keys = pd.MultiIndex.from_arrays([events.date, events.symbol.map(industry)])
                benchmark = bench.reindex(keys).to_numpy()
                contribution = (exposure * np.nan_to_num(benchmark)).groupby(events.date).sum()
                case = dict(phase=phase, arm=arm, trade_bps=fee, missing_penalty=penalty)
                book["industry_bps_vs_b0"] = book.date.map(contribution)*1e4
                book["selection_and_unpriced_bps_vs_b0"] = (book.gross_ret - books.get("b0", book).gross_ret)*1e4 - book.industry_bps_vs_b0
                book["industry_priced_weight"] = events.filled.where(np.isfinite(benchmark), 0.).groupby(events.date).sum().reindex(dates).to_numpy()
                tables.append(dict(**case, **metrics(book), tail10=tail_mean(book.net.to_numpy()),
                                   industry_bps_vs_b0=book.industry_bps_vs_b0.mean(),
                                   selection_and_unpriced_bps_vs_b0=book.selection_and_unpriced_bps_vs_b0.mean(),
                                   industry_priced_weight=book.industry_priced_weight.mean()))
                weeks.append(book.assign(**case))
                for control in ["b0", "risk"]:
                    if control in books:
                        contrasts.append(dict(**case, control=control, **paired(book.net.to_numpy(), books[control].net.to_numpy())))
                books[arm] = book
            for t in (.02, .05):
                for arm, control in [(f"p6_selected_T{t}", f"p6_industry_T{t}"),
                                     (f"selected_ridge_T{t}", f"industry_ridge_T{t}"),
                                     (f"industry_plus_residual_T{t}", f"industry_ridge_T{t}")]:
                    contrasts.append(dict(phase=phase, arm=arm, trade_bps=fee, missing_penalty=penalty,
                                          control=control, **paired(books[arm].net.to_numpy(), books[control].net.to_numpy())))
            if preflight:
                print("Validation preflight passed", flush=True)
                return
        print(f"{phase}: {len(dates)} weeks replayed", flush=True)

    def save(stage):
        pd.DataFrame(tables).to_csv(stage/"metrics.csv", index=False)
        pd.DataFrame(contrasts).to_csv(stage/"paired.csv", index=False)
        pd.concat(weeks).to_parquet(stage/"weekly.parquet", index=False)
        pd.concat(signals).to_parquet(stage/"signals.parquet", index=False)
    publish(out, save)
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.out.resolve(), args.preflight)
