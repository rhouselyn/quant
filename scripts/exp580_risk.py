"""R0 / R1 / R2: portfolio risk labels and position sizing (experiment 580).

The selection is frozen (3-seed x best+-1 fusion of the canonical runs); this
script only decides how much of the account to invest.  Nothing here retrains a
score model.

  R0  Top-20 fixed, always fully invested (the D0 replay); Top-40 as the fixed
      risk control; plus a constant-exposure Top-20 book matched to the dynamic
      rule's average exposure (diagnostic, uses ex-post information by design).
  R1  Top-20 sized by an EWMA of the realised weekly variance of the same book
      (half-life 8 weeks, seeded with the mean of the first 13 mature weeks).
  R2  R1's variance with a small log correction fitted on two causal features
      (market 20-day realised variance, planned-book average past 20-day
      variance), refitted every 13 weeks on labels mature before the decision.

Risk label contract (§2.1): RV_week = sum_t daily_gross_t^2 on the *full
exposure* book, where daily_gross_t drifts the position weights with prices and
no intra-week rebalancing happens.  A week is only usable when the whole daily
open-to-open path reconciles exactly (prod(1+daily) - 1 == weekly gross to
1e-8); otherwise the week stays on the calendar with a reason.

    python scripts/exp580_risk.py --stage targets
    python scripts/exp580_risk.py --stage all
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp580_common as C
from quant_mvp.long_only import long_only_backtest, prepare_groups

RUNS = {'42': 'abl2000_base', '43': 'abl2000_base_s43', '44': 'abl2000_base_s44'}
SELECTION = {'42': [2, 3, 4], '43': [1, 2, 3], '44': [5, 6, 7]}

OUT_R0 = C.EXP_ROOT / 'r0'
OUT_R2 = C.EXP_ROOT / 'r2'

# Pre-registered risk parameters (§2.2).  Locked before any return is read.
EWMA_HALFLIFE = 8
EWMA_SEED_WEEKS = 13
R2_MIN_SAMPLES = 52
R2_REFIT_WEEKS = 13
R2_RIDGE = 0.01
R2_SCALE = 0.8
EXPOSURE_LO, EXPOSURE_HI = 0.6, 1.0
CALIB_START, CALIB_END = '2018-01-01', '2019-12-31'
DEV_YEAR = 2020
RECHECK_START = '2021-01-08'
RISK_GATE_VOL_REL = 0.03
RISK_GATE_NET_BPS = -5.0
RISK_GATE_DD_PP = 2.0
PATH_TOL = 1e-8


def cfg_of(run='abl2000_base'):
    return yaml.safe_load((C.ROOT / 'outputs' / run / 'config.yaml').read_text(encoding='utf-8'))


def _z(frame, keys, column='score', out='z'):
    frame = frame.copy()
    frame[out] = frame.groupby(keys)[column].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    return frame


# ----------------------------------------------------------------- score series
def frozen_scores(cfg):
    """One continuous 2018-2026 score series with the frozen two-step z fusion.

    The validation half is rebuilt from ``val_scores`` and the test half from
    ``epoch_scores``; D0 verified both reconstructions reproduce the stored
    frozen files exactly (``outputs/exp580/d0/fusion_check.json``).
    """
    parts = []
    for seed, run in RUNS.items():
        window = SELECTION[seed]
        frames = []
        for name, column in (('val_scores.parquet', 'date'), ('epoch_scores.parquet', 'date')):
            frame = pd.read_parquet(C.ROOT / 'outputs' / run / name)
            frame['date'] = pd.to_datetime(frame[column])
            frame = frame[frame.epoch.isin(window)]
            frame = _z(frame, ['epoch', 'date'])
            frames.append(frame.groupby(['date', 'symbol'], as_index=False).agg(z=('z', 'mean')))
        both = pd.concat(frames, ignore_index=True).drop_duplicates(['date', 'symbol'])
        both = _z(both, ['date'], column='z', out='z')
        parts.append(both.rename(columns={'z': f'z{seed}'}))
    merged = parts[0]
    for frame in parts[1:]:
        merged = merged.merge(frame, on=['date', 'symbol'], how='inner')
    cols = [f'z{s}' for s in RUNS]
    merged['score'] = merged[cols].mean(axis=1)
    flags = []
    for path in ('outputs/abl2000_base/validation_predictions.parquet',
                 'outputs/abl2000_base/predictions.parquet'):
        frame = pd.read_parquet(C.ROOT / path)
        frame['date'] = pd.to_datetime(frame.date)
        flags.append(frame[['date', 'symbol', 'tradable', 'realized_return']]
                     .drop_duplicates(['date', 'symbol']))
    flags = pd.concat(flags, ignore_index=True).drop_duplicates(['date', 'symbol'])
    merged = merged.merge(flags, on=['date', 'symbol'], how='left')
    merged['tradable'] = merged.tradable.fillna(False).astype(bool)
    return merged[['date', 'symbol', 'score', 'realized_return', 'tradable']]


# ------------------------------------------------------------------ weight replay
def replay_weights(pred, top_n=C.LONG_TOP_N, cost_bps=C.COST_BPS, exposures=None):
    """Replicate ``long_only_backtest`` and additionally export the weight path.

    ``exposures`` optionally supplies a per-period total exposure in [0, 1].
    With exposures all 1 the book must reproduce ``long_only_backtest`` exactly;
    that equivalence is the acceptance test for every sizing number below.
    Buying stock is selling cash, so the one-sided traded notional is the stock
    leg alone (the cash leg is not counted twice).
    """
    rows = []
    previous = {}
    for i, (date, names_all, logret) in enumerate(prepare_groups(pred)):
        exposure = 1. if exposures is None else float(exposures[i])
        ret = np.expm1(logret)
        returns = {s: (float(r) if np.isfinite(r) else 0.) for s, r in zip(names_all, ret)}
        names = names_all[:top_n]
        unit = exposure / len(names)
        weights = {s: unit for s in names}
        turnover = sum(abs(weights.get(s, 0.) - previous.get(s, 0.))
                       for s in set(weights) | set(previous))
        gross = sum(w * returns.get(s, 0.) for s, w in weights.items())
        net = (1 - turnover * cost_bps / 10000) * (1 + gross) - 1
        drift = {s: w * (1 + returns.get(s, 0.)) / (1 + gross) for s, w in weights.items()}
        previous = drift
        rows.append(dict(date=pd.Timestamp(date), exposure=exposure, gross=gross, net=net,
                         turnover=turnover, cash=1. - exposure, weights=dict(weights),
                         holdings=list(names)))
    return pd.DataFrame(rows)


def check_replay(pred, cfg):
    curve, metrics = long_only_backtest(pred, cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
    replay = replay_weights(pred, cfg['long_top_n'], cfg['transaction_cost_bps'])
    curve['date'] = pd.to_datetime(curve.date)
    joined = replay.merge(curve, on='date', suffixes=('', '_ref'))
    return dict(
        periods=len(joined), book_periods=metrics['periods'],
        max_abs_net_diff=float(np.max(np.abs(joined.net - joined.long_net_return))),
        max_abs_gross_diff=float(np.max(np.abs(joined.gross - joined.long_gross_return))),
        max_abs_turnover_diff=float(np.max(np.abs(joined.turnover - joined.long_turnover))),
        identical=bool(np.max(np.abs(joined.net - joined.long_net_return)) <= 1e-12
                       and np.max(np.abs(joined.turnover - joined.long_turnover)) <= 1e-12),
        book=metrics)


# --------------------------------------------------------------------- daily data
def daily_matrices(symbols):
    """Open/close prices on the market trading calendar, one column per symbol."""
    raw_dir = C.ROOT / 'data/sw_file_20/raw_ak2000'
    opens, closes = [], []
    for symbol in symbols:
        frame = pd.read_parquet(raw_dir / f'{symbol}.parquet',
                                columns=['date', 'open', 'close'])
        frame['date'] = pd.to_datetime(frame.date)
        frame = frame.sort_values('date').set_index('date')
        opens.append(frame.open.rename(symbol))
        closes.append(frame.close.rename(symbol))
    open_px = pd.concat(opens, axis=1).sort_index()
    close_px = pd.concat(closes, axis=1).sort_index()
    return open_px, close_px


def relaxed_rv(open_px, base, calendar, weekly_open):
    """Carry-forward daily path with label-anchored endpoints (sensitivity twin).

    The strict construction drops a week whenever one held name lacks an open on
    one day, and those weeks are systematically higher-movement (suspensions
    follow large moves), so the strict RV sample is biased towards quiet weeks.
    This variant keeps every week: interior prices carry the last available open
    and the endpoints are the label's own entry/exit prices, so the path
    reconciles to the weekly gross by construction while a halted name's label
    timing shifts by at most a few days.
    """
    days = open_px.index
    anchors = pd.DatetimeIndex(sorted(calendar))
    position = {d: i for i, d in enumerate(anchors)}
    rows = []
    for _, period in base.iterrows():
        date = pd.Timestamp(period.date)
        i = position[date]
        names = list(period.holdings)
        if i + 2 >= len(anchors):
            rows.append(dict(date=date, rv_week_relaxed=np.nan, relaxed_ok=False))
            continue
        start = days.searchsorted(date, side='right')
        end = days.searchsorted(anchors[i + 1], side='right')
        if start >= len(days) or end >= len(days) or end <= start:
            rows.append(dict(date=date, rv_week_relaxed=np.nan, relaxed_ok=False))
            continue
        block = open_px.loc[days[start]:days[end], names].bfill().ffill()
        values = block.to_numpy(dtype=float)
        entry_price = weekly_open.loc[anchors[i + 1], names].to_numpy(dtype=float)
        exit_price = weekly_open.loc[anchors[i + 2], names].to_numpy(dtype=float)
        # Anchor both ends on the prices the label actually trades at.
        if np.isfinite(entry_price).all():
            values[0] = entry_price
        if np.isfinite(exit_price).all():
            values[-1] = exit_price
        if not np.isfinite(values).all():
            rows.append(dict(date=date, rv_week_relaxed=np.nan, relaxed_ok=False))
            continue
        steps = values[1:] / values[:-1] - 1.
        weights = np.array([period.weights[s] for s in names], dtype=float)
        contributions = np.empty(len(steps))
        total = 1.
        for j, step in enumerate(steps):
            port = float(np.dot(weights, step))
            contributions[j] = port
            total *= 1 + port
            weights = weights * (1 + step) / (1 + port)
        rows.append(dict(date=date, rv_week_relaxed=float(np.sum(contributions ** 2)),
                         relaxed_ok=True, relaxed_reconstructed=float(total - 1),
                         relaxed_book_gross=float(period.gross),
                         relaxed_interior_missing=int(block.isna().sum().sum())))
    return pd.DataFrame(rows)


def build_risk_targets(open_px, base, calendar):
    """RV_week per period from the drifted-weight daily path (§2.1 items 2-3).

    ``calendar`` is the *full* weekly anchor calendar, not the book's dates: the
    label of week t always runs from the open of bar t+1 to the open of bar t+2,
    even when bar t+1 was dropped from the book (a holiday week), so using the
    next surviving book date would silently merge two holding periods.
    """
    days = open_px.index
    anchors = pd.DatetimeIndex(sorted(calendar))
    position = {d: i for i, d in enumerate(anchors)}
    rows = []
    for _, period in base.iterrows():
        date = pd.Timestamp(period.date)
        entry = dict(date=date, entry_at=pd.NaT, exit_at=pd.NaT, label_available_at=pd.NaT,
                     holdings=len(period.holdings))
        i = position[date]
        if i + 1 >= len(anchors):
            rows.append(dict(entry, valid_rv=False, rv_week=np.nan, n_intervals=0,
                             missing_reason='last_anchor_no_exit'))
            continue
        next_anchor = anchors[i + 1]
        start = days.searchsorted(date, side='right')
        end = days.searchsorted(next_anchor, side='right')
        if start >= len(days) or end >= len(days) or end <= start:
            rows.append(dict(entry, valid_rv=False, rv_week=np.nan, n_intervals=0,
                             missing_reason='daily_calendar_exhausted'))
            continue
        entry_day, exit_day = days[start], days[end]
        entry.update(entry_at=entry_day, exit_at=exit_day, label_available_at=exit_day)
        symbols = list(period.holdings)
        block = open_px.loc[entry_day:exit_day, symbols]
        bad = block.columns[block.isna().any()].tolist() if block.isna().any().any() else []
        if bad:
            rows.append(dict(entry, valid_rv=False, rv_week=np.nan, n_intervals=0,
                             missing_reason=f'missing_open:{len(bad)} names'))
            continue
        steps = block.to_numpy(dtype=float)
        steps = steps[1:] / steps[:-1] - 1.
        weights = np.array([period.weights[s] for s in symbols], dtype=float)
        contributions = np.empty(len(steps))
        total = 1.
        for j, step in enumerate(steps):
            port = float(np.dot(weights, step))
            contributions[j] = port
            total *= 1 + port
            weights = weights * (1 + step) / (1 + port)
        if abs(total - (1 + period.gross)) > PATH_TOL:
            rows.append(dict(entry, valid_rv=False, rv_week=np.nan, n_intervals=len(steps),
                             missing_reason=f'path_mismatch:{total - (1 + period.gross):.2e}'))
            continue
        rows.append(dict(entry, valid_rv=True, rv_week=float(np.sum(contributions ** 2)),
                         n_intervals=len(steps), reconstructed=float(total - 1),
                         book_gross=float(period.gross), missing_reason=''))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- risk models
def ewma_states(targets, halflife=EWMA_HALFLIFE, seed_weeks=EWMA_SEED_WEEKS):
    """Causal EWMA of the mature RV series, indexed by maturity.

    RV(s) becomes known at ``exit_at(s)`` (the open of the following week), so a
    decision on Friday ``d`` may only use rows with ``exit_at <= d``.  The state
    after the first ``seed_weeks`` mature rows is their mean; later rows update
    it exponentially.  Returns one state per valid row plus a per-decision
    lookup that never sees an immature label.
    """
    valid = targets[targets.valid_rv].sort_values('exit_at').reset_index(drop=True)
    alpha = 1 - 0.5 ** (1 / halflife)
    states = []
    state = None
    for k, row in valid.iterrows():
        if k < seed_weeks - 1:
            state = None
        elif k == seed_weeks - 1:
            state = float(np.mean(valid.loc[:k, 'rv_week'].to_numpy()))
        else:
            state = (1 - alpha) * state + alpha * float(row.rv_week)
        states.append(state)
    valid['v_ewma_row'] = states
    exits = valid.exit_at.to_numpy()
    per_row = valid[['date', 'v_ewma_row']].copy()

    decisions = targets[['date']].drop_duplicates().sort_values('date').reset_index(drop=True)
    lookup = []
    for date in decisions.date:
        eligible = np.where(exits <= date.to_datetime64())[0]
        lookup.append(float(valid.v_ewma_row.iloc[eligible[-1]])
                      if len(eligible) and pd.notna(valid.v_ewma_row.iloc[eligible[-1]])
                      else np.nan)
    decisions['v_ewma_decision'] = lookup
    return valid, per_row, decisions


def market_rv_features(open_px, base, window=20):
    """Causal per-decision features: market 20-day RV and planned-book average
    20-day variance, both ending at the last trading day at or before Friday."""
    rets = open_px.pct_change(fill_method=None)
    market = rets.mean(axis=1)
    index = open_px.index
    holdings = dict(zip(base.date, base.holdings))
    rows = []
    for date in sorted(base.date):
        pos = index.searchsorted(pd.Timestamp(date), side='right')
        days = index[max(pos - window, 0):pos]
        mkt = market.reindex(days).dropna().to_numpy(dtype=float)
        market_var = float(np.sum(mkt ** 2)) if len(mkt) else np.nan
        variances = []
        for symbol in holdings.get(pd.Timestamp(date), []):
            series = rets[symbol].reindex(days).dropna().to_numpy(dtype=float)
            if len(series) >= window // 2:
                variances.append(float(np.sum(series ** 2)))
        rows.append(dict(date=pd.Timestamp(date), market_var=market_var,
                         book_var=float(np.mean(variances)) if variances else np.nan,
                         book_var_names=len(variances)))
    return pd.DataFrame(rows)


def fit_r2(train, x_row):
    """One QLIKE fit of ``eta = log(v_ewma) + a + b x``, intercept unpenalised."""
    from scipy.optimize import minimize

    frame = train.dropna(subset=['v_ewma_decision', 'rv_week', 'market_var', 'book_var'])
    if len(frame) < R2_MIN_SAMPLES:
        return None, f'only {len(frame)} mature samples < {R2_MIN_SAMPLES}'
    feat = np.log(np.maximum(frame[['market_var', 'book_var']].to_numpy(dtype=float), 1e-8))
    mu, sd = feat.mean(0), feat.std(0) + 1e-6
    z = np.clip((feat - mu) / sd, -5, 5)
    # The offset must be the variance a trader could have formed at that row's
    # own decision, i.e. the EWMA state before that label matured.  Using
    # ``v_ewma_row`` here would put the row's own RV into its offset.
    offset = np.log(np.maximum(frame.v_ewma_decision.to_numpy(dtype=float), 1e-8))
    rv = np.maximum(frame.rv_week.to_numpy(dtype=float), 1e-8)

    def objective(theta):
        eta = offset + theta[0] + z @ theta[1:]
        return float(np.mean(eta + rv * np.exp(-eta)) + R2_RIDGE * np.sum(theta[1:] ** 2))

    result = minimize(objective, np.zeros(3), method='L-BFGS-B')
    if not result.success or not np.all(np.isfinite(result.x)):
        return None, f'optimiser failed: {result.message}'
    x = np.log(np.maximum(np.asarray(x_row, dtype=float), 1e-8))
    z_pred = np.clip((x - mu) / sd, -5, 5)
    return dict(theta=result.x, mu=mu, sd=sd, z=z_pred, n=len(frame)), ''


def run_risk_models(targets, features):
    """Per-decision R1 and R2 variance forecasts with a 13-week refit schedule."""
    valid, per_row, decisions = ewma_states(targets)
    valid = valid.merge(features, on='date', how='left').merge(
        decisions, on='date', how='left')
    risk = decisions.merge(features, on='date', how='left')
    # Mature rows for each decision, used only for the R2 fit.
    exits = valid.exit_at.to_numpy()
    r2_rows, fitted = [], {}
    latest, reason = None, 'not fitted yet'
    for i, row in risk.iterrows():
        if i % R2_REFIT_WEEKS == 0:
            eligible = valid.iloc[:np.searchsorted(exits, row.date.to_datetime64(), side='right')]
            latest, reason = (fit_r2(eligible, [row.market_var, row.book_var])
                              if len(eligible) else (None, 'no mature rows'))
            fitted[str(pd.Timestamp(row.date).date())] = dict(
                n=int(len(eligible)), ok=latest is not None, reason=reason,
                theta=None if latest is None else latest['theta'].tolist())
        if latest is None or not np.isfinite(row.v_ewma_decision):
            r2_rows.append(dict(date=row.date, log_v_r2=np.nan,
                                fallback_reason=reason if latest is None else 'no ewma state'))
            continue
        eta = (np.log(max(row.v_ewma_decision, 1e-8)) + latest['theta'][0]
               + float(latest['z'] @ latest['theta'][1:]))
        r2_rows.append(dict(date=row.date, log_v_r2=float(eta), fallback_reason=''))
    risk = risk.reset_index(drop=True).merge(pd.DataFrame(r2_rows), on='date', how='left')
    risk['v_r1'] = risk.v_ewma_decision
    risk['v_r2'] = np.exp(risk.log_v_r2)
    fell_back = ~np.isfinite(risk.v_r2)
    risk.loc[fell_back, 'v_r2'] = risk.loc[fell_back, 'v_r1']
    risk['r2_used_r1'] = fell_back
    return risk, per_row, pd.DataFrame([dict(refit_date=k, **v) for k, v in fitted.items()])


def calibrate(targets, first_application=f'{DEV_YEAR}-01-03'):
    """Median sqrt(RV) over 2018-2019 labels mature before the first application."""
    window = targets[(targets.valid_rv)
                     & (targets.date >= pd.Timestamp(CALIB_START))
                     & (targets.date <= pd.Timestamp(CALIB_END))
                     & (pd.to_datetime(targets.exit_at) <= pd.Timestamp(first_application))]
    target_vol = float(np.median(np.sqrt(window.rv_week.to_numpy(dtype=float))))
    return target_vol, window


def sized(pred, risk, column, cost_bps=C.COST_BPS):
    """Book with a per-period exposure taken from ``risk`` (ffill over gaps)."""
    dates = pd.DatetimeIndex(sorted(pred.date.unique()))
    mapping = risk.set_index('date')[column]
    exposure = mapping.reindex(dates).ffill().fillna(EXPOSURE_HI).to_numpy(dtype=float)
    return replay_weights(pred, C.LONG_TOP_N, cost_bps, exposures=exposure)


def perf(replay):
    return C.perf_summary(replay.net.to_numpy(dtype=float))


def compare(cand, ctrl, label, start, end=None):
    mask = (cand.date >= pd.Timestamp(start))
    if end is not None:
        mask &= cand.date <= pd.Timestamp(end)
    left = cand[mask]
    right = ctrl[ctrl.date.isin(left.date)]
    merged = left[['date', 'net', 'turnover', 'exposure']].merge(
        right[['date', 'net', 'turnover', 'exposure']], on='date', suffixes=('_c', '_k'))
    summary = C.paired_summary(merged.net_c, merged.net_k, merged.date, label=label)
    summary.update(candidate=perf(merged.rename(columns={'net_c': 'net'})),
                   control=perf(merged.rename(columns={'net_k': 'net'})),
                   candidate_turnover=float(merged.turnover_c.mean()),
                   control_turnover=float(merged.turnover_k.mean()),
                   mean_exposure_candidate=float(merged.exposure_c.mean()),
                   mean_exposure_control=float(merged.exposure_k.mean()),
                   weeks=int(len(merged)))
    summary['vol_candidate'] = summary['candidate']['vol']
    summary['vol_control'] = summary['control']['vol']
    summary['vol_reduction'] = (1 - summary['vol_candidate'] / summary['vol_control']
                                if summary['vol_control'] else None)
    summary['dd_change_pp'] = 100 * (summary['candidate']['max_drawdown']
                                     - summary['control']['max_drawdown'])
    return summary


def risk_gate(summary):
    vol_ok = summary['vol_reduction'] is not None and summary['vol_reduction'] >= RISK_GATE_VOL_REL
    net_ok = summary['mean_bps'] >= RISK_GATE_NET_BPS
    dd_ok = summary['dd_change_pp'] >= -RISK_GATE_DD_PP
    return dict(vol_reduction=summary['vol_reduction'], vol_pass=bool(vol_ok),
                net_bps=summary['mean_bps'], net_pass=bool(net_ok),
                dd_change_pp=summary['dd_change_pp'], dd_pass=bool(dd_ok),
                pass_=bool(vol_ok and net_ok and dd_ok),
                inconclusive=bool(summary['ci_lo_bps'] <= 0 <= summary['ci_hi_bps']))


def causality_checks(open_px, base, targets):
    """§2.1 item 4: no future price may enter the features, and a label delayed
    past a decision date must drop out of that decision's fit sample."""
    anchor_rows = base[base.date >= pd.Timestamp(f'{DEV_YEAR}-01-03')]
    picks = [anchor_rows.date.iloc[0], anchor_rows.date.iloc[len(anchor_rows) // 2],
             anchor_rows.date.iloc[-1]]
    features = []
    for date in picks:
        single = base[base.date == pd.Timestamp(date)].reset_index(drop=True)
        clean = market_rv_features(open_px, single)
        mutated = open_px.copy()
        later = mutated.index > pd.Timestamp(date)
        mutated.loc[later] = mutated.loc[later] * 1.5
        dirty = market_rv_features(mutated, single)
        same = bool(np.allclose(clean[['market_var', 'book_var']].to_numpy(),
                                dirty[['market_var', 'book_var']].to_numpy(),
                                equal_nan=True, atol=0, rtol=0))
        features.append(dict(date=str(pd.Timestamp(date).date()), unchanged=same))
    valid, per_row, decisions = ewma_states(targets)
    # Delay one label: everything decided before its exit must be identical.
    target = valid.iloc[len(valid) // 2]
    perturbed = targets.copy()
    idx = perturbed.index[perturbed.date == target.date][0]
    perturbed.loc[idx, 'rv_week'] = float(perturbed.loc[idx, 'rv_week']) * 10
    _, _, moved = ewma_states(perturbed)
    before = decisions.date < pd.Timestamp(target.exit_at)
    after_window = (decisions.date >= pd.Timestamp(target.exit_at)) &                    (decisions.date <= pd.Timestamp(target.exit_at) + pd.Timedelta(weeks=6))
    early_same = bool(np.allclose(decisions.loc[before, 'v_ewma_decision'].to_numpy(),
                                  moved.loc[before, 'v_ewma_decision'].to_numpy(),
                                  equal_nan=True, atol=0, rtol=0))
    late_changed = bool(not np.allclose(
        decisions.loc[after_window, 'v_ewma_decision'].to_numpy(),
        moved.loc[after_window, 'v_ewma_decision'].to_numpy(), equal_nan=True))
    return dict(perturbed_week=str(pd.Timestamp(target.date).date()),
                perturbed_exit=str(pd.Timestamp(target.exit_at).date()),
                features_no_lookahead=features,
                features_pass=all(row['unchanged'] for row in features),
                decisions_before_exit_unchanged=early_same,
                decisions_after_exit_changed=late_changed,
                n_before=int(before.sum()), n_after=int(after_window.sum()),
                pass_=bool(all(row['unchanged'] for row in features) and early_same
                           and late_changed))


def acceptance_tests(investable):
    """§2.2 acceptance: gross=1 == R0, gross=0 from flat == pure cash, and a
    pre-held book cut to zero pays the sell cost."""
    dates = sorted(investable.date.unique())
    checks = {}
    exposures = np.ones(len(dates))
    flat = replay_weights(investable, C.LONG_TOP_N, C.COST_BPS, exposures=exposures)
    reference = replay_weights(investable, C.LONG_TOP_N, C.COST_BPS)
    checks['gross_one_reproduces_r0'] = bool(
        np.allclose(flat.net.to_numpy(), reference.net.to_numpy(), atol=0, rtol=0)
        and np.allclose(flat.turnover.to_numpy(), reference.turnover.to_numpy(), atol=0, rtol=0))
    zero = replay_weights(investable, C.LONG_TOP_N, C.COST_BPS,
                          exposures=np.zeros(len(dates)))
    checks['gross_zero_from_flat'] = dict(
        max_abs_net=float(np.max(np.abs(zero.net))),
        max_turnover=float(np.max(np.abs(zero.turnover))),
        ok=bool(np.allclose(zero.net, 0.) and np.allclose(zero.turnover, 0.)))
    drop = np.ones(len(dates))
    drop[1:] = 0.
    cut = replay_weights(investable, C.LONG_TOP_N, C.COST_BPS, exposures=drop)
    sell_cost = C.COST_BPS / 10000
    expected = (1 - sell_cost) * (1 + cut.gross.iloc[1]) - 1
    checks['preheld_then_zero'] = dict(
        week2_turnover=float(cut.turnover.iloc[1]),
        week2_net=float(cut.net.iloc[1]), expected_net=float(expected),
        ok=bool(np.isclose(cut.turnover.iloc[1], 1.0)
                and np.isclose(cut.net.iloc[1], expected)))
    checks['all_ok'] = bool(checks['gross_one_reproduces_r0']
                            and checks['gross_zero_from_flat']['ok']
                            and checks['preheld_then_zero']['ok'])
    return checks


def qlike(eta, rv):
    rv = np.maximum(np.asarray(rv, dtype=float), 1e-8)
    return np.asarray(eta, dtype=float) + rv * np.exp(-np.asarray(eta, dtype=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', default='all', choices=['targets', 'all'])
    args = parser.parse_args()
    OUT_R0.mkdir(parents=True, exist_ok=True)
    OUT_R2.mkdir(parents=True, exist_ok=True)

    cfg = cfg_of()
    C.write_protocol(
        OUT_R0, experiment_id='r0r1r2_risk_sizing',
        parent_run='canonical 3seed x best+-1 fusion (rebuilt, verified vs frozen files)',
        seed='42/43/44', config_diff='no score-model change; exposure only',
        dev_window=str(DEV_YEAR), recheck_window=f'{RECHECK_START}..2026-10-16',
        cost=dict(one_way_bps=C.COST_BPS, accounting='(1-turnover*bps)*(1+gross)-1',
                  turnover='sum |target_w - drifted_w| on the stock leg'),
        risk_label='RV_week = sum(daily gross^2) on the full-exposure book; a week enters the '
                   'fit only if its daily open-to-open path reconciles to the weekly gross '
                   'within 1e-8',
        parameters=dict(ewma_halflife=EWMA_HALFLIFE, ewma_seed_weeks=EWMA_SEED_WEEKS,
                        r2_min_samples=R2_MIN_SAMPLES, r2_refit_weeks=R2_REFIT_WEEKS,
                        r2_ridge=R2_RIDGE, scale=R2_SCALE,
                        exposure_bounds=[EXPOSURE_LO, EXPOSURE_HI]),
        planned_metrics=['exposure', 'net bps/week', 'weekly vol', 'max drawdown', 'QLIKE'],
        gate=dict(vol_reduction_rel=RISK_GATE_VOL_REL, net_bps_min=RISK_GATE_NET_BPS,
                  dd_worsening_pp=RISK_GATE_DD_PP))

    scores = frozen_scores(cfg)
    scores.to_parquet(OUT_R0 / 'scores.parquet', index=False)
    investable = scores[scores.tradable].copy().reset_index(drop=True)
    check = check_replay(investable, cfg)
    C.write_json(OUT_R0 / 'replay_check.json', check)
    print(json.dumps({k: v for k, v in check.items() if k != 'book'}, indent=1), flush=True)
    if not check['identical']:
        raise SystemExit('weight replay does not reproduce long_only_backtest; refusing to size')

    base = replay_weights(investable, C.LONG_TOP_N, C.COST_BPS)
    symbols = sorted(scores.symbol.unique())
    open_px, _ = daily_matrices(symbols)
    print(f'daily matrix {open_px.shape} {open_px.index.min().date()}..'
          f'{open_px.index.max().date()}', flush=True)

    calendar = pd.DatetimeIndex(sorted(pd.to_datetime(pd.read_parquet(
        C.ROOT / cfg['cache_path'], columns=['date']).date).unique()))
    targets = build_risk_targets(open_px, base, calendar)
    weekly_open = pd.read_parquet(C.ROOT / cfg['cache_path'],
                                  columns=['date', 'symbol', 'open', 'close'])
    weekly_open['date'] = pd.to_datetime(weekly_open.date)
    weekly_open = weekly_open.set_index(['date', 'symbol'])
    w_open = weekly_open.open.unstack('symbol').reindex(calendar)
    targets = targets.merge(relaxed_rv(open_px, base, calendar, w_open),
                            on='date', how='left')
    targets.to_parquet(OUT_R0 / 'risk_targets.parquet', index=False)
    reasons = targets[~targets.valid_rv].missing_reason.str.split(':').str[0].value_counts()
    usable_share = float(targets.valid_rv.mean())
    after_start = targets[targets.date >= pd.Timestamp(f'{DEV_YEAR}-01-03')]
    print(f'RV usable weeks {int(targets.valid_rv.sum())}/{len(targets)} '
          f'({usable_share:.2%}); dev+ weeks '
          f'{int(after_start.valid_rv.sum())}/{len(after_start)}; reasons {reasons.to_dict()}',
          flush=True)

    # §2.1 item 3: if complete weeks fall short of 95% of the development window,
    # check whether the missing weeks concentrate in high-risk periods.
    gross_by_date = base.set_index('date').gross
    targets['abs_gross'] = targets.date.map(gross_by_date).abs()
    targets['abs_gross'] = pd.to_numeric(targets.abs_gross, errors='coerce')
    quality = targets.groupby(targets.date.dt.year).agg(
        weeks=('valid_rv', 'size'), usable=('valid_rv', 'sum'))
    quality['share'] = quality.usable / quality.weeks
    usable_abs = targets.loc[targets.valid_rv, 'abs_gross'].dropna()
    missing_abs = targets.loc[~targets.valid_rv, 'abs_gross'].dropna()
    dev_window = targets[(targets.date >= pd.Timestamp(f'{DEV_YEAR}-01-01'))
                         & (targets.date <= pd.Timestamp(f'{DEV_YEAR}-12-31'))]
    relaxed = targets.dropna(subset=['rv_week_relaxed'])
    relaxed_share = float(len(relaxed) / len(targets))
    data_quality = dict(
        relaxed_usable_weeks=int(len(relaxed)), relaxed_usable_share=relaxed_share,
        relaxed_mean_rv=float(relaxed.rv_week_relaxed.mean()) if len(relaxed) else None,
        strict_mean_rv=float(targets.loc[targets.valid_rv, 'rv_week'].mean()),
        relaxed_vs_strict_rv_ratio=(float(relaxed.rv_week_relaxed.mean()
                                          / targets.loc[targets.valid_rv, 'rv_week'].mean())
                                    if len(relaxed) else None),
        per_year=quality.share.round(4).to_dict(),
        dev_usable=int(dev_window.valid_rv.sum()), dev_weeks=int(len(dev_window)),
        dev_share=float(dev_window.valid_rv.mean()),
        usable_abs_gross_mean=float(usable_abs.mean()),
        missing_abs_gross_mean=float(missing_abs.mean()) if len(missing_abs) else None,
        missing_weeks=int(len(missing_abs)),
        missing_vs_usable_ratio=(float(missing_abs.mean() / usable_abs.mean())
                                 if len(missing_abs) and usable_abs.mean() else None),
        threshold=0.95,
        below_threshold=bool(dev_window.valid_rv.mean() < 0.95),
        interpretation='missing weeks are not higher-movement than usable weeks'
                       if len(missing_abs) and missing_abs.mean() <= usable_abs.mean()
                       else 'missing weeks are higher-movement; treat the risk read as BLOCKED_DATA')
    C.write_json(OUT_R0 / 'risk_label_quality.json', data_quality)
    print(json.dumps(data_quality, indent=1, default=str), flush=True)

    features = market_rv_features(open_px, base)
    risk, per_row, fit_audit = run_risk_models(targets, features)
    target_vol, calibration = calibrate(targets)
    for column, name in (('v_r1', 'gross_r1'), ('v_r2', 'gross_r2')):
        risk[name] = np.clip(R2_SCALE * target_vol / np.sqrt(risk[column].clip(lower=1e-12)),
                             EXPOSURE_LO, EXPOSURE_HI)
    risk.to_parquet(OUT_R2 / 'risk_predictions.parquet', index=False)
    fit_audit.to_csv(OUT_R2 / 'fit_audit.csv', index=False)

    r0 = base
    r1 = sized(investable, risk, 'gross_r1')
    r2 = sized(investable, risk, 'gross_r2')
    top40 = replay_weights(investable, C.RISK_CONTROL_TOP_N, C.COST_BPS)

    segments = dict(dev=(f'{DEV_YEAR}-01-01', f'{DEV_YEAR}-12-31'),
                    recheck=(RECHECK_START, None),
                    calibration=(CALIB_START, CALIB_END))
    matched = {}
    for name, book in (('r1', r1), ('r2', r2)):
        for seg in ('dev', 'recheck'):
            start, end = segments[seg]
            mask = book.date >= pd.Timestamp(start)
            if end is not None:
                mask &= book.date <= pd.Timestamp(end)
            avg = float(book.loc[mask, 'exposure'].mean())
            constant = np.full(len(book), avg)
            reviewed = replay_weights(investable, C.LONG_TOP_N, C.COST_BPS, exposures=constant)
            matched[f'{name}_{seg}'] = dict(mean_exposure=avg, book=reviewed)

    qrows = risk[(risk.date >= pd.Timestamp(f'{DEV_YEAR}-01-03'))].copy()
    qrows = qrows[qrows.v_r1.notna() & qrows.v_r2.notna()]
    qrows = qrows.merge(targets[['date', 'rv_week', 'valid_rv']], on='date', how='left')
    qrows = qrows[qrows.valid_rv & qrows.rv_week.notna()]
    qrows['L_r1'] = qlike(np.log(qrows.v_r1), qrows.rv_week)
    qrows['L_r2'] = qlike(np.log(qrows.v_r2), qrows.rv_week)
    qrows['dL'] = qrows.L_r2 - qrows.L_r1
    half = len(qrows) // 2
    qlike_summary = dict(
        weeks=int(len(qrows)), mean_dL=float(qrows.dL.mean()),
        dev_mean_dL=float(qrows[qrows.date.dt.year == DEV_YEAR].dL.mean()),
        recheck_mean_dL=float(qrows[qrows.date >= pd.Timestamp(RECHECK_START)].dL.mean()),
        first_half_dL=float(qrows.dL.iloc[:half].mean()),
        second_half_dL=float(qrows.dL.iloc[half:].mean()),
        share_r2_better=float((qrows.dL < 0).mean()),
        r2_better=bool(qrows.dL.mean() < 0))
    qrows.to_csv(OUT_R2 / 'qlike.csv', index=False)

    metrics = dict(
        data_quality=data_quality,
        rv=dict(usable_weeks=int(targets.valid_rv.sum()), total_weeks=len(targets),
                usable_share=usable_share, reasons=reasons.to_dict(),
                dev_plus_usable=int(after_start.valid_rv.sum()),
                dev_plus_total=len(after_start),
                target_vol=target_vol,
                calibration_weeks=int(len(calibration)),
                calibration_window=[str(calibration.entry_at.min().date()),
                                    str(calibration.entry_at.max().date())]
                if len(calibration) else None),
        qlike=qlike_summary,
        exposure=dict(
            r1_dev=float(r1.loc[(r1.date >= pd.Timestamp(segments['dev'][0]))
                                & (r1.date <= pd.Timestamp(segments['dev'][1])), 'exposure'].mean()),
            r2_dev=float(r2.loc[(r2.date >= pd.Timestamp(segments['dev'][0]))
                                & (r2.date <= pd.Timestamp(segments['dev'][1])), 'exposure'].mean()),
            r1_recheck=float(r1.loc[r1.date >= pd.Timestamp(RECHECK_START), 'exposure'].mean()),
            r2_recheck=float(r2.loc[r2.date >= pd.Timestamp(RECHECK_START), 'exposure'].mean()),
            r2_fallback_weeks=int(risk.r2_used_r1.sum())),
        books=dict(r0=perf(r0), r1=perf(r1), r2=perf(r2), top40=perf(top40)),
        comparisons={}, gates={})
    for seg in ('dev', 'recheck'):
        start, end = segments[seg]
        metrics['comparisons'][f'r1_vs_r0_{seg}'] = compare(r1, r0, f'R1-R0 ({seg})', start, end)
        metrics['comparisons'][f'r2_vs_r1_{seg}'] = compare(r2, r1, f'R2-R1 ({seg})', start, end)
        metrics['comparisons'][f'r2_vs_r0_{seg}'] = compare(r2, r0, f'R2-R0 ({seg})', start, end)
        metrics['comparisons'][f'r2_vs_matched_{seg}'] = compare(
            r2, matched[f'r2_{seg}']['book'], f'R2-R0matched ({seg})', start, end)
        metrics['comparisons'][f'top40_vs_r0_{seg}'] = compare(
            top40, r0, f'Top40-R0 ({seg})', start, end)
    metrics['gates'] = {k: risk_gate(v) for k, v in metrics['comparisons'].items()}
    acceptance = acceptance_tests(investable)
    causality = causality_checks(open_px, base, targets)
    C.write_json(OUT_R0 / 'causality.json', causality)
    acceptance['causality'] = causality
    C.write_json(OUT_R0 / 'acceptance.json', acceptance)
    metrics['acceptance'] = acceptance
    # §2.2 adoption rule: R2 needs a better (negative) QLIKE difference in the
    # development window, the same sign in both halves, and to pass the risk gate.
    metrics['r2_adopt'] = dict(
        dev_mean_dL=qlike_summary['dev_mean_dL'],
        halves=(qlike_summary['first_half_dL'], qlike_summary['second_half_dL']),
        qlike_pass=bool(qlike_summary['dev_mean_dL'] < 0
                        and qlike_summary['first_half_dL'] < 0
                        and qlike_summary['second_half_dL'] < 0),
        risk_gate_pass=bool(metrics['gates']['r2_vs_r0_dev']['pass_']),
        adopt=bool(qlike_summary['dev_mean_dL'] < 0
                   and qlike_summary['first_half_dL'] < 0
                   and qlike_summary['second_half_dL'] < 0
                   and metrics['gates']['r2_vs_r0_dev']['pass_']))
    metrics['r1_keep'] = bool(metrics['gates']['r1_vs_r0_dev']['pass_']
                              or metrics['gates']['r1_vs_r0_recheck']['pass_'])
    metrics['matched_exposure'] = {k: v['mean_exposure'] for k, v in matched.items()}
    C.write_json(OUT_R2 / 'metrics.json', metrics)

    weekly = r0[['date']].copy()
    for name, book in (('r0', r0), ('r1', r1), ('r2', r2), ('top40', top40)):
        weekly = weekly.merge(
            book[['date', 'net', 'turnover', 'exposure']].rename(columns={
                'net': f'net_{name}', 'turnover': f'turnover_{name}',
                'exposure': f'exposure_{name}'}), on='date', how='outer')
    weekly = weekly.merge(risk[['date', 'v_r1', 'v_r2', 'gross_r1', 'gross_r2']],
                          on='date', how='left')
    weekly = weekly.merge(targets[['date', 'valid_rv', 'rv_week', 'n_intervals']],
                          on='date', how='left')
    weekly.to_csv(OUT_R2 / 'weekly.csv', index=False)
    print(json.dumps(dict(qlike=qlike_summary, exposure=metrics['exposure'],
                          gates={k: v['pass_'] for k, v in metrics['gates'].items()},
                          acceptance=acceptance, causality=causality,
                          r2_adopt=metrics['r2_adopt'],
                          r1_keep=metrics['r1_keep']),
                     indent=1, default=str), flush=True)


if __name__ == '__main__':
    main()
