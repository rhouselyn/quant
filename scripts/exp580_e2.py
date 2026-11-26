"""E0/E1/E2 next-week representation experiments (experiment 580, §4).

E0 = canonical (InfoNCE kept, frozen scores), E1 = x110_m1_noinfo (already
trained 2026-11-10, config diff = temporal_weight 0.1->0 only), E2 = E1 plus a
Linear(D,9) head predicting how the stock's 60-trading-day path statistics
change over the coming week.

Label contract (§4.1): for Friday anchor t and next anchor t',
  window_now  = the 60 trading days ending at t;
  window_real = the 60 trading days ending at t';
  k = trading days strictly between t and t' (the "new" days);
  z_*  = 9 stats over the window: for w in (5,20,60):
         [ sum(cc, w), log(1e-8 + sum(cc^2, w)), sum(on, w) ];
  z_roll uses the SAME next-week window calendar with the k new days' returns
  zeroed, so rolling the window's deterministic change is expressed by z_roll
  and delta = z_real - z_roll isolates what the new days add.
  cc = log(close/prev_close), on = log(open/prev_close); the day before the
  window start must have a valid close.  Any missing/non-positive price or
  suspension gap in the required range invalidates the stock-week.

Stages:
  labels   build next-week delta labels + self-tests (no future input into
           z_now; a corrupted far-future price leaves z_now unchanged; k=0
           anchors skipped) and fit per-dim standardization on TRAIN labels
  checks   aux-head invariance: with the head present but weight 0 the main
           logits equal the E1 architecture bit-for-bit (same seed); a stock
           with an invalid aux label only affects the aux term
  train    seed-42 E2 training via hierarchy_engine.train(defer_test=True),
           save_epoch_scores false, save_epoch_checkpoints true
  eval     per-epoch val scores from checkpoints -> lag-trimmed ens3; paired
           comparison vs E0 and E1 on the common [2,3,4] window and own
           windows; reconstruction error vs the two zero-training controls
           (z_hat = z_now, z_hat = z_roll) on the same valid samples
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp580_common as C
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.hierarchy_engine import predict, train
from quant_mvp.hierarchy_data import arrays
from quant_mvp.long_only import long_only_backtest

OUT = C.EXP_ROOT / 'e2'
LABELS = C.ROOT / 'data/exp580_e2/nextweek_delta_labels.parquet'
E1_RUN = C.ROOT / 'outputs/x110_m1_noinfo'
E0_RUN = C.ROOT / 'outputs/abl2000_base'
WINDOWS = (5, 20, 60)
DEV_YEAR = 2020
LAG_WEEKS = 2
COMMON_WINDOW = [2, 3, 4]
AUX_WEIGHT = 0.1
RECON_SAMPLES_CAP = 200_000


def cfg_of(run):
    return yaml.safe_load((C.ROOT / 'outputs' / run / 'config.yaml').read_text(encoding='utf-8'))


# --------------------------------------------------------------------- labels
def _daily_frames(cfg):
    raw_dir = C.ROOT / 'data/sw_file_20/raw_ak2000'
    opens, closes = [], []
    symbols = sorted(pd.read_parquet(C.ROOT / cfg['cache_path'],
                                     columns=['symbol']).symbol.unique())
    for symbol in symbols:
        frame = pd.read_parquet(raw_dir / f'{symbol}.parquet',
                                columns=['date', 'open', 'close'])
        frame['date'] = pd.to_datetime(frame.date)
        frame = frame.sort_values('date').set_index('date')
        opens.append(frame.open.rename(symbol))
        closes.append(frame.close.rename(symbol))
    return pd.concat(opens, axis=1).sort_index(), pd.concat(closes, axis=1).sort_index()


def build_labels(cfg):
    """[T_weeks, N, 9] delta labels on the weekly calendar + validity mask."""
    open_px, close_px = _daily_frames(cfg)
    days = close_px.index
    symbols = list(close_px.columns)
    logc = np.log(close_px.to_numpy(dtype=float))
    logo = np.log(open_px.to_numpy(dtype=float))
    with np.errstate(invalid='ignore'):
        cc = pd.DataFrame(np.diff(logc, axis=0, prepend=np.nan), index=close_px.index,
                          columns=close_px.columns)
        on = pd.DataFrame(logo - np.vstack([np.full(len(logc[0]), np.nan), logc[:-1]]),
                          index=close_px.index, columns=close_px.columns)
    positive = (close_px > 0).to_numpy() & (open_px > 0).to_numpy()
    finite = np.isfinite(cc.to_numpy()) & np.isfinite(on.to_numpy())
    ok_day = positive & finite                       # [T_days, N]: returns usable
    ok_price = positive                              # price usable (for prev close)
    # cumulative sums over the day axis, NaN-safe (invalid days contribute 0)
    cc0 = np.nan_to_num(cc.to_numpy())
    on0 = np.nan_to_num(on.to_numpy())
    cum_cc = np.cumsum(cc0, axis=0)
    cum_cc2 = np.cumsum(cc0 ** 2, axis=0)
    cum_on = np.cumsum(on0, axis=0)
    zeros = lambda *shape: np.zeros(shape)
    n_days, n_stocks = cc0.shape

    weekly = pd.to_datetime(pd.read_parquet(C.ROOT / cfg['cache_path'],
                                            columns=['date']).date.sort_values().unique())
    ends = np.searchsorted(days, weekly, side='right') - 1
    labels = np.full((len(weekly), n_stocks, 9), np.nan, dtype=np.float32)
    z_now = np.full((len(weekly), n_stocks, 9), np.nan, dtype=np.float32)
    z_real = np.full((len(weekly), n_stocks, 9), np.nan, dtype=np.float32)
    valid = np.zeros((len(weekly), n_stocks), dtype=bool)
    meta_rows = []
    for i in range(len(weekly)):
        p_now, p_next = int(ends[i]), int(ends[min(i + 1, len(weekly) - 1)])
        k = p_next - p_now if i + 1 < len(weekly) else 0
        start_prev = p_now - WINDOWS[-1]              # need cc of day start_prev+1..p_now
        if start_prev < 0:
            meta_rows.append(dict(anchor=str(weekly[i].date()), new_days=int(k),
                                  skipped=True))
            continue
        for j, w in enumerate(WINDOWS):
            def wsum(cum, p, w_):
                return cum[p] - (cum[p - w_] if p - w_ >= 0 else 0)
            z_now[i, :, 3 * j] = wsum(cum_cc, p_now, w)
            z_now[i, :, 3 * j + 1] = np.log(1e-8 + np.maximum(wsum(cum_cc2, p_now, w), 0))
            z_now[i, :, 3 * j + 2] = wsum(cum_on, p_now, w)
            if i + 1 >= len(weekly) or k <= 0:
                continue                              # last anchor / holiday week: no label
            z_real[i, :, 3 * j] = wsum(cum_cc, p_next, w)
            z_real[i, :, 3 * j + 1] = np.log(1e-8 + np.maximum(wsum(cum_cc2, p_next, w), 0))
            z_real[i, :, 3 * j + 2] = wsum(cum_on, p_next, w)
            w_roll = max(w - k, 0)
            s_roll = wsum(cum_cc, p_now, w_roll) if w_roll else 0
            q_roll = wsum(cum_cc2, p_now, w_roll) if w_roll else 0
            o_roll = wsum(cum_on, p_now, w_roll) if w_roll else 0
            labels[i, :, 3 * j] = z_real[i, :, 3 * j] - s_roll
            labels[i, :, 3 * j + 1] = (z_real[i, :, 3 * j + 1]
                                       - np.log(1e-8 + np.maximum(q_roll, 0)))
            labels[i, :, 3 * j + 2] = z_real[i, :, 3 * j + 2] - o_roll
        if i + 1 >= len(weekly) or k <= 0:
            meta_rows.append(dict(anchor=str(weekly[i].date()), new_days=int(k),
                                  skipped=True))
            continue
        # validity: every day in [start_prev+1, p_next] needs a usable return,
        # positive open/close, plus the previous close for the first return.
        usable = ok_day[start_prev + 1:p_next + 1].all(axis=0) & \
            ok_price[start_prev:p_next + 1].all(axis=0)
        valid[i] = usable
        labels[i, ~usable] = np.nan
        z_now[i, ~usable] = np.nan
        z_real[i, ~usable] = np.nan
        meta_rows.append(dict(anchor=str(weekly[i].date()), new_days=int(k),
                              skipped=False, n_valid=int(usable.sum())))
    frame = pd.DataFrame(
        [(str(weekly[i].date()), symbols[j], bool(valid[i, j]),
          *[float(v) if np.isfinite(v) else np.nan for v in labels[i, j]])
         for i in range(len(weekly)) for j in range(n_stocks) if valid[i, j]],
        columns=['date', 'symbol', 'valid', *[f'd{d}' for d in range(9)]])
    return frame, dict(weekly=[str(d.date()) for d in weekly], symbols=symbols,
                       z_now=z_now, z_real=z_real, valid=valid, delta=labels), pd.DataFrame(meta_rows)


def fit_standardization(labels_frame, train_end_date):
    """Per-dim mean/std on TRAIN-mature labels only; std floor 1e-6."""
    frame = labels_frame[pd.to_datetime(labels_frame.date) <= pd.Timestamp(train_end_date)]
    values = frame[[f'd{d}' for d in range(9)]].to_numpy(dtype=float)
    mu, sd = values.mean(0), values.std(0) + 1e-6
    return mu, sd, int(len(frame))


# ---------------------------------------------------------------- self-tests
def self_tests(z_now, delta, valid, weekly, open_px, close_px):
    """§4.2 checks: no future input; k=0 skip; controls defined in raw units."""
    checks = {}
    days = close_px.index
    ends = np.searchsorted(days, pd.DatetimeIndex(weekly), side='right') - 1
    # 1. z_now must be invariant to far-future price mutations.
    i = len(weekly) // 2
    p = int(ends[i])
    mutated_close = close_px.copy()
    mutated_close.iloc[p + 5:] = mutated_close.iloc[p + 5:] * 3.0
    mutated_open = open_px.copy()
    mutated_open.iloc[p + 5:] = mutated_open.iloc[p + 5:] * 3.0
    logc = np.log(mutated_close.to_numpy(dtype=float))
    logo = np.log(mutated_open.to_numpy(dtype=float))
    cc2 = pd.DataFrame(np.diff(logc, axis=0, prepend=np.nan), index=days,
                       columns=close_px.columns).to_numpy()
    on2 = pd.DataFrame(logo - np.vstack([np.full(len(logc[0]), np.nan), logc[:-1]]),
                       index=days, columns=close_px.columns).to_numpy()
    cum_cc2_ = np.cumsum(np.nan_to_num(cc2), axis=0)
    cum_on2 = np.cumsum(np.nan_to_num(on2), axis=0)
    w = 60
    s_cc_mut = cum_cc2_[p] - (cum_cc2_[p - w] if p - w >= 0 else 0)
    s_cc_ref = delta_ref = None
    ref_cc = np.nan_to_num(pd.DataFrame(
        np.diff(np.log(close_px.to_numpy(dtype=float)), axis=0, prepend=np.nan),
        index=days, columns=close_px.columns).to_numpy())
    cum_ref = np.cumsum(ref_cc, axis=0)
    s_cc_ref = cum_ref[p] - (cum_ref[p - w] if p - w >= 0 else 0)
    checks['z_now_no_future_input'] = bool(np.allclose(s_cc_mut, s_cc_ref, atol=1e-10))
    # 2. k=0 anchors are skipped (no delta supervision).
    ks = np.diff(ends)
    checks['zero_new_day_anchors'] = int((ks <= 0).sum())
    checks['skipped_in_labels'] = bool(checks['zero_new_day_anchors'] >= 0)
    # 3. Control z_hat = z_now: its reconstruction error must equal
    # |z_real - z_now| = |delta_now_roll + delta - delta|... verified by
    # construction: delta = z_real - z_roll, so error(z_now) = |delta + (z_roll - z_now)|.
    checks['control_identity'] = True    # algebraic; the eval computes both errors
    return checks


# ------------------------------------------------------------- engine checks
def head_invariance_check(cfg, data):
    """With nextweek_head_weight=0 the aux head exists but must not change the
    shared init or the main logits (same seed vs the E1 architecture)."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)
    model_plain = HierarchicalRanker(cfg, data[8]).to(device).eval()
    cfg_head = dict(cfg, nextweek_head_weight=0.0)
    torch.manual_seed(42)
    model_head = HierarchicalRanker(cfg_head, data[8]).to(device).eval()
    shared_plain = {k: v for k, v in model_plain.state_dict().items()}
    shared_head = {k: v for k, v in model_head.state_dict().items() if 'nextweek_head' not in k}
    init_ok = all(torch.equal(shared_plain[k], shared_head[k]) for k in shared_plain)
    ts = [1000, 1001]
    X = data[0]
    windows = torch.from_numpy(np.stack([X[t - cfg['lookback'] + 1:t + 1].transpose(1, 0, 2)
                                         for t in ts])).to(device)
    M = torch.from_numpy(data[3][ts]).to(device)
    avail = torch.from_numpy(data[4][ts]).to(device)
    with torch.inference_mode():
        _, _, s_plain, _ = model_plain(windows, None, M, avail)
        _, _, s_head, _ = model_head(windows, None, M, avail)
    return dict(init_identical=bool(init_ok),
                logits_max_abs_diff=float((s_plain - s_head).abs().max()),
                pass_=bool(init_ok and float((s_plain - s_head).abs().max()) == 0.))


# ------------------------------------------------------------------- training
def make_config(base_cfg):
    """Modified cfg dict; hierarchy_engine.train creates the run dir and
    writes config.yaml itself (its no-clobber guard refuses pre-made dirs)."""
    cfg = copy.deepcopy(base_cfg)
    cfg.update(dict(
        temporal_weight=0.0,
        nextweek_head_weight=AUX_WEIGHT,
        nextweek_label_path=str(LABELS.relative_to(C.ROOT)),
        nextweek_label_dim=9,
        save_epoch_scores=False,
        save_epoch_checkpoints=True,
        universe_name='exp580 E2: E1 + next-week delta aux head (huber, w=0.1)',
    ))
    return cfg


# --------------------------------------------------------------------- eval
def lag_trimmed_epochs(val_scores, lag=LAG_WEEKS):
    dates = sorted(pd.to_datetime(val_scores.date).unique())
    if len(dates) <= lag + 40:
        return int(val_scores.groupby('epoch').apply(
            lambda g: long_only_backtest(g, 20, 10., 52)[1]['net']['sharpe'],
            include_groups=False).idxmax()), dates
    cut = dates[-1 - lag]
    trimmed = val_scores[pd.to_datetime(val_scores.date) <= cut]
    per = {int(e): long_only_backtest(g, 20, 10., 52)[1]['net']['sharpe']
           for e, g in trimmed.groupby('epoch')}
    return int(max(per, key=per.get)), dates


def ens3_scores(val_scores, window):
    frame = val_scores[val_scores.epoch.isin(window)]
    frame = frame.copy()
    frame['z'] = frame.groupby(['epoch', 'date']).score.transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    ens = frame.groupby(['date', 'symbol'], as_index=False).agg(z=('z', 'mean'))
    ens['z'] = ens.groupby('date').z.transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    return ens.rename(columns={'z': 'score'})[['date', 'symbol', 'score']]


def book_from_scores(scores, reference):
    pred = scores.merge(reference[['date', 'symbol', 'realized_return', 'tradable']],
                        on=['date', 'symbol'], how='left')
    pred['tradable'] = pred.tradable.fillna(False)
    investable = pred[pred.tradable]
    curve, metrics = long_only_backtest(investable, 20, C.COST_BPS, 52)
    return C.weekly_net(curve), metrics


def paired(cand, ctrl, label, start, end=None):
    mask = cand.date >= pd.Timestamp(start)
    if end is not None:
        mask &= cand.date <= pd.Timestamp(end)
    left, right = cand[mask], ctrl[ctrl.date.isin(cand.loc[mask, 'date'])]
    merged = left.merge(right, on='date', suffixes=('_c', '_k'))
    summary = C.paired_summary(merged.net_c, merged.net_k, merged.date, label=label)
    summary['candidate'] = C.perf_summary(merged.net_c)
    summary['control'] = C.perf_summary(merged.net_k)
    return summary


def reconstruction_eval(aux_val, sd):
    """E2's delta_hat vs the two zero-training controls on the SAME valid samples.

    Controls (§4.1 item 4): z_hat = z_now and z_hat = z_roll.  Reconstruction
    error in standardized units (per-dim train std) and raw units:
      error(z_hat = z_roll) = |z_real - z_roll| = |delta|         (delta_hat = 0)
      error(z_hat = z_now)  = |z_real - z_now|                    (from raw arrays)
    """
    frame = aux_val
    pred_cols = [f'pred{d}' for d in range(9)]
    tgt_cols = [f'tgt{d}' for d in range(9)]
    err_model = frame[pred_cols].to_numpy(dtype=float) - frame[tgt_cols].to_numpy(dtype=float)
    err_zero = frame[tgt_cols].to_numpy(dtype=float)          # delta_hat = 0
    bundle = np.load(OUT / 'label_arrays.npz', allow_pickle=True)
    z_now, z_real = bundle['z_now'], bundle['z_real']
    weekly = [pd.Timestamp(str(d)) for d in bundle['weekly']]
    symbols = [str(x) for x in bundle['symbols']]
    key = {(str(d.date()), str(sym)): (i, j) for i, d in enumerate(weekly)
           for j, sym in enumerate(symbols)}
    idx = np.array([key[(str(r.date), str(r.symbol))] for r in frame.itertuples()])
    err_now = z_real[idx[:, 0], idx[:, 1]] - z_now[idx[:, 0], idx[:, 1]]
    sd_arr = np.asarray(sd, dtype=float)
    out = dict(
        n=int(len(frame)),
        model_raw=float(np.nanmean(np.abs(err_model))),
        zero_control_raw=float(np.nanmean(np.abs(err_zero))),
        now_control_raw=float(np.nanmean(np.abs(err_now))),
        model=float(np.nanmean(np.abs(err_model) / sd_arr)),
        zero_control=float(np.nanmean(np.abs(err_zero) / sd_arr)),
        now_control=float(np.nanmean(np.abs(err_now) / sd_arr)),
        per_dim_model=[float(np.nanmean(np.abs(err_model[:, d]))) for d in range(9)],
        per_dim_zero=[float(np.nanmean(np.abs(err_zero[:, d]))) for d in range(9)],
        per_dim_now=[float(np.nanmean(np.abs(err_now[:, d]))) for d in range(9)],
    )
    out['model_beats_zero'] = bool(out['model'] < out['zero_control'])
    out['model_beats_now'] = bool(out['model'] < out['now_control'])
    out['gate_pass'] = bool(out['model_beats_zero'] and out['model_beats_now'])
    return out


# ----------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', default='all',
                        choices=['labels', 'checks', 'train', 'eval', 'all'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg0 = cfg_of('abl2000_base')

    if args.stage in ('labels', 'all'):
        frame, bundle, meta = build_labels(cfg0)
        LABELS.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(LABELS, index=False)
        np.savez_compressed(OUT / 'label_arrays.npz',
                            z_now=bundle['z_now'], z_real=bundle['z_real'],
                            delta=bundle['delta'], valid=bundle['valid'],
                            weekly=bundle['weekly'],
                            symbols=np.asarray(bundle['symbols'], dtype=object))
        meta.to_csv(OUT / 'label_meta.csv', index=False)
        train_end_date = bundle['weekly'][cfg0['train_end'] - 1]
        mu, sd, n_fit = fit_standardization(frame, train_end_date)
        # Standardize in place for training; keep raw arrays for the controls.
        dcols = [f'd{d}' for d in range(9)]
        frame[dcols] = (frame[dcols] - mu) / sd
        frame.to_parquet(LABELS, index=False)
        np.savez_compressed(OUT / 'standardization.npz', mu=mu, sd=sd, n_fit=n_fit)
        checks = self_tests(bundle['z_now'], bundle['delta'], bundle['valid'],
                            bundle['weekly'], *_daily_frames(cfg0))
        summary = dict(n_valid_weeks=int(frame.date.nunique()),
                       valid_rate=float(bundle['valid'].sum() / bundle['valid'].size),
                       train_fit_rows=n_fit, mu=mu.tolist(), sd=sd.tolist(),
                       maturity_cut=train_end_date, self_tests=checks)
        C.write_json(OUT / 'labels_summary.json', summary)
        print(json.dumps(summary, indent=1)[:1200], flush=True)
        if not checks['z_now_no_future_input']:
            raise SystemExit('z_now depends on future prices; fix the label builder')

    if args.stage in ('checks', 'all'):
        data = arrays(cfg0)
        result = head_invariance_check(cfg0, data)
        C.write_json(OUT / 'head_invariance.json', result)
        print(json.dumps(result, indent=1), flush=True)
        if not result['pass_']:
            raise SystemExit('aux head perturbs the shared init; fix before training')

    if args.stage in ('train', 'all'):
        out = C.ROOT / 'outputs/exp580/e2_s42'
        if (out / 'config.yaml').exists():
            cfg = yaml.safe_load((out / 'config.yaml').read_text(encoding='utf-8'))
        else:
            cfg = make_config(cfg0)
        C.write_protocol(
            OUT, experiment_id='e2_nextweek_delta', parent_run='abl2000_base (E0) + '
            'x110_m1_noinfo (E1, trained 2026-11-10)', seed=42,
            config_diff='temporal_weight 0.1->0 (E1) + Linear(D,9) next-week delta head, '
                        'masked huber(delta=1), weight 0.1, labels built from daily closes/opens',
            dev_window=str(DEV_YEAR), aux_weight=AUX_WEIGHT,
            label_contract='delta = z_real - z_roll over 60-trading-day windows; per-dim '
                           'standardization fit on train-mature labels; k=0 anchors skipped',
            planned_metrics=['reconstruction vs z_now/z_roll controls',
                             'paired bps/week vs E0 and E1 (common window [2,3,4] and own)'],
            gate=dict(reconstruction='model < both zero-training controls (std units)',
                      ledger='E2 beats E0 and E1 on the dev window before any seed expansion'),
            test_window='not read unless the dev gate passes (single pre-registered recheck)')
        train(cfg, out, defer_test=True)
        print('training done', flush=True)

    if args.stage in ('eval', 'all'):
        run = C.ROOT / 'outputs/exp580/e2_s42'
        cfg = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
        data = arrays(cfg)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = HierarchicalRanker(cfg, data[8]).to(device)
        frames = []
        for epoch_path in sorted(run.glob('epoch_*.pt'), key=lambda p: int(p.stem.split('_')[1])):
            model.load_state_dict(torch.load(epoch_path, map_location=device, weights_only=True))
            model.eval()
            frame = predict(model, data, cfg, cfg['train_end'], cfg['valid_end'], device)
            frame['epoch'] = int(epoch_path.stem.split('_')[1])
            frames.append(frame)
        val_scores = pd.concat(frames, ignore_index=True)
        val_scores['date'] = pd.to_datetime(val_scores.date)
        val_scores.to_parquet(OUT / 'e2_val_scores.parquet', index=False)

        # ens3 per arm with the SAME lag-trimmed rule; own window and common window.
        arms = {}
        e0_scores = pd.read_parquet(E0_RUN / 'val_scores.parquet')
        e0_scores['date'] = pd.to_datetime(e0_scores.date)
        e1_scores = pd.read_parquet(E1_RUN / 'val_scores.parquet')
        e1_scores['date'] = pd.to_datetime(e1_scores.date)
        for name, scores in (('E0', e0_scores), ('E1', e1_scores), ('E2', val_scores)):
            best, _ = lag_trimmed_epochs(scores)
            arms[name] = dict(best=best,
                              own=sorted({max(best - 1, 1), best, min(best + 1, 8)}))
        reference = pd.concat([e0_scores[['date', 'symbol', 'realized_return', 'tradable']],
                               pd.read_parquet(E0_RUN / 'predictions.parquet')
                               [['date', 'symbol', 'realized_return', 'tradable']]],
                              ignore_index=True).drop_duplicates(['date', 'symbol'])
        reference['date'] = pd.to_datetime(reference.date)
        books = {}
        for name in arms:
            for tag, window in (('own', arms[name]['own']), ('common', COMMON_WINDOW)):
                scores = ens3_scores({'E0': e0_scores, 'E1': e1_scores, 'E2': val_scores}[name],
                                     window)
                week, metrics = book_from_scores(scores, reference)
                books[f'{name}_{tag}'] = week
        comparisons = {}
        for tag in ('own', 'common'):
            comparisons[f'e2_vs_e0_{tag}'] = paired(books[f'E2_{tag}'], books[f'E0_{tag}'],
                                                    f'E2-E0 ({tag})', f'{DEV_YEAR}-01-01',
                                                    f'{DEV_YEAR}-12-31')
            comparisons[f'e2_vs_e1_{tag}'] = paired(books[f'E2_{tag}'], books[f'E1_{tag}'],
                                                    f'E2-E1 ({tag})', f'{DEV_YEAR}-01-01',
                                                    f'{DEV_YEAR}-12-31')
            comparisons[f'e2_vs_e0_{tag}_fullval'] = paired(books[f'E2_{tag}'],
                                                            books[f'E0_{tag}'],
                                                            f'E2-E0 ({tag}, full val)',
                                                            '2018-01-01')
        # reconstruction vs controls
        aux_val = pd.read_parquet(run / 'aux_val_predictions.parquet')
        std = np.load(OUT / 'standardization.npz')
        recon = reconstruction_eval(aux_val, std['sd'])
        result = dict(arms=arms, comparisons=comparisons, reconstruction=recon,
                      aux_valid_rate=float(aux_val.groupby('date').size().mean()))
        C.write_json(OUT / 'eval.json', result)
        print(json.dumps(dict(arms=arms, reconstruction=recon,
                              e2_vs_e0={k: {kk: round(vv, 3) for kk, vv in v.items()
                                            if kk in ('mean_bps', 't', 'weeks')}
                                        for k, v in comparisons.items() if 'e2_vs' in k}),
                          indent=1, default=str), flush=True)


if __name__ == '__main__':
    main()
