"""U0 / U1: score the frozen model on an extended pool (experiment 580).

The canonical model is a pure per-stock function: it has no cross-stock block,
no market FiLM and no daily branch, and its L-G-L-G-L relation gates are frozen
at exactly zero (D0 ``identity_check.json``).  Each stock's score therefore
depends only on its own 40-week window, so extending the universe changes the
*selection pool*, not the function.  This script fixes the input contract that
makes that literally true:

* the training-window mean/std and every week's cross-sectional mean/std are
  taken from the **original 580** (the "reference" universe), so the reference
  names are only used for normalisation and never enter the wide-pool ranking;
* the 577 overlap names reuse the canonical ``arrays()`` matrix verbatim, and
  the wide cache is independently reconciled against it (recompute from the
  wide cache, assert bit-equality) so a source mismatch cannot hide;
* new names are standardised against the same 580 reference and use the same
  carry-forward rule.

U0 scores only the overlap sub-pool of the wide cache (a data-path test), U1
scores the whole wide pool.  The two must agree on the overlap to the D0
tolerance; then U1 is compared with the overlap-pool book on identical weeks,
costs and execution.

    python scripts/exp580_u1.py --stage wide-inputs
    python scripts/exp580_u1.py --stage all
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp580_common as C
from quant_mvp.hierarchy_data import arrays, board_limit
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.long_only import long_only_backtest, prepare_groups

OUT = C.EXP_ROOT / 'u1'
WIDE_CACHE = C.ROOT / 'data/exp580_wide_ak/weekly_fri_path30'
WIDE_UNIVERSE = C.ROOT / 'data/exp580_wide_ak/universe.csv'

# Pre-registered windows.  2020 is the development read (§0.2 item 2): the
# 2021-2026 section has already been used for exploration, so it is a single
# pre-registered re-check, reported once and never used to pick a variant.
DEV_YEAR = 2020
RECHECK_START = '2021-01-08'
GATE_BPS = 5.0
GATE_DD_PP = 2.0


def cfg_of(run='abl2000_base'):
    return yaml.safe_load((C.ROOT / 'outputs' / run / 'config.yaml').read_text(encoding='utf-8'))


def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_frozen():
    cfg = cfg_of()
    data = arrays(cfg)
    model = HierarchicalRanker(cfg, data[8]).to(device())
    model.load_state_dict(torch.load(C.ROOT / 'outputs/abl2000_base/best.pt',
                                    map_location=device(), weights_only=True))
    model.eval()
    return cfg, data, model


def _reorder_amount(panel_amount, position, overlap):
    """Weekly traded amount for the control (overlap) columns, in ``overlap`` order."""
    return panel_amount[:, [position[s] for s in overlap]]


def _panel(cache_path, symbols, dates, feats):
    panel = pd.read_parquet(cache_path)
    panel['date'] = pd.to_datetime(panel.date)
    index = pd.MultiIndex.from_product([dates, symbols], names=['date', 'symbol'])
    aligned = panel.set_index(['date', 'symbol']).reindex(index)
    # Keep the source dtype (float32): the canonical ``arrays`` arithmetic runs in
    # that precision, so casting to float64 would make the overlap comparison
    # fail on last-bit differences rather than on real data differences.
    raw = aligned[feats].to_numpy().reshape(len(dates), len(symbols), len(feats))
    observed = aligned.observed.to_numpy().reshape(len(dates), len(symbols)).astype(bool)
    open_ = aligned.open.to_numpy(dtype=float).reshape(len(dates), len(symbols))
    close = aligned.close.to_numpy(dtype=float).reshape(len(dates), len(symbols))
    amount = aligned.amount.to_numpy(dtype=float).reshape(len(dates), len(symbols))
    return raw, observed, open_, close, amount


def build_wide(cfg, data580):
    """Wide-pool inputs on the canonical 580 reference scale.

    Returns the canonical 577 overlap rows verbatim plus newly standardised rows
    for the added names, and asserts that recomputing the overlap inputs from
    the wide cache reproduces the canonical matrix exactly.
    """
    X580, y580, valid580, M, avail580, obs580, dates, sym580, ids580 = data580[:9]
    trad580 = data580[12]
    dates = np.asarray(dates)
    feats = list(cfg['feature_names'])
    cache580 = str(C.ROOT / cfg['cache_path'])
    cut = cfg['train_end']

    raw580, obs580b, open580, close580, _ = _panel(cache580, list(sym580), dates, feats)
    if not np.array_equal(obs580b, obs580):
        raise AssertionError('canonical observed mask changed; refusing to build the wide pool')
    fit_mask = obs580b[:cut] & np.isfinite(raw580[:cut]).all(axis=2)
    mu, sd = raw580[:cut][fit_mask].mean(0), raw580[:cut][fit_mask].std(0) + 1e-6
    scaled580 = np.clip((np.nan_to_num(raw580) - mu) / sd, -8, 8)
    cmean = np.zeros((len(dates), len(feats)))
    cstd = np.zeros((len(dates), len(feats)))
    for t in range(len(dates)):
        mask = obs580b[t] & np.isfinite(raw580[t]).all(axis=1)
        if mask.any():
            cmean[t] = scaled580[t, mask].mean(0)
            cstd[t] = scaled580[t, mask].std(0) + 1e-6
        elif t:
            # A week in which nothing traded (Spring Festival) has no reference
            # cross-section; ``arrays`` copies the previous row, so the
            # reference statistics must too or the whole week diverges.
            cmean[t], cstd[t] = cmean[t - 1], cstd[t - 1]

    wide_universe = pd.read_csv(WIDE_UNIVERSE).set_index('symbol')
    audit = pd.read_csv(WIDE_CACHE / 'prepare_audit.csv')
    sym_wide = sorted(audit.symbol.unique())
    raw_w, obs_w, open_w, close_w, amount_w = _panel(str(WIDE_CACHE / 'weekly.parquet'),
                                                    sym_wide, dates, feats)
    position = {s: i for i, s in enumerate(sym_wide)}
    overlap = [s for s in sym580 if s in position]
    base_positions = np.array([position[s] for s in overlap])
    base_in_wide = np.array([list(sym580).index(s) for s in overlap])

    # Independent recompute of the overlap inputs from the wide cache: opening
    # the wide cache and re-standardising must reproduce the canonical matrix.
    scaled_w = np.clip((np.nan_to_num(raw_w) - mu) / sd, -8, 8)
    X_check = np.zeros_like(scaled_w)
    mask_w = obs_w & np.isfinite(raw_w).all(axis=2)
    for t in range(len(dates)):
        if mask_w[t].any():
            X_check[t] = np.clip((scaled_w[t] - cmean[t]) / cstd[t], -6, 6)
            if t:
                X_check[t, ~mask_w[t]] = X_check[t - 1, ~mask_w[t]]
        elif t:
            X_check[t] = X_check[t - 1]
    # ``arrays`` stores X as float32, so the comparison must be made in that
    # precision; the pre-cast arithmetic is identical.
    overlap_diff = float(np.nanmax(np.abs(
        X_check.astype(np.float32)[:, base_positions] - X580[:, base_in_wide])))
    obs_diff = int((obs_w[:, base_positions] != obs580[:, base_in_wide]).sum())

    base_set = set(overlap)
    new_positions = [i for i in range(len(sym_wide)) if sym_wide[i] not in base_set]
    new_symbols = [sym_wide[i] for i in new_positions]
    # The canonical-only names (580 minus the 577 overlap) are not in the wide
    # pool at all, so both arms are built from the wide pool alone: control =
    # the 577 overlap names, candidate = all 1,893.
    canonical_positions = [list(sym580).index(s) for s in overlap]
    X = np.concatenate([X580[:, canonical_positions].astype(np.float32),
                        X_check[:, new_positions].astype(np.float32)], axis=1)
    symbols = list(overlap) + new_symbols

    coverage = pd.DataFrame(mask_w).rolling(cfg['lookback'],
                                            min_periods=cfg['lookback']).sum().to_numpy()
    avail_w = mask_w & (coverage >= cfg.get('min_history_weeks', 32))
    available = np.concatenate([avail580[:, canonical_positions].astype(bool),
                                avail_w[:, new_positions]], axis=1)

    # The limit mask must follow the wide panel's own column order.
    limit = board_limit(sym_wide, dates)
    y = np.full_like(open_w, np.nan)
    entry_, exit_ = open_w[1:-1], open_w[2:].copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        gap_exit = exit_ / close_w[1:-1] - 1
    exit_ = np.where(~np.isfinite(exit_) | (gap_exit <= -limit[2:]), close_w[2:], exit_)
    with np.errstate(divide='ignore', invalid='ignore'):
        y[:-2] = np.log(exit_ / entry_)
    tradable = np.zeros_like(open_w, dtype=bool)
    with np.errstate(divide='ignore', invalid='ignore'):
        gap_entry = open_w[1:] / close_w[:-1] - 1
    tradable[:-1] = np.isfinite(open_w[1:]) & (open_w[1:] > 0) & (gap_entry < limit[1:])
    y_wide = np.concatenate([y580[:, canonical_positions], y[:, new_positions]], axis=1)
    valid_wide = np.concatenate([valid580[:, canonical_positions],
                                np.isfinite(y[:, new_positions])], axis=1)
    trad_wide = np.concatenate([trad580[:, canonical_positions].astype(bool),
                                tradable[:, new_positions]], axis=1)

    ids = np.concatenate([ids580[canonical_positions].astype(np.int64),
                          wide_universe.loc[new_symbols, 'industry_id'].to_numpy(dtype=np.int64)])
    is_baseline = np.concatenate([np.ones(len(overlap), dtype=bool),
                                 np.zeros(len(new_positions), dtype=bool)])
    checks = dict(overlap_symbols=len(overlap), new_symbols=len(new_positions),
                  total_symbols=len(symbols),
                  overlap_feature_max_abs_diff=overlap_diff,
                  overlap_observed_mismatches=obs_diff,
                  overlap_inputs_identical=bool(overlap_diff == 0. and obs_diff == 0),
                  feature_mean_from='canonical 580 train window',
                  cross_section_from='canonical 580 available names per anchor',
                  n_industries=int(ids.max()) + 1,
                  industry_sizes=np.bincount(ids).tolist(),
                  constructed_at=pd.Timestamp.now(tz='Asia/Shanghai').isoformat())
    # U1-F sensitivity inputs: the same features but the per-anchor reference
    # cross-section taken over the whole wide pool instead of the 580 names.
    avail_w_all = mask_w & (pd.DataFrame(mask_w).rolling(
        cfg['lookback'], min_periods=cfg['lookback']).sum().to_numpy()
        >= cfg.get('min_history_weeks', 32))
    X_pool = np.zeros_like(scaled_w)
    for t in range(len(dates)):
        keep = avail_w_all[t]
        if keep.any():
            mean = scaled_w[t, keep].mean(0)
            std = scaled_w[t, keep].std(0) + 1e-6
            X_pool[t] = np.clip((scaled_w[t] - mean) / std, -6, 6)
            if t:
                X_pool[t, ~mask_w[t]] = X_pool[t - 1, ~mask_w[t]]
        elif t:
            X_pool[t] = X_pool[t - 1]
    X_wide_ref = np.concatenate([X_pool[:, [position[s] for s in overlap]].astype(np.float32),
                                 X_pool[:, new_positions].astype(np.float32)], axis=1)

    amount = np.concatenate([_reorder_amount(amount_w, position, overlap),
                             amount_w[:, new_positions]], axis=1)
    return dict(X=X, y=y_wide, valid=valid_wide, available=available, tradable=trad_wide,
                symbols=symbols, ids=ids, is_baseline=is_baseline, dates=dates,
                amount=amount, X_wide_ref=X_wide_ref, checks=checks)


def set_industry_layout(model, ids):
    """Re-register the padded industry layout for a different universe.

    ``HierarchicalRanker`` caches its padded layout as buffers built from the
    construction-time ``industry_ids``.  The weights are untouched; only the
    buffer (persistent) and the non-persistent index buffers change, so the
    frozen score head still sees the same per-stock function.  ``relate`` takes
    its fast path when the passed ids equal the registered buffer.
    """
    ids_t = torch.as_tensor(np.ascontiguousarray(np.asarray(ids)), dtype=torch.long)
    n = int(ids_t.max()) + 1
    counts = torch.bincount(ids_t, minlength=n)
    if int(counts.min()) < 1:
        raise ValueError(f'empty industry group in the new layout: {counts.tolist()}')
    model.register_buffer('industry_ids', ids_t)
    model.n_industries = n
    model.group_sizes = counts.tolist()
    model.group_size = int(counts.max())
    order = torch.argsort(ids_t, stable=True)
    slots, real_pos, pad_valid, cursor = [], [], [], 0
    for g, size in enumerate(model.group_sizes):
        base = g * model.group_size
        slots.extend(order[cursor:cursor + size].tolist())
        real_pos.extend((base + torch.arange(size)).tolist())
        slots.extend([int(order[0])] * (model.group_size - size))
        pad_valid.extend([True] * size + [False] * (model.group_size - size))
        cursor += size
    # Registered after the module already sits on its device, so the index
    # buffers must be created there explicitly (register_buffer does not
    # inherit the module's device).
    dev = model.score.weight.device
    model.register_buffer('_slots', torch.as_tensor(slots, device=dev), persistent=False)
    model.register_buffer('_real_pos', torch.as_tensor(real_pos, device=dev), persistent=False)
    model.register_buffer('_pad_valid', torch.tensor(pad_valid, device=dev), persistent=False)
    model.register_buffer('_inverse', torch.argsort(order).to(dev), persistent=False)
    return model


@torch.inference_mode()
def score_pool(model, X, available, anchors, lookback, chunk=1024):
    """Per-stock frozen score: encode -> final_norm -> normalise -> score.

    Verified equal to ``predict`` on the canonical pool to 0.0 (D0).  Scores of
    unavailable names are NaN.
    """
    dev = device()
    out = np.full((len(anchors), X.shape[1]), np.nan, dtype=np.float32)
    for row, t in enumerate(anchors):
        window = X[t - lookback + 1:t + 1].transpose(1, 0, 2)
        parts = []
        for start in range(0, window.shape[0], chunk):
            block = torch.from_numpy(window[start:start + chunk]).to(dev)
            temporal = model.encode(block[None])[0]
            value = model.score(F.normalize(model.final_norm(temporal), dim=-1)).squeeze(-1)
            parts.append(value.float().cpu())
        score = torch.cat(parts).numpy()
        score[~available[t]] = np.nan
        out[row] = score
    return out


@torch.inference_mode()
def score_full_path(model, X, available, anchors, lookback):
    """Same anchors through ``relate`` (padded industry layout), for the check
    that the wide padded layout does not leak across industries.

    No market features are supplied (zeros): the relation gates are frozen at
    zero, so neither the market token nor the industry tokens reach the score
    head, and D0 verified this path equals the per-stock path exactly.
    """
    dev = device()
    out = {}
    for t in anchors:
        windows = torch.from_numpy(X[t - lookback + 1:t + 1].transpose(1, 0, 2)[None]).to(dev)
        mask = torch.from_numpy(available[t]).to(dev)[None]
        market = torch.zeros(1, 6, device=dev)
        _, _, scores, _ = model(windows, None, market, mask)
        values = scores[0].float().cpu().numpy().copy()
        values[~available[t]] = np.nan
        out[t] = values
    return out


def as_predictions(scores, anchors, dates, symbols, y, valid, available, tradable,
                   is_baseline):
    frames = []
    for row, t in enumerate(anchors):
        frame = pd.DataFrame(dict(
            date=str(pd.Timestamp(dates[t]).date()), symbol=symbols,
            score=scores[row],
            realized_return=np.where(valid[t], y[t], np.nan),
            tradable=tradable[t], is_baseline_member=is_baseline))
        frame['available'] = available[t]
        frames.append(frame)
    pred = pd.concat(frames, ignore_index=True)
    pred['raw_score'] = pred.score
    ics = {}
    for date, group in pred.groupby('date'):
        keep = group.available & np.isfinite(group.realized_return)
        sub = group[keep]
        ics[date] = (float(sub.score.corr(sub.realized_return, method='spearman'))
                     if len(sub) > 2 else np.nan)
    pred['rank_ic'] = pred['date'].map(ics)
    return pred[['date', 'symbol', 'raw_score', 'score', 'available', 'is_baseline_member',
                 'tradable', 'realized_return', 'rank_ic']]


def book(pred, top_n=C.LONG_TOP_N):
    """Top-N book on a prediction frame restricted to available, tradable names."""
    frame = pred[pred.available & pred.tradable.fillna(False)].copy()
    curve, metrics = long_only_backtest(frame, top_n, C.COST_BPS, 52)
    return C.weekly_net(curve), metrics


def window_stats(cand, ctrl, label, start=None, end=None):
    left = cand if start is None else cand[cand.date >= pd.Timestamp(start)]
    right = ctrl if start is None else ctrl[ctrl.date >= pd.Timestamp(start)]
    if end is not None:
        left = left[left.date <= pd.Timestamp(end)]
        right = right[right.date <= pd.Timestamp(end)]
    merged = left.merge(right, on='date', suffixes=('_cand', '_ctrl'))
    summary = C.paired_summary(merged.net_cand, merged.net_ctrl, merged.date, label=label)
    summary['candidate_perf'] = C.perf_summary(merged.net_cand)
    summary['control_perf'] = C.perf_summary(merged.net_ctrl)
    summary['candidate_turnover'] = float(merged.turnover_cand.mean())
    summary['control_turnover'] = float(merged.turnover_ctrl.mean())
    summary['drawdown_change_pp'] = 100 * (summary['candidate_perf']['max_drawdown']
                                           - summary['control_perf']['max_drawdown'])
    return summary


def gate(summary):
    halves_ok = summary['half1_bps'] > 0 and summary['half2_bps'] > 0
    return dict(mean_bps=summary['mean_bps'], halves_positive=bool(halves_ok),
                dd_change_pp=summary['drawdown_change_pp'],
                pass_=bool(summary['mean_bps'] >= GATE_BPS and halves_ok
                           and summary['drawdown_change_pp'] >= -GATE_DD_PP),
                inconclusive=bool(summary['ci_lo_bps'] <= 0 <= summary['ci_hi_bps']))


def matched_diagnostic(pred, wide, dates, anchors, top_n=C.LONG_TOP_N, quintiles=5):
    """§1.2 item 4: separate selection from style with an industry x amount cell.

    For every candidate name that the wide pool buys but the control pool does
    not, the matched peer return is the equal-weight return of *control-pool*
    names in the same industry and the same current-week amount quintile.  The
    decomposition is
        new - matched   = selection inside the style cell
        matched - ctrl  = style/size tilt of the cells the new names occupy
    Weeks with no usable peer are reported separately as an insufficient-match
    rate rather than dropped silently.
    """
    amount = wide['amount']
    ids = wide['ids']
    is_base = wide['is_baseline']
    index = {str(pd.Timestamp(d).date()): i for i, d in enumerate(dates)}
    rows = []
    for date, group in pred.groupby('date'):
        t = index[date]
        live = group[(group.available) & (group.tradable.fillna(False))
                     & np.isfinite(group.realized_return)]
        if len(live) < top_n + 5:
            continue
        ranked = live.sort_values(['score', 'symbol'], ascending=[False, True])
        cand = ranked.head(top_n)
        ctrl = ranked[ranked.is_baseline_member].head(top_n)
        if len(ctrl) < top_n:
            continue
        new = cand[~cand.is_baseline_member]
        if new.empty:
            rows.append(dict(date=date, new_names=0, matched_share=np.nan,
                             selection_bps=0., style_bps=0., total_bps=0.))
            continue
        col = pd.Series(amount[t], index=wide['symbols'])
        live_amount = col.reindex(live.symbol)
        live_rank = live_amount.rank(pct=True, method='average')
        live_q = np.ceil(live_rank * quintiles).clip(1, quintiles)
        cells = pd.DataFrame(dict(symbol=live.symbol, q=live_q.to_numpy(),
                                  industry=ids[[wide['symbols'].index(x) for x in live.symbol]],
                                  ret=live.realized_return, base=live.is_baseline_member))
        control_pool = cells[cells.base]
        new_cells = cells[cells.symbol.isin(new.symbol)]
        matched_values, missing = [], 0
        for _, cell in new_cells.iterrows():
            peers = control_pool[(control_pool.industry == cell.industry)
                                 & (control_pool.q == cell.q)
                                 & (~control_pool.symbol.isin(cand.symbol))
                                 & (~control_pool.symbol.isin(ctrl.symbol))]
            if peers.empty:
                missing += 1
                continue
            matched_values.append(float(peers.ret.mean()))
        if not matched_values:
            rows.append(dict(date=date, new_names=len(new), matched_share=0.,
                             selection_bps=np.nan, style_bps=np.nan, total_bps=np.nan))
            continue
        matched = float(np.mean(matched_values))
        selection = float(new.realized_return.mean() - matched)
        style = float(matched - ctrl.realized_return.mean())
        rows.append(dict(date=date, new_names=len(new),
                         cand_quintile=float(cells[cells.symbol.isin(cand.symbol)].q.mean()),
                         ctrl_quintile=float(cells[cells.symbol.isin(ctrl.symbol)].q.mean()),
                         new_quintile=float(new_cells.q.mean()),
                         matched_share=float(len(matched_values) / len(new_cells)),
                         new_return=float(new.realized_return.mean()),
                         matched_return=matched,
                         control_return=float(ctrl.realized_return.mean()),
                         selection_bps=selection * 1e4, style_bps=style * 1e4,
                         total_bps=(float(cand.realized_return.mean())
                                    - float(ctrl.realized_return.mean())) * 1e4,
                         missing_matches=missing))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'matched_diagnostic.csv', index=False)
    usable = frame[frame.selection_bps.notna()]
    summary = dict(
        weeks=int(len(frame)), weeks_with_new_names=int((frame.new_names > 0).sum()),
        mean_new_names_in_top20=float(frame.new_names.mean()),
        match_coverage=float((frame.new_names * frame.matched_share.fillna(0)).sum()
                             / frame.new_names.sum()) if frame.new_names.sum() else None,
        insufficient_match_weeks=int((frame.matched_share.fillna(0) == 0).sum()),
        selection_bps=float(usable.selection_bps.mean()) if len(usable) else None,
        style_bps=float(usable.style_bps.mean()) if len(usable) else None,
        total_bps=float(usable.total_bps.mean()) if len(usable) else None,
        selection_share_negative=float((usable.selection_bps < 0).mean()) if len(usable) else None,
        candidate_mean_amount_quintile=float(usable.cand_quintile.mean()) if len(usable) else None,
        control_mean_amount_quintile=float(usable.ctrl_quintile.mean()) if len(usable) else None,
        new_name_mean_amount_quintile=float(usable.new_quintile.mean()) if len(usable) else None,
        note='selection = new name return minus its industry x amount-quintile matched '
             'control-pool peer; style = that peer minus the control Top-20')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', default='all', choices=['inputs', 'all'])
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not (WIDE_CACHE / 'weekly.parquet').exists():
        raise SystemExit(f'wide cache missing: {WIDE_CACHE}')

    cfg, data580, model = load_frozen()
    wide = build_wide(cfg, data580)
    C.write_json(OUT / 'wide_inputs_check.json', wide['checks'])
    print(json.dumps({k: v for k, v in wide['checks'].items() if k != 'industry_sizes'},
                     indent=1, ensure_ascii=False), flush=True)
    if not wide['checks']['overlap_inputs_identical']:
        raise SystemExit('overlap inputs differ between the canonical and wide caches; '
                         'fix the data path before reading any return')

    dates = wide['dates']
    idx = {str(pd.Timestamp(d).date()): i for i, d in enumerate(dates)}
    anchors = [i for i, d in enumerate(dates)
               if pd.Timestamp(d) >= pd.Timestamp(f'{DEV_YEAR}-01-03')
               and i >= cfg['lookback']]
    C.write_protocol(
        OUT, experiment_id='u1_frozen_extended_pool', parent_run='abl2000_base', parent_seed=42,
        config_diff='input universe only: canonical 580 -> same-source 1,893 pool; identical '
                    'weights, features, standardisation reference, labels and costs',
        seed=42, dev_window=f'{DEV_YEAR} (52 anchors, validation section)',
        recheck_window=f'{RECHECK_START}..2026-10-23 (single pre-registered read)',
        candidate_pool=wide['checks']['total_symbols'],
        control_pool=wide['checks']['overlap_symbols'],
        cost=dict(one_way_bps=C.COST_BPS, accounting='multiplicative, buy+sell notional'),
        execution='next-week open (open_open labels), entries require tradable',
        planned_metrics=['paired net bps/week', 'half-year signs', 'drawdown change',
                         'new-name RankIC', 'replacement share'],
        gate=dict(min_bps=GATE_BPS, both_halves_positive=True, max_dd_worsening_pp=GATE_DD_PP),
        windows=dict(dev=[str(pd.Timestamp(dates[anchors[0]]).date()),
                          str(pd.Timestamp(dates[anchors[-1]]).date())]))

    print(f'scoring {len(anchors)} anchors x {wide["checks"]["total_symbols"]} names', flush=True)
    cache = OUT / 'score_matrix.npy'
    if cache.exists() and not args.force:
        scores = np.load(cache)
        print(f'reused cached score matrix {scores.shape}', flush=True)
    else:
        scores = score_pool(model, wide['X'], wide['available'], anchors, cfg['lookback'])
        np.save(cache, scores)
    np.save(OUT / 'anchor_index.npy', np.asarray(anchors))
    pred = as_predictions(scores, anchors, dates, wide['symbols'], wide['y'], wide['valid'],
                          wide['available'], wide['tradable'], wide['is_baseline'])

    # Layout check: the padded wide industry layout (29 groups padded to the
    # largest one) must reproduce the per-stock path, i.e. padding cannot leak.
    probe = [anchors[0], anchors[len(anchors) // 2], anchors[-3]]
    set_industry_layout(model, wide['ids'])
    via_relate = score_full_path(model, wide['X'], wide['available'], probe, cfg['lookback'])
    layout = {int(t): float(np.nanmax(np.abs(via_relate[t] - scores[anchors.index(t)])))
              for t in probe}
    set_industry_layout(model, data580[8])
    C.write_json(OUT / 'layout_check.json',
                 dict(max_abs_diff=float(max(layout.values())), per_anchor=layout,
                      wide_group_size=int(max(np.bincount(wide['ids']))),
                      narrow_group_size=int(max(np.bincount(data580[8]))),
                      tolerance=C.SCORE_ATOL,
                      pass_=bool(max(layout.values()) <= C.SCORE_ATOL)))

    # U0: score the overlap sub-pool as its OWN pool.  Because the frozen model
    # is a per-stock function this must equal the wide-pool scores on the same
    # names; running the model twice with a different industry layout (577 names
    # padded into a 20-wide grid) is the check that the layout cannot leak.
    n_overlap = int(wide['is_baseline'].sum())
    u0_scores = score_pool(model, wide['X'][:, :n_overlap], wide['available'][:, :n_overlap],
                           anchors, cfg['lookback'])
    u0_diff = float(np.nanmax(np.abs(u0_scores - scores[:, :n_overlap])))
    layout_u0 = score_full_path(model, wide['X'][:, :n_overlap],
                                wide['available'][:, :n_overlap], probe, cfg['lookback'])
    layout_u0_diff = float(np.nanmax([np.abs(layout_u0[t] - u0_scores[anchors.index(t)]).max()
                                      for t in probe]))
    # Independent path: the canonical cache + canonical model, scored by the
    # engine itself on the overlapping names.
    canonical = pd.read_parquet(C.ROOT / 'outputs/abl2000_base/predictions.parquet')
    canonical['date'] = pd.to_datetime(canonical.date)
    ref = pred[pred.is_baseline_member].copy()
    ref['date'] = pd.to_datetime(ref.date)
    joined = ref.merge(canonical[['date', 'symbol', 'score']], on=['date', 'symbol'],
                       suffixes=('', '_frozen'))
    frozen_diff = float(np.nanmax(np.abs(joined.score - joined.score_frozen)))
    overlap_symbols = wide['symbols'][:n_overlap]
    top20_rows = []
    for row, t in enumerate(anchors):
        mine = [overlap_symbols[k] for k in np.argsort(-np.nan_to_num(
            u0_scores[row], nan=-np.inf), kind='stable')[:C.LONG_TOP_N]]
        theirs = [overlap_symbols[k] for k in np.argsort(-np.nan_to_num(
            scores[row, :n_overlap], nan=-np.inf), kind='stable')[:C.LONG_TOP_N]]
        top20_rows.append(dict(date=str(pd.Timestamp(dates[t]).date()),
                               shared=len(set(mine) & set(theirs))))
    top20 = pd.DataFrame(top20_rows)
    top20.to_csv(OUT / 'u0_top20.csv', index=False)
    C.write_json(OUT / 'u0_check.json', dict(
        overlap_names=n_overlap, wide_names=int(wide['checks']['total_symbols']),
        u0_pool_vs_u1_max_abs_diff=u0_diff,
        u0_layout_vs_per_stock_max_abs_diff=layout_u0_diff,
        u0_vs_frozen_canonical_max_abs_diff=frozen_diff,
        frozen_rows_compared=int(len(joined)),
        top20_min_shared=int(top20.shared.min()),
        top20_weeks_all_identical=int((top20.shared == C.LONG_TOP_N).sum()),
        top20_weeks=int(len(top20)),
        tolerance=C.SCORE_ATOL,
        pass_=bool(u0_diff <= C.SCORE_ATOL and layout_u0_diff <= C.SCORE_ATOL
                   and frozen_diff <= C.SCORE_ATOL
                   and top20.shared.min() >= C.LONG_TOP_N)))
    print(f'U0 pool-only vs wide {u0_diff:.3g}; layout {layout_u0_diff:.3g}; '
          f'vs frozen canonical {frozen_diff:.3g} on {len(joined)} rows', flush=True)

    pred.to_parquet(OUT / 'predictions.parquet', index=False)

    # ---- books: control = overlap sub-pool, candidate = wide pool
    ctrl_frame = pred[pred.is_baseline_member]
    cand_week, cand_metrics = book(pred)
    ctrl_week, ctrl_metrics = book(ctrl_frame)
    dev = window_stats(cand_week, ctrl_week, f'wide - overlap ({DEV_YEAR})',
                       f'{DEV_YEAR}-01-01', f'{DEV_YEAR}-12-31')
    recheck = window_stats(cand_week, ctrl_week, 'wide - overlap (2021-2026 recheck)',
                           RECHECK_START)
    full = window_stats(cand_week, ctrl_week, 'wide - overlap (all anchors)',
                        f'{DEV_YEAR}-01-01')
    summary = dict(dev=dev, recheck=recheck, all=full,
                   dev_gate=gate(dev), recheck_gate=gate(recheck),
                   candidate_book=cand_metrics, control_book=ctrl_metrics)
    C.write_json(OUT / 'metrics.json', summary)

    weekly = cand_week.rename(columns={'net': 'net_candidate', 'gross': 'gross_candidate',
                                       'turnover': 'turnover_candidate'}).merge(
        ctrl_week.rename(columns={'net': 'net_control', 'gross': 'gross_control',
                                  'turnover': 'turnover_control'}), on='date', how='outer')
    weekly['net_diff_bps'] = (weekly.net_candidate - weekly.net_control) * 1e4
    weekly.to_csv(OUT / 'weekly.csv', index=False)

    # ---- coverage and replacements
    rows = []
    for date, group in pred.groupby('date'):
        live = group[group.available & group.tradable.fillna(False)]
        if live.empty:
            continue
        ranked = live.sort_values(['score', 'symbol'], ascending=[False, True])
        top = ranked.head(C.LONG_TOP_N)
        base_live = live[live.is_baseline_member]
        base_top = base_live.sort_values(['score', 'symbol'], ascending=[False, True]
                                         ).head(C.LONG_TOP_N)
        rows.append(dict(date=date, n_available=int(group.available.sum()),
                         n_tradable=int(len(live)),
                         n_new_tradable=int(len(live[~live.is_baseline_member])),
                         n_new_in_top20=int((~top.is_baseline_member).sum()),
                         new_share_in_top20=float((~top.is_baseline_member).mean()),
                         top20_overlap_with_control=int(len(set(top.symbol) & set(base_top.symbol))),
                         replaced='|'.join(sorted(set(base_top.symbol) - set(top.symbol))),
                         entered='|'.join(top[~top.is_baseline_member].symbol.tolist())))
    cover = pd.DataFrame(rows)
    cover.to_csv(OUT / 'coverage.csv', index=False)
    replaced = cover[cover.replaced != ''].copy()
    replaced.to_csv(OUT / 'replacements.csv', index=False)
    new_ic = pred[~pred.is_baseline_member & pred.available & np.isfinite(pred.realized_return)]
    ics = {}
    for date, group in new_ic.groupby('date'):
        ics[date] = (float(group.score.corr(group.realized_return, method='spearman'))
                     if len(group) > 2 else np.nan)
    new_ic_weekly = pd.Series(ics)
    diag = dict(
        mean_new_in_top20=float(cover.n_new_in_top20.mean()),
        mean_new_share=float(cover.new_share_in_top20.mean()),
        share_weeks_with_replacement=float((cover.n_new_in_top20 > 0).mean()),
        mean_replaced_per_week=float(cover.replaced.str.split('|').apply(
            lambda items: len([x for x in items if x])).mean()),
        new_name_rank_ic_mean=float(new_ic_weekly.mean()),
        new_name_rank_ic_weeks=int(new_ic_weekly.notna().sum()),
        new_name_rank_ic_share_positive=float((new_ic_weekly.dropna() > 0).mean()),
        coverage_weeks=len(cover))
    diag['matched'] = matched_diagnostic(pred, wide, dates, anchors)

    # U1-F: pool normalisation sensitivity.  Same frozen model, same features,
    # but the per-anchor cross-section is taken over every available wide-pool
    # name.  Reported as a diagnostic only, never as the main arm.
    scores_pool = score_pool(model, wide['X_wide_ref'], wide['available'], anchors,
                             cfg['lookback'])
    pred_pool = as_predictions(scores_pool, anchors, dates, wide['symbols'], wide['y'],
                               wide['valid'], wide['available'], wide['tradable'],
                               wide['is_baseline'])
    common = pred.merge(pred_pool, on=['date', 'symbol'], suffixes=('', '_f'))
    corr_rows, top_rows = [], []
    for date, group in common.groupby('date'):
        keep = group.available & group.available_f
        if keep.sum() > 10:
            corr_rows.append(float(group.loc[keep, 'score'].corr(
                group.loc[keep, 'score_f'], method='spearman')))
        base = group[keep & group.is_baseline_member]
        if len(base) > C.LONG_TOP_N:
            a = base.sort_values(['score', 'symbol'], ascending=[False, True]).symbol.tolist()
            b = base.sort_values(['score_f', 'symbol'], ascending=[False, True]).symbol.tolist()
            top_rows.append(len(set(a[:C.LONG_TOP_N]) & set(b[:C.LONG_TOP_N])))
    pool_week, pool_metrics = book(pred_pool)
    pool_dev = window_stats(pool_week, ctrl_week, 'pool-ref wide - overlap', f'{DEV_YEAR}-01-01',
                            f'{DEV_YEAR}-12-31')
    pool_recheck = window_stats(pool_week, ctrl_week, 'pool-ref wide - overlap', RECHECK_START)
    cover_pool = []
    for date, group in pred_pool.groupby('date'):
        live = group[group.available & group.tradable.fillna(False)]
        if len(live) < C.LONG_TOP_N:
            continue
        top = live.sort_values(['score', 'symbol'], ascending=[False, True]).head(C.LONG_TOP_N)
        cover_pool.append(float((~top.is_baseline_member).mean()))
    diag['u1f_pool_reference'] = dict(
        mean_score_rank_correlation_on_overlap=float(np.nanmean(corr_rows)) if corr_rows else None,
        weeks_correlated=len(corr_rows),
        mean_overlap_top20_intersection=float(np.mean(top_rows)) if top_rows else None,
        mean_new_share_in_top20=float(np.mean(cover_pool)) if cover_pool else None,
        dev=pool_dev, recheck=pool_recheck,
        note='diagnostic only: the main arm keeps the pre-registered 580 reference '
             'statistics so the overlapping inputs stay identical to the frozen model')
    C.write_json(OUT / 'diagnostics.json', diag)
    print(json.dumps(dict(dev=dev, recheck=recheck, diag=diag), indent=1,
                     ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    main()
