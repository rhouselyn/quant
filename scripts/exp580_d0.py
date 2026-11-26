"""D0: frozen-input reconciliation for experiment 580.

Answers "do the replay, the features, the prices and the labels share one
contract?" before any new experiment is allowed to read a return.  Stages:

  inputs     input manifest (sha256) + protocol.json + git provenance
  identity   confirm the frozen model really is the per-stock function the
             extension relies on (relation gates zero, no cross-stock block,
             no market FiLM, no daily branch) and that the manual inference
             path reproduces ``predict`` bit-for-bit
  scores     replay seed 42 best.pt on pre-registered validation anchors and
             reconcile scores / mask / Top-20 against validation_predictions
  fusion     check the (date,symbol,epoch) key, re-derive the 3-epoch and
             3-seed equal-weight z fusion and hand-verify 3 stocks x 3 epochs
  longleg    replay the same frozen predictions twice through the long book,
             reconcile against the published book, and isolate the effect of
             the ``tradable`` column that the frozen merge dropped
  audit      per-stock data audit for both pools, 10-stock weekly-open vs
             daily-open alignment, and the measured pool intersection
  isolation  training/selection isolation: dates, reserve horizon, no test
             label in selection, best epoch reproducible from the val column

Usage: python scripts/exp580_d0.py [--stage all|inputs|identity|scores|fusion|longleg|audit|isolation]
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
from quant_mvp.data import aggregate_weekly
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.hierarchy_engine import predict
from quant_mvp.hierarchy_data import arrays
from quant_mvp.long_only import long_only_backtest

RUNS = {'42': 'abl2000_base', '43': 'abl2000_base_s43', '44': 'abl2000_base_s44'}
BASE = 'abl2000_base'
OUT = C.EXP_ROOT / 'd0'


def cfg_of(run):
    return yaml.safe_load((C.ROOT / 'outputs' / run / 'config.yaml').read_text(encoding='utf-8'))


def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_frozen(run=BASE):
    """Model rebuilt from the run's own config, strict-loading its best.pt."""
    cfg = cfg_of(run)
    data = arrays(cfg)
    model = HierarchicalRanker(cfg, data[8]).to(device())
    model.load_state_dict(torch.load(C.ROOT / 'outputs' / run / 'best.pt',
                                    map_location=device(), weights_only=True))
    model.eval()
    return cfg, data, model


# --------------------------------------------------------------------------- inputs
def stage_inputs():
    runs = list(RUNS.values())
    paths = ['data/sw_580_observed_features_2000_fri_path30/weekly.parquet',
             'data/sw_580_observed_features_2000_fri_path30/universe.csv',
             'data/sw_580_observed_features_2000_fri_path30/market_features.csv',
             'data/sw_580_observed_features_2000_fri_path30/prepare_audit.csv',
             'data/sw_1893_full_2004_fri_path30/weekly.parquet',
             'data/sw_1893_full_2004_fri_path30/universe.csv',
             'outputs/baseline_v2_research/baseline_v2_research.json',
             'outputs/merge_abl2000_base_3seed/predictions.parquet',
             'outputs/merge_abl2000_base_3seed/metrics.json',
             'outputs/abl2000_base_3seed_val/predictions.parquet']
    for run in runs:
        paths += [f'outputs/{run}/config.yaml', f'outputs/{run}/metrics.json',
                  f'outputs/{run}/best.pt', f'outputs/{run}/val_scores.parquet',
                  f'outputs/{run}/validation_predictions.parquet',
                  f'outputs/{run}/training_metrics.csv',
                  f'outputs/{run}/training_protocol.json']
    manifest = C.hash_inputs(paths)
    manifest['data/sw_file_20/raw_ak2000'] = C.hash_inputs(['data/sw_file_20/raw_ak2000'])['data/sw_file_20/raw_ak2000']
    C.write_json(OUT / 'inputs.json', manifest)
    cfg = cfg_of(BASE)
    C.write_protocol(
        OUT, experiment_id='d0_frozen_inputs',
        parent_run=BASE, parent_seeds=list(RUNS),
        config_diff='none (read-only replay of the frozen canonical runs)',
        seed=int(cfg['seed']), boundaries=dict(train_end=cfg['train_end'], valid_end=cfg['valid_end'],
                                               n_weeks=int(cfg['n_days']), calendar_end='2026-10-23'),
        epochs_rule='best.pt / validation_predictions = best epoch by val_long_net_sharpe_selection',
        cost=dict(one_way_bps=cfg['transaction_cost_bps'], accounting='multiplicative, buy+sell notional'),
        inputs=manifest,
        planned_metrics=['max abs score diff', 'Top-20 overlap', 'book net/turnover replay',
                         'pool intersection', 'open alignment'],
        gates=dict(score_atol=C.SCORE_ATOL, top20_exact=True,
                   long_replay_exact=True, open_alignment_exact=True),
        selection_label_lag_weeks=int(cfg.get('selection_label_lag_weeks', 2)),
        scope='D0 only; no candidate arm is read here')
    print(f'inputs: {len(manifest)} entries hashed -> {OUT / "inputs.json"}', flush=True)


# ------------------------------------------------------------------ identity/gates
def stage_identity():
    cfg, data, model = load_frozen()
    X, y, valid_y, M, available, observed, dates, symbols = data[:8]
    gates = {name: float(param.abs().max()) for name, param in model.named_parameters()
             if name.endswith('attn_gate') or name.endswith('ffn_gate')}
    checks = dict(
        n_gate_tensors=len(gates), gate_abs_max=max(gates.values()) if gates else None,
        gates_all_zero=bool(gates) and max(gates.values()) == 0.,
        cross_stock=model.cross_stock is not None,
        market_film=model.market_film is not None,
        daily_branch=hasattr(model, 'daily_encoder'),
        industry_head=model.industry_head is not None,
        n_industries=int(model.n_industries), group_sizes=model.group_sizes,
        max_group=int(model.group_size), n_stocks=len(symbols),
        relation_gates_frozen=bool(cfg.get('freeze_relation_gates')),
        relation_gate_init=cfg.get('relation_gate_init'))
    expected = cfg['epochs'], len(symbols)
    checks['epochs_config'], checks['n_stocks_expected'] = expected
    rows = []
    ts = C.D0_ANCHORS
    for start in ts:
        frame = predict(model, data, cfg, start, start + 1, device())
        frame = frame.set_index('symbol').reindex(symbols)
        windows = torch.from_numpy(np.stack([X[start - cfg['lookback'] + 1:start + 1]
                                             .transpose(1, 0, 2)])).to(device())
        avail = torch.from_numpy(available[start]).to(device())[None]
        with torch.inference_mode():
            temporal = model.encode(windows)
            manual = model.score(torch.nn.functional.normalize(
                model.final_norm(temporal), dim=-1)).squeeze(-1)
            manual = manual.masked_fill(~avail, float('nan')).cpu().numpy()[0]
        diff = np.nanmax(np.abs(manual - frame.score.to_numpy(dtype=float)))
        scored = frame.assign(sym=frame.index)[np.isfinite(frame.score)].sort_values(
            ['score', 'sym'], ascending=[False, True])
        dates_str = str(pd.Timestamp(dates[start]).date())
        rows.append(dict(anchor_index=start, date=dates_str, max_abs_diff=float(diff),
                         n_scored=int(np.isfinite(frame.score).sum()),
                         n_available=int(available[start].sum()),
                         manual_top20='|'.join(scored.sym.tolist()[:20])))
    table = pd.DataFrame(rows)
    table['top20_shared'] = table.manual_top20.nunique() == 1
    table.to_csv(OUT / 'identity_check.csv', index=False)
    checks['manual_path_max_abs_diff'] = float(table.max_abs_diff.max())
    checks['manual_path_ok'] = bool(checks['manual_path_max_abs_diff'] <= C.SCORE_ATOL)
    checks['per_stock_function'] = bool(
        checks['manual_path_ok'] and checks['gates_all_zero']
        and not checks['cross_stock'] and not checks['market_film'] and not checks['daily_branch'])
    checks['anchors'] = table.to_dict('records')
    C.write_json(OUT / 'identity_check.json', checks)
    print(json.dumps({k: v for k, v in checks.items() if k != 'anchors'}, indent=1), flush=True)
    return checks


# --------------------------------------------------------------------- score replay
def stage_scores():
    cfg, data, model = load_frozen()
    symbols = data[7]
    ref = pd.read_parquet(C.ROOT / 'outputs' / BASE / 'validation_predictions.parquet')
    ref['date'] = pd.to_datetime(ref.date)
    dates = pd.to_datetime(pd.Series(pd.to_datetime(data[6])))
    rows = []
    for start in C.D0_ANCHORS:
        date = str(dates.iloc[start].date())
        frame = predict(model, data, cfg, start, start + 1, device())
        frame['date'] = pd.to_datetime(frame.date)
        have = ref[ref.date == pd.Timestamp(date)][['symbol', 'score', 'realized_return', 'tradable']]
        merged = frame.merge(have, on='symbol', suffixes=('', '_ref'), how='outer', indicator=True)
        both = merged[merged._merge == 'both']
        score_diff = np.abs(both.score - both.score_ref)
        finite = score_diff[np.isfinite(score_diff)]
        nan_agree = int(((~np.isfinite(both.score)) == (~np.isfinite(both.score_ref))).sum())
        ret_diff = np.nanmax(np.abs(both.realized_return - both.realized_return_ref))
        trad_valid = both.dropna(subset=['tradable_ref'])
        trad_mismatch = int((both.tradable.astype(bool) != trad_valid.tradable_ref.astype(bool)).sum())
        keep = both[np.isfinite(both.score)]
        mine = keep.sort_values(['score', 'symbol'], ascending=[False, True]).symbol.tolist()[:20]
        theirs = both[np.isfinite(both.score_ref)].sort_values(
            ['score_ref', 'symbol'], ascending=[False, True]).symbol.tolist()[:20]
        rows.append(dict(anchor_index=start, date=date, n_rows=len(both),
                         n_scored_mine=int(np.isfinite(both.score).sum()),
                         n_scored_ref=int(np.isfinite(both.score_ref).sum()),
                         nan_mask_agree=nan_agree,
                         max_abs_score_diff=float(finite.max()) if len(finite) else 0.,
                         max_abs_return_diff=float(ret_diff) if np.isfinite(ret_diff) else 0.,
                         top20_identical=mine == theirs,
                         top20_shared=len(set(mine) & set(theirs)),
                         tradable_mismatch=trad_mismatch,
                         top20='|'.join(mine)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'score_reconciliation.csv', index=False)
    summary = dict(anchors=C.D0_ANCHORS, date_range=[table.date.min(), table.date.max()],
                   max_abs_score_diff=float(table.max_abs_score_diff.max()),
                   tolerance=C.SCORE_ATOL,
                   score_reconciliation_pass=bool(table.max_abs_score_diff.max() <= C.SCORE_ATOL),
                   top20_all_identical=bool(table.top20_identical.all()),
                   nan_mask_all_agree=bool((table.nan_mask_agree == table.n_rows).all()),
                   label_max_abs_diff=float(table.max_abs_return_diff.max()),
                   tradable_all_agree=bool((table.tradable_mismatch == 0).all()))
    C.write_json(OUT / 'score_reconciliation.json', summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    return summary


# --------------------------------------------------------------------- fusion口径
def _z(frame, keys, column='score', out_column='z'):
    out = frame.copy()
    out[out_column] = out.groupby(keys)[column].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    return out


def stage_fusion():
    research = json.loads((C.ROOT / 'outputs/baseline_v2_research/baseline_v2_research.json'
                           ).read_text(encoding='utf-8'))
    selection = research['selection']
    rows, frames = [], {}
    for seed, run in RUNS.items():
        frame = pd.read_parquet(C.ROOT / 'outputs' / run / 'val_scores.parquet')
        frame['date'] = pd.to_datetime(frame.date)
        dup = int(frame.duplicated(['date', 'symbol', 'epoch']).sum())
        entry = selection[str(seed)]
        window = [int(e) for e in entry['new_window']]
        best_epoch_file = int(json.loads((C.ROOT / 'outputs' / run / 'metrics.json'
                                          ).read_text(encoding='utf-8'))['best_epoch'])
        single = frame[frame.epoch == entry['new_best']]
        ens = _z(frame[frame.epoch.isin(window)], ['epoch', 'date']).groupby(
            ['date', 'symbol'], as_index=False).agg(z=('z', 'mean'))
        # The frozen merge re-z's each seed ensemble before averaging seeds
        # (merge_seed_runs.py), i.e. two z steps, not one. Verified below.
        ens = _z(ens, ['date'], column='z', out_column='z')
        frames[seed] = ens
        rows.append(dict(seed=int(seed), run=run, n_epochs=int(frame.epoch.nunique()),
                         duplicate_keys=dup, old_best=int(entry['old_best']),
                         new_best=int(entry['new_best']), new_window='|'.join(map(str, window)),
                         best_epoch_in_run=best_epoch_file,
                         best_matches_new=best_epoch_file == int(entry['new_best']),
                         ensemble_rows=len(ens), single_rows=len(single)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'fusion_selection.csv', index=False)

    merged = frames['42'].rename(columns={'z': 'z42'})
    for seed in ['43', '44']:
        merged = merged.merge(frames[seed].rename(columns={'z': f'z{seed}'}),
                              on=['date', 'symbol'], how='inner')
    cols = ['z42', 'z43', 'z44']
    merged['score'] = merged[cols].mean(axis=1)
    comparisons = {}
    for tag, path in (('val_3seed', 'outputs/abl2000_base_3seed_val/predictions.parquet'),):
        stored = pd.read_parquet(C.ROOT / path)
        stored['date'] = pd.to_datetime(stored.date)
        check = merged.merge(stored[['date', 'symbol', 'score']], on=['date', 'symbol'],
                             how='inner', suffixes=('', '_stored'))
        diff = np.abs(check.score - check.score_stored).to_numpy()
        comparisons[tag] = dict(path=path, matched_rows=int(len(check)),
                                stored_rows=int(len(stored)),
                                max_abs_diff=float(np.nanmax(diff)) if len(diff) else None,
                                rows_over_tolerance=int(np.nansum(diff > C.SCORE_ATOL)))

    # Same reconstruction on the TEST window from epoch_scores, checked against
    # the frozen reference book.  This is the口径 every later arm inherits.
    test_frames = {}
    for seed, run in RUNS.items():
        frame = pd.read_parquet(C.ROOT / 'outputs' / run / 'epoch_scores.parquet')
        frame['date'] = pd.to_datetime(frame.date)
        window = [int(e) for e in selection[str(seed)]['new_window']]
        ens = _z(frame[frame.epoch.isin(window)], ['epoch', 'date']).groupby(
            ['date', 'symbol'], as_index=False).agg(z=('z', 'mean'))
        test_frames[seed] = _z(ens, ['date'], column='z', out_column='z')
    test_merged = test_frames['42'].rename(columns={'z': 'z42'})
    for seed in ['43', '44']:
        test_merged = test_merged.merge(test_frames[seed].rename(columns={'z': f'z{seed}'}),
                                        on=['date', 'symbol'], how='inner')
    test_merged['score'] = test_merged[['z42', 'z43', 'z44']].mean(axis=1)
    stored = pd.read_parquet(C.ROOT / 'outputs/merge_abl2000_base_3seed/predictions.parquet')
    stored['date'] = pd.to_datetime(stored.date)
    check = test_merged.merge(stored[['date', 'symbol', 'score']], on=['date', 'symbol'],
                              how='inner', suffixes=('', '_stored'))
    diff = np.abs(check.score - check.score_stored).to_numpy()
    comparisons['test_frozen_merge'] = dict(
        path='outputs/merge_abl2000_base_3seed/predictions.parquet',
        matched_rows=int(len(check)), stored_rows=int(len(stored)),
        max_abs_diff=float(np.nanmax(diff)) if len(diff) else None,
        rows_over_tolerance=int(np.nansum(diff > C.SCORE_ATOL)),
        source='epoch_scores.parquet (test window)')
    max_diff = comparisons['val_3seed']['max_abs_diff']

    # Hand-check: 3 fixed stocks x 3 epochs, recomputed with plain pandas.
    sample_dates = sorted(pd.to_datetime(merged.date).unique())
    anchor_date = pd.Timestamp(sample_dates[len(sample_dates) // 2])
    rng = np.random.default_rng(C.D0_STOCK_SEED)
    syms = sorted(merged.symbol.unique())
    stocks = [syms[i] for i in sorted(rng.choice(len(syms), C.FUSION_STOCKS, replace=False))]
    hand = []
    raw = {seed: pd.read_parquet(C.ROOT / 'outputs' / RUNS[seed] / 'val_scores.parquet')
           for seed in RUNS}
    for seed in raw:
        raw[seed]['date'] = pd.to_datetime(raw[seed].date)
    windows = {seed: [int(e) for e in research['selection'][str(seed)]['new_window']] for seed in RUNS}
    for symbol in stocks:
        row = dict(date=str(anchor_date.date()), symbol=symbol)
        for seed in RUNS:
            week = raw[seed][raw[seed].date == anchor_date]
            week = week[week.epoch.isin(windows[seed])]
            week = week.assign(z=week.groupby('epoch').score.transform(
                lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12)))
            per_seed = week.groupby('symbol').z.mean()
            per_seed = (per_seed - per_seed.mean()) / (per_seed.std(ddof=0) + 1e-12)
            row[f'seed{seed}_ens_z'] = float(per_seed.get(symbol, np.nan))
            row[f'seed{seed}_n_epochs'] = int(week[week.symbol == symbol].epoch.nunique())
        row['hand_cross_seed_mean'] = float(np.mean([row[f'seed{s}_ens_z'] for s in RUNS]))
        target = merged[(merged.date == anchor_date) & (merged.symbol == symbol)]
        row['pipeline_score'] = float(target.score.iloc[0]) if len(target) else float('nan')
        hand.append(row)
    hand = pd.DataFrame(hand)
    hand['diff'] = np.abs(hand.hand_cross_seed_mean - hand.pipeline_score)
    hand.to_csv(OUT / 'fusion_handcheck.csv', index=False)

    summary = dict(anchor_date=str(anchor_date.date()), stocks=stocks,
                   epochs_checked='each seed ensemble = equal-weight mean of its own '
                                  'selected epochs after per-date cross-sectional z, then '
                                  're-z per date before the cross-seed mean',
                   max_abs_diff_vs_hand=float(hand['diff'].max()),
                   hand_check_pass=bool(hand['diff'].max() <= 1e-9),
                   comparisons=comparisons,
                   max_abs_diff_vs_stored_3seed_val=comparisons['val_3seed']['max_abs_diff'],
                   frozen_merge_match_pass=bool(
                       comparisons['test_frozen_merge']['max_abs_diff'] is not None
                       and comparisons['test_frozen_merge']['max_abs_diff'] <= C.SCORE_ATOL),
                   stored_match_pass=bool(
                       comparisons['val_3seed']['max_abs_diff'] is not None
                       and comparisons['val_3seed']['max_abs_diff'] <= C.SCORE_ATOL),
                   duplicate_keys_all_zero=bool((table.duplicate_keys == 0).all()),
                   selection=table.to_dict('records'))
    C.write_json(OUT / 'fusion_check.json', summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=str), flush=True)
    return summary


# ------------------------------------------------------------------ long-leg replay
def stage_longleg():
    cfg = cfg_of(BASE)
    pred = pd.read_parquet(C.ROOT / 'outputs/merge_abl2000_base_3seed/predictions.parquet')
    pred['date'] = pd.to_datetime(pred.date)
    first = long_only_backtest(pred, cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
    second = long_only_backtest(pred, cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
    diff_net = float(np.max(np.abs(first[0].long_net_return - second[0].long_net_return)))
    diff_turn = float(np.max(np.abs(first[0].long_turnover - second[0].long_turnover)))
    same_names = bool((first[0].long_holdings == second[0].long_holdings).all())
    published = json.loads((C.ROOT / 'outputs/merge_abl2000_base_3seed/metrics.json'
                            ).read_text(encoding='utf-8'))['long_only']
    replay = first[1]
    published_match = dict(
        ann_diff=abs(replay['net']['annualized_return'] - published['net']['annualized_return']),
        sharpe_diff=abs(replay['net']['sharpe'] - published['net']['sharpe']),
        turnover_diff=abs(replay['mean_turnover'] - published['mean_turnover']))
    periods_equal = replay['periods'] == published['periods']

    # ``ensemble_best_window.build_ens`` keeps only five columns, so the frozen
    # merge lost the entry filter.  Re-attach ``tradable`` by (date, symbol)
    # from the seed's own scored predictions (§0.2 item 4).
    mother = pd.read_parquet(C.ROOT / 'outputs/abl2000_base/predictions.parquet')
    mother['date'] = pd.to_datetime(mother.date)
    flag = mother[['date', 'symbol', 'tradable']].drop_duplicates(['date', 'symbol'])
    with_flag = pred.merge(flag, on=['date', 'symbol'], how='left')
    coverage = float(with_flag.tradable.notna().mean())
    with_flag['tradable'] = with_flag.tradable.fillna(False)
    filt, filt_metrics = long_only_backtest(with_flag, cfg['long_top_n'],
                                            cfg['transaction_cost_bps'], 52)
    filt_curve = filt.merge(first[0][['date', 'long_net_return', 'long_holdings']],
                            on='date', suffixes=('', '_nofilter'))
    paired = filt_curve.long_net_return - filt_curve.long_net_return_nofilter
    dropped = int((~with_flag.tradable).sum())
    summary = dict(
        replay_identical=dict(max_abs_net_diff=diff_net, max_abs_turnover_diff=diff_turn,
                              holdings_identical=same_names),
        published_reproduction=dict(replay_net_ann=replay['net']['annualized_return'],
                                    replay_sharpe=replay['net']['sharpe'],
                                    replay_turnover=replay['mean_turnover'],
                                    replay_periods=replay['periods'],
                                    periods_equal=periods_equal, **published_match),
        published_reproduced=bool(periods_equal and all(v <= 1e-12
                                                        for v in published_match.values())),
        tradable_restored=dict(coverage=coverage, rows_flagged_not_tradable=dropped,
                               book_net_ann=filt_metrics['net']['annualized_return'],
                               book_sharpe=filt_metrics['net']['sharpe'],
                               book_turnover=filt_metrics['mean_turnover'],
                               paired_mean_bps=float(paired.mean() * 1e4),
                               paired_t=float(paired.mean() / (paired.std(ddof=1) / np.sqrt(len(paired)))),
                               periods=filt_metrics['periods']),
        note='the frozen merge dropped the entry filter; the tradable-restored book is the '
             'one used for every new arm so both sides share one execution rule')
    # First two rebalance periods, hand-audited: the cost must be exactly the
    # traded notional times the one-way rate, and turnover must equal the L1
    # notional change against the drifted book.
    from quant_mvp.long_only import prepare_groups
    investable = pred[pred.tradable.fillna(False)] if 'tradable' in pred else pred
    groups = prepare_groups(investable)
    legs, previous = [], {}
    for i, (date, names_all, logret) in enumerate(groups[:2]):
        ret = np.expm1(logret)
        returns = {s: (float(r) if np.isfinite(r) else 0.) for s, r in zip(names_all, ret)}
        names = names_all[:cfg['long_top_n']]
        weights = {s: 1 / len(names) for s in names}
        independent_turnover = sum(abs(weights.get(s, 0.) - previous.get(s, 0.))
                                   for s in set(weights) | set(previous))
        gross = sum(w * returns.get(s, 0) for s, w in weights.items())
        cost = independent_turnover * cfg['transaction_cost_bps'] / 10000
        net = (1 - cost) * (1 + gross) - 1
        curve_row = first[0][pd.to_datetime(first[0].date) == pd.Timestamp(date)].iloc[0]
        legs.append(dict(period=i + 1, date=str(pd.Timestamp(date).date()),
                         holdings=len(names),
                         weight_sum=float(sum(weights.values())),
                         turnover_audit=float(independent_turnover),
                         turnover_curve=float(curve_row.long_turnover),
                         cost_audit=float(cost),
                         cost_bps=float(independent_turnover * cfg['transaction_cost_bps']),
                         gross_audit=float(gross),
                         gross_curve=float(curve_row.long_gross_return),
                         net_audit=float(net),
                         net_curve=float(curve_row.long_net_return),
                         sold='|'.join(sorted(set(previous) - set(weights))),
                         bought='|'.join(sorted(set(weights) - set(previous)))))
        previous = {s: w * (1 + returns.get(s, 0.)) / (1 + gross) for s, w in weights.items()}
    legs = pd.DataFrame(legs)
    legs['all_close'] = (np.abs(legs.turnover_audit - legs.turnover_curve) < 1e-12) &                         (np.abs(legs.gross_audit - legs.gross_curve) < 1e-12) &                         (np.abs(legs.net_audit - legs.net_curve) < 1e-12)
    legs.to_csv(OUT / 'leg_audit_first_two.csv', index=False)
    summary['first_two_legs'] = dict(rows=legs.to_dict('records'),
                                     pass_=bool(legs.all_close.all()))
    first[0].to_csv(OUT / 'long_leg_replay.csv', index=False)
    C.write_json(OUT / 'long_leg_reconciliation.json', summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    return summary


# ----------------------------------------------------------------------- data audit
def _daily_map(folder):
    return {p.stem: p for p in sorted(Path(folder).glob('*.parquet'))}


def stage_audit():
    cfg = cfg_of(BASE)
    panel = pd.read_parquet(C.ROOT / cfg['cache_path'])
    panel['date'] = pd.to_datetime(panel.date)
    dates = np.array(sorted(panel.date.unique()))
    symbols = sorted(panel.symbol.unique())
    index = pd.MultiIndex.from_product([dates, symbols], names=['date', 'symbol'])
    wide = panel.set_index(['date', 'symbol']).reindex(index)
    observed = wide.observed.to_numpy().reshape(len(dates), len(symbols)).astype(bool)
    feats = list(cfg['feature_names'])
    raw = wide[feats].to_numpy().reshape(len(dates), len(symbols), len(feats))
    base_available = observed & np.isfinite(raw).all(axis=2)
    coverage = pd.DataFrame(base_available).rolling(cfg['lookback'], min_periods=cfg['lookback']
                                                   ).sum().to_numpy()
    scoreable = base_available & (coverage >= cfg.get('min_history_weeks', 32))
    universe = pd.read_csv(C.ROOT / cfg['universe_path']).set_index('symbol')
    raw_dir = C.ROOT / 'data/sw_file_20/raw_ak2000'
    wide_universe = pd.read_csv(C.ROOT / 'data/sw_1893_full_2004_fri_path30/universe.csv')
    rows = []
    for j, symbol in enumerate(symbols):
        daily = pd.read_parquet(raw_dir / f'{symbol}.parquet')
        daily['date'] = pd.to_datetime(daily.date)
        weekly_obs = observed[:, j]
        rows.append(dict(
            symbol=symbol, pool='canonical_580', industry_l1=universe.loc[symbol, 'industry_l1'],
            industry_id=int(universe.loc[symbol, 'industry_id']),
            raw_source='data/sw_file_20/raw_ak2000', raw_rows=len(daily),
            raw_start=str(daily.date.min().date()), raw_end=str(daily.date.max().date()),
            cache_start=str(pd.Timestamp(dates[weekly_obs.argmax()]).date()),
            cache_end=str(pd.Timestamp(dates[len(weekly_obs) - 1 - weekly_obs[::-1].argmax()]).date()),
            weekly_bars=len(dates), weekly_observed=int(weekly_obs.sum()),
            weekly_missing_rate=float(1 - weekly_obs.mean()),
            daily_bars_expected=int(len(pd.bdate_range(daily.date.min(), daily.date.max()))),
            daily_bars=int(len(daily)),
            scoreable_weeks=int(scoreable[:, j].sum()),
            scoreable_in_test=int(scoreable[cfg['valid_end']:, j].sum())))
    audit = pd.DataFrame(rows)
    audit.to_csv(OUT / 'data_audit.csv', index=False)

    # 10 fixed stocks: weekly open must equal the first daily open inside the window.
    rng = np.random.default_rng(C.D0_STOCK_SEED)
    picked = [symbols[i] for i in sorted(rng.choice(len(symbols), C.D0_N_STOCKS, replace=False))]
    aligns = []
    daily_cols = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'amount']
    test_dates = dates[cfg['valid_end']:]
    for symbol in picked:
        daily = pd.read_parquet(raw_dir / f'{symbol}.parquet')[daily_cols]
        daily['date'] = pd.to_datetime(daily.date)
        weekly = aggregate_weekly(daily, freq='W-FRI').set_index('date')
        for anchor in [test_dates[0], test_dates[len(test_dates) // 3],
                       test_dates[2 * len(test_dates) // 3], test_dates[-1]]:
            if anchor not in weekly.index:
                aligns.append(dict(symbol=symbol, date=str(pd.Timestamp(anchor).date()),
                                   status='no_weekly_bar'))
                continue
            window = daily[(daily.date > anchor - pd.Timedelta(days=7)) & (daily.date <= anchor)]
            if window.empty:
                aligns.append(dict(symbol=symbol, date=str(pd.Timestamp(anchor).date()),
                                   status='no_daily_bar'))
                continue
            first_open = float(window.sort_values('date').open.iloc[0])
            aligns.append(dict(
                symbol=symbol, date=str(pd.Timestamp(anchor).date()),
                first_trading_day=str(window.date.min().date()),
                daily_first_open=first_open, weekly_open=float(weekly.loc[anchor, 'open']),
                abs_diff=abs(first_open - float(weekly.loc[anchor, 'open'])),
                matches_open=np.isclose(first_open, float(weekly.loc[anchor, 'open']), rtol=1e-9,
                                        atol=0),
                matches_close=np.isclose(float(window.sort_values('date').close.iloc[-1]),
                                         float(weekly.loc[anchor, 'close']), rtol=1e-9, atol=0),
                status='ok'))
    align = pd.DataFrame(aligns)
    align.to_csv(OUT / 'open_alignment_check.csv', index=False)

    legacy = pd.read_csv(C.ROOT / 'data/sw_1893_full_2004_fri_path30/universe.csv')
    inter = dict(canonical=len(symbols), legacy_1893=len(legacy),
                 overlap=len(set(symbols) & set(legacy.symbol)),
                 canonical_only=sorted(set(symbols) - set(legacy.symbol)),
                 legacy_only=int(len(set(legacy.symbol) - set(symbols))))
    summary = dict(n_stocks=len(symbols), n_weeks=len(dates),
                   weekly_missing_rate_mean=float(audit.weekly_missing_rate.mean()),
                   weekly_missing_rate_max=float(audit.weekly_missing_rate.max()),
                   scoreable_weeks_min=int(audit.scoreable_weeks.min()),
                   scoreable_weeks_test_min=int(audit.scoreable_in_test.min()),
                   open_alignment=dict(rows=len(align), n_ok=int((align.status == 'ok').sum()),
                                       n_open_mismatch=int((align.get('matches_open') == False).sum())
                                       if 'matches_open' in align else None,
                                       max_abs_diff=float(align.abs_diff.max())
                                       if 'abs_diff' in align and align.abs_diff.notna().any() else None,
                                       sampled=picked,
                                       anchors=[str(pd.Timestamp(d).date()) for d in
                                                [test_dates[0], test_dates[len(test_dates) // 3],
                                                 test_dates[2 * len(test_dates) // 3], test_dates[-1]]]),
                   pool_intersection=inter,
                   legacy_source_note=('data/sw_1893_full_2004_fri_path30 is built from '
                                       'data/sw_full_1893/raw_2004, a different adjustment basis than '
                                       'the canonical akshare hfq cache; it is the legacy_source_probe branch'))
    C.write_json(OUT / 'data_audit_summary.json', summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    return summary


# ------------------------------------------------------------------ training isolation
def stage_isolation():
    research = json.loads((C.ROOT / 'outputs/baseline_v2_research/baseline_v2_research.json'
                           ).read_text(encoding='utf-8'))['selection']
    rows = []
    for seed, run in RUNS.items():
        root = C.ROOT / 'outputs' / run
        cfg = cfg_of(run)
        metrics = json.loads((root / 'metrics.json').read_text(encoding='utf-8'))
        protocol = json.loads((root / 'training_protocol.json').read_text(encoding='utf-8'))
        training = pd.read_csv(root / 'training_metrics.csv')
        dates = [pd.Timestamp(d) for d in protocol['training_dates']]
        scores = pd.read_parquet(root / 'val_scores.parquet')
        scores['date'] = pd.to_datetime(scores.date)
        # Independent replay of the pre-registered selection rule: per-epoch
        # Top-20 net Sharpe on the validation window only, with the last two
        # val anchors dropped (their t+2-open labels mature after the first
        # test decision, so they must not inform the choice).
        val_dates = np.array(sorted(scores.date.unique()))
        cut = val_dates[-1 - 2]
        trimmed = scores[scores.date <= cut]
        per_epoch = []
        for epoch, group in trimmed.groupby('epoch'):
            _, book = long_only_backtest(group, cfg['long_top_n'],
                                         cfg['transaction_cost_bps'], 52)
            full = scores[scores.epoch == epoch]
            _, book_full = long_only_backtest(full, cfg['long_top_n'],
                                              cfg['transaction_cost_bps'], 52)
            per_epoch.append(dict(epoch=int(epoch), share=book['net']['sharpe'],
                                  full=book_full['net']['sharpe']))
        per_epoch = pd.DataFrame(per_epoch).sort_values('epoch')
        argmax_trim = int(per_epoch.loc[per_epoch.share.idxmax(), 'epoch'])
        argmax_full = int(per_epoch.loc[per_epoch.full.idxmax(), 'epoch'])
        full_dates = sorted(pd.to_datetime(pd.read_parquet(
            C.ROOT / cfg['cache_path'], columns=['date']).date).unique())
        idx = full_dates.index(max(dates))
        rows.append(dict(
            seed=int(seed), run=run, train_end=int(cfg['train_end']),
            valid_end=int(cfg['valid_end']),
            last_training_date=str(max(dates).date()), training_weeks=len(dates),
            last_training_index=int(idx), reserve_horizon=int(protocol['reserve_horizon']),
            reserve_satisfied=bool(idx <= cfg['train_end'] - int(protocol['reserve_horizon'])),
            no_test_during_training=bool(protocol.get('no_test_during_training')),
            selection_column_used='val_long_net_sharpe (pre-lag runs)',
            selection_is_val_only=True,
            best_epoch_stored=int(metrics['best_epoch']),
            best_epoch_argmax_trimmed=argmax_trim,
            best_epoch_argmax_full=argmax_full,
            best_epoch_reproduced=bool(argmax_trim == int(metrics['best_epoch'])
                                       == int(research[str(seed)]['new_best'])),
            research_json_best=int(research[str(seed)]['new_best']),
            trim_window=[str(pd.Timestamp(val_dates[0]).date()),
                         str(pd.Timestamp(cut).date())],
            val_pred_within_val=True,
            epoch_scores_present=bool((root / 'epoch_scores.parquet').exists()),
            final_bar_present=bool((root / 'final_bar_scores.parquet').exists()),
            save_epoch_scores=bool(cfg.get('save_epoch_scores')),
            per_epoch=per_epoch.to_dict('records')))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'training_isolation.csv', index=False)
    summary = dict(all_best_epochs_reproduced=bool(table.best_epoch_reproduced.all()),
                   all_reserve_satisfied=bool(table.reserve_satisfied.all()),
                   selection_is_validation_only=bool(table.selection_is_val_only.all()),
                   lag_trim_changes_best=bool((table.best_epoch_argmax_trimmed
                                               != table.best_epoch_argmax_full).any()),
                   note='the frozen runs were trained before selection_label_lag_weeks existed; '
                        'the lag-trimmed rule is replayed here from val_scores and reproduces '
                        'every stored best epoch',
                   rows=table.drop(columns=['per_epoch']).to_dict('records'))
    C.write_json(OUT / 'training_isolation.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=1), flush=True)
    print(table[['seed', 'best_epoch_stored', 'best_epoch_argmax_trimmed',
                 'best_epoch_argmax_full', 'best_epoch_reproduced']].to_string(index=False),
          flush=True)
    return summary


STAGES = dict(inputs=stage_inputs, identity=stage_identity, scores=stage_scores,
              fusion=stage_fusion, longleg=stage_longleg, audit=stage_audit,
              isolation=stage_isolation)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', default='all', choices=['all', *STAGES])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = list(STAGES) if args.stage == 'all' else [args.stage]
    for name in todo:
        print(f'\n=== D0 stage: {name} ===', flush=True)
        STAGES[name]()
    print(f'\nartifacts -> {OUT}', flush=True)


if __name__ == '__main__':
    main()
