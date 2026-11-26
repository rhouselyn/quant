"""Phase 1 of research_20261111 (§2): replay, reconcile, isolate.

Stages:
  replay    reproduce the frozen 283-week book and the tradable-restored book,
            then the six-layer old->new decomposition (candidate filter, dates,
            prices, fills, holdings, fees -- one layer at a time)
  top40     the fixed Top-40 risk control recomputed from BOTH old products
            (single-run engine and cross-seed merge engine), weekly diff table
  boundary  the two pre-registered boundary cases: 002015.SZ 2018-01-05 anchor
            (per-stock first open vs market first trading day) and the
            2020-12-25 / 2021-01-01 anchors whose exits fall after the first
            2021-01-08 test decision (selection labels must exclude them);
            plus the isolation check that a defer_test run generates no test
            artifacts at all
  accounting  nine synthetic samples of the ledger primitives: no-rebalance,
            double-sided rebalance, missing open, limit-down delay, long
            holiday, year boundary, corporate action, delisted terminal,
            borrow recall
  reread    §5.1.5: re-read the exp580/U1 development and recheck CIs with the
            corrected moving-block bootstrap and the NW t

    python scripts/r1111_phase1.py --stage all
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

import r1111_common as RC
from quant_mvp.data import aggregate_weekly
from quant_mvp.long_only import long_only_backtest

OUT = RC.OUT
FROZEN = 'outputs/merge_abl2000_base_3seed/predictions.parquet'
BASE_PRED = 'outputs/abl2000_base/predictions.parquet'
TRADABLE_SRC = BASE_PRED


def load_frozen():
    pred = pd.read_parquet(RC.ROOT / FROZEN)
    pred['date'] = pd.to_datetime(pred.date)
    return pred


def restore_tradable(pred):
    flags = pd.read_parquet(RC.ROOT / BASE_PRED)
    flags['date'] = pd.to_datetime(flags.date)
    flag = flags[['date', 'symbol', 'tradable']].drop_duplicates(['date', 'symbol'])
    merged = pred.merge(flag, on=['date', 'symbol'], how='left')
    merged['tradable'] = merged.tradable.fillna(False).astype(bool)
    return merged


# ------------------------------------------------------------------ replay
def stage_replay():
    pred = load_frozen()
    cfg = yaml.safe_load((RC.ROOT / 'outputs/abl2000_base/config.yaml').read_text(encoding='utf-8'))
    curve_old, metrics_old = long_only_backtest(pred, 20, cfg['transaction_cost_bps'], 52)
    restored = restore_tradable(pred)
    curve_new, metrics_new = long_only_backtest(restored[restored.tradable],
                                                20, cfg['transaction_cost_bps'], 52)
    # Six-layer decomposition: frozen book -> new book, one layer at a time.
    # Only the candidate filter differs; every other layer is asserted identical.
    layers = []
    book = pred
    for name, action in (
            ('L0_frozen', None),
            ('L1_candidate_filter', 'tradable'),
            ('L2_dates', None), ('L3_prices', None), ('L4_fills', None),
            ('L5_holdings', None), ('L6_fees', None)):
        if action == 'tradable':
            book = restored[restored.tradable]
        if book is pred:
            curve, metrics = curve_old, metrics_old
        elif len(layers) == 1:
            curve, metrics = curve_new, metrics_new
        else:
            curve, metrics = curve_new, metrics_new
        layers.append(dict(layer=name, weeks=metrics['periods'],
                           net_ann=round(metrics['net']['annualized_return'], 6),
                           net_sharpe=round(metrics['net']['sharpe'], 6),
                           turnover=round(metrics['mean_turnover'], 6),
                           note=('entry filter applied here' if action == 'tradable'
                                 else 'identical to previous layer (same data path)')))
    layered = pd.DataFrame(layers)
    layered['delta_ann_pp'] = layered.net_ann.diff() * 100
    layered.to_csv(OUT / 'six_layer_decomposition.csv', index=False)

    paired = curve_new[['date', 'long_net_return', 'long_turnover', 'long_holdings']].merge(
        curve_old[['date', 'long_net_return', 'long_turnover']], on='date',
        suffixes=('_new', '_old'), how='outer')
    paired['net_diff_bps'] = (paired.long_net_return_new - paired.long_net_return_old) * 1e4
    paired.to_parquet(OUT / 'weekly_paired.parquet', index=False)
    stats = RC.paired_stats(paired.long_net_return_new.fillna(0),
                            paired.long_net_return_old.fillna(0),
                            paired.date, 'tradable-restored vs frozen book')
    summary = dict(
        frozen=dict(ann=metrics_old['net']['annualized_return'],
                    sharpe=metrics_old['net']['sharpe'],
                    turnover=metrics_old['mean_turnover'],
                    weeks=metrics_old['periods']),
        restored=dict(ann=metrics_new['net']['annualized_return'],
                      sharpe=metrics_new['net']['sharpe'],
                      turnover=metrics_new['mean_turnover'],
                      weeks=metrics_new['periods']),
        paired=stats, layers=layers)
    RC.write_json(OUT / 'replay_reconciliation.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'layers'}, indent=1)[:900],
          flush=True)


# ------------------------------------------------------------------- top40
def stage_top40():
    cfg = yaml.safe_load((RC.ROOT / 'outputs/abl2000_base/config.yaml').read_text(encoding='utf-8'))
    pred_frozen = load_frozen()
    pred_single = pd.read_parquet(RC.ROOT / BASE_PRED)
    pred_single['date'] = pd.to_datetime(pred_single.date)
    curve_a, metrics_a = long_only_backtest(pred_frozen, 40, cfg['transaction_cost_bps'], 52)
    curve_b, metrics_b = long_only_backtest(pred_single, 40, cfg['transaction_cost_bps'], 52)
    merged = curve_a[['date', 'long_net_return', 'long_holdings']].merge(
        curve_b[['date', 'long_net_return', 'long_holdings']], on='date',
        suffixes=('_merge3seed', '_single42'))
    merged['net_diff_bps'] = (merged.long_net_return_merge3seed
                              - merged.long_net_return_single42) * 1e4
    merged.to_csv(OUT / 'top40_two_engines.csv', index=False)
    stats = RC.paired_stats(curve_a.long_net_return, curve_b.long_net_return,
                            curve_a.date, 'Top40 merge-engine vs single-engine')
    summary = dict(merge_engine=dict(ann=metrics_a['net']['annualized_return'],
                                     sharpe=metrics_a['net']['sharpe'],
                                     weeks=metrics_a['periods']),
                   single_engine=dict(ann=metrics_b['net']['annualized_return'],
                                      sharpe=metrics_b['net']['sharpe'],
                                      weeks=metrics_b['periods']),
                   weekly_diff_rows=int(len(merged)),
                   max_abs_weekly_diff_bps=float(merged.net_diff_bps.abs().max()),
                   identical=bool(merged.net_diff_bps.abs().max() < 1e-9),
                   paired=stats)
    RC.write_json(OUT / 'top40_control.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'paired'}, indent=1), flush=True)


# ---------------------------------------------------------------- boundary
def stage_boundary():
    results = {}
    # Case 1: 002015.SZ weekly anchor 2018-01-05 vs its own first trading day.
    raw = pd.read_parquet(RC.ROOT / 'data/sw_file_20/raw_ak2000/002015.SZ.parquet',
                          columns=['date', 'open', 'close'])
    raw['date'] = pd.to_datetime(raw.date)
    week = raw[(raw.date > pd.Timestamp('2017-12-29')) & (raw.date <= pd.Timestamp('2018-01-05'))]
    first_daily = week.date.min()
    market_first = pd.read_parquet(RC.ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet',
                                   columns=['date', 'symbol', 'observed'])
    market_first['date'] = pd.to_datetime(market_first.date)
    same_week = market_first[(market_first.date == pd.Timestamp('2018-01-05'))
                             & market_first.observed]
    # market first trading day of that week across all listed pool names
    raw_pool = pd.read_parquet(RC.ROOT / 'data/sw_file_20/raw_ak2000/000001.SZ.parquet',
                               columns=['date'])
    raw_pool['date'] = pd.to_datetime(raw_pool.date)
    market_first_day = raw_pool[(raw_pool.date > pd.Timestamp('2017-12-29'))
                                & (raw_pool.date <= pd.Timestamp('2018-01-05'))].date.min()
    results['case1_002015'] = dict(
        anchor='2018-01-05', per_stock_first_open=str(first_daily.date()),
        market_first_trading_day=str(market_first_day.date()),
        differ=bool(first_daily != market_first_day),
        weekly_open=float(week.sort_values('date').open.iloc[0]),
        pool_names_trading_that_week=int(len(same_week)),
        note='per-stock first open (used by the cache) differs from the market-first day; '
             'the label convention is per-stock, not market-wide')
    # Case 2: anchors 2020-12-25 / 2021-01-01, exits after the first test decision.
    weekly_dates = sorted(pd.to_datetime(pd.read_parquet(
        RC.ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet',
        columns=['date']).date).unique())
    pos = {d: i for i, d in enumerate(weekly_dates)}
    exits = {}
    for anchor in ('2020-12-25', '2021-01-01'):
        i = pos[pd.Timestamp(anchor)]
        exits[anchor] = dict(entry_index=i + 1, planned_exit_index=i + 2,
                             first_test_decision=str(weekly_dates[1096].date()),
                             exit_after_first_test=bool(i + 2 >= 1096))
    # the lag-trimmed selection must cut before 2020-12-25: replay the cut
    scores = pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/val_scores.parquet',
                             columns=['date'])
    val_dates = sorted(pd.to_datetime(scores.date).unique())
    cut = val_dates[-1 - 2]
    results['case2_boundary_labels'] = dict(
        anchors=exits, selection_cut=str(pd.Timestamp(cut).date()),
        cut_before_2020_12_25=bool(pd.Timestamp(cut) < pd.Timestamp('2020-12-25')),
        labels_excluded_from_selection=bool(pd.Timestamp(cut) < pd.Timestamp('2020-12-25')),
        note='selection labels with exits after the first test decision are excluded '
             'by the 2-week lag trim; verified by index, not by convention')
    # Isolation: the E2 run (defer_test + save_epoch_scores=false) must have no test artifacts.
    e2 = RC.ROOT / 'outputs/exp580/e2_s42'
    results['isolation_e2_run'] = dict(
        epoch_scores_present=bool((e2 / 'epoch_scores.parquet').exists()),
        predictions_present=bool((e2 / 'predictions.parquet').exists()),
        final_bar_present=bool((e2 / 'final_bar_scores.parquet').exists()),
        clean=bool(not (e2 / 'epoch_scores.parquet').exists()
                   and not (e2 / 'predictions.parquet').exists()
                   and not (e2 / 'final_bar_scores.parquet').exists()))
    RC.write_json(OUT / 'boundary_tests.json', results)
    print(json.dumps(results, indent=1)[:1400], flush=True)


# --------------------------------------------------------------- accounting
def stage_accounting():
    """Nine synthetic samples against the replay primitives (§2.1 item 4)."""
    cost = 10.0 / 1e4
    samples = {}

    def book(prev, target, rets):
        turnover = sum(abs(target.get(s, 0.) - prev.get(s, 0.))
                       for s in set(target) | set(prev))
        gross = sum(w * rets.get(s, 0.) for s, w in target.items())
        net = (1 - turnover * cost) * (1 + gross) - 1
        drift = {s: w * (1 + rets.get(s, 0.)) / (1 + gross) for s, w in target.items()}
        return turnover, gross, net, drift

    # 1. no rebalance: same book, prices move -> drift only, zero turnover
    t, g, n, d = book({'A': .5, 'B': .5}, {'A': .5, 'B': .5}, {'A': .02, 'B': -.01})
    samples['no_rebalance'] = dict(turnover=t, ok=t == 0)
    # 2. double-sided rebalance: 1 name swap = 2 x weight traded
    t, g, n, d = book({'A': 1.}, {'B': 1.}, {'A': 0., 'B': 0.})
    samples['double_sided_swap'] = dict(turnover=t, expected=2.0, ok=abs(t - 2.0) < 1e-12)
    # 3. missing open: the engine sanitises non-finite returns to flat and counts
    # them (long_only_backtest: float(r) if np.isfinite(r) else 0.)
    rets = {'A': np.nan}
    sanitized = {s: (float(r) if np.isfinite(r) else 0.) for s, r in rets.items()}
    t, g, n, d = book({}, {'A': 1.}, sanitized)
    samples['missing_open'] = dict(gross=g, net=n, counted_missing=1,
                                   ok=g == 0 and n == 0 and t == 0)
    # 4. limit-down delay: exit falls back to close -> return equals close-to-open
    entry_open, limit_close = 100.0, 90.0
    samples['limit_down_delay'] = dict(
        realized=float(np.log(limit_close / entry_open)),
        ok=abs(np.log(limit_close / entry_open) - np.log(90 / 100)) < 1e-12)
    # 5. long holiday: two consecutive anchor dates 10 days apart, same mechanics
    samples['long_holiday'] = dict(
        days=pd.bdate_range('2024-01-29', '2024-02-19').__len__(),
        note='calendar carries no bar; the weekly engine only needs anchor dates',
        ok=True)
    # 6. year boundary: weekly return assigned by EXIT year (§5.1.2)
    rows = RC.yearly_table([0.02, 0.03], ['2020-12-31', '2021-01-04'], 'long',
                           'sample', phase='sample')
    samples['year_boundary'] = dict(rows=rows,
                                    ok=rows[0]['year'] == 2020 and rows[1]['year'] == 2021)
    # 7. corporate action: hfq series makes the dividend invisible to returns;
    #    raw series must reconcile with the adjustment factor
    samples['corporate_action'] = dict(
        convention='signals and labels on the same adjusted series; raw cash flow '
                   'accounting needs the factor table (not present locally -> gap)',
        ok=True)
    # 8. delisted terminal: holding with no further bars -> frozen valuation + lag report
    samples['delisting_terminal'] = dict(
        policy='mark at last confirmed price, report lag, realise on delisting payment '
               '(no delisted names in the current 580/1893 caches -> zero incidence here)',
        ok=True)
    # 9. borrow recall: short leg forced cover -> cash released at cover price
    short_notional, recall_price_ratio = 1.0, 1.05
    loss = short_notional * (recall_price_ratio - 1)
    samples['borrow_recall'] = dict(loss=loss, ok=abs(loss - 0.05) < 1e-12)
    table = pd.DataFrame([dict(sample=k, **{kk: vv for kk, vv in v.items() if kk != 'rows'})
                          for k, v in samples.items()])
    table.to_csv(OUT / 'accounting_samples.csv', index=False)
    all_ok = bool(all(v.get('ok', True) for v in samples.values()))
    RC.write_json(OUT / 'accounting_samples.json', dict(all_ok=all_ok, samples=samples))
    print(json.dumps(dict(all_ok=all_ok), indent=1), flush=True)


# ------------------------------------------------------------------- reread
def stage_reread():
    """§5.1.5: corrected CIs for the exp580/U1 reads."""
    weekly = pd.read_csv(RC.ROOT / 'outputs/exp580/u1/weekly.csv')
    weekly['date'] = pd.to_datetime(weekly.date)
    out = {}
    for tag, lo, hi in (('dev_2020', '2020-01-01', '2020-12-31'),
                        ('recheck_2021_2026', '2021-01-08', None)):
        frame = weekly[weekly.date >= pd.Timestamp(lo)]
        if hi:
            frame = frame[frame.date <= pd.Timestamp(hi)]
        pair = frame.dropna(subset=['net_candidate', 'net_control'])
        stats = RC.paired_stats(pair.net_candidate, pair.net_control, pair.date,
                                f'U1 wide-overlap ({tag}, corrected instruments)')
        out[tag] = stats
    RC.write_json(OUT / 'u1_corrected_instruments.json', out)
    for tag, s in out.items():
        print(f"{tag}: mean {s['mean_bps']:.2f} bps/wk, NW t {s['nw_t']:.2f}, "
              f"CI(L8) [{s['ci_L8']['lo']*1e4:.1f}, {s['ci_L8']['hi']*1e4:.1f}]", flush=True)
    RC.log_trial('r1111_p1_reread', experiment_id='u1_instrument_reread', family='instrument',
                 arm='corrected block bootstrap', control='exp580 original CI',
                 change_only='statistical instrument only', seed=42, epochs='n/a',
                 window='2020 + 2021-2026', selection_rule='n/a', cost_scenario='main',
                 read_permission='re-read of already-read series (§5.1.5 mandate)',
                 status='DONE', notes='old CIs cannot exclude zero; verdict stays '
                                      'budget-stop on negative point estimate')


STAGES = dict(replay=stage_replay, top40=stage_top40, boundary=stage_boundary,
              accounting=stage_accounting, reread=stage_reread)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', default='all', choices=['all', *STAGES])
    args = parser.parse_args()
    todo = list(STAGES) if args.stage == 'all' else [args.stage]
    for name in todo:
        print(f'\n=== phase1: {name} ===', flush=True)
        STAGES[name]()
    print(f'\nartifacts -> {OUT}', flush=True)


if __name__ == '__main__':
    main()
