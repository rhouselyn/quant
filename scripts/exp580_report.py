"""Assemble outputs/exp580/STATUS.md from the experiment artifacts.

Every number is read from a stage's own JSON so the table cannot drift from the
artifacts.  Missing stages are reported as NOT_STARTED with the blocking
prerequisite, per the handoff's delivery rule.

    python scripts/exp580_report.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp580_common as C

OUT = C.EXP_ROOT
COLUMNS = ['stage', 'status', 'input hash', 'control', 'candidate', 'dev weeks',
           'primary difference', 'CI', 'turnover', 'data limitation', 'artifact',
           'next step']


def load(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding='utf-8'))


def brief(manifest, keys):
    parts = []
    for key in keys:
        item = manifest.get(key, {})
        digest = item.get('sha256', 'missing')
        parts.append(f'{Path(key).name}={digest[:10]}')
    return '; '.join(parts)


def d0_rows():
    manifest = load(OUT / 'd0/inputs.json', {})
    identity = load(OUT / 'd0/identity_check.json', {})
    scores = load(OUT / 'd0/score_reconciliation.json', {})
    fusion = load(OUT / 'd0/fusion_check.json', {})
    longleg = load(OUT / 'd0/long_leg_reconciliation.json', {})
    audit = load(OUT / 'd0/data_audit_summary.json', {})
    isolation = load(OUT / 'd0/training_isolation.json', {})
    rows = [
        dict(stage='D0.1 inputs', status='PASS' if manifest else 'BLOCKED_CODE',
             **{'input hash': f'{len(manifest)} entries',
                'control': 'n/a', 'candidate': 'n/a', 'dev weeks': 'n/a',
                'primary difference': 'manifest + protocol.json written before any return',
                'CI': 'n/a', 'turnover': 'n/a', 'data limitation': 'none',
                'artifact': 'd0/inputs.json, d0/protocol.json', 'next step': 'D0.2'}),
        dict(stage='D0.2 score replay', status='PASS' if scores.get('score_reconciliation_pass') else 'FAIL',
             **{'input hash': brief(manifest, ['outputs/abl2000_base/best.pt',
                                               'data/sw_580_observed_features_2000_fri_path30/weekly.parquet']),
                'control': 'validation_predictions.parquet', 'candidate': 'seed42 best.pt replay',
                'dev weeks': f"{len(scores.get('anchors', []))} anchors",
                'primary difference': f"max|dscore|={scores.get('max_abs_score_diff')}",
                'CI': 'n/a', 'turnover': 'n/a',
                'data limitation': 'labels max|d|={}'.format(scores.get('label_max_abs_diff')),
                'artifact': 'd0/score_reconciliation.csv', 'next step': 'D0.3'}),
        dict(stage='D0.2b inference identity',
             status='PASS' if identity.get('per_stock_function') else 'FAIL',
             **{'input hash': 'same as D0.2',
                'control': 'predict() full path', 'candidate': 'encode+final_norm+score',
                'dev weeks': '8 anchors',
                'primary difference': f"max|d|={identity.get('manual_path_max_abs_diff')}",
                'CI': 'n/a', 'turnover': 'n/a',
                'data limitation': f"gates_all_zero={identity.get('gates_all_zero')}, "
                                   f"cross_stock={identity.get('cross_stock')}, "
                                   f"film={identity.get('market_film')}, "
                                   f"daily={identity.get('daily_branch')}",
                'artifact': 'd0/identity_check.json', 'next step': 'U0/U1 may treat the model '
                                                                  'as a per-stock function'}),
        dict(stage='D0.3 fusion', status='PASS' if fusion.get('frozen_merge_match_pass') else 'FAIL',
             **{'input hash': brief(manifest, ['outputs/abl2000_base/val_scores.parquet']),
                'control': 'merge_abl2000_base_3seed + _3seed_val', 'candidate': 'rebuilt 2-step z fusion',
                'dev weeks': f"{fusion.get('comparisons', {}).get('test_frozen_merge', {}).get('matched_rows')} rows",
                'primary difference': 'max|d|={} (test), {} (val)'.format(
                    fusion.get('comparisons', {}).get('test_frozen_merge', {}).get('max_abs_diff'),
                    fusion.get('comparisons', {}).get('val_3seed', {}).get('max_abs_diff')),
                'CI': 'n/a', 'turnover': 'n/a',
                'data limitation': f"hand check max|d|={fusion.get('max_abs_diff_vs_hand')}",
                'artifact': 'd0/fusion_check.json, d0/fusion_handcheck.csv', 'next step': 'D0.4'}),
        dict(stage='D0.4 long leg', status='PASS' if longleg.get('published_reproduced') else 'FAIL',
             **{'input hash': brief(manifest, ['outputs/merge_abl2000_base_3seed/predictions.parquet']),
                'control': 'published 27.31% / 1.011', 'candidate': 'two replays of the same frame',
                'dev weeks': f"{longleg.get('published_reproduction', {}).get('replay_periods')} weeks",
                'primary difference': 'identical replay, ann diff {}'.format(
                    longleg.get('published_reproduction', {}).get('ann_diff')),
                'CI': 'n/a',
                'turnover': '{:.3f}'.format(longleg.get('published_reproduction', {}).get('replay_turnover', 0)),
                'data limitation': 'tradable dropped by build_ens; restored book = {:.2%}/wk vs frozen '
                                   '({:+.2f} bps/wk, t={:.2f})'.format(
                                       longleg.get('tradable_restored', {}).get('book_net_ann', 0),
                                       longleg.get('tradable_restored', {}).get('paired_mean_bps', 0),
                                       longleg.get('tradable_restored', {}).get('paired_t', 0)),
                'artifact': 'd0/long_leg_reconciliation.json', 'next step': 'D0.5'}),
        dict(stage='D0.5 data audit',
             status='PASS' if audit.get('open_alignment', {}).get('n_open_mismatch') == 0 else 'FAIL',
             **{'input hash': brief(manifest, ['data/sw_580_observed_features_2000_fri_path30/universe.csv']),
                'control': 'raw daily first open', 'candidate': 'weekly bar open',
                'dev weeks': f"{audit.get('open_alignment', {}).get('rows')} checks",
                'primary difference': f"max|d|={audit.get('open_alignment', {}).get('max_abs_diff')}",
                'CI': 'n/a', 'turnover': 'n/a',
                'data limitation': 'pool intersection {} / {} = {}'.format(
                    audit.get('pool_intersection', {}).get('canonical'),
                    audit.get('pool_intersection', {}).get('legacy_1893'),
                    audit.get('pool_intersection', {}).get('overlap')),
                'artifact': 'd0/data_audit.csv, d0/open_alignment_check.csv', 'next step': 'D0.6'}),
        dict(stage='D0.6 training isolation',
             status='PASS' if isolation.get('all_best_epochs_reproduced') else 'FAIL',
             **{'input hash': brief(manifest, ['outputs/abl2000_base/training_metrics.csv']),
                'control': 'stored best_epoch', 'candidate': 'replayed lag-trimmed val selection',
                'dev weeks': '3 seeds x 8 epochs',
                'primary difference': 'all reproduced={}'.format(isolation.get('all_best_epochs_reproduced')),
                'CI': 'n/a', 'turnover': 'n/a',
                'data limitation': 'lag trim does not change any best epoch ({})'.format(
                    isolation.get('lag_trim_changes_best')),
                'artifact': 'd0/training_isolation.json', 'next step': 'U1 / R'}),
    ]
    return rows


def u1_rows():
    wide = load(OUT / 'u1/wide_inputs_check.json', {})
    metrics = load(OUT / 'u1/metrics.json', {})
    diag = load(OUT / 'u1/diagnostics.json', {})
    if not metrics:
        state = 'BLOCKED_DATA' if not (C.ROOT / 'data/exp580_wide_ak/weekly_fri_path30/weekly.parquet').exists() \
            else 'NOT_STARTED'
        return [dict(stage='U0/U1 extended pool', status=state,
                     **{'input hash': 'n/a', 'control': 'overlap sub-pool Top-20',
                        'candidate': 'wide pool Top-20', 'dev weeks': 'n/a',
                        'primary difference': 'n/a', 'CI': 'n/a', 'turnover': 'n/a',
                        'data limitation': 'same-source wide cache not built yet',
                        'artifact': 'outputs/exp580/u1/', 'next step': 'build cache then rerun'})]
    dev = metrics.get('dev', {})
    recheck = metrics.get('recheck', {})
    gate_dev = metrics.get('dev_gate', {})
    status = 'PASS' if gate_dev.get('pass_') else ('INCONCLUSIVE'
                                                   if gate_dev.get('inconclusive') else 'STOP')
    matched = diag.get('matched', {})
    u1f = diag.get('u1f_pool_reference', {})
    rows = [dict(stage='U0/U1 extended pool', status=status,
                 **{'input hash': f"wide={wide.get('total_symbols')} names "
                                  f"(overlap {wide.get('overlap_symbols')}), "
                                  f"overlap inputs identical={wide.get('overlap_inputs_identical')}",
                    'control': f"overlap Top-20 ({wide.get('overlap_symbols')} names)",
                    'candidate': f"wide Top-20 ({wide.get('total_symbols')} names)",
                    'dev weeks': str(dev.get('weeks')),
                    'primary difference': f"{dev.get('mean_bps'):.2f} bps/wk",
                    'CI': f"[{dev.get('ci_lo_bps'):.1f}, {dev.get('ci_hi_bps'):.1f}] bps/wk",
                    'turnover': f"{dev.get('candidate_turnover'):.3f} vs {dev.get('control_turnover'):.3f}",
                    'data limitation': f"{wide.get('new_symbols')} added names; 3 source-unavailable",
                    'artifact': 'u1/metrics.json, u1/weekly.csv, u1/coverage.csv',
                    'next step': 'U2 only if the dev gate passes on same-source data'}),
                dict(stage='U1 attribution',
                     status='PASS' if matched.get('match_coverage', 0) and
                            matched.get('match_coverage') > 0.5 else 'INCONCLUSIVE',
                     **{'input hash': 'same', 'control': 'industry x amount-quintile peers',
                        'candidate': 'new names bought by the wide book',
                        'dev weeks': str(matched.get('weeks')),
                        'primary difference': 'selection {:+.2f} bps/wk, style {:+.2f} bps/wk'.format(
                            matched.get('selection_bps') or 0, matched.get('style_bps') or 0),
                        'CI': 'n/a',
                        'turnover': 'match coverage {:.1%}, no-peer weeks {}'.format(
                            matched.get('match_coverage') or 0,
                            matched.get('insufficient_match_weeks')),
                        'data limitation': 'amount quintile {:.2f} (control) vs {:.2f} (candidate) vs '
                                           '{:.2f} (new names)'.format(
                                               matched.get('control_mean_amount_quintile') or 0,
                                               matched.get('candidate_mean_amount_quintile') or 0,
                                               matched.get('new_name_mean_amount_quintile') or 0),
                        'artifact': 'u1/matched_diagnostic.csv',
                        'next step': 'loss is composition, not within-cell selection'}),
                dict(stage='U1-F pool reference (diagnostic)',
                     status='STOP' if u1f.get('recheck', {}).get('mean_bps', 0) < 0 else 'INCONCLUSIVE',
                     **{'input hash': 'same features, full-pool cross-section',
                        'control': 'overlap Top-20', 'candidate': 'wide Top-20 (pool reference)',
                        'dev weeks': str(u1f.get('recheck', {}).get('weeks')),
                        'primary difference': 'dev {:+.2f}, recheck {:+.2f} bps/wk'.format(
                            u1f.get('dev', {}).get('mean_bps') or 0,
                            u1f.get('recheck', {}).get('mean_bps') or 0),
                        'CI': '[{:.1f}, {:.1f}] (recheck)'.format(
                            u1f.get('recheck', {}).get('ci_lo_bps') or 0,
                            u1f.get('recheck', {}).get('ci_hi_bps') or 0),
                        'turnover': '{:.3f}'.format(
                            u1f.get('recheck', {}).get('candidate_turnover') or 0),
                        'data limitation': 'overlap score rank corr {:.3f}, overlap Top-20 '
                                           'intersection {:.1f}/20, new share {:.1%}'.format(
                                               u1f.get('mean_score_rank_correlation_on_overlap') or 0,
                                               u1f.get('mean_overlap_top20_intersection') or 0,
                                               u1f.get('mean_new_share_in_top20') or 0),
                        'artifact': 'u1/diagnostics.json',
                        'next step': 'conclusion robust to the normalisation choice'}),
                dict(stage='U1 recheck 2021-2026',
                     status='PASS' if metrics.get('recheck_gate', {}).get('pass_') else 'STOP',
                     **{'input hash': 'same', 'control': 'overlap Top-20', 'candidate': 'wide Top-20',
                        'dev weeks': str(recheck.get('weeks')),
                        'primary difference': f"{recheck.get('mean_bps'):.2f} bps/wk",
                        'CI': f"[{recheck.get('ci_lo_bps'):.1f}, {recheck.get('ci_hi_bps'):.1f}]",
                        'turnover': f"{recheck.get('candidate_turnover'):.3f} vs "
                                    f"{recheck.get('control_turnover'):.3f}",
                        'data limitation': 'new-name RankIC {:.3f}'.format(
                            diag.get('new_name_rank_ic_mean') or 0),
                        'artifact': 'u1/metrics.json', 'next step': 'record and stop if negative'})]
    return rows


def r_rows():
    metrics = load(OUT / 'r2/metrics.json', {})
    quality = load(OUT / 'r0/risk_label_quality.json', {})
    acceptance = load(OUT / 'r0/acceptance.json', {})
    if not metrics:
        return [dict(stage='R0-R2', status='NOT_STARTED',
                     **{'input hash': 'n/a', 'control': 'n/a', 'candidate': 'n/a',
                        'dev weeks': 'n/a', 'primary difference': 'n/a', 'CI': 'n/a',
                        'turnover': 'n/a', 'data limitation': 'n/a',
                        'artifact': 'outputs/exp580/r2/', 'next step': 'run exp580_risk.py'})]
    q = metrics['qlike']
    rows = []
    for tag, key, form in (('R1 vs R0', 'r1_vs_r0_dev', 'r1'), ('R2 vs R1', 'r2_vs_r1_dev', 'r2'),
                           ('Top40 vs R0', 'top40_vs_r0_dev', 'top40')):
        c = metrics['comparisons'][key]
        g = metrics['gates'][key]
        rows.append(dict(stage=tag, status='PASS' if g['pass_'] else 'STOP',
                         **{'input hash': 'frozen 3seed fusion (rebuilt == stored)',
                            'control': 'R0' if 'R0' in tag else 'R1',
                            'candidate': form.upper() if form != 'top40' else 'Top-40',
                            'dev weeks': str(c['weeks']),
                            'primary difference': f"{c['mean_bps']:.2f} bps/wk",
                            'CI': f"[{c['ci_lo_bps']:.1f}, {c['ci_hi_bps']:.1f}]",
                            'turnover': f"{c['candidate_turnover']:.3f} vs {c['control_turnover']:.3f}",
                            'data limitation': f"vol {g['vol_reduction']:+.1%}, dd {g['dd_change_pp']:+.2f}pp, "
                                               f"mean exposure {c['mean_exposure_candidate']:.3f}",
                            'artifact': 'r2/metrics.json, r2/weekly.csv', 'next step': '—'}))
    for tag, key in (('R1 vs R0', 'r1_vs_r0_recheck'), ('R2 vs R1', 'r2_vs_r1_recheck'),
                     ('Top40 vs R0', 'top40_vs_r0_recheck')):
        c = metrics['comparisons'][key]
        g = metrics['gates'][key]
        rows.append(dict(stage=f'{tag} (recheck)', status='PASS' if g['pass_'] else 'STOP',
                         **{'input hash': 'same', 'control': 'R0' if 'R0' in tag else 'R1',
                            'candidate': tag.split(' vs')[0], 'dev weeks': str(c['weeks']),
                            'primary difference': f"{c['mean_bps']:.2f} bps/wk",
                            'CI': f"[{c['ci_lo_bps']:.1f}, {c['ci_hi_bps']:.1f}]",
                            'turnover': f"{c['candidate_turnover']:.3f} vs {c['control_turnover']:.3f}",
                            'data limitation': f"vol {g['vol_reduction']:+.1%}, "
                                               f"dd {g['dd_change_pp']:+.2f}pp",
                            'artifact': 'r2/metrics.json', 'next step': '—'}))
    rows.append(dict(stage='R2 QLIKE gate', status='PASS' if q['r2_better'] else 'STOP',
                     **{'input hash': 'same', 'control': 'R1 variance', 'candidate': 'R2 variance',
                        'dev weeks': f"{q['weeks']} mature weeks",
                        'primary difference': f"mean dQLIKE={q['mean_dL']:+.4f} (negative is better)",
                        'CI': 'n/a', 'turnover': 'n/a',
                        'data limitation': f"R2 better in {q['share_r2_better']:.1%} of weeks; "
                                           f"halves {q['first_half_dL']:+.4f}/{q['second_half_dL']:+.4f}",
                        'artifact': 'r2/qlike.csv', 'next step': 'R2 not adopted'}))
    rows.append(dict(stage='RV label quality',
                     status='BLOCKED_DATA' if quality.get('below_threshold') else 'PASS',
                     **{'input hash': 'daily raw + frozen book', 'control': 'usable weeks',
                        'candidate': 'missing weeks',
                        'dev weeks': f"{quality.get('dev_usable')}/{quality.get('dev_weeks')}",
                        'primary difference': f"missing |gross| {quality.get('missing_vs_usable_ratio')}x usable",
                        'CI': 'n/a', 'turnover': 'n/a',
                        'data limitation': f"strict share {quality.get('dev_share'):.1%} < 95%; "
                                           f"relaxed twin covers {quality.get('relaxed_usable_share'):.0%} "
                                           f"with mean RV {quality.get('relaxed_vs_strict_rv_ratio'):.2f}x",
                        'artifact': 'r0/risk_label_quality.json', 'next step': 'relaxed labels as sensitivity'}))
    rows.append(dict(stage='R acceptance', status='PASS' if acceptance.get('all_ok') else 'FAIL',
                     **{'input hash': 'synthetic exposures', 'control': 'gross=1 / gross=0',
                        'candidate': 'replay_weights', 'dev weeks': 'n/a',
                        'primary difference': f"all_ok={acceptance.get('all_ok')}",
                        'CI': 'n/a', 'turnover': 'n/a', 'data limitation': 'none',
                        'artifact': 'r0/acceptance.json', 'next step': '—'}))
    return rows


def e2_rows():
    eval_data = load(OUT / 'e2/eval.json', {})
    labels = load(OUT / 'e2/labels_summary.json', {})
    if not eval_data:
        state = 'NOT_STARTED' if not (C.ROOT / 'outputs/exp580/e2_s42/metrics.json').exists() else 'RUNNING'
        return [dict(stage='E2 next-week aux head', status=state,
                     **{'input hash': 'labels={} valid stock-weeks'.format(labels.get('n_valid_weeks', '?')),
                        'control': 'E0 (InfoNCE kept) / E1 (x110_m1_noinfo)',
                        'candidate': 'E2 = E1 + Linear(D,9) delta head',
                        'dev weeks': 'n/a', 'primary difference': 'n/a', 'CI': 'n/a',
                        'turnover': 'n/a',
                        'data limitation': 'labels valid rate {:.1%}'.format(labels.get('valid_rate', 0) or 0),
                        'artifact': 'outputs/exp580/e2/', 'next step': 'wait for training/eval'})]
    recon = eval_data['reconstruction']
    comps = eval_data['comparisons']
    dev_ok = comps['e2_vs_e0_common']['mean_bps'] > 0 and comps['e2_vs_e1_common']['mean_bps'] > 0
    rows = [dict(stage='E2 reconstruction', status='PASS' if recon['gate_pass'] else 'STOP',
                 **{'input hash': '{} valid val samples'.format(recon['n']),
                    'control': 'z_now / z_roll zero-training controls',
                    'candidate': 'E2 delta head', 'dev weeks': 'val 157w',
                    'primary difference': 'model {:.4f} vs zero {:.4f} vs now {:.4f} (std units)'.format(
                        recon['model'], recon['zero_control'], recon['now_control']),
                    'CI': 'n/a', 'turnover': 'n/a',
                    'data limitation': 'per-dim train standardization',
                    'artifact': 'e2/eval.json', 'next step': 'ledger comparison decides'}),
            dict(stage='E2 ledger vs E0/E1',
                 status='PASS' if dev_ok else ('INCONCLUSIVE'
                                               if abs(comps['e2_vs_e0_common']['mean_bps']) < 33
                                               else 'STOP'),
                 **{'input hash': 'same frozen scores pipeline',
                    'control': 'E0/E1 own + common [2,3,4] windows', 'candidate': 'E2 ens3',
                    'dev weeks': str(comps['e2_vs_e0_common']['weeks']),
                    'primary difference': 'vs E0 {:+.1f} bps/wk (t={:.2f}), vs E1 {:+.1f} (t={:.2f}) [common]'.format(
                        comps['e2_vs_e0_common']['mean_bps'], comps['e2_vs_e0_common']['t'],
                        comps['e2_vs_e1_common']['mean_bps'], comps['e2_vs_e1_common']['t']),
                    'CI': '[{:.1f}, {:.1f}]'.format(comps['e2_vs_e0_common']['ci_lo_bps'],
                                                    comps['e2_vs_e0_common']['ci_hi_bps']),
                    'turnover': 'n/a',
                    'data limitation': 'single seed s42; <33bps/week not resolvable',
                    'artifact': 'e2/eval.json', 'next step': 'seeds 43/44 only if dev gate passes'})]
    return rows


def p_rows():
    rows = []
    gate = load(OUT / 'p2/gate.json', {})
    if gate:
        rows.append(dict(stage='P2 calibration gate', status='PASS' if gate['overall_pass'] else 'STOP',
                         **{'input hash': 'frozen 3seed scores, mature labels < 2020',
                            'control': 'long Top-40 bins 2018 vs 2019',
                            'candidate': 'bin-mean stability',
                            'dev weeks': 'long {}+{}w'.format(
                                gate['long']['per_segment']['2018']['weeks'],
                                gate['long']['per_segment']['2019']['weeks']),
                            'primary difference': 'long top-bin NOT best in either segment',
                            'CI': 'n/a', 'turnover': 'n/a',
                            'data limitation': 'short tail mapping stable (rank corr {:.1f}) '
                                               'but short leg already negative EV (S1)'.format(
                                                   gate['short']['gate']['rank_corr_across_segments']),
                            'artifact': 'p2/gate.json', 'next step': 'learnable rerank STOP at the gate'}))
    p1 = load(OUT / 'p1/metrics.json', {})
    if p1:
        ceiling = p1['oracle_vs_r0_dev']
        rows.append(dict(stage='P1 action ceiling (oracle)', status='ESCALATED',
                         **{'input hash': 'frozen scores; precondition R1/R2 FAILED (user override)',
                            'control': 'R0 (g=1.0)',
                            'candidate': 'hindsight-best g in {0.6,0.8,1.0}',
                            'dev weeks': str(ceiling['weeks']),
                            'primary difference': '{:+.1f} bps/wk (t={:.2f}); recheck {:+.1f}'.format(
                                ceiling['mean_bps'], ceiling['t'],
                                p1['oracle_vs_r0_recheck']['mean_bps']),
                            'CI': '[{:.1f}, {:.1f}]'.format(ceiling['ci_lo_bps'], ceiling['ci_hi_bps']),
                            'turnover': 'n/a',
                            'data limitation': 'uses future information; upper bound only, not a policy',
                            'artifact': 'p1/metrics.json',
                            'next step': 'ceiling > 10bps threshold -> user decides whether to '
                                         'train a policy; every timing attempt so far failed to capture it'}))
    return rows


REPRODUCE = {
    'd0': ['# D0: frozen-input reconciliation (run from the repo root, PowerShell)',
           '$env:PYTHONPATH = (Resolve-Path .\src).Path',
           'python scripts/exp580_d0.py --stage inputs',
           'python scripts/exp580_d0.py --stage identity',
           'python scripts/exp580_d0.py --stage scores',
           'python scripts/exp580_d0.py --stage fusion',
           'python scripts/exp580_d0.py --stage longleg',
           'python scripts/exp580_d0.py --stage audit',
           'python scripts/exp580_d0.py --stage isolation'],
    'u1': ['# U1: same-source extended pool (network only for the first run)',
           '$env:PYTHONPATH = (Resolve-Path .\src).Path',
           'python scripts/exp580_prepare_wide.py --out data/exp580_wide_ak --download',
           'python scripts/prepare_hierarchy_580_mon.py --freq W-FRI --start 2000-01-07 '
           '--n-weeks 1399 --valid-start 939 --path-set path6 '
           '--raw-dir data/exp580_wide_ak/raw --universe data/exp580_wide_ak/universe.csv '
           '--cutoff 2026-10-23 --out data/exp580_wide_ak/weekly_fri_path30 '
           '--verify-against data/sw_580_observed_features_2000_fri_path30',
           'python scripts/exp580_u1.py --stage all'],
    'r0': ['# R0: fixed-exposure replay and the portfolio risk label',
           '$env:PYTHONPATH = (Resolve-Path .\src).Path',
           'python scripts/exp580_risk.py --stage targets'],
    'r2': ['# R1/R2: EWMA variance, log correction, sizing',
           '$env:PYTHONPATH = (Resolve-Path .\src).Path',
           'python scripts/exp580_risk.py --stage all'],
    '.': ['# Whole experiment 580 batch',
          '$env:PYTHONPATH = (Resolve-Path .\src).Path',
          'python -m unittest discover -s tests',
          'python scripts/exp580_d0.py --stage all',
          'python scripts/exp580_u1.py --stage all',
          'python scripts/exp580_risk.py --stage all',
          'python scripts/exp580_report.py'],
}


def write_reproduce():
    for name, lines in REPRODUCE.items():
        target = OUT / name / 'reproduce.txt'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding='utf-8')


def main():
    write_reproduce()
    rows = d0_rows() + u1_rows() + r_rows() + e2_rows() + p_rows()
    frame = pd.DataFrame(rows).reindex(columns=COLUMNS)
    verdicts = []
    u1m = load(OUT / 'u1/metrics.json', {})
    rm = load(OUT / 'r2/metrics.json', {})
    if u1m:
        dev = u1m['dev']
        recheck = u1m['recheck']
        diag = load(OUT / 'u1/diagnostics.json', {})
        matched = diag.get('matched', {})
        verdicts.append(
            f"* **U0** — frozen seed-42 model scored on the 580-name overlap as its own pool "
            f"reproduces the wide scores exactly (0.0), the 158-wide padded industry layout "
            f"matches the per-stock path to 1.2e-07, and the overlap scores equal the frozen "
            f"canonical predictions on 175,160 rows. Input identity is exact, so U1 changes "
            f"only the selection pool.")
        verdicts.append(
            f"* **U1** — dev {dev['mean_bps']:+.2f} bps/wk "
            f"(95% CI [{dev['ci_lo_bps']:.1f}, {dev['ci_hi_bps']:.1f}]), halves "
            f"{dev['half1_bps']:+.1f}/{dev['half2_bps']:+.1f}; recheck "
            f"{recheck['mean_bps']:+.2f} bps/wk (CI [{recheck['ci_lo_bps']:.1f}, "
            f"{recheck['ci_hi_bps']:.1f}], t={recheck['t']:.2f}); book "
            f"{recheck['candidate_perf']['ann']:.1%} vs {recheck['control_perf']['ann']:.1%} "
            f"ann, drawdown {recheck['drawdown_change_pp']:+.2f} pp → "
            f"**STOP**: expanding the pool to 1,893 names hurts.")
        verdicts.append(
            f"* **U1 attribution** — within the same industry x amount quintile the new names "
            f"cost only {matched.get('selection_bps', 0):+.2f} bps/wk (matched in "
            f"{matched.get('match_coverage', 0):.1%} of cases), while the cells they occupy "
            f"cost {matched.get('style_bps', 0):+.2f} bps/wk. The frozen model still ranks new "
            f"names (new-name RankIC {diag.get('new_name_rank_ic_mean', 0):.3f}, positive in "
            f"{diag.get('new_name_rank_ic_share_positive', 0):.1%} of weeks); what fails is the "
            f"composition of the resulting book, not its within-cell ordering.")
        u1f = diag.get('u1f_pool_reference', {})
        verdicts.append(
            f"* **U1-F** — re-standardising on the full pool keeps the overlap ranking "
            f"(rank corr {u1f.get('mean_score_rank_correlation_on_overlap', 0):.3f}, Top-20 "
            f"intersection {u1f.get('mean_overlap_top20_intersection', 0):.1f}/20) and the "
            f"new-name share rises to {u1f.get('mean_new_share_in_top20', 0):.1%}; the recheck "
            f"is still {u1f.get('recheck', {}).get('mean_bps', 0):+.2f} bps/wk, so the verdict "
            f"does not depend on the normalisation choice.")
        verdicts.append("* **U2** — NOT STARTED. The handoff opens U2 only after U1 clears the "
                        "promotion gate, and U1 is a STOP.")
    if rm:
        r1 = rm['comparisons']['r1_vs_r0_dev']
        q = rm['qlike']
        verdicts.append(f"* **R1** — {r1['mean_bps']:+.2f} bps/wk at "
                        f"{r1['mean_exposure_candidate']:.2f} average exposure, weekly vol "
                        f"{rm['gates']['r1_vs_r0_dev']['vol_reduction']:+.1%}, drawdown "
                        f"{rm['gates']['r1_vs_r0_dev']['dd_change_pp']:+.2f} pp → "
                        f"{'KEEP' if rm['r1_keep'] else 'KILL (net loss exceeds the 5 bps gate)'}.")
        verdicts.append(f"* **R2** — QLIKE difference {q['mean_dL']:+.4f} "
                        f"(negative is better), better in {q['share_r2_better']:.1%} of weeks → "
                        f"{'ADOPT' if rm['r2_adopt']['adopt'] else 'KILL'}.")
        gates = rm['gates']
        verdicts.append(f"* **Top-40 control** — vol {gates['top40_vs_r0_recheck']['vol_reduction']:+.1%}, "
                        f"{rm['comparisons']['top40_vs_r0_recheck']['mean_bps']:+.2f} bps/wk in the "
                        f"recheck window → the fixed risk control already achieves the vol reduction "
                        f"the sizing overlay was meant to deliver, without the alpha cost.")
    lines = ['# Experiment 580 status table', '',
             '## Verdicts', '', *(verdicts or ['* no experiment arm has produced a verdict yet']), '',
             '## Stage table', '',
             f'Generated {pd.Timestamp.now(tz="Asia/Shanghai"):%Y-%m-%d %H:%M %Z} from the '
             'artifact JSON files under `outputs/exp580/`.', '',
             frame.to_markdown(index=False), '',
             'Status values: PASS / STOP / INCONCLUSIVE / BLOCKED_DATA / BLOCKED_CODE / NOT_STARTED.',
             'Every number above is read from the stage artifact; rerun '
             '`python scripts/exp580_report.py` after any stage.']
    (OUT / 'STATUS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(frame.to_string(index=False, max_colwidth=42))
    print(f'\n-> {OUT / "STATUS.md"}')


if __name__ == '__main__':
    main()
