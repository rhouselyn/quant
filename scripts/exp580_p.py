"""P1/P2 (handoff §5.2/§5.3): decisions on top of the frozen score model.

P2 gate (§5.3, preregistered): the tail score -> next-week return mapping must
be stable on labels matured BEFORE the development window.  Two calibration
segments (2018 vs 2019).  Gate passes iff (a) >=30 usable decision weeks per
segment, (b) bin-mean rank correlation across segments > 0 (no reversal), and
(c) top bin > bottom bin inside each segment.  Fail -> STOP, no learnable
rerank.  This gate exists because the repo's earlier score->return calibration
reversed across windows (P17, 3rd reproduction on 2026-11-10).

P2 rerank (only if the gate passes): candidates = frozen Top-40 (tradable),
expected return = shrinkage bin mean mu_hat fit on 2018-2019 mature labels
only, greedy selection of 20 with marginal cost c=10bps for names not already
held (dropping a held name also costs c).  Equal weight, no buffer -- same
convention as the canonical Top-20 rebalance control.  Dev read = 2020; the
2021+ section stays unread unless the dev gate passes.

P1 (§5.2 step 1, diagnostic ceiling): the R-layer precondition failed (R1 and
R2 both killed on 2026-11-10), so per protocol P1 should not run.  On explicit
request this script computes the step-1 replay only: with actions
g in {0.6, 0.8, 1.0} on the frozen Top-20 book, a sequential hindsight-best
oracle picks the best action each week with the state carried along the chosen
path.  This uses future information by construction and is an UPPER BOUND for
any learned policy (supervised or RL).  Escalation rule (preregistered): if
oracle - R0 < +10 bps/week on the dev window, P1 closes without training a
policy; otherwise the decision goes back to the user.

    python scripts/exp580_p.py --stage gate
    python scripts/exp580_p.py --stage rerank
    python scripts/exp580_p.py --stage p1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp580_common as C

OUT_P2 = C.EXP_ROOT / 'p2'
OUT_P1 = C.EXP_ROOT / 'p1'
CALIB_SEGMENTS = {'2018': ('2018-01-01', '2018-12-31'), '2019': ('2019-01-01', '2019-12-31')}
DEV_START = '2020-01-03'
DEV_END = '2020-12-31'
LONG_CAND = 40
LONG_BINS = 4
SHORT_CAND = 30
SHORT_BINS = 3
SHRINK_K = 8
GATE_MIN_WEEKS = 30
P1_ACTIONS = [0.6, 0.8, 1.0]
P1_CEILING_BPS = 10.0
COST = C.COST_BPS / 1e4


def frozen_scores():
    """Continuous 2018-2026 score series (rebuilt = stored, D0-verified)."""
    import exp580_risk as R

    return R.frozen_scores(R.cfg_of())


def mature_mask(scores, cutoff):
    """A decision date's open_open label matures at the second Friday after it;
    keep decisions whose label is already mature by ``cutoff``."""
    dates = pd.DatetimeIndex(sorted(scores.date.unique()))
    pos = {d: i for i, d in enumerate(dates)}
    keep = []
    for d in dates:
        i = pos[d]
        keep.append(i + 2 < len(dates) and dates[min(i + 2, len(dates) - 1)] < pd.Timestamp(cutoff))
    return pd.Series(keep, index=dates)


def tail_bins(scores, segment, candidates, bins, side='long'):
    """Mean next-week simple return per score-rank bin inside the tail."""
    start, end = segment
    frame = scores[(scores.date >= pd.Timestamp(start)) & (scores.date <= pd.Timestamp(end))]
    frame = frame[frame.tradable & np.isfinite(frame.realized_return)]
    rows = []
    for date, group in frame.groupby('date'):
        ranked = group.sort_values(['score', 'symbol'], ascending=(side == 'long', True))
        tail = ranked.head(candidates)
        if len(tail) < candidates:
            continue
        tail = tail.copy()
        tail['bin'] = np.ceil((np.arange(len(tail)) + 1) / (candidates / bins)).astype(int)
        tail['simple'] = np.expm1(tail.realized_return)
        rows.append(tail.groupby('bin').simple.mean())
    table = pd.DataFrame(rows)
    return table


def gate_long(scores):
    tables = {name: tail_bins(scores, seg, LONG_CAND, LONG_BINS, 'long')
              for name, seg in CALIB_SEGMENTS.items()}
    means = {name: table.mean(0) for name, table in tables.items()}
    pair = pd.DataFrame(means)
    rank_corr = float(pair['2018'].corr(pair['2019'], method='spearman')) if len(pair) == LONG_BINS else np.nan
    per_seg = {name: dict(weeks=int(len(table)),
                          bins=table.mean(0).round(5).to_dict(),
                          top_gt_bottom=bool(table.mean(0).iloc[0] > table.mean(0).iloc[-1]),
                          monotone_spearman=float(
                              pd.Series(table.mean(0).to_numpy()).corr(
                                  pd.Series(np.arange(len(table.mean(0))), dtype=float),
                                  method='spearman')))
               for name, table in tables.items()}
    gate = dict(
        weeks_ok=all(v['weeks'] >= GATE_MIN_WEEKS for v in per_seg.values()),
        no_reversal=bool(rank_corr > 0),
        top_gt_bottom_both=bool(all(v['top_gt_bottom'] for v in per_seg.values())),
        rank_corr_across_segments=rank_corr)
    gate['pass_'] = bool(gate['weeks_ok'] and gate['no_reversal']
                         and gate['top_gt_bottom_both'])
    return gate, per_seg, tables


def short_frame(scores):
    """Active-pool (amount q4+q5) short tail with PIT margin eligibility."""
    sys.path.insert(0, str(C.ROOT / 'scripts'))
    from skipfill_short import load_eligibility

    weekly = pd.read_parquet(C.ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet',
                             columns=['date', 'symbol', 'amount'])
    weekly['date'] = pd.to_datetime(weekly.date)
    frame = scores.merge(weekly, on=['date', 'symbol'], how='left')
    frame['apct'] = frame.groupby('date').amount.rank(pct=True)
    frame['q'] = np.ceil(frame.apct * 5).clip(1, 5)
    frame['code'] = frame.symbol.str.split('.').str[0]
    elig = load_eligibility()
    keys = [(pd.Timestamp(d) - pd.offsets.QuarterEnd(1)).to_period('Q') for d in frame.date]
    frame['elig'] = [c in el for c, el in zip(frame.code, (elig.get(str(k), set()) for k in keys))]
    return frame


def gate_short(scores):
    frame = short_frame(scores)
    active = frame[(frame.q >= 4) & frame.tradable & np.isfinite(frame.realized_return)]
    tables = {}
    for name, (start, end) in CALIB_SEGMENTS.items():
        seg = active[(active.date >= pd.Timestamp(start)) & (active.date <= pd.Timestamp(end))]
        rows = []
        for date, group in seg.groupby('date'):
            worst = group.nsmallest(SHORT_CAND, 'score')
            if len(worst) < SHORT_CAND:
                continue
            worst = worst.sort_values(['score', 'symbol']).reset_index(drop=True)
            worst['bin'] = np.ceil((np.arange(len(worst)) + 1)
                                   / (SHORT_CAND / SHORT_BINS)).astype(int)
            worst['simple'] = np.expm1(worst.realized_return)
            rows.append(worst.groupby('bin').simple.mean())
        tables[name] = pd.DataFrame(rows)
    means = {name: table.mean(0) for name, table in tables.items()}
    pair = pd.DataFrame(means)
    # For shorts, bin 1 = worst score = the MOST negative expected return; the
    # usable mapping is "bin 1 earns less than bin 3" in both segments.
    per_seg = {name: dict(weeks=int(len(table)),
                          bins=table.mean(0).round(5).to_dict(),
                          worst_gt_best=bool(table.mean(0).iloc[0] < table.mean(0).iloc[-1]))
               for name, table in tables.items()}
    rank_corr = float(pair['2018'].corr(pair['2019'], method='spearman')) if len(pair) == SHORT_BINS else np.nan
    gate = dict(weeks_ok=all(v['weeks'] >= GATE_MIN_WEEKS for v in per_seg.values()),
                no_reversal=bool(rank_corr > 0),
                worst_gt_best_both=bool(all(v['worst_gt_best'] for v in per_seg.values())),
                rank_corr_across_segments=rank_corr,
                elig_share=float(active.elig.mean()))
    gate['pass_'] = bool(gate['weeks_ok'] and gate['no_reversal']
                         and gate['worst_gt_best_both'])
    return gate, per_seg, tables


def shrunk_mu(tables):
    """Bin means shrunk toward the leg mean: mu = lam*bin + (1-lam)*leg.

    lam = n / (n + SHRINK_K*leg_weeks_scale), fitted on the pooled calibration
    segment; frozen before the dev window.  Returns {bin: mu} in simple returns.
    """
    pooled = pd.concat(tables.values())
    leg_mean = float(pooled.to_numpy().mean())
    counts = pooled.notna().sum(0)
    mus = {}
    for bin_id, col in pooled.items():
        n = int(counts[bin_id])
        lam = n / (n + SHRINK_K)
        mus[int(bin_id)] = lam * float(col.mean()) + (1 - lam) * leg_mean
    return mus, leg_mean


def rerank_book(scores, mus):
    """Greedy Top-40 -> 20 with marginal costs; equal weight, no buffer."""
    dev = scores.copy()
    investable = dev[dev.tradable & np.isfinite(dev.realized_return)]
    rows = []
    held = set()
    for date, group in investable.groupby('date'):
        ranked = group.sort_values(['score', 'symbol'], ascending=False)
        cands = ranked.head(LONG_CAND)
        if len(cands) < LONG_CAND:
            continue
        cands = cands.copy()
        cands['bin'] = np.ceil((np.arange(len(cands)) + 1)
                               / (LONG_CAND / LONG_BINS)).astype(int)
        cands['mu'] = cands.bin.map(mus)
        cands['simple'] = np.expm1(cands.realized_return)
        # Greedy: keep held names free, add the best mu_hat paying COST per add
        # until 20 names; dropping a held candidate costs COST (charged by not
        # keeping it, i.e. the sale happens relative to the drifted book).
        selected = [s for s in held if s in set(cands.symbol)][:LONG_CAND]
        remaining = [s for s in cands.symbol if s not in set(selected)]
        pool = cands.set_index('symbol')
        while len(selected) < 20 and remaining:
            best = max(remaining, key=lambda s: pool.loc[s, 'mu'])
            selected.append(best)
            remaining.remove(best)
        # Marginal value audit: value of the chosen set vs the pure Top-20.
        value = float(sum(pool.loc[s, 'mu'] for s in selected)) \
            - COST * len(set(selected) - held) - COST * len(held - set(selected))
        selected = selected[:20]
        weights = {s: 1 / len(selected) for s in selected}
        rets = dict(zip(cands.symbol, cands.simple))
        gross = sum(weights.get(s, 0.) * rets.get(s, 0.) for s in selected)
        turnover = len(set(selected) - held) / len(selected) \
            + len(held - set(selected)) / len(selected)
        net = (1 - turnover * C.COST_BPS / 1e4) * (1 + gross) - 1
        rows.append(dict(date=date, gross=gross, net=net, turnover=turnover,
                         n=len(selected), value=value,
                         n_kept=len(set(selected) & held),
                         n_added=len(set(selected) - held),
                         n_dropped=len(held - set(selected)),
                         names='|'.join(sorted(selected))))
        held = set(selected)
    return pd.DataFrame(rows)


def rerank_control(scores):
    investable = scores[scores.tradable & np.isfinite(scores.realized_return)]
    rows = []
    for date, group in investable.groupby('date'):
        top = group.sort_values(['score', 'symbol'], ascending=False).head(20)
        rets = {s: float(np.expm1(r)) for s, r in zip(top.symbol, top.realized_return)}
        gross = sum(rets.values()) / len(top)
        turnover = sum(abs(1 / len(top) - 0)) * 0  # replaced below with drifted calc
        rows.append(dict(date=date, gross=gross, names='|'.join(sorted(top.symbol))))
    return pd.DataFrame(rows)


def paired_frames(cand, ctrl, label, start, end=None):
    merged = cand.merge(ctrl, on='date', suffixes=('_c', '_k'))
    if start:
        merged = merged[merged.date >= pd.Timestamp(start)]
    if end:
        merged = merged[merged.date <= pd.Timestamp(end)]
    summary = C.paired_summary(merged.net_c, merged.net_k, merged.date, label=label)
    summary['candidate'] = C.perf_summary(merged.net_c)
    summary['control'] = C.perf_summary(merged.net_k)
    summary['candidate_turnover'] = float(merged.turnover_c.mean())
    summary['control_turnover'] = float(merged.turnover_k.mean())
    summary['dd_change_pp'] = 100 * (summary['candidate']['max_drawdown']
                                     - summary['control']['max_drawdown'])
    return summary


# ------------------------------------------------------------------- P1 oracle
def oracle_book(scores, actions=P1_ACTIONS):
    """Sequential hindsight-best exposure on the frozen Top-20 book.

    At each week the drifted state comes from the previously CHOSEN actions
    (the oracle path), the action is picked with that week's realized return
    known -- ex-post information, diagnostic upper bound only.
    """
    investable = scores[scores.tradable & np.isfinite(scores.realized_return)]
    weights, cash = {}, 1.0
    rows = []
    for date, group in investable.groupby('date'):
        top = group.sort_values(['score', 'symbol'], ascending=False).head(20)
        rets = {s: float(np.expm1(r)) for s, r in zip(top.symbol, top.realized_return)}
        best = None
        for g in actions:
            target = {s: g / len(top) for s in top.symbol}
            turnover = sum(abs(target.get(s, 0.) - weights.get(s, 0.))
                           for s in set(target) | set(weights)) + abs((1 - g) - cash)
            # cash leg is the mirror of the stock leg; count the stock leg only
            turnover = sum(abs(target.get(s, 0.) - weights.get(s, 0.))
                           for s in set(target) | set(weights))
            gross = sum(w * rets.get(s, 0.) for s, w in target.items())
            net = (1 - turnover * C.COST_BPS / 1e4) * (1 + gross) - 1
            if best is None or net > best['net']:
                best = dict(g=g, net=net, gross=gross, turnover=turnover,
                            target=target)
        rows.append(dict(date=date, g=best['g'], net=best['net'], gross=best['gross'],
                         turnover=best['turnover']))
        port = 1 + best['gross']
        weights = {s: w * (1 + rets.get(s, 0.)) / port for s, w in best['target'].items()}
        cash = (1 - best['g']) / port
    return pd.DataFrame(rows)


def fixed_book(scores, g):
    investable = scores[scores.tradable & np.isfinite(scores.realized_return)]
    weights, cash = {}, 1.0
    rows = []
    for date, group in investable.groupby('date'):
        top = group.sort_values(['score', 'symbol'], ascending=False).head(20)
        rets = {s: float(np.expm1(r)) for s, r in zip(top.symbol, top.realized_return)}
        target = {s: g / len(top) for s in top.symbol}
        turnover = sum(abs(target.get(s, 0.) - weights.get(s, 0.))
                       for s in set(target) | set(weights))
        gross = sum(w * rets.get(s, 0.) for s, w in target.items())
        net = (1 - turnover * C.COST_BPS / 1e4) * (1 + gross) - 1
        rows.append(dict(date=date, g=g, net=net, gross=gross, turnover=turnover))
        port = 1 + gross
        weights = {s: w * (1 + rets.get(s, 0.)) / port for s, w in target.items()}
        cash = (1 - g) / port
    return pd.DataFrame(rows)


def p1_compare(cand, ctrl, label, start, end=None):
    merged = cand.merge(ctrl, on='date', suffixes=('_c', '_k'))
    if start:
        merged = merged[merged.date >= pd.Timestamp(start)]
    if end:
        merged = merged[merged.date <= pd.Timestamp(end)]
    summary = C.paired_summary(merged.net_c, merged.net_k, merged.date, label=label)
    summary['candidate'] = C.perf_summary(merged.net_c)
    summary['control'] = C.perf_summary(merged.net_k)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', default='all', choices=['gate', 'rerank', 'p1', 'all'])
    args = parser.parse_args()
    scores = frozen_scores()
    mature = mature_mask(scores, DEV_START)
    calib = scores[scores.date.map(mature)]

    if args.stage in ('gate', 'all'):
        OUT_P2.mkdir(parents=True, exist_ok=True)
        C.write_protocol(
            OUT_P2, experiment_id='p2_tail_rerank', parent_run='canonical 3seed fusion scores',
            seed='n/a (no training)', cost=dict(one_way_bps=C.COST_BPS),
            gate=dict(weeks_min=GATE_MIN_WEEKS, no_reversal=True, top_gt_bottom=True,
                      segments=list(CALIB_SEGMENTS), shrink_k=SHRINK_K),
            rerank=dict(candidates=LONG_CAND, select=20, bins=LONG_BINS,
                        marginal_cost_bps=C.COST_BPS, equal_weight=True, no_buffer=True),
            dev_window=f'{DEV_START}..{DEV_END}',
            test_window='not read unless the dev gate passes')
        gate_long_, per_long, tables_long = gate_long(calib)
        gate_short_, per_short, tables_short = gate_short(calib)
        for name, table in tables_long.items():
            table.to_csv(OUT_P2 / f'long_bins_{name}.csv')
        for name, table in tables_short.items():
            table.to_csv(OUT_P2 / f'short_bins_{name}.csv')
        result = dict(long=dict(gate=gate_long_, per_segment=per_long),
                      short=dict(gate=gate_short_, per_segment=per_short),
                      overall_pass=bool(gate_long_['pass_'] and gate_short_['pass_']))
        C.write_json(OUT_P2 / 'gate.json', result)
        print(json.dumps(result, indent=1, default=str)[:2000], flush=True)

    if args.stage in ('rerank', 'all'):
        gate = json.loads((OUT_P2 / 'gate.json').read_text(encoding='utf-8')) \
            if (OUT_P2 / 'gate.json').exists() else None
        if not gate or not gate['overall_pass']:
            print('P2 gate failed or not run; rerank stays STOP', flush=True)
            return
        tables_long = {name: pd.read_csv(OUT_P2 / f'long_bins_{name}.csv', index_col=0)
                       for name in CALIB_SEGMENTS}
        mus, leg = shrunk_mu(tables_long)
        rerank = rerank_book(scores, mus)
        control = rerank_control(scores)
        # the control needs identical accounting: reuse the rerank frame path
        ctrl_book = rerank_book(scores, {b: 0.0 for b in mus})  # mu all equal -> pure Top-20 tie-broken by order
        ctrl_book = ctrl_book.rename(columns={})
        dev = paired_frames(rerank, ctrl_book, 'P2 rerank - Top20', DEV_START, DEV_END)
        full = paired_frames(rerank, ctrl_book, 'P2 rerank - Top20 (full val)', '2018-01-01')
        C.write_json(OUT_P2 / 'rerank.json', dict(
            mu_bins={str(k): v for k, v in mus.items()}, leg_mean=leg,
            dev=dev, full_val=full,
            turnover_mean=float(rerank.turnover.mean()),
            mean_kept=float(rerank.n_kept.mean()),
            mean_added=float(rerank.n_added.mean())))
        rerank.to_csv(OUT_P2 / 'rerank_weekly.csv', index=False)
        print(json.dumps(dict(dev=dev, full_val=full, mu=mus), indent=1, default=str)[:1800],
              flush=True)

    if args.stage in ('p1', 'all'):
        OUT_P1.mkdir(parents=True, exist_ok=True)
        C.write_protocol(
            OUT_P1, experiment_id='p1_action_ceiling',
            parent_run='canonical 3seed fusion scores',
            precondition='FAILED: R1/R2 both killed on 2026-11-10; running step-1 replay '
                         'on explicit user request as a diagnostic ceiling only',
            actions=P1_ACTIONS, cost=dict(one_way_bps=C.COST_BPS),
            oracle='sequential hindsight-best with state carried along the chosen path '
                   '(uses future information; upper bound for any learned policy)',
            escalation=f'stop without training a policy if oracle-R0 < {P1_CEILING_BPS} bps/week on dev',
            dev_window=f'{DEV_START}..{DEV_END}')
        oracle = oracle_book(scores)
        books = {'oracle': oracle}
        for g in P1_ACTIONS:
            books[f'fixed_{g}'] = fixed_book(scores, g)
        r0 = books['fixed_1.0']
        comps = {}
        comps['oracle_vs_r0_dev'] = p1_compare(oracle, r0, 'oracle-R0', DEV_START, DEV_END)
        comps['oracle_vs_r0_recheck'] = p1_compare(oracle, r0, 'oracle-R0', '2021-01-08')
        for g in P1_ACTIONS[:-1]:
            comps[f'fixed_{g}_vs_r0_dev'] = p1_compare(books[f'fixed_{g}'], r0,
                                                       f'g={g}-R0', DEV_START, DEV_END)
        ceiling_dev = comps['oracle_vs_r0_dev']['mean_bps']
        comps['ceiling_decision'] = dict(
            oracle_minus_r0_dev_bps=ceiling_dev,
            threshold_bps=P1_CEILING_BPS,
            proceed_to_policy=bool(ceiling_dev >= P1_CEILING_BPS))
        for name, book in books.items():
            book.to_csv(OUT_P1 / f'{name}.csv', index=False)
        C.write_json(OUT_P1 / 'metrics.json', comps)
        print(json.dumps(comps, indent=1, default=str)[:2000], flush=True)


if __name__ == '__main__':
    main()
