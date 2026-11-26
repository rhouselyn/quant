"""§3.1 composition-matching diagnostic on the existing wide-pool artifacts.

The PIT universe-event reconstruction is data-blocked (no listing/delisting
announcement stream locally, see prereg §9), so this stage runs the achievable
half: with the frozen seed-42 model and the same-source 1,893-name pool, split
the U1 failure into "which cells the book sits in" vs "who is picked inside a
cell", using industry x amount-quintile slots defined by the OLD book.

Books (per decision week, same tradable rule, Top-20 slots):
  control   old pool (baseline members) Top-20;
  quota     each slot keeps its cell (industry, quintile of the OLD pool's
            amount distribution); inside the cell the wide pool's best-scored
            available+tradable name is picked (the old name itself is eligible,
            so a slot is always filled; no cash slots);
  placebo   same cells as quota, but the name inside each cell is drawn
            uniformly among cell-eligible wide names (seed 42) -- separates
            within-cell selection from cell composition;
  global    wide-pool global Top-20 (= the U1 candidate).

    python scripts/r1111_quota.py --stage all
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
from quant_mvp.long_only import long_only_backtest

OUT = RC.OUT / 'quota'
DEV_YEAR = 2020
QUINTILES = 5
PLACEBO_SEED = 42


def weekly_with_amount():
    wide = pd.read_parquet(RC.ROOT / 'data/exp580_wide_ak/weekly_fri_path30/weekly.parquet',
                           columns=['date', 'symbol', 'amount', 'observed'])
    wide['date'] = pd.to_datetime(wide.date)
    return wide


def build(pred, wide, universe):
    """One name per slot, no duplicates.

    Slot order = the OLD book's own score ranking, so the best old names pick
    first.  Within a slot's cell the highest-scored still-unused wide name wins
    (the old name is eligible).  If the cell is exhausted the slot falls back to
    the same industry (any quintile), then to the best unused name anywhere, and
    the fallback is counted.
    """
    industry = dict(zip(universe.symbol, universe.industry_id))
    rows, frames = [], {}
    rng = np.random.default_rng(PLACEBO_SEED)
    for date, group in pred.groupby('date'):
        live = group[group.available & group.tradable.fillna(False)
                     & np.isfinite(group.realized_return)].copy()
        if len(live) < 40:
            continue
        amounts = wide[wide.date == pd.Timestamp(date)]
        live['amount'] = live.symbol.map(dict(zip(amounts.symbol, amounts.amount)))
        base = live[live.is_baseline_member & live.amount.notna()]
        if len(base) < 20:
            continue
        edges = base.amount.quantile(np.linspace(0, 1, QUINTILES + 1)).to_numpy()
        edges[0], edges[-1] = -np.inf, np.inf
        live['q'] = np.digitize(live.amount.fillna(-np.inf), edges[1:-1], right=True) + 1
        live['ind'] = live.symbol.map(industry)
        ranked = live.sort_values(['score', 'symbol'], ascending=[False, True])
        control = ranked[ranked.is_baseline_member].head(20)
        cells = [(int(r.ind), int(r.q)) for _, r in control.iterrows()]
        by_cell = {k: g.symbol.tolist() for k, g in ranked.groupby(['ind', 'q'])}
        by_ind = {k: g.symbol.tolist() for k, g in ranked.groupby('ind')}
        all_sorted = ranked.symbol.tolist()

        def fill(pick_fn):
            used, names, fallbacks = set(), [], 0
            for ind, q in cells:
                pool = [x for x in by_cell.get((ind, q), []) if x not in used]
                if pool:
                    choice = pick_fn(pool)
                else:
                    pool = [x for x in by_ind.get(ind, []) if x not in used]
                    if pool:
                        choice = pick_fn(pool)
                        fallbacks += 1
                    else:
                        rest = [x for x in all_sorted if x not in used]
                        if not rest:
                            break
                        choice = pick_fn(rest)
                        fallbacks += 1
                used.add(choice)
                names.append(choice)
            return names, fallbacks

        def best(pool):
            return pool[0] if len(pool) == 1 else pool[0]

        quota_names, quota_fb = fill(lambda p: p[0])
        def random_pick(pool):
            return pool[int(rng.integers(len(pool)))]
        placebo_names, placebo_fb = fill(random_pick)
        global_names = ranked.head(20).symbol.tolist()
        def make(names):
            names = list(dict.fromkeys(names))
            sub = live[live.symbol.isin(names)].drop_duplicates('symbol')
            if len(sub) < 2:
                return None
            weights = {s: 1 / len(names) for s in names}
            rets = dict(zip(sub.symbol, np.expm1(sub.realized_return)))
            gross = sum(weights[s] * rets.get(s, 0.) for s in names)
            return dict(date=date, names='|'.join(sorted(names)), gross=gross,
                        n=len(names))
        for tag, names in (('control', control.symbol.tolist()),
                           ('quota', quota_names), ('placebo', placebo_names),
                           ('global', global_names)):
            book = make(names)
            if book:
                frames.setdefault(tag, []).append(book)
        rows.append(dict(date=date, quota_fallbacks=quota_fb,
                         placebo_fallbacks=placebo_fb,
                         n_quota=len(quota_names),
                         new_names_in_quota=len(set(quota_names) - set(control.symbol)),
                         mean_cell_eligible=float(np.mean([len(v) for v in by_cell.values()]))))
    out = {}
    for tag, books in frames.items():
        frame = pd.DataFrame(books).sort_values('date').reset_index(drop=True)
        frame['prev_names'] = frame.names.shift(1).fillna('')
        frame['turnover'] = [len(set(a.split('|')) ^ set(b.split('|'))) / 20
                             for a, b in zip(frame.names, frame.prev_names)]
        frame['net'] = (1 - frame.turnover * 10.0 / 1e4) * (1 + frame.gross) - 1
        out[tag] = frame[['date', 'names', 'gross', 'turnover', 'net', 'n']]
    return out, pd.DataFrame(rows)


def paired(a, b, tag, lo, hi=None):
    m = a.merge(b, on='date', suffixes=('_a', '_b'))
    m = m[m.date >= pd.Timestamp(lo)]
    if hi:
        m = m[m.date <= pd.Timestamp(hi)]
    stats = RC.paired_stats(m.net_a, m.net_b, m.date, tag)
    stats['turnover_a'] = float(m.turnover_a.mean())
    stats['turnover_b'] = float(m.turnover_b.mean())
    return stats


def main():
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(RC.ROOT / 'outputs/exp580/u1/predictions.parquet')
    pred['date'] = pd.to_datetime(pred.date)
    universe = pd.read_csv(RC.ROOT / 'data/exp580_wide_ak/universe.csv')
    wide = weekly_with_amount()
    books, meta = build(pred, wide, universe)
    meta.to_csv(OUT / 'slots.csv', index=False)
    for tag, frame in books.items():
        frame.to_csv(OUT / f'book_{tag}.csv', index=False)
    comps = {}
    for tag, lo, hi in (('dev', f'{DEV_YEAR}-01-01', f'{DEV_YEAR}-12-31'),
                        ('recheck', '2021-01-08', None)):
        comps[f'quota_vs_control_{tag}'] = paired(books['quota'], books['control'],
                                                  f'quota-control ({tag})', lo, hi)
        comps[f'global_vs_quota_{tag}'] = paired(books['global'], books['quota'],
                                                 f'global-quota ({tag})', lo, hi)
        comps[f'quota_vs_placebo_{tag}'] = paired(books['quota'], books['placebo'],
                                                  f'quota-placebo ({tag})', lo, hi)
        comps[f'global_vs_control_{tag}'] = paired(books['global'], books['control'],
                                                   f'global-control ({tag})', lo, hi)
    summary = dict(
        weeks=int(len(meta)),
        mean_quota_fallbacks=float(meta.quota_fallbacks.mean()),
        mean_new_names_in_quota=float(meta.new_names_in_quota.mean()),
        mean_quota_holdings=float(meta.n_quota.mean()),
        mean_cell_eligible=float(meta.mean_cell_eligible.mean()),
        books={tag: dict(ann=RC.perf_summary(f.net)['ann'],
                         sharpe=RC.perf_summary(f.net)['sharpe'],
                         weeks=RC.perf_summary(f.net)['weeks'],
                         turnover=float(f.turnover.mean()))
               for tag, f in books.items()},
        comparisons=comps,
        identity='diagnostic only: frozen model on a retrospective same-source pool; '
                 'PIT universe reconstruction is data-blocked (prereg §9)')
    RC.write_json(OUT / 'quota_summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'identity'}, indent=1,
                     default=str)[:2400], flush=True)
    RC.log_trial('r1111_s31_quota', experiment_id='s31_composition_match', family='universe',
                 arm='quota/placebo/global vs control', control='old-pool Top-20',
                 change_only='book construction only (frozen scores)',
                 seed=f'{PLACEBO_SEED} (placebo rng)', epochs='n/a',
                 window='dev + recheck diagnostic', selection_rule='n/a',
                 cost_scenario='main', read_permission='diagnostic (data-blocked PIT arm)',
                 status='DONE', notes='three-way split of the U1 failure')


if __name__ == '__main__':
    main()
