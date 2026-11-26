"""Build the baseline strategy stack artifact (zero training).

Baseline stack (ledger §21.8, 2026-11-05):
  long  : canonical monopen 3seed book, global Top-20 (weekly rebalance metric)
  short : skip-and-fill margin-eligible short — pool q4+q5 (most liquid two
          amount quintiles), exit circle = pool bottom-30, target 10 names,
          10bps turnover-based cost.  Excluding non-borrowable names is MANDATORY.
  combo : 50/50 weekly blend of the two legs.

Writes outputs/baseline_stack/ with definition, per-window metrics and curves.
Rerunnable: delete the dir to rebuild.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from quant_mvp.long_only import performance  # noqa: E402
from skipfill_short import load_predictions_with_liquidity, skipfill_short_curve  # noqa: E402

WINDOWS = {
    'val': 'abl2000_base_3seed_val',
    'test': 'merge_abl2000_base_3seed',
}
OUT = ROOT / 'outputs/baseline_stack'


def perf(x, weeks=52):
    return performance(np.asarray(x, dtype=float), weeks)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    result = dict(
        defined='2026-11-05',
        definition=dict(
            long='canonical monopen 3seed book, global Top-20, Monday-open, 10bps',
            short='skip-and-fill margin-eligible: pool q4+q5, exit circle bottom-30, '
                  'target_n=10, excluding non-borrowable names is mandatory',
            combo='50/50 weekly blend of the two legs',
            refs=dict(long_book='merge_abl2000_base_3seed (test) / '
                                'abl2000_base_3seed_val (val)',
                      short_module='scripts/skipfill_short.py',
                      margin_lists='data/margin_eligibility/ (quarterly)',
                      ledger='docs/experiment_ledger.md §21.8'),
            known_gaps=['borrow fee not modelled (~8%/yr => ~0.3-0.4 combo Sharpe)',
                        'broker actual borrow availability pending',
                        '10bps flat cost may understate thin-name impact on the long leg']),
    )
    for tag, run in WINDOWS.items():
        lc = pd.read_csv(ROOT / 'outputs' / run / 'long_only_curve.csv',
                         parse_dates=['date']).set_index('date')
        long_r = lc.long_net_return
        bench_r = lc.benchmark_net_return
        m = load_predictions_with_liquidity(run)
        short_r, short_curve = skipfill_short_curve(m, hold_k=30)
        j = pd.concat([long_r.rename('long'), short_r.rename('short'),
                       bench_r.rename('bench')], axis=1).dropna()
        combo = (j['long'] + j['short']) / 2
        pl, ps, pc = perf(j['long']), perf(j['short']), perf(combo)
        corr = float(j['long'].corr(j['short']))
        block = dict(
            weeks=int(len(j)),
            long=dict(ann=round(pl['annualized_return'], 4), sharpe=round(pl['sharpe'], 3),
                      mdd=round(pl['max_drawdown'], 4)),
            short=dict(ann=round(ps['annualized_return'], 4), sharpe=round(ps['sharpe'], 3),
                       mdd=round(ps['max_drawdown'], 4),
                       turnover=round(float(short_curve.turnover.mean()), 3)),
            combo=dict(ann=round(pc['annualized_return'], 4), sharpe=round(pc['sharpe'], 3),
                       mdd=round(pc['max_drawdown'], 4)),
            leg_corr=round(corr, 3))
        result[tag] = block
        curve = pd.DataFrame({'long_net_return': j['long'], 'short_net_return': j['short'],
                              'combo_net_return': combo, 'benchmark_net_return': j['bench']})
        curve.to_csv(OUT / f'combo_curve_{tag}.csv', encoding='utf-8')
        print(f"{tag}: long {block['long']['sharpe']:.3f} | short {block['short']['sharpe']:.3f} "
              f"| combo {block['combo']['sharpe']:.3f} (ann {block['combo']['ann']*100:.1f}%, "
              f"MDD {block['combo']['mdd']*100:.1f}%, corr {block['leg_corr']:.2f}, {block['weeks']}w)")
    (OUT / 'baseline_stack.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
