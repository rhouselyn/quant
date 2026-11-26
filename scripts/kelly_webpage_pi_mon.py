"""Webpage Kelly cash dial (f = 0.5*mu/sigma^2, 26w, clamp [0,1]) on the
Monday-anchor retrained arms, direct vs dial, vs the Friday deployed arm.

Monday arms: real_hierarchical_580_mon_base_15ep / mon_path_15ep — the deployed
recipe (frozen gates, lambda=1, seed 42) retrained on W-MON bars (snapshot
Monday close, hold five trading days), same splits as the deployed Friday arm.
No 3-seed Monday fusion exists, so the Friday reference here is the single
seed-42 member of the deployed fused arm for an arm-matched comparison, plus
the fused arm itself (as displayed last round).

Series: longonly_topn_sweep.book accounting (EW head, churn turnover, 10bps,
anchor-to-anchor proxy). Dial: kelly_webpage_pi.kelly_pos (dashboard
_kelly_control formula). Readout: direct vs cont per split, paired weekly.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import SPLITS, book, perf  # noqa: E402
from longonly_topn_ensemble import fused_frame, SEEDS  # noqa: E402
from kelly_webpage_pi import kelly_pos, series_stats  # noqa: E402

OUT = Path('outputs/kelly_webpage_pi_mon')
ARMS = {
    'mon_base': 'real_hierarchical_580_mon_base_15ep',
    'mon_path': 'real_hierarchical_580_mon_path_15ep',
    'fri_s42': SEEDS['s42'],
    'fri_fused': None,
}


def frame(run, fname):
    if run is None:
        return fused_frame(fname)
    p = pd.read_parquet(Path('outputs') / run / fname)
    p = p.dropna(subset=['score']).copy()
    p['date'] = pd.to_datetime(p['date'])
    p['r'] = np.expm1(p.realized_return)
    p['rank'] = p.groupby('date').score.rank(ascending=False, method='first')
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm, run in ARMS.items():
        for split, fname in SPLITS.items():
            p = frame(run, fname)
            for k in (10, 20):
                b = book(p, k)
                r = b.net
                pos = kelly_pos(r.to_numpy())
                cont = pd.Series(pos * r.to_numpy(), index=r.index)
                d = (cont - r).dropna()
                t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
                bench = b.net - b.excess          # implied universe EW series
                dial_b = pd.DataFrame({'net': cont, 'excess': cont - bench,
                                       'to': b.to.reindex(cont.index)})
                qd, qc = perf(b), perf(dial_b)
                rows.append(dict(arm=arm, split=split, k=k,
                                 direct_sharpe=qd['sharpe'], direct_ann=qd['annual'],
                                 dial_sharpe=qc['sharpe'], dial_ann=qc['annual'],
                                 dial_maxdd=qc['maxdd'], direct_maxdd=qd['maxdd'],
                                 avg_pos=pos.mean(),
                                 cash_wks=float((pos < 0.999).mean()),
                                 paired_bps=1e4 * d.mean(), t=t, weeks=len(r)))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / 'mon_dial.csv', index=False)
    pd.set_option('display.width', 250)
    print('=== webpage cash dial f=0.5*mu/sigma^2 (26w, clamp[0,1]), Top-10/20 ===')
    print(tab.round(3).to_string(index=False))
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()
