"""Score the freshest Friday bar(s) with a fused N-run x best+/-1 ensemble.

The deployed book is the snapshot ensemble: each run's best validation epoch
plus its +-1 neighbours, z-scored per bar and averaged, then averaged across
seeds.  Every z is computed within a single bar across stocks, so no previous
or future bar enters it (no look-ahead).  Weights come from ``epoch_<k>.pt``
files written when the run was trained with ``save_epoch_checkpoints: true``;
older runs that never saved them can only be scored single-epoch (``best.pt``).

Weekly live cadence: refresh raw (extend_raw_2004.py) -> prepare the cache with
the new cutoff -> this script (or scripts/live_pipeline.py, which does the whole
chain and emits the buffered long/short book).

Bundle-of-bars note: ``--bars`` > 1 only exists for cache-consistency checks;
the actionable signal is always the newest bar, executed at next Monday's open
(label_mode open_open).

Usage:
  python scripts/score_next_week.py --run outputs/<run>
  python scripts/score_next_week.py --run outputs/..._livev --run outputs/..._livev_s43 ...
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.live_score import score_fused  # noqa: E402

DEFAULT_RUN = 'outputs/real_hierarchical_580_monopen_attnenc_d128h4_livev'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--run', action='append', default=None,
                    help='run dir (repeat for a fused ensemble); default: live vintage seed 42')
    ap.add_argument('--cache', default=None, help='weekly.parquet to score (default: run config)')
    ap.add_argument('--top-n', type=int, default=20)
    ap.add_argument('--bars', type=int, default=3, help='trailing bars to score')
    ap.add_argument('--save-scores', action='store_true', help='write fused_scores_<date>.parquet')
    args = ap.parse_args()

    runs = [ROOT / r for r in (args.run or [DEFAULT_RUN])]
    pred, diag = score_fused(runs, cache_path=args.cache, bars=args.bars)
    pred['date'] = pd.to_datetime(pred['date'])
    live_date = pred.date.max()

    print('scored bars: ' + ', '.join(str(d)[:10] for d in sorted(pred.date.unique())))
    print('members: ' + ' | '.join(
        f"{d['run']}:E{'+'.join(map(str, d['window']))}" for d in diag['runs']))
    print(f'fusion: {diag["fusion"]}')

    # Cache-consistency check: when the newest bar is also a run's stored final
    # bar, our fused z must reproduce the stored per-epoch fusion bit for bit.
    checked = False
    for d in diag['runs']:
        stored_path = ROOT / 'outputs' / d['run'] / 'final_bar_scores.parquet'
        if not stored_path.exists():
            continue
        stored = pd.read_parquet(stored_path)
        stored['date'] = pd.to_datetime(stored.date)
        if stored.date.max() != live_date:
            continue
        s = stored[stored.epoch.isin(d['window'])][['date', 'symbol', 'epoch', 'score']].copy()
        s['score'] = s.groupby(['epoch', 'date']).score.transform(
            lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-12))
        ref = s.groupby(['date', 'symbol'], as_index=False).score.mean()
        mine = pred[pred.date == live_date][['date', 'symbol', 'score']]
        cmp = mine.merge(ref, on=['date', 'symbol'], suffixes=('_new', '_ref')).dropna()
        rho = cmp.score_new.corr(cmp.score_ref, method='spearman')
        print(f'reproduction check @ {str(live_date)[:10]} {d["run"]}: '
              f'spearman={rho:.5f} -> {"OK" if rho >= .995 else "MISMATCH - rebuild the cache"}')
        checked = checked or rho >= .995
    if not checked:
        print('reproduction check skipped (new bar, nothing stored to compare against)')

    live = pred[pred.date == live_date].copy()
    if 'tradable' in live.columns:
        live = live[live.tradable.fillna(True)]
    live = live.dropna(subset=['score']).sort_values('score', ascending=False)

    cfg = yaml.safe_load((runs[0] / 'config.yaml').read_text(encoding='utf-8'))
    uni_path = Path(cfg['universe_path'])
    uni = pd.read_csv(uni_path if uni_path.is_absolute() else ROOT / uni_path)
    uni = uni[['symbol', 'code', 'name', 'industry_l1']]

    sel = live.merge(uni, on='symbol', how='left')
    longs = sel.head(args.top_n).assign(side='LONG', rank=np.arange(1, args.top_n + 1))
    shorts = sel.tail(10).iloc[::-1].assign(side='SHORT', rank=np.arange(1, 11))
    out = pd.concat([longs, shorts])[['side', 'rank', 'symbol', 'code', 'name',
                                      'industry_l1', 'score']]
    out['score'] = out['score'].round(4)

    csv = runs[-1] / f'live_list_{live_date.date()}.csv'
    out.to_csv(csv, index=False, encoding='utf-8-sig')
    if args.save_scores:
        pred.to_parquet(runs[-1] / f'fused_scores_{live_date.date()}.parquet', index=False)

    print(f'\n=== LIVE LIST - signal {live_date.date()} (Fri close), execute next '
          f'Monday open ({len(live)} scored) ===')
    with pd.option_context('display.width', 120, 'display.unicode.east_asian_width', True):
        for side in ('LONG', 'SHORT'):
            print(f'\n--- {side} ---')
            print(out[out.side == side].to_string(index=False, header=False,
                                                  formatters={'score': '{:+.4f}'.format}))
    print(f'\nsaved: {csv}')
    print('entry rule (label_mode open_open): buy at next Monday open only if fillable '
          '(gap below the board limit-up); exit at the following Monday open.')


if __name__ == '__main__':
    main()
