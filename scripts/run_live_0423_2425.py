"""Train the 04->23 / 24->25 split arm and produce the live Monday-open list.

Derived arm of docs/baseline_monopen.md: identical recipe, the only change is
the split — train 2004-01-02..2023-12-29 (indices 0..1043), valid
2024-01-05..2025-12-26 (104 weeks), so the "test" section is 2026 YTD and the
final label-less Friday bar is the live week.  Each epoch also scores that
final bar (final_bar_scores.parquet), letting the deployed ens3 best+/-1
fusion cover it; the fused cross-section gives the live list — long Top-20 /
short Bottom-10, executed at next Monday's open (label_mode open_open).

Usage:  python scripts/run_live_0423_2425.py [--skip-train]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

CONFIG = ROOT / 'configs/hierarchical_580_monopen_train0423_val2425.yaml'
RUN = 'real_hierarchical_580_monopen_train0423_val2425_e8'
REFERENCE_RUN = 'real_hierarchical_580_path30_2004_train0418_val1821_monopen_ep_e8_ens3'


def tstat(x):
    x = np.asarray(x, dtype='float64')
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def completed(run_dir: Path) -> bool:
    f = run_dir / 'metrics.json'
    return f.exists() and json.loads(f.read_text(encoding='utf-8')).get('status') == 'complete'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--skip-train', action='store_true')
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    out = ROOT / 'outputs' / RUN

    # ---- 1. train ----------------------------------------------------------
    if not args.skip_train:
        if completed(out):
            print(f'training already complete: {out}')
        else:
            from quant_mvp.hierarchy_engine import train
            print(f'training {RUN} (train_end={cfg["train_end"]}, valid_end={cfg["valid_end"]}) ...')
            result = train(cfg, out)
            print(json.dumps({k: result.get(k) for k in ['status', 'best_epoch', 'selection_value']}))

    # ---- 2. ens3 (best +/-1 by val Top-20 net Sharpe) -----------------------
    ens_dir = next((d for d in sorted((ROOT / 'outputs').glob(f'{RUN}_ens*')) if completed(d)), None)
    if ens_dir is None:
        r = subprocess.run([sys.executable, 'scripts/ensemble_best_window.py',
                            RUN, '--rule', 'window'], cwd=ROOT)
        assert r.returncode == 0, 'ens3 build failed'
        ens_dir = next(d for d in sorted((ROOT / 'outputs').glob(f'{RUN}_ens*')) if completed(d))
    ens_cfg = yaml.safe_load((ens_dir / 'config.yaml').read_text(encoding='utf-8'))
    window = ens_cfg['ensemble_window']
    m = json.loads((ens_dir / 'metrics.json').read_text(encoding='utf-8'))
    print(f'\nens3: {ens_dir.name}  window={window} (best={m["ensemble"]["best_epoch"]})')

    # ---- 3. test-window summary (2026 YTD, informational) -------------------
    c = pd.read_csv(ens_dir / 'long_only_curve.csv', parse_dates=['date'])
    c['excess'] = c.long_net_return - c.benchmark_net_return
    lo = m['long_only']['net']
    print('\n=== 2026 YTD test window (Monday-open, Top-20 EW, 10bps; '
          f'{c.date.min().date()}..{c.date.max().date()}, {len(c)} weeks) ===')
    print(f'rank_ic={m["rank_ic_mean"]:.4f}  net_ann={lo["annualized_return"]:.2%}  '
          f'sharpe={lo["sharpe"]:.3f}  maxdd={lo["max_drawdown"]:.2%}  '
          f'turnover={float(c.long_turnover.mean()):.3f}  '
          f'excess={c.excess.mean() * 1e4:+.1f} bps/wk (t={tstat(c.excess):+.2f})')
    ref = ROOT / 'outputs' / REFERENCE_RUN
    if ref.exists():
        cr = pd.read_csv(ref / 'long_only_curve.csv', parse_dates=['date'])
        cr['excess'] = cr.long_net_return - cr.benchmark_net_return
        mask, mask_r = c.date.isin(cr.date), cr.date.isin(c.date)
        d = c.loc[mask, 'excess'].to_numpy() - cr.loc[mask_r, 'excess'].to_numpy()
        print(f'paired vs deployed arm over {len(d)} common weeks: '
              f'{d.mean() * 1e4:+.1f} bps/wk, t={tstat(d):+.2f}, win {np.mean(d > 0):.0%}')
    print('(42 weeks cannot resolve small differences; read with docs/baseline_monopen.md §7 caveats)')

    # ---- 4. live list from the final (label-less) Friday bar ----------------
    final = pd.read_parquet(out / 'final_bar_scores.parquet')
    date = final.date.max()
    sel = final[(final.date == date) & final.epoch.isin(window) & final.score.notna()].copy()
    # Same fusion math as ensemble_best_window.build_ens, restricted to this date.
    sel['z'] = sel.groupby('epoch').score.transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    fused = sel.groupby('symbol', as_index=False).agg(z=('z', 'mean'))
    uni = pd.read_csv(cfg['universe_path'])[['symbol', 'code', 'name', 'industry_l1']]
    fused = fused.merge(uni, on='symbol').sort_values('z', ascending=False).reset_index(drop=True)
    n_scored = len(fused)

    longs = fused.head(cfg['long_top_n']).reset_index(drop=True)
    shorts = fused.tail(10).iloc[::-1].reset_index(drop=True)
    live = pd.concat([longs.assign(side='LONG', rank=lambda d: np.arange(1, len(d) + 1)),
                      shorts.assign(side='SHORT', rank=lambda d: np.arange(1, len(d) + 1))])
    live = live[['side', 'rank', 'symbol', 'code', 'name', 'industry_l1', 'z']]
    live['z'] = live['z'].round(3)
    csv = ens_dir / f'live_list_{date}.csv'
    live.to_csv(csv, index=False, encoding='utf-8-sig')

    print(f'\n=== LIVE LIST — signal {date} (Fri close), execute Monday open, '
          f'{n_scored} stocks scored ===')
    with pd.option_context('display.width', 120, 'display.unicode.east_asian_width', True):
        for side in ('LONG', 'SHORT'):
            print(f'\n--- {side} ({cfg["long_top_n"] if side == "LONG" else 10}) ---')
            print(live[live.side == side].to_string(index=False,
                  header=(side == 'LONG'), formatters={'z': '{:+.3f}'.format}))
    print(f'\nsaved: {csv}')
    print('entry rule (label_mode open_open): buy/sell at Monday open only if the open is '
          'fillable (gap below the board limit-up for longs, below limit-down for shorts); '
          'exit at the following Monday open.')


if __name__ == '__main__':
    main()
