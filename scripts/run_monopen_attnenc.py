"""One-command attnenc arm: monopen baseline recipe with a gated-attention tower.

Derived arm per docs/baseline_monopen.md discipline: identical to the canonical
baseline (30-feature monopen, 8 epochs, seed 42, ens3 best+/-1) except the
temporal encoder, which swaps Mamba2 for the Qwen-style gated attention tower
(RoPE + QK-RMSNorm + sigmoid output gate, causal).

Pre-registered keep/kill criteria (ledger SS7-B1, written before the run in
configs/hierarchical_580_monopen_attnenc.yaml): keep iff the ens3 weekly excess
paired t vs the frozen reference ledger is > -1 AND the point estimate is
> -10 bps/week; otherwise kill. RankIC/ledger decoupling is expected (SS7-2);
secondary readings are reported but do not gate.

Usage:
  python scripts/run_monopen_attnenc.py               # full pass, seed 42
  python scripts/run_monopen_attnenc.py --seed 43     # replication arm
  python scripts/run_monopen_attnenc.py --skip-train  # ens3+report only
  python scripts/run_monopen_attnenc.py --dry-run     # print the plan only
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from run_monopen_baseline import (REFERENCE, REFERENCE_RUN, ensure_dashboard,
                                  load_curve, summarise, tstat)

CONFIG = ROOT / 'configs/hierarchical_580_monopen_attnenc.yaml'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    cfg['seed'] = args.seed
    suffix = '' if args.seed == 42 else f'_s{args.seed}'
    run = f'real_hierarchical_580_monopen_attnenc{suffix}'
    out = ROOT / 'outputs' / run
    ens_run = f'{run}_ens3'
    ens_out = ROOT / 'outputs' / ens_run

    plan = [f'train  : {run} (seed {args.seed}, {cfg["epochs"]} epochs, '
            f'temporal_encoder={cfg["temporal_encoder"]}, save_epoch_scores)',
            f'ens3   : {ens_run} (best +/-1 by val long_net_sharpe)',
            'report : test summary vs frozen reference + paired weekly check',
            f'web    : http://127.0.0.1:8501/?experiment={ens_run}']
    print('\n'.join('  ' + p for p in plan))
    if args.dry_run:
        return

    # ---- 1. train ----------------------------------------------------------
    if not args.skip_train:
        from quant_mvp.hierarchy_engine import train
        done = out / 'metrics.json'
        if done.exists() and json.loads(done.read_text(encoding='utf-8')).get('status') == 'complete':
            print(f'training already complete: {out}')
        else:
            print('training ...')
            result = train(cfg, out)
            print(json.dumps({k: result.get(k) for k in
                              ['status', 'best_epoch', 'selection_value']}))
    else:
        assert (out / 'epoch_scores.parquet').exists(), \
            f'{out} has no epoch_scores (train first, or drop --skip-train)'

    # ---- 2. ens3 (best +/-1) ----------------------------------------------
    if (ens_out / 'metrics.json').exists():
        print(f'ens3 already complete: {ens_out}')
    else:
        if ens_out.exists():
            import shutil
            shutil.rmtree(ens_out)          # partial leftover from an aborted run
        import subprocess
        r = subprocess.run([sys.executable, 'scripts/ensemble_best_window.py',
                            run, '--rule', 'window'], cwd=ROOT)
        assert r.returncode == 0 and (ens_out / 'metrics.json').exists(), 'ens3 build failed'

    # ---- 3. report: pre-registered keep/kill -------------------------------
    new, c_new = summarise(ens_run)
    print('\n=== test window (Monday-open, Top-20 EW, 10bps) ===')
    tbl = pd.DataFrame([dict(arm=ens_run, **new),
                        dict(arm='reference 2026-10-24', **REFERENCE)])
    print(tbl.to_string(index=False))

    c_ref = load_curve(REFERENCE_RUN)
    common = c_new.date.isin(c_ref.date)
    d = (c_new.loc[common, 'excess'].to_numpy() -
         c_ref.loc[c_ref.date.isin(c_new.date), 'excess'].to_numpy())
    t = tstat(d)
    mean_bps = float(d.mean() * 1e4)
    win = float(np.mean(d > 0))
    print(f'\npaired check vs reference ledger: {mean_bps:+.1f} bps/week, '
          f'paired t={t:+.2f}, win {win:.0%} over {len(d)} weeks')
    verdict = 'KEEP' if (t > -1 and mean_bps > -10) else 'KILL'
    print(f'pre-registered verdict (seed-42 arm only): {verdict} '
          f'(keep iff t > -1 AND mean > -10 bps/week)')
    if args.seed == 42:
        write = dict(paired_mean_bps=round(mean_bps, 1), paired_t=round(t, 2),
                     win_rate=round(win, 3), weeks=int(len(d)), verdict=verdict,
                     criteria='keep iff paired t > -1 AND mean > -10 bps/week')
        (ROOT / 'outputs' / run / 'keepkill.json').write_text(
            json.dumps(write, indent=2), encoding='utf-8')

    # ---- 4. dashboard ------------------------------------------------------
    if ensure_dashboard():
        print(f'\ndashboard: http://127.0.0.1:8501/?experiment={ens_run}')
        if not args.no_browser:
            import webbrowser
            webbrowser.open(f'http://127.0.0.1:8501/?experiment={ens_run}')


if __name__ == '__main__':
    main()
