"""Recency 5-seed queue for the winning abl2000 arm: train to 2023-10, validate
everything since 2023-11 (the last 8 cache weeks are a small technical test
section so the engine's test paths stay populated; ens3 epoch selection uses
the validation window only).

Produces, per seed 42..46:  outputs/abl2000_<ARM>_r2023[_sN] + _ens3
Then fuses the five ens3 books:  outputs/merge_abl2000_<ARM>_r2023_5seed

Idempotent: completed trainings/ens3/merge are skipped on relaunch.

Usage:  python scripts/queue_abl2000_recency.py <arm>
        <arm> in {base, fin2, fin3}
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CAL_START = pd.Timestamp('2000-01-07')
N_WEEKS = 1399
SEEDS = (42, 43, 44, 45, 46)


def first_friday_after(date_str: str) -> int:
    d = pd.Timestamp(date_str)
    fri = d + pd.Timedelta(days=(4 - d.dayofweek) % 7)
    if fri <= d:
        fri += pd.Timedelta(weeks=1)
    return int((fri - CAL_START).days // 7)


def complete(name: str) -> bool:
    p = ROOT / 'outputs' / name / 'metrics.json'
    try:
        return p.exists() and json.loads(p.read_text(encoding='utf-8')).get('status') == 'complete'
    except Exception:
        return False


def run(args: list[str]) -> None:
    print('[run] ' + ' '.join(args), flush=True)
    r = subprocess.run([sys.executable] + args, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f'command failed: {args}')


def main() -> None:
    arm = sys.argv[1] if len(sys.argv) > 1 else 'fin2'
    base_cfg = yaml.safe_load((ROOT / f'configs/abl2000_{arm}.yaml').read_text(encoding='utf-8'))

    # train through 2023-10-27 (last Friday before "three years ago");
    # validation = 2023-11-03 .. 2026-08-21; test = final 8 weeks.
    train_end = first_friday_after('2023-10-27')       # first val week index
    valid_end = N_WEEKS - 8
    print(f'[split] train_end={train_end} (first val week), '
          f'valid_end={valid_end}, n_weeks={N_WEEKS}', flush=True)

    cfg = dict(base_cfg)
    cfg['train_end'] = train_end
    cfg['valid_end'] = valid_end
    cfg['n_days'] = N_WEEKS
    # per-epoch weights on disk so score_next_week/live_pipeline can reproduce
    # the 5 seed x best+/-1 z-score fusion on the live week (same as livev)
    cfg['save_epoch_checkpoints'] = True
    cfg['universe_name'] = (f'abl2000 {arm} recency: train -> 2023-10, '
                            f'validate 2023-11 -> 2026-08, 5 seeds')
    rec_cfg_path = ROOT / f'configs/abl2000_{arm}_r2023.yaml'
    rec_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                            encoding='utf-8')

    ens_names = []
    for seed in SEEDS:
        run_name = f'abl2000_{arm}_r2023' + ('' if seed == 42 else f'_s{seed}')
        ens_name = run_name + '_ens3'
        ens_names.append(ens_name)
        if not complete(run_name):
            run(['scripts/run_monopen_arm.py', '--config', f'configs/abl2000_{arm}_r2023.yaml',
                 '--run', f'abl2000_{arm}_r2023', '--seed', str(seed), '--no-browser'])
        else:
            print(f'[skip] training complete: {run_name}', flush=True)
        if not complete(ens_name):
            run(['scripts/ensemble_best_window.py', run_name, '--rule', 'window'])
        else:
            print(f'[skip] ens3 complete: {ens_name}', flush=True)

    merge_name = f'merge_abl2000_{arm}_r2023_5seed'
    if not complete(merge_name):
        run(['scripts/merge_seed_runs.py', merge_name] + ens_names)
    else:
        print(f'[skip] merge complete: {merge_name}', flush=True)

    print(f'[done] {merge_name}', flush=True)
    # quick recency-window report vs canonical reference
    sys.path.insert(0, str(ROOT / 'scripts'))
    from run_monopen_baseline import load_curve, summarise, tstat
    import numpy as np
    new, _ = summarise(merge_name)
    ref, _ = summarise('merge_monopen_attnenc_d128h4_3seed')
    c_new = load_curve(merge_name)
    c_ref = load_curve('merge_monopen_attnenc_d128h4_3seed')
    m = c_new.merge(c_ref, on='date', suffixes=('_new', '_ref'))
    d = (m.excess_new - m.excess_ref).to_numpy()
    print('\n=== recency window common weeks vs canonical reference ===', flush=True)
    print(f'new: {new}', flush=True)
    print(f'ref: {ref}', flush=True)
    print(f'paired: {d.mean()*1e4:+.1f} bps/week, t={tstat(d):+.2f}, '
          f'win {np.mean(d>0):.0%} over {len(d)} weeks', flush=True)


if __name__ == '__main__':
    main()
