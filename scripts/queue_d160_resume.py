"""Finish the d160 three-seed chain that was interrupted mid-s43.

s42 is complete (train + ens3). s43 stopped after epoch 1, so it is resumed in
place from newest.pt instead of restarted; s44 trains fresh; then the three
ens3 books are equal-weight merged. Idempotent: every step is skipped when its
metrics.json already reports status=complete, so the driver can be relaunched
after a crash without redoing finished work.

Usage: python scripts/queue_d160_resume.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = 'configs/hierarchical_1893_full_attn160_15ep_2021split.yaml'
BASE = 'real_hierarchical_1893_attn160_2021split'
EPOCHS = 15
MERGE = 'merge_monopen_attn160_3seed'


def complete(name):
    p = ROOT / 'outputs' / name / 'metrics.json'
    try:
        return p.exists() and json.loads(p.read_text(encoding='utf-8')).get('status') == 'complete'
    except Exception:
        return False


def epochs_done(name):
    p = ROOT / 'outputs' / name / 'training_metrics.csv'
    if not p.exists():
        return 0
    import pandas as pd
    return int(pd.read_csv(p).epoch.max())


def run(args):
    print('[run] ' + ' '.join(args), flush=True)
    subprocess.run([sys.executable] + args, cwd=ROOT)


def main():
    for seed in (43, 44):
        run_name = f'{BASE}_s{seed}'
        ens_name = f'{run_name}_ens3'
        if complete(ens_name):
            print(f'[skip] {run_name}: already complete', flush=True)
            continue
        done = epochs_done(run_name)
        if done >= EPOCHS:
            print(f'[ens3] {run_name}: {done} epochs stored, only ensemble missing', flush=True)
        elif done > 0:
            print(f'[resume] {run_name}: {done} -> {EPOCHS} epochs', flush=True)
            run(['scripts/continue_training.py', '--run', run_name, '--epochs', str(EPOCHS)])
        else:
            print(f'[train ] {run_name}: fresh {EPOCHS} epochs', flush=True)
            run(['scripts/run_monopen_arm.py', '--config', CFG, '--run', BASE,
                 '--seed', str(seed), '--no-browser'])

    if complete(MERGE):
        print(f'[skip] {MERGE}: already complete', flush=True)
    else:
        print(f'[merge] {MERGE}', flush=True)
        run(['scripts/merge_seed_runs.py', MERGE,
             f'{BASE}_ens3', f'{BASE}_s43_ens3', f'{BASE}_s44_ens3'])
    print('d160 chain complete', flush=True)


if __name__ == '__main__':
    main()
