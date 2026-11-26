"""Train the live vintage: 2004->2023-11 train, 117w val, 5 seeds, epoch checkpoints.

Canonical d128h4 recipe; only the split and checkpoint retention differ
(configs/hierarchical_580_monopen_attnenc_d128h4_livev.yaml):
  train_end=1044 (2024-01-05, first val week; train labels end 2023-11)
  valid_end=1161 (2026-04-03, first test week -> 117w val, 26w sanity test)
  save_epoch_checkpoints: true  -> epoch_1..8.pt kept for live ens3 scoring

Per seed run_monopen_arm.py trains 8 epochs and builds the best+/-1 ens3 book;
after all five, merge_seed_runs.py fuses them (per-date cross-sectional z, equal
weight) into merge_monopen_d128h4_livev_5seed.

Idempotent: completed stages are skipped on relaunch.

Usage: python scripts/queue_livev_train.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = 'configs/hierarchical_580_monopen_attnenc_d128h4_livev.yaml'
BASE = 'real_hierarchical_580_monopen_attnenc_d128h4_livev'
SEEDS = (42, 43, 44, 45, 46)
MERGE = 'merge_monopen_d128h4_livev_5seed'


def complete(name):
    p = ROOT / 'outputs' / name / 'metrics.json'
    try:
        return p.exists() and json.loads(p.read_text(encoding='utf-8')).get('status') == 'complete'
    except Exception:
        return False


def run(args):
    print('[run] ' + ' '.join(args), flush=True)
    subprocess.run([sys.executable] + args, cwd=ROOT)


def main():
    ens_names = []
    for seed in SEEDS:
        run_name = BASE if seed == 42 else f'{BASE}_s{seed}'
        ens_name = f'{run_name}_ens3'
        ens_names.append(ens_name)
        if complete(ens_name):
            print(f'[skip] {ens_name}: already complete', flush=True)
            continue
        run(['scripts/run_monopen_arm.py', '--config', CFG, '--run', BASE,
             '--seed', str(seed), '--no-browser'])
        if not complete(ens_name):
            print(f'[FAIL] {ens_name} did not complete; aborting', flush=True)
            return
    if complete(MERGE):
        print(f'[skip] {MERGE}: already complete', flush=True)
    else:
        run(['scripts/merge_seed_runs.py', MERGE, *ens_names])
        if not complete(MERGE):
            print(f'[FAIL] {MERGE} did not complete', flush=True)
            return
    print('live vintage complete: 5 seeds trained, ens3 books + 5-seed z-score merge written', flush=True)


if __name__ == '__main__':
    main()
