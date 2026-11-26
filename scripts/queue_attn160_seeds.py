"""Wait for the running full-pool seeds to finish, then train attn160 s43/s44.

Each attn160 seed uses the 10-epoch config (the user capped it) and is built
into its own ens3.  Runs strictly after the current queue so the two trainings
never share the GPU.

Usage: python scripts/queue_attn160_seeds.py [--poll 60]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WAIT_FOR = ['real_hierarchical_1893_full_attn_s43_ens3',
            'real_hierarchical_1893_full_attn_s44_ens3']
JOBS = [(43, 'real_hierarchical_1893_attn160_10ep'),
        (44, 'real_hierarchical_1893_attn160_10ep')]
CONFIG = 'configs/hierarchical_1893_full_attn160_10ep_2021split.yaml'


def done(name):
    p = ROOT / 'outputs' / name / 'metrics.json'
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text(encoding='utf-8')).get('status') == 'complete'
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--poll', type=int, default=60)
    args = ap.parse_args()
    while not all(done(n) for n in WAIT_FOR):
        missing = [n for n in WAIT_FOR if not done(n)]
        print(f'waiting: {len(missing)} arm(s) still running ({missing[0]})', flush=True)
        time.sleep(args.poll)
    print('upstream queue clear; starting attn160 seeds', flush=True)
    for seed, run in JOBS:
        # attn160 has no '_ens3' suffix collision: run_full_pool appends _s<seed>
        cmd = [sys.executable, 'scripts/run_full_pool.py', '--config', CONFIG,
               '--run', run, '--seed', str(seed), '--no-browser']
        print('run:', ' '.join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT)
    print('attn160 seeds finished', flush=True)


if __name__ == '__main__':
    main()
