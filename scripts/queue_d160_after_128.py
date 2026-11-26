"""Queue the d160 three-seed arms after the attn128 chain completes.

Waits for the attn128 3-seed merge artifact, then trains d160 seeds 42/43/44
(15 epochs each, same protocol) and equal-weight merges their ens3 books.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = ROOT / 'outputs' / 'merge_monopen_attn128_3seed' / 'metrics.json'
CONFIG = 'configs/hierarchical_1893_full_attn160_15ep_2021split.yaml'
RUN = 'real_hierarchical_1893_attn160_2021split'


def main():
    while not MARKER.exists():
        time.sleep(120)
    print('attn128 chain complete; starting d160 seeds', flush=True)
    for seed in (42, 43, 44):
        args = ['scripts/run_monopen_arm.py', '--config', CONFIG, '--run', RUN,
                '--seed', str(seed), '--no-browser']
        print(f'[d160] seed {seed}', flush=True)
        subprocess.run([sys.executable] + args, cwd=ROOT)
    subprocess.run([sys.executable, 'scripts/merge_seed_runs.py',
                    'merge_monopen_attn160_3seed',
                    f'{RUN}_ens3', f'{RUN}_s43_ens3', f'{RUN}_s44_ens3'], cwd=ROOT)
    print('d160 chain complete', flush=True)


if __name__ == '__main__':
    main()
