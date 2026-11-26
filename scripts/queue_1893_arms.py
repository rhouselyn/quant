"""Queue the three 1893-stock arms after the currently running job exits.

The machine has one 8 GB GPU; running several 1,893-stock trainings at once
would thrash memory, so each arm starts only after the previous one finishes.
Every arm runs the standard monopen pipeline (train -> ens3 best+/-1 -> report).

Usage: python scripts/queue_1893_arms.py --wait-pid 28700
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ARMS = [
    ('mamba96', 'configs/hierarchical_1893_full_mamba96_2021split.yaml',
     'real_hierarchical_1893_mamba96_2021split'),
    ('mamba128', 'configs/hierarchical_1893_full_mamba128_2021split.yaml',
     'real_hierarchical_1893_mamba128_2021split'),
    ('attn128', 'configs/hierarchical_1893_full_attn128_2021split.yaml',
     'real_hierarchical_1893_attn128_2021split'),
]


def alive(pid):
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}'],
                             capture_output=True, text=True).stdout
        return str(pid) in out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wait-pid', type=int, default=0)
    ap.add_argument('--max-wait-min', type=int, default=240)
    args = ap.parse_args()

    if args.wait_pid:
        print(f'waiting for pid {args.wait_pid} to exit ...', flush=True)
        deadline = time.time() + args.max_wait_min * 60
        while alive(args.wait_pid) and time.time() < deadline:
            time.sleep(30)
        print('previous job finished (or wait deadline reached)', flush=True)

    for key, cfg, run in ARMS:
        out = ROOT / 'outputs' / run
        done = out / 'metrics.json'
        if done.exists():
            print(f'[skip] {key}: already trained', flush=True)
        else:
            print(f'[run ] {key}: {cfg}', flush=True)
            subprocess.run([sys.executable, 'scripts/run_monopen_arm.py',
                            '--config', cfg, '--run', run, '--no-browser'],
                           cwd=ROOT)
        print(f'[done] {key}', flush=True)
    print('[all ] three arms finished', flush=True)


if __name__ == '__main__':
    main()
