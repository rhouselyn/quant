"""Queue the cell-balanced 1,893-stock arm, one seed at a time, with retries.

The machine has a single 8 GB GPU and a commit limit that background apps
periodically squeeze, so each seed runs strictly sequentially and every job is
retried: an interrupted seed resumes in place via ``continue_training.py``
(keeping the best epoch across old + new epochs), and a run whose parquet
snapshots were corrupted by a mid-write disk-full is wiped and retrained from
scratch.  A memory gate waits for free commit before each attempt so a retry
does not fail instantly.

Each job is the standard full-pool pipeline: train -> ens3 (best validation
epoch +/-1) -> report; after all seeds finish the paired comparison runs.

Usage:
  python scripts/queue_cell_balance.py
  python scripts/queue_cell_balance.py --seeds 42
  python scripts/queue_cell_balance.py --wait-pid 28700
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUN = 'real_hierarchical_1893_cellbal_a05_2021split'
CONFIG = 'configs/hierarchical_1893_cellbal_a05_2021split.yaml'
SNAPSHOTS = ('epoch_scores.parquet', 'val_scores.parquet', 'final_bar_scores.parquet')


def metrics_status(name):
    path = ROOT / 'outputs' / name / 'metrics.json'
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8')).get('status')
    except Exception:
        return None


def complete(name):
    return metrics_status(name) == 'complete'


def epochs_done(name):
    path = ROOT / 'outputs' / name / 'training_metrics.csv'
    if not path.exists():
        return 0
    try:
        return int(pd.read_csv(path).epoch.max())
    except Exception:
        return 0


def snapshots_ok(name):
    """All per-epoch score snapshots must be readable, or the run cannot resume."""
    for filename in SNAPSHOTS:
        path = ROOT / 'outputs' / name / filename
        if not path.exists():
            return False
        try:
            import pyarrow.parquet as pq
            pq.ParquetFile(path).metadata
        except Exception:
            return False
    return True


def free_commit_gb():
    try:
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_uint64), ('ullAvailPhys', ctypes.c_uint64),
                        ('ullTotalPageFile', ctypes.c_uint64), ('ullAvailPageFile', ctypes.c_uint64),
                        ('ullTotalVirtual', ctypes.c_uint64), ('ullAvailVirtual', ctypes.c_uint64),
                        ('ullAvailExtendedVirtual', ctypes.c_uint64)]
        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullAvailPageFile / 2 ** 30
    except Exception:
        try:
            import psutil
            return psutil.virtual_memory().available / 2 ** 30
        except Exception:
            return 999.


def alive(pid):
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}'],
                             capture_output=True, text=True).stdout
        return str(pid) in out


def wait_for_memory(min_gb, max_wait_min, poll=60):
    deadline = time.time() + max_wait_min * 60
    while True:
        free = free_commit_gb()
        if free >= min_gb:
            return free
        if time.time() >= deadline:
            print(f'[warn] memory gate timeout: free commit {free:.1f} GB < {min_gb} GB; '
                  f'attempting anyway', flush=True)
            return free
        print(f'[wait] free commit {free:.1f} GB < {min_gb} GB; '
              f'waiting for memory to free up ...', flush=True)
        time.sleep(poll)


def run_name(seed):
    return RUN if seed == 42 else f'{RUN}_s{seed}'


def cfg_epochs():
    cfg = yaml.safe_load((ROOT / CONFIG).read_text(encoding='utf-8'))
    return int(cfg['epochs'])


def train_command(seed, name, budget):
    run_dir = ROOT / 'outputs' / name
    if not run_dir.exists():
        return [sys.executable, 'scripts/run_full_pool.py', '--config', CONFIG,
                '--run', RUN, '--seed', str(seed), '--no-browser']
    if not snapshots_ok(name):
        print(f'[wipe] {name}: snapshot parquet corrupted (mid-write crash); retraining from scratch',
              flush=True)
        shutil.rmtree(run_dir)
        return [sys.executable, 'scripts/run_full_pool.py', '--config', CONFIG,
                '--run', RUN, '--seed', str(seed), '--no-browser']
    done = epochs_done(name)
    if done >= budget:
        return None  # fully trained; only a crash after the last epoch could land here
    return [sys.executable, 'scripts/continue_training.py', '--run', name, '--epochs', str(budget)]


def finish_ensemble(seed):
    """Build the ens3 for a run whose training is complete but ens3 is missing."""
    cmd = [sys.executable, 'scripts/run_full_pool.py', '--config', CONFIG,
           '--run', RUN, '--seed', str(seed), '--no-browser', '--skip-train']
    subprocess.run(cmd, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seeds', default='42,43,44')
    ap.add_argument('--wait-pid', type=int, default=0)
    ap.add_argument('--max-wait-min', type=int, default=720)
    ap.add_argument('--poll', type=int, default=60)
    ap.add_argument('--min-free-gb', type=float, default=10.)
    ap.add_argument('--max-attempts', type=int, default=8)
    ap.add_argument('--retry-wait-sec', type=int, default=300)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-compare', action='store_true')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    budget = cfg_epochs()

    if args.wait_pid:
        print(f'waiting for pid {args.wait_pid} to exit ...', flush=True)
        deadline = time.time() + args.max_wait_min * 60
        while alive(args.wait_pid) and time.time() < deadline:
            time.sleep(args.poll)
        print('previous job finished (or wait deadline reached)', flush=True)

    for seed in seeds:
        name = run_name(seed)
        for attempt in range(1, args.max_attempts + 1):
            if complete(name) and complete(name + '_ens3'):
                print(f'[skip] seed {seed}: {name} and ens3 already complete', flush=True)
                break
            wait_for_memory(args.min_free_gb, 30, args.poll)
            cmd = train_command(seed, name, budget)
            if cmd is None:
                print(f'[edge] seed {seed}: {epochs_done(name)}/{budget} epochs done but run '
                      f'incomplete; finishing ens3 only', flush=True)
                if not args.dry_run:
                    finish_ensemble(seed)
            else:
                print(f'[run ] seed {seed} attempt {attempt}/{args.max_attempts}: '
                      f'{" ".join(cmd[1:3])} ...', flush=True)
                if args.dry_run:
                    print('       (dry run: would execute)', flush=True)
                    break
                code = subprocess.run(cmd, cwd=ROOT).returncode
                if code != 0:
                    print(f'[fail] seed {seed} attempt {attempt} exited with code {code}', flush=True)
                    if attempt < args.max_attempts:
                        print(f'[wait] retrying in {args.retry_wait_sec}s ...', flush=True)
                        time.sleep(args.retry_wait_sec)
                    continue
            if complete(name) and complete(name + '_ens3'):
                print(f'[done] seed {seed}', flush=True)
                break
        else:
            print(f'[stop] seed {seed}: still incomplete after {args.max_attempts} attempts', flush=True)
            return 2

    print('[all ] cell-balance queue finished', flush=True)
    if not args.no_compare and not args.dry_run:
        subprocess.run([sys.executable, 'scripts/compare_cell_balance.py'], cwd=ROOT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
