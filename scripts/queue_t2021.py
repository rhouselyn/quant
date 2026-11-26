"""Train the t2021 recency arm (three-year validation) x 3 seeds + ens3 + merge.

Freshness queue v3: training 2004 -> end 2021, validation = 2022..2024
(156 weeks), test = 2025-01-03 .. cache end (94 weeks).  Relative to the
canonical d128h4 split (731/888) only train_end/valid_end change
(940/1096; end boundaries are exclusive, so validation is [940,1096) and
the test section is [1096,1190)).

Pre-registered judgement lives in the config header; the comparison against
the canonical 3-seed merge on the common test window is built afterwards by
tmp_compare_t2021.py.

Idempotent: finished trainings/ens3/merges are skipped on relaunch.

Usage: python scripts/queue_t2021.py [--seed 42|43|44]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'real_hierarchical_580_monopen_attnenc_d128h4_t2021'
CONFIG = 'configs/hierarchical_580_monopen_attnenc_d128h4_t2021.yaml'
SEEDS = (42, 43, 44)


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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seed', type=int, choices=SEEDS)
    args = ap.parse_args()
    seeds = (args.seed,) if args.seed else SEEDS
    ens_names = []
    for seed in seeds:
        run_name = BASE if seed == 42 else f'{BASE}_s{seed}'
        ens_name = f'{run_name}_ens3'
        ens_names.append(ens_name)
        if complete(ens_name):
            print(f'[skip] {ens_name}: already complete', flush=True)
            continue
        run(['scripts/run_monopen_arm.py', '--config', CONFIG, '--run', BASE,
             '--seed', str(seed), '--no-browser'])
        if not complete(ens_name):
            print(f'[FAIL] {ens_name} did not complete; aborting', flush=True)
            return
    if args.seed:
        return
    merge_name = 'merge_monopen_d128h4_t2021_3seed'
    if complete(merge_name):
        print(f'[skip] {merge_name}: already complete', flush=True)
        return
    run(['scripts/merge_seed_runs.py', merge_name, *ens_names])
    print('[done] t2021 3 seeds trained, ens3 built, merge written', flush=True)


if __name__ == '__main__':
    main()
