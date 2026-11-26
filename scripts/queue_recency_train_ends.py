"""Train the recency queue v2 (three-year validation): 2004->2013..2018 x 3 seeds.

Each arm changes only train_end/valid_end relative to the canonical d128h4
(train_end 731 / valid_end 888): training runs 2004 -> year Y, validation is
the following three calendar years (156-157 weeks, the canonical val length),
epoch selection stays best+/-1 by val long_net_sharpe, and the test section
runs to the cache end.  t2017's split IS the canonical split, so its three
seeds are the existing canonical runs and are not retrained.

Per seed the runner also builds the argmax+/-1 ens3 book; after all runs each
arm's three ens3 books are fused with merge_seed_runs.py.  The common-test-
window (2021-01-08+) trimmed fused books used for the compare-app comparison
are built separately afterwards (tmp_build_recency_books.py).

Idempotent: finished trainings/ens3/merges are skipped on relaunch.

Usage: python scripts/queue_recency_train_ends.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BASE = 'real_hierarchical_580_monopen_attnenc_d128h4'
CANONICAL = 'configs/hierarchical_580_monopen_attnenc_d128h4.yaml'
ARMS = {
    't2013': 'configs/hierarchical_580_monopen_attnenc_d128h4_t2013.yaml',
    't2014': 'configs/hierarchical_580_monopen_attnenc_d128h4_t2014.yaml',
    't2015': 'configs/hierarchical_580_monopen_attnenc_d128h4_t2015.yaml',
    't2016': 'configs/hierarchical_580_monopen_attnenc_d128h4_t2016.yaml',
    # t2017 == canonical split (731/888): reuse the existing three canonical runs
    't2018': 'configs/hierarchical_580_monopen_attnenc_d128h4_t2018.yaml',
}
# t2021 (train_end 940 / valid_end 1096: 2022-2024 val, 2025+ test) is trained
# by scripts/queue_t2021.py and reported by tmp_compare_t2021.py.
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
    print('[note] t2017 skipped: split == canonical (731/888), reusing '
          f'{BASE}{{,_s43,_s44}} and merge_monopen_attnenc_d128h4_3seed', flush=True)
    for arm, cfg in ARMS.items():
        base = f'{BASE}_{arm}'
        ens_names = []
        for seed in SEEDS:
            run_name = base if seed == 42 else f'{base}_s{seed}'
            ens_name = f'{run_name}_ens3'
            ens_names.append(ens_name)
            if complete(ens_name):
                print(f'[skip] {ens_name}: already complete', flush=True)
                continue
            run(['scripts/run_monopen_arm.py', '--config', cfg, '--run', base,
                 '--seed', str(seed), '--no-browser'])
            if not complete(ens_name):
                print(f'[FAIL] {ens_name} did not complete; aborting queue', flush=True)
                return
        merge_name = f'merge_monopen_d128h4_{arm}_3seed'
        if complete(merge_name):
            print(f'[skip] {merge_name}: already complete', flush=True)
            continue
        run(['scripts/merge_seed_runs.py', merge_name, *ens_names])
        if not complete(merge_name):
            print(f'[FAIL] {merge_name} did not complete', flush=True)
            return
    print('queue complete: 5 arms x 3 seeds trained (+t2017 reused), ens3 built, merges written', flush=True)


if __name__ == '__main__':
    main()
