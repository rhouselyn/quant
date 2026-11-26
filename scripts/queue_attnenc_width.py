"""Finish the attnenc width/head sweep on the 580 monopen family.

d128 currently has only seed 42; d112 (midpoint arm, 4 heads / head_dim 28) and
d128h4 (head-count arm, d_model 128 with 4 heads / head_dim 32 — zero-parameter
ablation against the 8-head d128) have nothing. This queue trains the missing
seeds, builds each ens3, merges the three-seed books, and prints the sweep
summary against the d96 merge and the mamba baseline merge. Idempotent:
finished steps are skipped on relaunch.

Usage: python scripts/queue_attnenc_width.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

D128 = 'real_hierarchical_580_monopen_attnenc_d128'
D112 = 'real_hierarchical_580_monopen_attnenc_d112'
H4 = 'real_hierarchical_580_monopen_attnenc_d128h4'
CFG128 = 'configs/hierarchical_580_monopen_attnenc_d128.yaml'
CFG112 = 'configs/hierarchical_580_monopen_attnenc_d112.yaml'
CFGH4 = 'configs/hierarchical_580_monopen_attnenc_d128h4.yaml'
MERGE128 = 'merge_monopen_attnenc_d128_3seed'
MERGE112 = 'merge_monopen_attnenc_d112_3seed'
MERGEH4 = 'merge_monopen_attnenc_d128h4_3seed'
EPOCHS = 8


def complete(name):
    p = ROOT / 'outputs' / name / 'metrics.json'
    try:
        return p.exists() and json.loads(p.read_text(encoding='utf-8')).get('status') == 'complete'
    except Exception:
        return False


def run(args):
    print('[run] ' + ' '.join(args), flush=True)
    subprocess.run([sys.executable] + args, cwd=ROOT)


def train_seed(cfg, base, seed):
    run_name = f'{base}_s{seed}' if seed != 42 else base
    ens_name = f'{run_name}_ens3'
    if complete(ens_name):
        print(f'[skip] {ens_name}: already complete', flush=True)
        return
    run(['scripts/run_monopen_arm.py', '--config', cfg, '--run', base,
         '--seed', str(seed), '--no-browser'])


def merge(out_name, base):
    if complete(out_name):
        print(f'[skip] {out_name}: already complete', flush=True)
        return
    run(['scripts/merge_seed_runs.py', out_name,
         f'{base}_ens3', f'{base}_s43_ens3', f'{base}_s44_ens3'])


def summary():
    import pandas as pd
    rows = []
    for name, tag in [(MERGE112, 'attn d112 4h (28/hd)'),
                      ('merge_monopen_attnenc_3seed', 'attn d96 4h (24/hd)'),
                      (MERGEH4, 'attn d128 4h (32/hd)'),
                      (MERGE128, 'attn d128 8h (16/hd)'),
                      ('merge_monopen_baseline_3seed', 'mamba d128 (ref)')]:
        p = ROOT / 'outputs' / name / 'metrics.json'
        if not p.exists():
            print(f'[warn] {name} missing, summary incomplete')
            continue
        m = json.loads(p.read_text(encoding='utf-8'))
        lo = m['long_only']
        rows.append(dict(book=name, periods=lo.get('periods'),
                         exec_anchor=lo.get('execution'),
                         excess_bps=round(lo['excess_mean'] * 1e4, 1),
                         long_sharpe=round(lo['net']['sharpe'], 3),
                         maxdd=round(lo['net']['max_drawdown'], 3),
                         turnover=round(lo.get('mean_turnover'), 3),
                         rank_ic=round(m.get('rank_ic_mean'), 4)))
    print('\n=== width sweep, merged 3-seed books (close-to-close re-backtest) ===', flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def main():
    for seed in (43, 44):
        train_seed(CFG128, D128, seed)
    for seed in (42, 43, 44):
        train_seed(CFG112, D112, seed)
    for seed in (42, 43, 44):
        train_seed(CFGH4, H4, seed)
    merge(MERGE128, D128)
    merge(MERGE112, D112)
    merge(MERGEH4, H4)
    summary()
    print('attnenc width chain complete', flush=True)


if __name__ == '__main__':
    main()
