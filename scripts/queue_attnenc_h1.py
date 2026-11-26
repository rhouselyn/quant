"""Single-head attention arms (temporal_heads=1) on the 580 monopen family.

Head-count axis endpoint: RankIC already favors 4 heads over 8 (paired t=3.24
on merged books); this queue completes the curve to 1 head at both widths
(d96h1 / d128h1, head_dim = d_model). Trains 3 seeds each, builds ens3,
merges, and prints the head-count summary against the existing merges.
Idempotent: finished steps are skipped on relaunch.

Usage: python scripts/queue_attnenc_h1.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

D96H1 = 'real_hierarchical_580_monopen_attnenc_d96h1'
D128H1 = 'real_hierarchical_580_monopen_attnenc_d128h1'
CFG96H1 = 'configs/hierarchical_580_monopen_attnenc_d96h1.yaml'
CFG128H1 = 'configs/hierarchical_580_monopen_attnenc_d128h1.yaml'
MERGE96H1 = 'merge_monopen_attnenc_d96h1_3seed'
MERGE128H1 = 'merge_monopen_attnenc_d128h1_3seed'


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
    for name, tag in [(MERGE128H1, 'attn d128 1h (128/hd)'),
                      (MERGE96H1, 'attn d96 1h (96/hd)'),
                      ('merge_monopen_attnenc_d128h4_3seed', 'attn d128 4h (32/hd)'),
                      ('merge_monopen_attnenc_d128_3seed', 'attn d128 8h (16/hd)'),
                      ('merge_monopen_attnenc_3seed', 'attn d96 4h (24/hd)'),
                      ('merge_monopen_baseline_3seed', 'mamba d128 (ref)')]:
        p = ROOT / 'outputs' / name / 'metrics.json'
        if not p.exists():
            print(f'[warn] {name} missing, summary incomplete')
            continue
        m = json.loads(p.read_text(encoding='utf-8'))
        lo = m['long_only']
        rows.append(dict(book=tag, periods=lo.get('periods'),
                         excess_bps=round(lo['excess_mean'] * 1e4, 1),
                         long_sharpe=round(lo['net']['sharpe'], 3),
                         maxdd=round(lo['net']['max_drawdown'], 3),
                         turnover=round(lo['mean_turnover'], 3),
                         rank_ic=round(m.get('rank_ic_mean'), 4)))
    print('\n=== head-count sweep, merged 3-seed books (close-to-close re-backtest) ===', flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def main():
    for seed in (42, 43, 44):
        train_seed(CFG96H1, D96H1, seed)
    for seed in (42, 43, 44):
        train_seed(CFG128H1, D128H1, seed)
    merge(MERGE96H1, D96H1)
    merge(MERGE128H1, D128H1)
    summary()
    print('single-head chain complete', flush=True)


if __name__ == '__main__':
    main()
