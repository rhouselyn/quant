"""One-command standard training/validation pipeline for the monopen baseline.

This is the canonical arm of the repo (docs/baseline_monopen.md).  Running it
end-to-end constitutes one standard training+validation pass:

  1. train   : 30-feature monopen recipe, 8 epochs, seed 42 (default),
               ``save_epoch_scores: true`` so the ens3 fusion is possible.
  2. ens3    : best validation epoch +/-1 (the original ens3 rule,
               ``ensemble_best_window.py --rule window``); the window shrinks
               at the epoch boundary (best=1 -> [1,2]).
  3. report  : test-window summary table against the frozen reference numbers
               plus, for seed 42, a weekly paired reproduction check against
               the reference run (GPU nondeterminism is expected to be small;
               the paired t quantifies it).
  4. dashboard: ensure the Flask dashboard is serving on 127.0.0.1:8501
               (started detached if not) and open the browser at the new
               ens3 experiment page.

Multi-seed extension (NOT the default): rerun with ``--seed 43`` / ``--seed 44``
into the suffixed run dir; read arm-level paired weekly t-tests against the
seed-42 baseline - do not fuse seeds by default (docs/baseline_monopen.md §6).

Usage:
  python scripts/run_monopen_baseline.py               # full standard pass
  python scripts/run_monopen_baseline.py --seed 43     # replication arm
  python scripts/run_monopen_baseline.py --skip-train  # ens3+report only
  python scripts/run_monopen_baseline.py --dry-run     # print the plan only
"""
import argparse
import json
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

CONFIG = ROOT / 'configs/hierarchical_580_monopen_baseline.yaml'
# 2026-11-04 第四次基线切换：数据集保持当前 ak2000，模型回到原始 30 特征
# monopen 配方（fin2 的 32 特征被 abl2000 2x2 淘汰：同起点 C-D RankIC
# +0.0069 t=3.40；fin2/32 纯多书最差 +26.0bps/Sharpe 0.850）。冻结参考账本 =
# merge_abl2000_base_3seed（3 seed × best±1 ens3 的跨 seed z 融合，公共窗
# 283 周 2021-01-08..2026-10-09，monday-open）。架构/30 特征/损失/8 epochs/
# 切分日历与 2004-yahoo 旧基线一致，只换了数据集与起点（2000）。
# 旧 fin2 配方归档: configs/hierarchical_580_monopen_baseline_fin2_20261104.yaml；
# 旧 2004-yahoo 配方: configs/hierarchical_580_monopen_baseline_ak2004_20261103.yaml；
# 更旧 mamba 配方: configs/hierarchical_580_monopen_baseline_mamba2_20261024.yaml。
# 上线候选（recency 切分，非本 baseline）= abl2000_base_r2023 5seed。
# 从头重训基线单 seed 用 run_monopen_arm.py --config $CONFIG --run <新名>，勿复用
# real_hierarchical_580_monopen_baseline* 名字（那是 mamba 时代账本）。
REFERENCE_RUN = 'merge_abl2000_base_3seed'
REFERENCE = dict(window='3seed x ens3', rank_ic=0.0835, net_ann=0.2731, sharpe=1.011,
                 maxdd=-0.290, turnover=1.038, excess_bps=35.2, excess_t=3.62)
DASH_HOST, DASH_PORT = '127.0.0.1', 8501


def tstat(x):
    x = np.asarray(x, dtype='float64')
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def port_open(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def ensure_dashboard():
    if port_open(DASH_HOST, DASH_PORT):
        return True
    log = (ROOT / 'outputs' / 'dashboard.log').open('ab')
    flags = 0
    if sys.platform == 'win32':
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([sys.executable, 'dashboard/app.py'], cwd=ROOT,
                     stdout=log, stderr=log, creationflags=flags)
    for _ in range(30):
        if port_open(DASH_HOST, DASH_PORT):
            return True
        time.sleep(1.0)
    return False


def load_curve(run):
    c = pd.read_csv(ROOT / 'outputs' / run / 'long_only_curve.csv', parse_dates=['date'])
    c['excess'] = c.long_net_return - c.benchmark_net_return
    return c


def summarise(run):
    m = json.loads((ROOT / 'outputs' / run / 'metrics.json').read_text(encoding='utf-8'))
    lo, ens = m['long_only']['net'], m.get('ensemble', {})
    c = load_curve(run)
    return dict(window=str(ens.get('window', '-')), rank_ic=round(m['rank_ic_mean'], 4),
                net_ann=round(lo['annualized_return'], 4), sharpe=round(lo['sharpe'], 3),
                maxdd=round(lo['max_drawdown'], 3), turnover=round(float(c.long_turnover.mean()), 3),
                excess_bps=round(float(c.excess.mean() * 1e4), 1),
                excess_t=round(tstat(c.excess), 2)), c


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    cfg['seed'] = args.seed
    suffix = '' if args.seed == 42 else f'_s{args.seed}'
    run = f'real_hierarchical_580_monopen_baseline{suffix}'
    out = ROOT / 'outputs' / run
    ens_run = f'{run}_ens3'
    ens_out = ROOT / 'outputs' / ens_run

    plan = [f'train  : {run} (seed {args.seed}, {cfg["epochs"]} epochs, '
            f'{cfg["n_features"]} features, save_epoch_scores)',
            f'ens3   : {ens_run} (best +/-1 by val long_net_sharpe)',
            f'report : test summary vs frozen reference; seed-42 reproduction paired check',
            f'web    : http://{DASH_HOST}:{DASH_PORT}/?experiment={ens_run}']
    print('\n'.join('  ' + p for p in plan))
    if args.dry_run:
        return

    # ---- 1. train ----------------------------------------------------------
    if not args.skip_train:
        from quant_mvp.hierarchy_engine import train
        done = out / 'metrics.json'
        if done.exists() and json.loads(done.read_text(encoding='utf-8')).get('status') == 'complete':
            print(f'training already complete: {out}')
        else:
            print('training ...')
            result = train(cfg, out)
            print(json.dumps({k: result.get(k) for k in
                              ['status', 'best_epoch', 'selection_value']}))
    else:
        assert (out / 'epoch_scores.parquet').exists(), \
            f'{out} has no epoch_scores (train first, or drop --skip-train)'

    # ---- 2. ens3 (best +/-1) ----------------------------------------------
    if (ens_out / 'metrics.json').exists():
        print(f'ens3 already complete: {ens_out}')
    else:
        if ens_out.exists():
            import shutil
            shutil.rmtree(ens_out)          # partial leftover from an aborted run
        r = subprocess.run([sys.executable, 'scripts/ensemble_best_window.py',
                            run, '--rule', 'window'], cwd=ROOT)
        assert r.returncode == 0 and (ens_out / 'metrics.json').exists(), 'ens3 build failed'

    # ---- 3. report ---------------------------------------------------------
    new, c_new = summarise(ens_run)
    print('\n=== test window (Monday-open, Top-20 EW, 10bps) ===')
    tbl = pd.DataFrame([dict(arm=ens_run, **new),
                        dict(arm='reference (abl2000_fin2_ens3)', **REFERENCE)])
    print(tbl.to_string(index=False))
    ref_dir = ROOT / 'outputs' / REFERENCE_RUN
    if args.seed == 42 and ref_dir.exists():
        c_ref = load_curve(REFERENCE_RUN)
        common = c_new.date.isin(c_ref.date)
        d = (c_new.loc[common, 'excess'].to_numpy() -
             c_ref.loc[c_ref.date.isin(c_new.date), 'excess'].to_numpy())
        print(f'\nreproduction check vs reference: {d.mean() * 1e4:+.1f} bps/week, '
              f'paired t={tstat(d):+.2f}, win {np.mean(d > 0):.0%} over {len(d)} weeks')
        print('(GPU nondeterminism makes exact reproduction unlikely; a large |t| here '
              'means the baseline moved - investigate before trusting any comparison.)')

    # ---- 4. dashboard ------------------------------------------------------
    if ensure_dashboard():
        # The dashboard is a single-page app: experiments are deep-linked via
        # the /?experiment= query param (there is no /experiment/<name> page).
        url = f'http://{DASH_HOST}:{DASH_PORT}/?experiment={ens_run}'
        print(f'\ndashboard: {url}')
        if not args.no_browser:
            webbrowser.open(url)
    else:
        print(f'\ndashboard failed to start; run manually: python dashboard/app.py '
              f'then open http://{DASH_HOST}:{DASH_PORT}/experiment/{ens_run}')


if __name__ == '__main__':
    main()
