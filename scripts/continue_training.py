"""Continue an existing run in place: extend training to a larger epoch budget.

Loads the run's complete training_state.pt, appends epochs to the existing
training_metrics.csv / epoch_scores.parquet / val_scores.parquet, keeps the
best-epoch selection across ALL epochs (old + new), then rebuilds the ens3
(best+/-1) so the published ensemble covers the extended budget.

Weight-only legacy runs cannot resume. For v2 use run_weekly_architecture.py
train --resume; v2 scoring must stay isolated from training.

Usage: python scripts/continue_training.py --run <name> --epochs 10
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from quant_mvp.hierarchy_engine import train
from run_monopen_baseline import summarise, tstat, load_curve
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--epochs', type=int, required=True)
    args = ap.parse_args()

    run_dir = ROOT / 'outputs' / args.run
    cfg = yaml.safe_load((run_dir / 'config.yaml').read_text(encoding='utf-8'))
    if cfg.get('dataset_schema_version') == 2:
        raise SystemExit('v2 requires run_weekly_architecture.py train --resume and separate locked scoring')
    if not (run_dir/'training_state.pt').is_file():
        raise SystemExit('Exact resume requires training_state.pt; weight-only runs cannot resume')
    done = int(torch.load(run_dir/'training_state.pt', map_location='cpu', weights_only=True)['completed_epochs'])
    if args.epochs <= done:
        raise SystemExit(f'{args.run} already has {done} epochs; --epochs must exceed it')
    print(f'continue {args.run}: {done} -> {args.epochs} epochs', flush=True)
    cfg['epochs'] = args.epochs

    result = train(cfg, run_dir, defer_test=False, resume=run_dir)
    # keep the on-disk config snapshot in sync (train() does not rewrite it)
    snap = yaml.safe_load((run_dir / 'config.yaml').read_text(encoding='utf-8'))
    if int(snap.get('epochs', 0)) != int(args.epochs):
        snap['epochs'] = int(args.epochs)
        (run_dir / 'config.yaml').write_text(
            yaml.safe_dump(snap, sort_keys=False, allow_unicode=True), encoding='utf-8')
    print(json.dumps({k: result.get(k) for k in
                      ('status', 'completed_epochs', 'best_epoch', 'selection_value')}), flush=True)

    # Rebuild the ens3 so it reflects the extended budget (the old window was
    # chosen over the shorter history).
    ens_dir = ROOT / 'outputs' / f'{args.run}_ens3'
    if ens_dir.exists():
        shutil.rmtree(ens_dir)
    r = subprocess.run([sys.executable, 'scripts/ensemble_best_window.py',
                        args.run, '--rule', 'window'], cwd=ROOT)
    assert r.returncode == 0 and (ens_dir / 'metrics.json').exists(), 'ens3 rebuild failed'

    new, _ = summarise(ens_dir.name)
    print('\n=== extended-budget ens3 (test window) ===')
    print(pd.DataFrame([dict(arm=ens_dir.name, **new)]).to_string(index=False), flush=True)
    write = dict(status=result['status'], completed_epochs=result['completed_epochs'],
                 best_epoch=result['best_epoch'], selection_value=result['selection_value'],
                 ens3=new)
    (run_dir / 'resume_note.json').write_text(json.dumps(write, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
