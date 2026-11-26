"""Re-select the live vintage's epochs over the FULL labeled validation window.

Training only depends on train_end, not valid_end, so the saved epoch_<k>.pt
weights are unchanged by extending validation over the 26 weeks that were
previously held out as a (useless) sanity test window.  For a live book there
is no test set: train -> validate -> score forward.  This script re-scores each
run's 8 checkpoints over train_end..N-5 and writes live_selection.json:

    best_epoch, window, per-epoch val sharpe / rank_ic, val window bounds

var_engine.train's selection convention is reproduced exactly (Top-20 long-only
net Sharpe, close-to-close proxy, tradable-filtered entries).

Usage: python scripts/reselect_epochs.py [--valid-end 1187]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.hierarchy import HierarchicalRanker  # noqa: E402
from quant_mvp.hierarchy_data import arrays  # noqa: E402
from quant_mvp.hierarchy_engine import predict  # noqa: E402
from quant_mvp.long_only import long_only_backtest  # noqa: E402

BASE = 'real_hierarchical_580_monopen_attnenc_d128h4_livev'
SEEDS = (42, 43, 44, 45, 46)
OUT_NAME = 'live_selection.json'


def window_for(best, n):
    """Live selection window.

    E1 guard (pre-registered 2026-11-02): argmax at the first epoch would
    otherwise yield [1,2]; the livev fused check showed [1,2,3] is book-neutral
    (+0.8bps/wk, t=0.25) with better IC (+0.0034, t=3.24) and ~10% lower
    turnover, so the boundary window takes one extra step forward.  Mirrors
    quant_mvp.live_score.epoch_window.
    """
    if best >= n:
        return list(range(n - 2, n + 1))
    if best == 1:
        return list(range(1, min(n, 3) + 1))
    return sorted({max(best - 1, 1), best, min(best + 1, n)})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--valid-end', type=int, default=1187,
                    help='first forward bar: validation ends at N-5 (labels need 5 weeks)')
    ap.add_argument('--base', default=BASE,
                    help='run-name base (default the livev vintage; pass the previous '
                         'vintage name for a blend leg)')
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    rows = []
    for seed in SEEDS:
        run_dir = ROOT / 'outputs' / (a.base if seed == 42 else f'{a.base}_s{seed}')
        cfg = yaml.safe_load((run_dir / 'config.yaml').read_text(encoding='utf-8'))
        cfg['valid_end'] = a.valid_end
        data = arrays(cfg)
        n_epochs = int(cfg['epochs'])
        model = HierarchicalRanker(cfg, data[8]).to(device)

        sharpe, ric = {}, {}
        for epoch in range(1, n_epochs + 1):
            ckpt = run_dir / f'epoch_{epoch}.pt'
            if not ckpt.exists():
                raise FileNotFoundError(ckpt)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            val = predict(model, data, cfg, cfg['train_end'], cfg['valid_end'], device)
            _, vm = long_only_backtest(val, cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
            sharpe[epoch] = float(vm['net']['sharpe'])
            ric[epoch] = float(val.groupby('date').rank_ic.first().dropna().mean())
            print(f'{run_dir.name} E{epoch}: val_sharpe={sharpe[epoch]:.4f} val_ic={ric[epoch]:.4f}',
                  flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        best = max(sharpe, key=sharpe.get)
        window = window_for(best, n_epochs)
        payload = dict(
            best_epoch=best, n_epochs=n_epochs, window=window,
            val_sharpe=[round(sharpe[e], 5) for e in range(1, n_epochs + 1)],
            val_rank_ic=[round(ric[e], 5) for e in range(1, n_epochs + 1)],
            train_end=int(cfg['train_end']), valid_end=int(cfg['valid_end']),
            valid_weeks=int(cfg['valid_end'] - cfg['train_end']),
            rule=('argmax val long_net_sharpe +/-1; validated over the full labeled '
                  'window (no test set for a live book)'),
            note='weights unchanged (training depends on train_end only); selection only')
        (run_dir / OUT_NAME).write_text(json.dumps(payload, indent=2), encoding='utf-8')
        rows.append(dict(seed=seed, best=best, window=str(window),
                         val_sharpe=round(sharpe[best], 3),
                         ic_at_best=round(ric[best], 4),
                         ic_at_last=round(ric[n_epochs], 4)))

    print(f'\n=== re-selected {a.base} on validation up to bar {a.valid_end} ===')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
