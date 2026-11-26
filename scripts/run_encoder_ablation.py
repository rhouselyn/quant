"""Encoder A/B: mamba2 temporal tower vs Qwen-style gated attention tower.

Both arms share the lambda=1 frozen-gate 2014 recipe and differ only in
`temporal_encoder` (and 10 epochs instead of 15 for a quick comparison).
Runs sequentially on the single GPU. Skips any run whose metrics.json already
says complete.
"""
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.hierarchy_engine import train, write_json

ARMS = [
    ('mamba_10ep_s42', 'configs/ab_encoder_mamba_10ep_2014.yaml',
     'outputs/encoder_ablation/mamba_10ep_s42'),
    ('attn_10ep_s42', 'configs/ab_encoder_attn_10ep_2014.yaml',
     'outputs/encoder_ablation/attn_10ep_s42'),
]


def main():
    root = Path('outputs/encoder_ablation')
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, config, run in ARMS:
        out = Path(run)
        write_json(root / 'progress.json',
                   dict(status='training', current=key, completed=rows))
        if (out / 'metrics.json').exists():
            result = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
            if result.get('status') == 'complete':
                rows.append(dict(arm=key, run=out.name, skipped=True,
                                 best_epoch=result.get('best_epoch'),
                                 selection_value=result.get('selection_value')))
                print(f'[skip] {key} already complete', flush=True)
                continue
        cfg = yaml.safe_load(Path(config).read_text(encoding='utf-8'))
        print(f'[run ] {key} encoder={cfg.get("temporal_encoder", "mamba2")}', flush=True)
        result = train(cfg, out)
        rows.append(dict(arm=key, run=out.name, skipped=False,
                         best_epoch=result['best_epoch'],
                         selection_value=result['selection_value']))
    write_json(root / 'progress.json', dict(status='complete', completed=rows))
    print('[done] encoder A/B finished', flush=True)


if __name__ == '__main__':
    main()
