"""Train the lambda=1 frozen-gate arm on the 2014-extended 580 dataset, 3 seeds.

Same recipe as run_seed_confirmation.py; configs differ from the base only in
`seed` (42/43/44) and point at data/sw_580_observed_features_2014 with the
60/20/20 split (train_end 398 / valid_end 530). Runs sequentially on the single
GPU. Skips any run whose metrics.json already says complete.
"""
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.hierarchy_engine import train, write_json

ARMS = [
    ('lambda1_2014_s42', 'configs/hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014.yaml',
     'outputs/real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014'),
    ('lambda1_2014_s43', 'configs/hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s43.yaml',
     'outputs/real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s43'),
    ('lambda1_2014_s44', 'configs/hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s44.yaml',
     'outputs/real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s44'),
]


def main():
    root = Path('outputs/seed_confirmation_2014')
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
                                 best_epoch=result['best_epoch'],
                                 selection_value=result['selection_value']))
                continue
        cfg = yaml.safe_load(Path(config).read_text(encoding='utf-8'))
        result = train(cfg, out)
        rows.append(dict(arm=key, run=out.name, skipped=False, seed=cfg['seed'],
                         best_epoch=result['best_epoch'],
                         selection_value=result['selection_value']))
        write_json(root / 'progress.json',
                   dict(status='trained', current=key, completed=rows))
    write_json(root / 'progress.json', dict(status='complete', rows=rows))
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()
