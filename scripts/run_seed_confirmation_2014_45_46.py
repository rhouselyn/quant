"""Train two additional seeds (45, 46) on the 2014-extended dataset."""
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.hierarchy_engine import train, write_json

ARMS = [
    ('lambda1_2014_s45', 'configs/hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s45.yaml',
     'outputs/real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s45'),
    ('lambda1_2014_s46', 'configs/hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s46.yaml',
     'outputs/real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s46'),
]


def main():
    root = Path('outputs/seed_confirmation_2014_45_46')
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
