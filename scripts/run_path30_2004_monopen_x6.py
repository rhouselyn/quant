"""Train the monopen_x6 arm: the monopen recipe (Friday features, Monday-open
execution, 30 features, seed 42) plus the six probe-selected daily-path
factors.  The matched 30-feature control is ``monopen_ep`` (same recipe,
``save_epoch_scores`` only difference), trained under the identical split.

Run:  python scripts/run_path30_2004_monopen_x6.py
"""
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.hierarchy_engine import train

CONFIG = 'configs/hierarchical_580_path30_2004_train0418_val1821_monopen_x6.yaml'
RUN = 'outputs/real_hierarchical_580_path30_2004_train0418_val1821_monopen_x6'


def main():
    out = Path(RUN)
    if (out / 'metrics.json').exists():
        result = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
        if result.get('status') == 'complete':
            print('already complete:', out)
            return
    cfg = yaml.safe_load(Path(CONFIG).read_text(encoding='utf-8'))
    result = train(cfg, out)
    print(json.dumps({k: result.get(k) for k in
                      ['status', 'best_epoch', 'selection_value']}, indent=2))


if __name__ == '__main__':
    main()
