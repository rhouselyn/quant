"""Train the path30 arm on the 2004-extended 580 dataset with a MONDAY anchor.

Identical recipe to ``run_path30_2004.py`` (single seed 42, 15 epochs); the only
change is the cache: W-MON bars, i.e. score Monday's close and hold until the
next Monday close.  Splits: train 2004-01-05 .. 2017-12-25 (train_end=731),
validation 2018-01-01 .. 2021-01-04 (valid_end=888), test 2021-01-11 .. 2026-10-19.

Run:  python scripts/run_path30_2004_mon.py
"""
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.hierarchy_engine import train, write_json

CONFIG = 'configs/hierarchical_580_path30_2004_mon_train0418_val1821.yaml'
RUN = 'outputs/real_hierarchical_580_path30_2004_mon_train0418_val1821'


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
