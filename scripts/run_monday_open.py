"""Train the path30 arm with Monday-open execution (open-to-open labels).

Same 2004-extended 580 dataset and splits as run_path30_2004.py (train_end=731,
valid_end=888), 15 epochs.  Labels are log(open[t+2]/open[t+1]): features sit at
Friday close t, the book is bought at next week's open and sold at the following
week's open.  Limit-down or missing exit opens fall back to that week's close,
and entries that are unfillable at the open (suspended or gapping to limit-up)
are excluded from the Top-N book and the investable benchmark.

Run:  python scripts/run_monday_open.py
"""
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.hierarchy_engine import train

CONFIG = 'configs/hierarchical_580_path30_2004_train0418_val1821_monopen.yaml'
RUN = 'outputs/real_hierarchical_580_path30_2004_train0418_val1821_monopen'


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
