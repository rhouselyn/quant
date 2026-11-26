"""Quick 2-week-target arm: same architecture/data, target = log(close[t+2]/close[t]).

Run: python scripts/run_h2_quick.py
"""
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.hierarchy_engine import train

CONFIG = 'configs/hierarchical_580_path30_2004_h2_quick.yaml'
RUN = 'outputs/real_hierarchical_580_path30_2004_h2_quick'


def main():
    out = Path(RUN)
    cfg = yaml.safe_load(Path(CONFIG).read_text(encoding='utf-8'))
    result = train(cfg, out)
    print(json.dumps({k: result.get(k) for k in
                      ['status', 'best_epoch', 'selection_value']}, indent=2))


if __name__ == '__main__':
    main()
