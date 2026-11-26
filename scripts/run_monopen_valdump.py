"""Retrain the monopen recipe (15 epochs, seed 42) with per-epoch validation
predictions dumped (val_scores.parquet) for sub-window selection studies.
Identical config to monopen_ep; the only delta is the engine's new val dump.

Run:  python scripts/run_monopen_valdump.py
"""
import json, sys
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.hierarchy_engine import train

CONFIG = 'configs/hierarchical_580_path30_2004_train0418_val1821_monopen_ep.yaml'
RUN = 'outputs/real_hierarchical_580_path30_2004_train0418_val1821_monopen_valdump'

def main():
    out = Path(RUN)
    if (out / 'metrics.json').exists():
        r = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
        if r.get('status') == 'complete':
            print('already complete:', out); return
    cfg = yaml.safe_load(Path(CONFIG).read_text(encoding='utf-8'))
    # 部署基准 monopen_ep_e8 用的是同一条训练轨迹的前 8 个 epoch（学习率恒定、
    # 无调度器、每 epoch 采样只依赖 seed+epoch），所以这里只跑 8 个 epoch 即可
    # 拿到与基准逐位对应的 per-epoch 验证分数。
    cfg['epochs'] = 8
    result = train(cfg, out)
    print(json.dumps({k: result.get(k) for k in ['status', 'best_epoch', 'selection_value']}))

if __name__ == '__main__':
    main()
