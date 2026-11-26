from pathlib import Path
import sys, yaml
sys.path.insert(0, 'src')
from quant_mvp.hierarchy_engine import train
cfg0 = yaml.safe_load(Path('outputs/abl2000_base/config.yaml').read_text(encoding='utf-8'))
for stage in ('freeze_input_linear', 'slow_first_block'):
    for seed in (42, 43, 44):
        cfg = dict(cfg0, research_stage=stage, seed=seed, save_epoch_scores=False)
        path = Path('outputs') / f'research_stock_{stage}_s{seed}'
        train(cfg, path, defer_test=True)
