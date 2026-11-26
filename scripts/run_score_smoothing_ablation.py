"""Train and compare the 4-layer median-Score smoothing arm.

Includes the existing continuous-tail 4-layer arm over both five and eight
selection epochs.  Existing runs are reused; only the new arm is trained.

Usage:
  python scripts/run_score_smoothing_ablation.py
  python scripts/run_score_smoothing_ablation.py --analyze-only
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import run_tail_depth_ablation as pipeline  # noqa: E402

continuous = pipeline.ARMS[1]
pipeline.RESULT_DIR = ROOT / 'outputs/score_smoothing_ablation'
pipeline.ARMS = [
    pipeline.ARMS[0],
    continuous,
    dict(continuous, key='continuous_tail_5epoch',
         label='continuous RankIC+Score, first 5 epochs', max_epoch=5),
    dict(key='score_smoothed', label='4-layer median Score smoothing',
         run='real_hierarchical_580_monopen_continuous_tail_score_smoothed',
         config=ROOT / 'configs/hierarchical_580_monopen_continuous_tail_score_smoothed.yaml',
         train=True),
    dict(key='score_smoothed_uniform_rankic', label='median Score smoothing, uniform RankIC',
         run='real_hierarchical_580_monopen_score_smoothed_uniform_rankic',
         config=ROOT / 'configs/hierarchical_580_monopen_score_smoothed_uniform_rankic.yaml',
         train=True),
]


if __name__ == '__main__':
    pipeline.main()
