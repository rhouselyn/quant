"""Compare validation-selected stock encoders with identical long-short execution."""
from pathlib import Path
import numpy as np
import pandas as pd
from directional_2018_experiment import extract, groups_for
from directional_three_seed import SEEDS, cache_path, standard_scores
from attention_followup import replay, compare
from r1111_common import perf_summary, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/research_stock_freeze_comparison'
OUT.mkdir(parents=True, exist_ok=True)
REFERENCE = ROOT / 'outputs/directional_2018/three_seed/followup/context_ablation_full_val/portfolio_weekly.csv'
reference = pd.read_csv(REFERENCE, parse_dates=['date'])
reference = reference[reference.arm == 'mean_bce']
frames = []
for arm in ('original', 'freeze_input_linear', 'slow_first_block'):
    scores = []
    for seed in SEEDS:
        if arm == 'original':
            cache_file = cache_path(seed)
        else:
            cache_file = OUT / f'{arm}_s{seed}.npz'
            if not cache_file.exists():
                extract(ROOT / f'outputs/research_stock_{arm}_s{seed}', cache_file)
        with np.load(cache_file) as cache:
            if not scores:
                data = {key: cache[key] for key in cache.files if key != 'z'}
            else:
                assert np.array_equal(data['dates'], cache['dates'])
                assert np.array_equal(data['symbols'], cache['symbols'])
            scores.append(standard_scores(cache['score'], data['available']))
    data['score'] = np.mean(scores, axis=0)
    dates = pd.to_datetime(data['dates'])
    baskets = [(l[:40], s[:10]) for l, s in groups_for(data, dates)]
    for split in ('val', 'test'):
        target_dates = reference.loc[reference.split == split, 'date']
        indices = dates.get_indexer(target_dates)
        assert (indices >= 0).all()
        assert all(len(baskets[t][0]) == 40 and len(baskets[t][1]) == 10 for t in indices)
        for long_share in (.5, .8):
            frame = replay(data, dates, baskets, indices, np.full(len(indices), long_share), arm)
            frames.append(frame.assign(split=split, allocation=long_share))
weekly = pd.concat(frames, ignore_index=True)
weekly.to_csv(OUT / 'weekly.csv', index=False)
report = {}
for (arm, split, allocation), frame in weekly.groupby(['arm', 'split', 'allocation']):
    base = weekly[(weekly.arm == 'original') & (weekly.split == split) & (weekly.allocation == allocation)]
    assert frame.date.tolist() == base.date.tolist()
    paired = compare(frame, base)
    if not np.isfinite(paired['nw_t']):
        paired['nw_t'] = None
    report[f'{arm}_{split}_{allocation}'] = dict(**perf_summary(frame.net), vs_original=paired)
write_json(OUT / 'report.json', report)
print(report, flush=True)
