"""Evaluate the independent second-week auxiliary score on mature labels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from eval_weekly_architecture import evaluation_dates, fuse_epochs, replay_dates
from r1111_common import newey_west_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, nargs='+', default=[2,3,4])
    args = parser.parse_args()
    scores = pd.read_parquet(args.run/'dev_scores.parquet')
    if 'score_h2' not in scores:
        raise ValueError('missing second-week scores')
    scores['date'] = pd.to_datetime(scores.date)
    h1 = fuse_epochs(scores, args.epochs).rename(columns={'score':'h1'})
    h2 = fuse_epochs(scores[['date','symbol','epoch','score_h2']].rename(
        columns={'score_h2':'score'}), args.epochs).rename(columns={'score':'h2'})
    labels = pd.read_parquet(args.labels)
    labels['date'] = pd.to_datetime(labels.date)
    valid_days = replay_dates(evaluation_dates(args.data))
    frame = h1.merge(h2,on=['date','symbol'],validate='one_to_one').merge(
        labels[['date','symbol','ret','valid','label_available_at']],
        on=['date','symbol'],validate='one_to_one')
    frame = frame[frame.date.isin(valid_days)].copy()
    rows = []
    for day, group in frame.groupby('date',sort=True):
        known = group.dropna(subset=['h1','h2']).sort_values(['h1','symbol'],ascending=[False,True])
        candidate = known.head(100)
        for name, pool in [('all',known),('top100',candidate)]:
            pool = pool[pool.valid & np.isfinite(pool.ret)]
            if len(pool) < 10:
                continue
            rows.append(dict(date=day,pool=name,n=len(pool),
                h1=pool.h1.corr(pool.ret,method='spearman'),
                h2=pool.h2.corr(pool.ret,method='spearman')))
    report = pd.DataFrame(rows).dropna()
    args.out.mkdir(parents=True,exist_ok=False)
    report.to_csv(args.out/'weekly_ic.csv',index=False)
    metrics = {}
    for pool, group in report.groupby('pool'):
        diff = group.h2.to_numpy()-group.h1.to_numpy()
        metrics[pool] = dict(weeks=len(group),h1=float(group.h1.mean()),h2=float(group.h2.mean()),
                             diff=float(diff.mean()),nw5=float(newey_west_t(diff)))
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
