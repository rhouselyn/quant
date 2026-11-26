"""Export frozen validation representations for the time-forward ranker."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=['validation','history'], default='validation')
    args = parser.parse_args()
    cfg = yaml.safe_load((args.run / 'config.yaml').read_text(encoding='utf-8'))
    if args.phase == 'history':
        data_dir = ROOT/'data/sw_580_observed_features_2000_fri_path30'
        cfg.update(cache_path=str(data_dir/'weekly.parquet'), market_path=str(data_dir/'market_features.csv'),
                   universe_path=str(data_dir/'universe.csv'))
    data = arrays(cfg)
    dates, symbols = pd.DatetimeIndex(data[6]), np.asarray(data[7])
    device = torch.device('cuda')
    model = HierarchicalRanker(cfg, data[8]).to(device).eval()
    model.load_state_dict(torch.load(args.run / f'epoch_{args.epoch}.pt',
                                     map_location=device, weights_only=True), strict=True)
    rows = []
    with torch.no_grad():
        start = cfg['train_end'] if args.phase == 'validation' else 1096
        end = cfg['valid_end'] if args.phase == 'validation' else len(dates)-2
        for t in range(start, end):
            _, z, score, _ = model(*make_batch(data, [t], cfg, device))
            keep = data[4][t]
            vectors = z[0].cpu().numpy()[keep]
            rows.append(pd.DataFrame(dict(date=dates[t], symbol=symbols[keep],
                score=score[0].cpu().numpy()[keep], embedding=list(vectors),
                target=data[1][t][keep], valid=data[2][t][keep],
                label_available_at=dates[t + 2])))
    result = pd.concat(rows, ignore_index=True)
    old_path = (args.run/'dev_scores.parquet' if args.phase == 'validation' else
                ROOT/'outputs/weekly_architecture_v1/eval/history_B0_s42/history_scores.parquet')
    old = pd.read_parquet(old_path)
    old = old[old.epoch.eq(args.epoch)].copy()
    old['date'] = pd.to_datetime(old.date)
    check = result.merge(old, on=['date', 'symbol'], validate='one_to_one', suffixes=('', '_old'))
    if len(check) != len(result) or not np.allclose(check.score, check.score_old, rtol=1e-4, atol=2e-5):
        raise ValueError('frozen representation scores disagree with prior export')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    result.to_parquet(args.out, index=False)
    print(f'{len(result)} stock-weeks -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
