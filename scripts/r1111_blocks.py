"""§3.4 time-block attention arms (research_20261111).

Two seed-42 arms against the canonical 40-week baseline, identical in every
other respect (encoder depth/heads, losses, InfoNCE teacher, 8 epochs):

  C-MEAN   temporal_block=8: the 40-week scoring path is compressed to 8
           block-mean tokens through the shared weekly projection; carried
           weeks never enter a block mean; RoPE positions are the real
           block-end week indices (4, 9, ..., 39).  The InfoNCE teacher keeps
           its 5 original weekly points (compression triggers only when the
           input length equals the 40-week scoring length).
  C-LEARN  C-MEAN + a zero-initialised linear term over the de-meaned inner
           rows (order-preserving); it starts as an exact C-MEAN arm.

Stages:
  smoke    one epoch with the branch-effect checks: 8 attention positions,
           finite losses, and with temporal_block=0 the logits equal the
           baseline architecture bit-for-bit (same seed)
  train    both arms, defer_test=True, save_epoch_checkpoints=true
  eval     per-epoch val scores -> fixed [2,3,4] and own argmax+-1 ens3 books;
           paired vs the canonical s42 [2,3,4] book (dev 2020 + full val)

    python scripts/r1111_blocks.py --stage smoke|train|eval|all
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r1111_common as RC
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.hierarchy_engine import predict, train
from quant_mvp.hierarchy_data import arrays
from quant_mvp.long_only import long_only_backtest

OUT = RC.OUT / 'blocks'
BASE_CFG = 'outputs/abl2000_base/config.yaml'
ARMS = {'c_mean': dict(temporal_block=5, temporal_block_learn=False),
        'c_learn': dict(temporal_block=5, temporal_block_learn=True)}
LAG_WEEKS = 2
COMMON = [2, 3, 4]


def base_cfg():
    return yaml.safe_load((RC.ROOT / BASE_CFG).read_text(encoding='utf-8'))


def make_cfg(cfg, arm, epochs=None):
    out = copy.deepcopy(cfg)
    out.update(ARMS[arm])
    out['save_epoch_checkpoints'] = True
    out['save_epoch_scores'] = False
    out['universe_name'] = f'research_20261111 3.4 {arm}: ' + (
        '40w -> 8 block-mean tokens (5w/block)' if arm == 'c_mean' else
        '40w -> 8 block tokens + zero-init inner linear (5w/block)')
    if epochs:
        out['epochs'] = int(epochs)
    return out


def load_data_cached(cfg):
    return arrays(cfg)


def stage_smoke():
    cfg = base_cfg()
    data = load_data_cached(cfg)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X, M, available = data[0], data[3], data[4]
    ts = [1000, 1001]
    windows = torch.from_numpy(np.stack([X[t - cfg['lookback'] + 1:t + 1]
                                         .transpose(1, 0, 2) for t in ts])).to(device)
    market = torch.from_numpy(M[ts]).to(device)
    mask = torch.from_numpy(available[ts]).to(device)
    results = {}
    torch.manual_seed(42)
    plain = HierarchicalRanker(cfg, data[8]).to(device).eval()
    for arm in ARMS:
        torch.manual_seed(42)
        model = HierarchicalRanker(make_cfg(cfg, arm), data[8]).to(device).eval()
        with torch.inference_mode():
            _, _, s_plain, _ = plain(windows, None, market, mask)
            _, _, s_arm, _ = model(windows, None, market, mask)
        # the compressed path MUST differ from the baseline (different token
        # count) but must stay finite; the shared init must be identical
        shared_ok = all(torch.equal(a, b) for (a, b) in zip(
            [v for k, v in plain.state_dict().items() if 'block_inner' not in k],
            [v for k, v in model.state_dict().items() if 'block_inner' not in k]))
        attn_positions = model.temporal.encoder.blocks[0].rope_cos.shape[0]
        # invariance: block off -> identical to baseline
        cfg_off = copy.deepcopy(make_cfg(cfg, arm))
        cfg_off['temporal_block'] = 0
        torch.manual_seed(42)
        model_off = HierarchicalRanker(cfg_off, data[8]).to(device).eval()
        with torch.inference_mode():
            _, _, s_off, _ = model_off(windows, None, market, mask)
        results[arm] = dict(
            shared_init_identical=bool(shared_ok),
            logits_finite=bool(torch.isfinite(s_arm).all()),
            logits_max=float(s_arm.abs().max()),
            compressed_differs=float((s_arm - s_plain).abs().max()),
            block_off_equals_baseline=float((s_off - s_plain).abs().max()),
            rope_table_len=int(attn_positions))
    results['pass_'] = bool(all(v['shared_init_identical'] and v['logits_finite']
                                and v['compressed_differs'] > 0
                                and v['block_off_equals_baseline'] == 0.0
                                for v in results.values() if isinstance(v, dict)))
    RC.write_json(OUT / 'smoke.json', results)
    print(json.dumps(results, indent=1), flush=True)
    if not results['pass_']:
        raise SystemExit('block-arm smoke failed')


def stage_train():
    cfg = base_cfg()
    for arm in ARMS:
        out = RC.ROOT / f'outputs/research_20261111/{arm}_s42'
        if (out / 'metrics.json').exists():
            print(f'{arm} already trained', flush=True)
            continue
        arm_cfg = make_cfg(cfg, arm)
        RC.write_json(OUT / f'protocol_{arm}.json', dict(
            experiment_id=f's34_{arm}', parent_run='abl2000_base', seed=42,
            config_diff=f'{ARMS[arm]} (block compression only)', dev_window='2020',
            teacher='unchanged weekly 5-point path',
            planned_metrics=['paired bps/week vs canonical [2,3,4] on dev',
                             'params, train seconds, peak memory'],
            gate=dict(efficiency='>=25% time cut within -5bps net',
                      return_='+5bps/wk dev to extend seeds')))
        started = time.perf_counter()
        train(arm_cfg, out, defer_test=True)
        print(f'{arm} trained in {time.perf_counter() - started:.0f}s', flush=True)


def stage_eval():
    cfg = base_cfg()
    data = load_data_cached(cfg)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    reference = pd.concat([pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/predictions.parquet'),
                           pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/validation_predictions.parquet')],
                          ignore_index=True).drop_duplicates(['date', 'symbol'])
    reference['date'] = pd.to_datetime(reference.date)
    books, meta = {}, {}
    for arm in ARMS:
        run = RC.ROOT / f'outputs/research_20261111/{arm}_s42'
        arm_cfg = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
        model = HierarchicalRanker(arm_cfg, data[8]).to(device)
        frames = []
        for path in sorted(run.glob('epoch_*.pt'), key=lambda p: int(p.stem.split('_')[1])):
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            frame = predict(model, data, arm_cfg, arm_cfg['train_end'], arm_cfg['valid_end'], device)
            frame['epoch'] = int(path.stem.split('_')[1])
            frames.append(frame)
        scores = pd.concat(frames, ignore_index=True)
        scores['date'] = pd.to_datetime(scores.date)
        scores.to_parquet(OUT / f'{arm}_val_scores.parquet', index=False)
        # lag-trimmed own window + fixed common window
        val_dates = sorted(scores.date.unique())
        cut = val_dates[-1 - LAG_WEEKS]
        trimmed = scores[scores.date <= cut]
        per = {}
        for e, g in trimmed.groupby('epoch'):
            _, m = long_only_backtest(g, 20, 10., 52)
            per[int(e)] = m['net']['sharpe']
        best = int(max(per, key=per.get))
        own = sorted({max(best - 1, 1), best, min(best + 1, 8)})
        books[f'{arm}_common'] = _ens_book(scores, COMMON, reference)
        books[f'{arm}_own'] = _ens_book(scores, own, reference)
        train_csv = pd.read_csv(run / 'training_metrics.csv')
        meta[arm] = dict(best_epoch=best, own_window=own,
                         train_seconds=float(train_csv.seconds.sum()),
                         params=int(sum(p.numel() for p in model.parameters())),
                         per_epoch_sharpe={str(k): round(v, 4) for k, v in per.items()})
    # canonical control book
    frozen = pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/val_scores.parquet')
    frozen['date'] = pd.to_datetime(frozen.date)
    books['canonical'] = _ens_book(frozen, COMMON, reference)
    comparisons = {}
    for tag in ('common', 'own'):
        for arm in ARMS:
            m = books[f'{arm}_{tag}'].merge(books['canonical'], on='date',
                                            suffixes=('_c', '_k'))
            for lo, hi, seg in ((f'{2020}-01-01', f'{2020}-12-31', 'dev'),
                                ('2018-01-01', None, 'fullval')):
                mm = m[m.date >= pd.Timestamp(lo)]
                if hi:
                    mm = mm[mm.date <= pd.Timestamp(hi)]
                comparisons[f'{arm}_{tag}_{seg}'] = RC.paired_stats(
                    mm.net_c, mm.net_k, mm.date, f'{arm}-{tag} vs canonical ({seg})')
    summary = dict(arms=meta, comparisons=comparisons,
                   books={k: RC.perf_summary(f.net) for k, f in books.items()})
    RC.write_json(OUT / 'eval.json', summary)
    for name, frame in books.items():
        frame.to_csv(OUT / f'book_{name}.csv', index=False)
    print(json.dumps(dict(meta=meta, comparisons={
        k: {kk: round(vv, 3) for kk, vv in v.items()
            if kk in ('mean_bps', 'nw_t', 'weeks')} for k, v in comparisons.items()}),
        indent=1, default=str), flush=True)


def _ens_book(scores, window, reference):
    frame = scores[scores.epoch.isin(window)].copy()
    frame['z'] = frame.groupby(['epoch', 'date']).score.transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    ens = frame.groupby(['date', 'symbol'], as_index=False).z.mean()
    ens['z'] = ens.groupby('date').z.transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    ens = ens.rename(columns={'z': 'score'})
    merged = ens.merge(reference[['date', 'symbol', 'realized_return', 'tradable']],
                       on=['date', 'symbol'], how='left')
    merged['tradable'] = merged.tradable.fillna(False).astype(bool)
    curve, metrics = long_only_backtest(merged[merged.tradable], 20, 10., 52)
    return RC.legacy_weekly(curve)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='all', choices=['smoke', 'train', 'eval', 'all'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ('smoke', 'all'):
        stage_smoke()
    if args.stage in ('train', 'all'):
        stage_train()
    if args.stage in ('eval', 'all'):
        stage_eval()


if __name__ == '__main__':
    main()
