"""Ablate pre-pool stock features and return-gap loss on frozen encoders."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from attention_followup import OUT as FOLLOWUP, LegPool, compare, replay
from directional_2018_experiment import groups_for, select_model
from directional_three_seed import SEEDS, cache_path, standard_scores, stock_inputs
from r1111_common import perf_summary, write_json

OUT = FOLLOWUP / 'leg_pool_ablation'
ARMS = ('mean_bce', 'stock_gelu', 'leg_std', 'gap_mse', 'gap_huber')


class DispersionPool(LegPool):
    def __init__(self):
        super().__init__(False)
        self.dispersion = nn.Linear(32, 32, bias=False)
        nn.init.zeros_(self.dispersion.weight)

    def pool(self, h):
        dispersion = torch.stack((h[:, :40].std(1, correction=0),
                                  h[:, 40:].std(1, correction=0)), dim=1)
        return super().pool(h) + self.dispersion(dispersion)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    scores = []
    for seed in SEEDS:
        with np.load(cache_path(seed)) as cache:
            if seed == 42:
                data = {key: cache[key] for key in cache.files if key != 'z'}
            else:
                for key in ('dates', 'symbols', 'available', 'valid', 'y'):
                    assert np.array_equal(data[key], cache[key], equal_nan=key == 'y'), (seed, key)
            scores.append(standard_scores(cache['score'], data['available']))
    data['score'] = np.mean(scores, axis=0)
    dates = pd.to_datetime(data['dates'])
    baskets = [(long[:40], short[:10]) for long, short in groups_for(data, dates)]
    first_val = dates.searchsorted('2018-01-05')
    first_test = dates.searchsorted('2021-01-08')
    complete = np.zeros(len(dates), dtype=bool)
    gaps = np.full(len(dates), np.nan, dtype=np.float32)
    for t, (long, short) in enumerate(baskets):
        if len(long) != 40 or len(short) != 10 or not data['valid'][t].any():
            continue
        ids = np.r_[long, short]
        y = data['y'][t, ids]
        valid = data['valid'][t, ids] & np.isfinite(y)
        r = np.expm1(np.where(valid, y, 0))
        gaps[t] = (r[:40].mean() + r[40:].mean() + .08/52) * 1e4
        complete[t] = valid.all()
    indices = np.arange(len(dates))
    train = indices[(indices < first_val - 2) & complete]
    val = indices[(indices >= first_val) & (indices < first_test - 2) & np.isfinite(gaps)]
    val_labels = val[complete[val]]
    test = indices[(indices >= first_test) & np.isfinite(gaps)]
    assert (len(train), len(val_labels), len(val), len(test)) == (473, 123, 133, 283)
    scale = float(gaps[train].std())
    prediction = {arm: [] for arm in ARMS}
    selections = []
    for seed in SEEDS:
        with np.load(cache_path(seed)) as cache:
            z = cache['z']
        x = {t: stock_inputs(z, t, baskets[t])[2] for t in np.r_[train, val, test]}
        del z
        tr = np.stack([x[t] for t in train])
        mu, sd = tr.reshape(-1, 129).mean(0), tr.reshape(-1, 129).std(0) + 1e-6
        tx = torch.from_numpy((tr - mu) / sd)
        vx = torch.from_numpy((np.stack([x[t] for t in val_labels]) - mu) / sd)
        evaluation = np.r_[val, test]
        ex = torch.from_numpy((np.stack([x[t] for t in evaluation]) - mu) / sd)
        for arm in ARMS:
            torch.manual_seed(seed)
            net = DispersionPool() if arm == 'leg_std' else LegPool(False)
            if arm == 'stock_gelu':
                net.proj = nn.Sequential(net.proj, nn.GELU())
            loss = {'gap_mse': nn.MSELoss, 'gap_huber': nn.HuberLoss}.get(arm)
            if arm == 'mean_bce':
                saved = torch.load(FOLLOWUP / f'mean_pool_s{seed}.pt', map_location='cpu', weights_only=True)
                assert np.array_equal(mu, saved['mean'].numpy()) and np.array_equal(sd, saved['std'].numpy())
                net.load_state_dict(saved['model'])
                net.eval()
            else:
                labels = (gaps > 0).astype(np.float32) if loss is None else gaps / scale
                net, step, val_loss = select_model(net, tx, torch.from_numpy(labels[train]),
                    vx, torch.from_numpy(labels[val_labels]), regression_loss=None if loss is None else loss())
                selections.append(dict(seed=seed, arm=arm, step=step, val_loss=val_loss))
                torch.save(dict(model=net.state_dict(), mean=torch.from_numpy(mu), std=torch.from_numpy(sd),
                                scale=scale if loss is not None else 1.), OUT / f'{arm}_s{seed}.pt')
                print(selections[-1], flush=True)
            with torch.inference_mode():
                prediction[arm].append(net(ex).numpy().ravel() * (scale if loss is not None else 1.))

    frames = []
    report = dict(training_weeks=len(train), validation_label_weeks=len(val_labels),
                  gap_scale_bps=scale, selections=selections, arms={})
    for split, ix, sl in [('val', val, slice(0, len(val))), ('test', test, slice(len(val), None))]:
        curves = {}
        for arm, parts in prediction.items():
            score = np.mean(parts, axis=0)[sl]
            frame = replay(data, dates, baskets, ix, np.where(score > 0, .7, .4), arm)
            curves[arm] = frame
            frames.append(frame.assign(split=split, score=score))
            valid = complete[ix]
            stats = dict(**perf_summary(frame.net), accuracy=float(((score > 0) == (gaps[ix] > 0))[valid].mean()),
                         long_weeks=int((score > 0).sum()), turnover=float(frame.turnover.mean()))
            if arm.startswith('gap_'):
                stats['mae_bps'] = float(np.mean(np.abs(score[valid] - gaps[ix][valid])))
                stats['gap_corr'] = float(np.corrcoef(score[valid], gaps[ix][valid])[0, 1])
            report['arms'][f'{split}_{arm}'] = stats
        for arm in ARMS[1:]:
            report['arms'][f'{split}_{arm}']['vs_mean_bce'] = compare(curves[arm], curves['mean_bce'])
    weekly = pd.concat(frames, ignore_index=True)
    previous = pd.read_csv(FOLLOWUP / 'fixed_tilt_comparison.csv', parse_dates=['date'])
    expected = previous[(previous.arm == 'mean_pool') & (previous.positive_long == .7)]
    control = weekly[weekly.arm == 'mean_bce'].merge(expected, on=['split', 'date'], validate='one_to_one')
    assert len(control) == len(val) + len(test) and np.allclose(control.net_x, control.net_y)
    weekly.to_csv(OUT / 'weekly.csv', index=False)
    write_json(OUT / 'report.json', report)
    print(OUT, flush=True)


if __name__ == '__main__':
    main()
