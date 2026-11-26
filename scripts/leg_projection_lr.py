"""Compare projection-only learning-rate reduction or sweep hard-freeze timing."""
import argparse

import numpy as np
import pandas as pd
import torch

from attention_context_ablation import OUT as CONTROL, fit_portfolio
from attention_followup import compare, replay
from directional_2018_experiment import groups_for
from directional_three_seed import SEEDS, cache_path, standard_scores, stock_inputs
from r1111_common import perf_summary, write_json


def main(freeze_sweep=False):
    out = CONTROL / ('projection_freeze_sweep' if freeze_sweep else 'projection_lr')
    out.mkdir(parents=True, exist_ok=True)
    schedules = {f'freeze_{step}': ('freeze_projection', step) for step in (0, 2, 5, 10, 20, 40, 60)}
    if not freeze_sweep:
        schedules = {'slow_projection': ('slow_projection', 10)}
    torch.set_num_threads(4)
    stock_scores = []
    for seed in SEEDS:
        with np.load(cache_path(seed)) as cache:
            if seed == 42:
                data = {key: cache[key] for key in cache.files if key != 'z'}
            stock_scores.append(standard_scores(cache['score'], data['available']))
    data['score'] = np.mean(stock_scores, axis=0)
    dates = pd.to_datetime(data['dates'])
    baskets = [(l[:40], s[:10]) for l, s in groups_for(data, dates)]
    reference = pd.read_csv(CONTROL / 'portfolio_weekly.csv', parse_dates=['date'], float_precision='round_trip')
    control = reference[reference.arm == 'mean_bce']
    evaluation = dates.get_indexer(control.date)
    assert (evaluation >= 0).all()
    complete = np.zeros(len(dates), dtype=bool)
    gaps = np.full(len(dates), np.nan, dtype=np.float32)
    for t, (long, short) in enumerate(baskets):
        if len(long) != 40 or len(short) != 10:
            continue
        ids = np.r_[long, short]
        valid = data['valid'][t, ids] & np.isfinite(data['y'][t, ids])
        complete[t] = valid.all()
        r = np.expm1(np.where(valid, data['y'][t, ids], 0))
        gaps[t] = r[:40].mean() + r[40:].mean() + .08 / 52
    train = np.flatnonzero(complete & (np.arange(len(dates)) < dates.searchsorted('2018-01-05')-2))
    val = evaluation[(control.split == 'val').to_numpy() & complete[evaluation]]
    assert (len(train), len(val), len(evaluation)) == (473, 123, 416)
    estimates, rows, traces = {name: [] for name in schedules}, [], []
    for seed in SEEDS:
        with np.load(cache_path(seed)) as cache:
            z = cache['z']
        x = np.zeros((len(dates), 50, 129), dtype=np.float32)
        for t in np.r_[train, evaluation]:
            x[t] = stock_inputs(z, t, baskets[t])[2]
        for name, (arm, step) in schedules.items():
            checkpoint_dir = out / name if freeze_sweep else out
            checkpoint_dir.mkdir(exist_ok=True)
            pred, selected, trace = fit_portfolio(x, gaps, train, val, evaluation, seed,
                                                  arms=(arm,), out=checkpoint_dir, freeze_step=step)
            estimates[name].append(pred[arm][:, 0])
            rows.extend(dict(row, arm=name, freeze_step=step) for row in selected)
            traces.extend(dict(row, arm=name, freeze_step=step) for row in trace)
    trace = pd.DataFrame(traces)
    base_trace = pd.read_csv(CONTROL / 'learning_curves.csv')
    before = trace[trace.step <= trace.freeze_step].merge(base_trace[base_trace.arm == 'mean_bce'],
                                                         on=['seed', 'step'], validate='many_to_one')
    assert len(before) == len(SEEDS) * sum(step for _, step in schedules.values())
    assert np.allclose(before.val_loss_x, before.val_loss_y)
    if freeze_sweep:
        original = base_trace[base_trace.arm == 'freeze_projection']
        repeated = trace[trace.arm == 'freeze_10'].merge(original, on=['seed', 'step'], validate='one_to_one')
        assert len(repeated) == len(SEEDS) * 100 and np.allclose(repeated.val_loss_x, repeated.val_loss_y)
    scores = {name: np.mean(predictions, axis=0) for name, predictions in estimates.items()}
    reports, frames = {}, []
    for split in ('val', 'test'):
        mask = (control.split == split).to_numpy()
        refs = reference[reference.split == split]
        joint = refs[refs.arm == 'mean_bce']
        frozen = refs[refs.arm == 'freeze_projection']
        results = {}
        for name, score in scores.items():
            frame = replay(data, dates, baskets, evaluation[mask], np.where(score[mask] > 0, .7, .4), name)
            assert frame.date.tolist() == joint.date.tolist() == frozen.date.tolist()
            if freeze_sweep and all(not row['after_freeze'] for row in rows if row['arm'] == name):
                assert np.array_equal(frame.net.to_numpy(), joint.net.to_numpy())
            paired = {key: compare(frame, ref) for key, ref in (('vs_joint', joint), ('vs_freeze', frozen))}
            for stats in paired.values():
                if not np.isfinite(stats['nw_t']):
                    stats['nw_t'] = None
            results[name] = dict(**perf_summary(frame.net), **paired)
            frames.append(frame.assign(split=split, score=score[mask]))
        if split == 'val' and freeze_sweep:
            validation_sharpe = {name: stats['sharpe'] for name, stats in results.items()}
            validation_sharpe['mean_bce'] = perf_summary(joint.net)['sharpe']
            selected_schedule = max(validation_sharpe, key=validation_sharpe.get)
            write_json(out / 'selection.json', dict(selected_schedule=selected_schedule, validation_sharpe=validation_sharpe))
        reports[split] = results if freeze_sweep else results['slow_projection']
        print(split, {name: round(stats['sharpe'], 4) for name, stats in results.items()}, flush=True)
    pd.concat(frames, ignore_index=True).to_csv(out / 'weekly.csv', index=False)
    trace.to_csv(out / 'learning_curves.csv', index=False)
    write_json(out / 'report.json', dict(checkpoints=rows, performance=reports))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-sweep', action='store_true')
    main(parser.parse_args().freeze_sweep)
