"""Compare the two traded legs without the old training targets or a validation selector."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import direct_pair as head
import hybrid_portfolio as book
import legacy_training_check as base
import replacement_trial as trial
import run_brier_switch as prior
from hybrid_persistent import ROOT, O, P6, OUT, publish, read, save, sha

PROTOCOL = ROOT/'docs/research_20261214_direct_legs_protocol.md'
TRAIN = O/'rolling_short_v1/a001'
SOURCE = O/'source_replay_v1/a002'
PRICE = P6/'P6_MUON_SQRELU/seed42/oof_source.parquet'
CUT = pd.Timestamp('2018-01-01', tz='Asia/Shanghai')
SEEDS = (42, 43, 44)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def representation(s):
    return O/'directional_2018'/('features.npz' if s == 42 else f'features_s{s}.npz')


def inputs():
    files = prior.fixed.inputs()
    for root, key in [(TRAIN, '20261213_rolling_short'), (SOURCE, '20261214_source_replay')]:
        archived = ROOT/'docs/evidence'/key
        hashes = read(archived/'archive.json')
        for name in ('summary.json', 'manifest.json'):
            assert sha(root/name) == hashes[name] == sha(archived/name)
            files += [root/name, archived/name]
        files.extend([archived/'archive.json', ROOT/f'docs/research_{key}_results.md'])
    files += book.locked(TRAIN/'manifest.json', PRICE)
    files += book.locked(TRAIN/'summary.json', TRAIN/'orders.parquet', TRAIN/'availability.parquet')
    files += book.locked(SOURCE/'manifest.json', *[representation(s) for s in SEEDS])
    return files + [ROOT/'tests/test_direct_pair.py', ROOT/'docs/research_20261214_matched_loss_results.md']


def universe():
    p = pd.read_parquet(TRAIN/'orders.parquet')
    rows = pd.concat([p.loc[p.is_long, book.KEY].assign(side=1),
                      p.loc[p.chosen, book.KEY].assign(side=-1)], ignore_index=True)
    assert not rows.duplicated(book.KEY + ['side']).any()
    return rows


def supervise(rows, panel):
    if not panel.label_available_at.dt.tz:
        raise ValueError('availability must carry a timezone')
    visible = panel.loc[panel.label_available_at.lt(CUT) & np.isfinite(panel.encoder_score)]
    data = rows.merge(visible, on=book.KEY, how='left', validate='many_to_one')
    l = data[data.side.eq(1)].groupby('date').long_r
    s = data[data.side.eq(-1)].groupby('date').short_r
    count = visible.groupby('date').long_r.count()
    eligible = (l.count() >= 16) & (s.count() >= 8) & (count.reindex(l.size().index, fill_value=0) >= 100)
    # short_r is the underlying return when covered. A short earns its negative.
    return (l.mean() + s.mean() + .12*7/365).loc[eligible]


def population():
    rows = universe()
    st = pd.read_parquet(TRAIN/'availability.parquet').set_index('date')
    assert len(st) == 358 and rows.date.nunique() == 358 and st.index.is_unique
    panel = pd.read_parquet(PRICE, columns=book.KEY + ['encoder_score', 'long_r', 'short_r', 'label_available_at'])
    panel = panel[panel.date.isin(st.index) & np.isfinite(panel.encoder_score)]
    times = panel.groupby('date').label_available_at.max()
    pd.testing.assert_series_equal(times, st.maturity, check_names=False)
    gap = supervise(rows, panel)
    days = st.index[st.fit]
    assert len(days) == 355 and days.equals(gap.index) and times.loc[days].max() < CUT
    altered = panel.copy()
    altered.loc[~altered.label_available_at.lt(CUT), ['long_r', 'short_r']] = [-107., 100.]
    pd.testing.assert_series_equal(gap, supervise(rows, altered), check_exact=True)
    target, scale = head.targets(gap)
    return rows, days, target, dict(weeks=len(days), median_abs=scale, long_wins=int(gap.gt(0.).sum()),
               first=str(days.min().date()), end=str(days.max().date()), latest=times.loc[days].max().isoformat(),
               identity=base.signature(torch.from_numpy(gap.to_numpy())))


def pairs(symbols, dates, mask, z, rows, days):
    if not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError('need ascending, distinct decisions')
    t = dates.get_indexer(days)
    if t.min() < 0:
        raise ValueError('missing decision date')
    selected = rows.loc[rows.date.isin(days), book.KEY + ['side']].sort_values(book.KEY)
    if selected.duplicated(book.KEY + ['side']).any() or not selected.side.isin([1,-1]).all():
        raise ValueError('invalid two-leg roster')
    data = []
    for side, size in [(1, 20), (-1, 10)]:
        g = selected[selected.side.eq(side)]
        if not g.groupby('date').size().reindex(days).eq(size).all():
            raise ValueError('incomplete leg')
        codes = symbols.get_indexer(g.symbol).reshape(len(t), size)
        if codes.min() < 0 or not mask[t[:, None], codes].all():
            raise ValueError('an input is unavailable at the decision date')
        x = z[t[:, None], codes]
        if x.shape != (len(t), size, 128) or not np.isfinite(x).all():
            raise ValueError('bad stock representation')
        data.append(np.concatenate([x, np.full((*x.shape[:2], 1), side, dtype=x.dtype)], axis=2))
    return np.concatenate(data, axis=1)


def observe(seed, roster, days, check=False):
    with np.load(representation(seed), allow_pickle=False) as r:
        symbols, dates = pd.Index(r['symbols']), pd.DatetimeIndex(r['dates'])
        assert dates.is_monotonic_increasing and dates.is_unique and symbols.is_unique
        mask, z = r['available'], r['z']
        data = pairs(symbols, dates, mask, z, roster, days)
        if check:
            for i in (0, len(days)//2, len(days)-1):
                stop = dates.get_loc(days[i]) + 1
                sample = pairs(symbols, dates[:stop], mask[:stop], z[:stop],
                               roster.loc[roster.date <= days[i]].iloc[::-1], days[:i+1])
                np.testing.assert_array_equal(sample, data[:i+1])
        return data


def preflight():
    paths = inputs()
    rows, days, t, evidence = population()
    assert set(t) == set(head.ARMS)
    for seed in SEEDS:
        observed = observe(seed, rows, days, True)
        assert observed.shape == (355, 30, 129)
        head.standardize(observed)
    smoke = check_resume(OUT/'demo_direct.pt', OUT/'resume_direct.pt')
    save(OUT/'ready.json', dict(data=evidence, sources=len(paths), resume=smoke))


def check_resume(whole, split):
    rng = np.random.default_rng(20261214)
    data = rng.normal(size=(23, 30, 129)).astype(np.float32)
    target = head.targets(rng.normal(size=23))[0]['SIZE20']
    ref = head.fit(data, target, 44, whole, 14)
    for step in (6, 10, 11, 14):
        if split.exists() and torch.load(split, map_location='cpu', weights_only=True)['epoch'] > step:
            continue
        replay = head.fit(data, target, 44, split, step)
    assert ref == replay
    return True


def fit(seed):
    rows, days, t, evidence = population()
    assert read(OUT/'ready.json')['data'] == evidence
    x = observe(seed, rows, days)
    center, scale = head.standardize(x)
    data = (x-center)/scale
    heads = {}
    for name in head.ARMS:
        fp = OUT/f'{name}_{seed}.pt'
        spec = head.fit(data, t[name], seed, fp)
        assert len(spec['losses']) == 100
        heads[name] = dict(**spec, checkpoint=sha(fp))
        print(name, seed, 'final update 100', flush=True)
    save(OUT/f'fit_{seed}.json', dict(seed=seed, center=center.tolist(), scale=scale.tolist(),
                                     heads=heads, evidence=evidence))


def infer(phase, days, arms):
    rows, a = book.roster(phase)
    assert days.equals(a[a].index)
    frames = {k: pd.DataFrame(index=days) for k in arms}
    reverse = np.r_[np.arange(20)[::-1], np.arange(20, 30)[::-1]]
    for s in SEEDS:
        spec = read(OUT/f'fit_{s}.json')
        x = observe(s, rows, days, True)
        z = (x-np.asarray(spec['center'], dtype=x.dtype))/np.asarray(spec['scale'], dtype=x.dtype)
        for arm, frame in frames.items():
            net = spec['heads'][arm]
            parts, bias, score = head.explain(net, z)
            parts2, _, score2 = head.explain(net, z[:, reverse])
            np.testing.assert_allclose(parts2, parts, atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(score2, score, atol=1.e-12, rtol=0.)
            frame[f'long_{s}'] = parts[:, 0]
            frame[f'short_{s}'] = parts[:, 1]
            frame[f'bias_{s}'] = bias
            frame[f'score_{s}'] = score
    for k, frame in frames.items():
        for name in ('long','short','bias','score'):
            frame[name] = frame[[f'{name}_{s}' for s in SEEDS]].mean(1)
        np.testing.assert_allclose(frame.long + frame.short + frame.bias, frame.score, atol=1.e-12, rtol=0.)
        frame['arm'] = k
        frame['long_target'] = frame.score.gt(0.).astype(float)
    return pd.concat([v.rename_axis('date').reset_index() for v in frames.values()], ignore_index=True)


def report():
    rows, days, t, evidence = population()
    last = {}
    for s in SEEDS:
        spec = read(OUT/f'fit_{s}.json')
        assert spec['seed'] == s and spec['evidence'] == evidence
        x = observe(s, rows, days)
        center, scale = head.standardize(x)
        assert spec['center'] == center.tolist() and spec['scale'] == scale.tolist()
        x_sig = base.signature(torch.from_numpy((x-center)/scale))
        for name, net in spec['heads'].items():
            assert net['identity'] == [s, x_sig, base.signature(torch.from_numpy(t[name]))]
            assert net['checkpoint'] == sha(OUT/f'{name}_{s}.pt')
            assert len(net['losses']) == 100
            last[f'{name}_{s}'] = net['losses'][-1]
    candidate.report(dict(data=evidence, final_loss=last, arms=head.ARMS, validation_used=False))


candidate = trial.Trial(head.ARMS, infer, [f'fit_{s}.json' for s in SEEDS])
if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'publish':
        steps = dict(preflight=['ready.json'])
        steps.update({f'fit_{s}':[f'fit_{s}.json', *[f'{k}_{s}.pt' for k in head.ARMS]] for s in SEEDS})
        steps.update(trial.STEPS)
        deps = prior.fixed.deps() + [Path(m.__file__) for m in (base, head, trial, prior, prior.model)]
        publish(Path(__file__),sys.argv[2],inputs,steps,[*prior.fixed.NEEDS,'matched_loss_a001_report',
                'source_replay_a002_report','rolling_short_a001_report'],protocol=PROTOCOL,deps=deps)
    elif stage.startswith('fit_'):
        fit(int(stage.split('_')[1]))
    else:
        dict(preflight=preflight,plan=lambda:candidate.plan('validation'),
             validation=lambda:candidate.settle('validation'),conditional=lambda:candidate.plan('test'),
             history=lambda:candidate.settle('test'),report=report)[stage]()
