"""Paired frozen-roster BCE ablation of encoder source and P6 state inputs."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import run_p6_linear_native_bce443 as parent
from attention_followup import LegPool
from report_p6_linear_native_bce import diagnostic
from report_rolling_anchor_seeds import checked_stats, paired
from report_anchor_judge_seeds import update_text

ROOT, q, n = parent.ROOT, parent.q, parent.n
PARENT = parent.OUT
OUT = ROOT / 'outputs/bce_state_channel_v1'
PROTOCOL = ROOT / 'docs/research_20261124_bce_state_channel_protocol.md'
RESULT = ROOT / 'docs/research_20261124_bce_state_channel_results.md'
FAMILIES = ('old_z', 'new_z', 'new_state')
ARMS = tuple(f'{family}_{suffix}' for family in FAMILIES for suffix in ('plain', 'fixed5'))
SEEDS = (42, 43, 44)
FIELDS = ('market_log', 'industry_log', 'alpha_log', 'mu_log', 'scale_log')
CONTEXT = [f'market_{i}' for i in range(6)] + [f'c_{i}' for i in range(4)] + list(FIELDS)
read, write, sha = q.read, q.write, q.sha


class StatePool(LegPool):
    def __init__(self):
        super().__init__(False)
        self.context = nn.Linear(15, 32, bias=False)
        nn.init.zeros_(self.context.weight)

    def forward(self, x):
        h = self.proj(x[..., :129]) + self.context(x[..., 129:])
        pooled = self.norm(self.pool(h))
        return self.output(self.final_norm(pooled + self.ffn(pooled)).flatten(1))


class CachedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.values = None
        self.position = 0

    def forward(self, windows, normalize=False, modulation=None):
        assert not normalize and modulation is None
        start = self.position
        self.position += len(windows)
        return self.values[start:self.position]


def phases():
    result = {k: pd.DatetimeIndex(v) for k, v in read(PARENT / 'dates.json').items()}
    assert [len(result[k]) for k in ('train', 'validation', 'test')] == [443, 123, 295]
    return result


def verify():
    manifest = read(OUT / 'input_manifest.json')
    for name, digest in manifest['files'].items():
        assert sha(name) == digest, name
    for name, digest in manifest['source'].items():
        assert sha(OUT / 'source' / name) == digest, name


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    complete = read(PARENT / 'complete.json')
    assert complete['status'] == 'complete'
    for name, digest in complete['files'].items():
        assert sha(name) == digest, name
    parent.q.verify(read(PARENT / 'prepared_inputs.json'))
    paths = [Path(__file__), PROTOCOL, PARENT / 'complete.json', PARENT / 'input_manifest.json',
             PARENT / 'validation_lock.json', PARENT / 'prepared_inputs.json', PARENT / 'dates.json',
             PARENT / 'signal_baskets.csv', PARENT / 'signals.csv', PARENT / 'training_loss.csv',
             PARENT / 'weekly.parquet', n.PARENT / 'specs.json', n.DATES,
             q.TAPE, q.TAPE.with_name('eligibility.parquet'),
             ROOT / 'outputs/p6_linear_frozen_bce_v1/weekly.parquet',
             ROOT / 'outputs/bce_final_audit_v1/complete_calendar_signals.csv']
    for directory in (q.TRAIN, q.STANDARD / 'validation', q.STANDARD / 'history'):
        paths.append(directory / 'manifest.json')
        for name, digest in read(directory / 'manifest.json')['files'].items():
            file = directory / name
            assert sha(file) == digest, file
            paths.append(file)
    for seed in SEEDS:
        paths += [PARENT / f'native_s{seed}_data.npz', n.cache_path(seed)]
        for suffix in ('plain', 'fixed5'):
            paths.append(PARENT / f'native_{suffix}_s{seed}.pt')
        spec = n.specs()[seed]
        paths += [Path(spec['run']) / name for name in ('epoch_8.pt', 'config.yaml', 'preprocessing.json')]
        for phase in phases():
            paths += [PARENT / 'exports' / f's{seed}_{phase}{ext}' for ext in ('.npz', '.json')]
    paths += [path for book in ('L20', 'S10', 'LS50')
              for path in [n.PARENT / f'orders/test/{n.FAMILY}_linear/{book}.parquet']]
    for module in list(sys.modules.values()):
        file = getattr(module, '__file__', None)
        if file and Path(file).is_file() and Path(file).suffix == '.py' and Path(file).resolve().is_relative_to(ROOT):
            paths.append(Path(file).resolve())
    sources = {}
    for path in sorted(set(paths)):
        if path.suffix != '.py':
            continue
        relative = path.resolve().relative_to(ROOT)
        target = OUT / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert target.read_bytes() == path.read_bytes(), path
        else:
            shutil.copyfile(path, target)
        sources[str(relative)] = sha(target)
    q.immutable(OUT / 'input_manifest.json', dict(files={str(p): sha(p) for p in sorted(set(paths))},
        source=sources, context=CONTEXT, torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
        legacy_insample_representation=True, historical_test_already_read=True))
    q.immutable(OUT / 'rule_lock.json', dict(families=list(FAMILIES), seeds=list(SEEDS), suffixes=['plain', 'fixed5'],
        train=443, validation=123, test=295, steps=100, freeze_after=10, selection='minimum validation BCE, earliest tie',
        fees=[[10, .0835], [30, .12]], state_projection='15->32 bias-free zero init, freeze with original proj',
        context=CONTEXT, labels_and_augmentation='exact parent native cache and signal_baskets', threshold=0))
    verify()
    q.state('prepared', heads=18)


@torch.inference_mode()
def export_state(seed, phase):
    path = OUT / 'exports' / f's{seed}_{phase}.npz'
    stamp = path.with_suffix('.json')
    identity = dict(input_manifest=sha(OUT / 'input_manifest.json'), seed=seed, phase=phase)
    if stamp.exists():
        meta = read(stamp)
        assert meta['identity'] == identity and meta['sha256'] == sha(path)
        return
    assert not path.exists(), f'uncommitted state cache: {path}'
    spec = n.specs()[seed]
    n.phases = phases
    cfg, data, indices = n.dataset(spec, phase)
    assert not cfg.get('market_history')
    source = PARENT / 'exports' / f's{seed}_{phase}.npz'
    assert sha(source) == read(source.with_suffix('.json'))['sha256']
    with np.load(source) as a:
        z, mask, symbols = a['z'].copy(), a['available'].copy(), a['symbols'].copy()
        np.testing.assert_array_equal(a['dates'], phases()[phase].values)
    np.testing.assert_array_equal(mask, data[4][indices])
    np.testing.assert_array_equal(symbols, data[7])
    assert mask.any(1).all()
    model = n.p.build_model(cfg, data[8], data[9]).eval()
    model.load_state_dict(torch.load(Path(spec['run']) / 'epoch_8.pt', map_location='cpu', weights_only=True))
    market = torch.from_numpy(data[3][indices])
    c = model.state_head(market).numpy()
    with q.exclusive(q.DATA / 'gpu.lock', wait=True):
        model.to('cuda')
        batch = n.p.make_batch(data, indices[:1], cfg, torch.device('cuda'))
        golden = {key: value.cpu().numpy() for key, value in model(*batch).items() if key in FIELDS}
        model.to('cpu')
        del batch
        torch.cuda.empty_cache()
    model.encoder = CachedEncoder()
    model.final_norm = nn.Identity()
    pieces = []
    for start in range(0, len(indices), 16):
        zz = torch.from_numpy(z[start:start + 16])
        available = torch.from_numpy(mask[start:start + 16])
        model.encoder.values, model.encoder.position = zz.flatten(0, 1), 0
        dummy = torch.zeros((*zz.shape[:2], 1, 1))
        output = model(dummy, None, market[start:start + 16], available)
        assert model.encoder.position == zz.shape[0] * zz.shape[1]
        if start == 0:
            errors = {}
            for key in FIELDS:
                actual = output[key][:1].numpy()
                np.testing.assert_allclose(actual, golden[key], rtol=1e-4, atol=1e-6, equal_nan=True, err_msg=key)
                errors[key] = float(np.nanmax(np.abs(actual - golden[key])))
        pieces.append(torch.stack([output[key] for key in FIELDS], dim=-1).numpy())
    predicted = np.concatenate(pieces)
    assert predicted.shape == (len(indices), 580, 5) and np.isfinite(predicted[mask]).all()
    np.testing.assert_allclose(predicted[mask, 3], predicted[mask, :3].sum(-1), rtol=1e-4, atol=1e-6)
    context = np.concatenate([np.broadcast_to(market.numpy()[:, None, :], (len(indices), 580, 6)),
        np.broadcast_to(c[:, None, :], (len(indices), 580, 4)), predicted], axis=-1).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.npz')
    np.savez(temporary, dates=phases()[phase].values, symbols=symbols, available=mask, context=context)
    temporary.replace(path)
    write(stamp, dict(identity=identity, sha256=sha(path), full_gpu_forward_errors=errors,
                     cached_z_second_normalization=True))
    print('state export', seed, phase, errors, flush=True)


def build_inputs():
    rosters = pd.read_csv(PARENT / 'signal_baskets.csv', parse_dates=['date'])
    rosters = rosters.loc[rosters.family.eq('native')]
    days = phases()
    outputs = []
    for seed in SEEDS:
        with np.load(n.cache_path(seed)) as a:
            old_z, old_dates, old_symbols = a['z'].copy(), pd.DatetimeIndex(a['dates']), pd.Index(a['symbols'])
        features = {family: {} for family in FAMILIES}
        for phase, key in (('train', 'base'), ('validation', 'vx'), ('test', 'hx')):
            export = OUT / 'exports' / f's{seed}_{phase}.npz'
            assert sha(export) == read(export.with_suffix('.json'))['sha256']
            with np.load(export) as a:
                context, available, symbols = a['context'].copy(), a['available'].copy(), pd.Index(a['symbols'])
            with np.load(PARENT / 'exports' / f's{seed}_{phase}.npz') as a:
                new_z = a['z'].copy()
            rows = rosters.loc[rosters.phase.eq(phase)].set_index('date').reindex(days[phase])
            assert rows.longs.notna().all() and rows.shorts.notna().all()

            def values(row):
                t = days[phase].get_loc(row.date)
                names = row.longs.split('|') + row.shorts.split('|')
                ids, old_ids = symbols.get_indexer(names), old_symbols.get_indexer(names)
                assert len(names) == 50 and len(set(names)) == 50 and (ids >= 0).all() and (old_ids >= 0).all()
                assert available[t, ids].all(), (phase, row.date)
                side = np.repeat([1., -1.], [40, 10])[:, None]
                old = np.column_stack([old_z[old_dates.get_loc(row.date), old_ids], side]).astype(np.float32)
                new = np.column_stack([new_z[t, ids], side]).astype(np.float32)
                assert np.isfinite(old).all() and np.isfinite(new).all() and np.isfinite(context[t, ids]).all()
                return dict(old_z=np.column_stack([old, np.zeros((50, 15), np.float32)]),
                    new_z=np.column_stack([new, np.zeros((50, 15), np.float32)]),
                    new_state=np.column_stack([new, context[t, ids]]))

            base_rows = rows.rename_axis('date').reset_index()
            built = [values(row) for row in base_rows.itertuples(index=False)]
            for family in FAMILIES:
                features[family][key] = np.stack([row[family] for row in built])
            if phase == 'train':
                extra = [values(row) for row in rosters.loc[rosters.phase.eq('augmentation')].itertuples(index=False)]
                for family in FAMILIES:
                    features[family]['aug_x'] = np.concatenate([features[family]['base'],
                        np.stack([row[family] for row in extra])])
        with np.load(PARENT / f'native_s{seed}_data.npz') as original:
            for key in ('base', 'vx', 'hx', 'aug_x'):
                np.testing.assert_array_equal(features['new_z'][key][..., :129], original[key])
                np.testing.assert_array_equal(features['new_state'][key][..., :129], original[key])
            labels = {key: original[key].copy() for key in ('y', 'vy', 'hy', 'aug_y', 'aug_w')}
        for family in FAMILIES:
            path = OUT / f'{family}_s{seed}_data.npz'
            temporary = path.with_suffix('.partial.npz')
            np.savez(temporary, **features[family], **labels)
            temporary.replace(path)
            outputs.append(path)
    q.immutable(OUT / 'prepared_inputs.json', dict(input_manifest=sha(OUT / 'input_manifest.json'),
        files={str(path): sha(path) for path in outputs}, common_rosters=sha(PARENT / 'signal_baskets.csv'),
        shared_labels_and_augmentation=True))


def fit(data, seed, family, suffix):
    arm = f'{family}_{suffix}'
    stamp = OUT / f'{arm}_s{seed}.json'
    identity = dict(prepared_inputs=sha(OUT / 'prepared_inputs.json'), family=family, suffix=suffix, seed=seed)
    if stamp.exists():
        commit = read(stamp)
        assert commit['identity'] == identity and sha(commit['selection']['path']) == commit['checkpoint_sha256']
        return commit['selection'], commit['trace']
    path = OUT / f'{arm}_s{seed}.pt'
    assert not path.exists(), f'uncommitted checkpoint: {path}'
    flat = data['base'].reshape(-1, 144)
    # Preserve the original 129-column reduction layout for exact baseline replay.
    raw = data['base'][..., :129].copy().reshape(-1, 129)
    mu = np.r_[raw.mean(0), flat[:, 129:].mean(0)]
    sd = np.r_[raw.std(0) + 1e-6, flat[:, 129:].std(0) + 1e-6]
    x, y, w = (data['base'], data['y'], np.ones(443)) if suffix == 'plain' else (data['aug_x'], data['aug_y'], data['aug_w'])
    xx, vx = (torch.from_numpy((v - mu) / sd) for v in (x, data['vx']))
    yy, vy = (torch.tensor(v > 0, dtype=torch.float32) for v in (y, data['vy']))
    wt = torch.tensor(w, dtype=torch.float32)
    assert np.isclose(w.sum(), 443)
    torch.manual_seed(seed)
    head = StatePool()
    optimizer = torch.optim.Adam(head.parameters(), lr=.001, weight_decay=.01)
    best, trace = np.inf, []
    for step in range(1, 101):
        if step == 11:
            head.proj.requires_grad_(False)
            head.context.requires_grad_(False)
            frozen = [v.detach().clone() for mod in (head.proj, head.context) for v in mod.parameters()]
        optimizer.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(head(xx).flatten(), yy, reduction='none') * wt).sum() / 443
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            value = F.binary_cross_entropy_with_logits(head(vx).flatten(), vy).item()
        trace.append(dict(arm=arm, encoder_seed=seed, step=step, train_bce=float(loss.detach()), val_bce=value))
        if value < best:
            best, selected, state = value, step, copy.deepcopy(head.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(frozen, [v for mod in (head.proj, head.context) for v in mod.parameters()]))
    if family != 'new_state':
        assert torch.count_nonzero(state['context.weight']).item() == 0
    if family == 'new_z':
        original = torch.load(PARENT / f'native_{suffix}_s{seed}.pt', map_location='cpu', weights_only=True)
        for key, value in original['state'].items():
            torch.testing.assert_close(state[key], value, rtol=0, atol=0, msg=key)
        np.testing.assert_array_equal(mu[:129], original['mu'].numpy())
        np.testing.assert_array_equal(sd[:129], original['sd'].numpy())
        original_trace = pd.read_csv(PARENT / 'training_loss.csv')
        original_trace = original_trace.loc[original_trace.arm.eq('native_' + suffix) & original_trace.encoder_seed.eq(seed)]
        np.testing.assert_array_equal(pd.DataFrame(trace)[['train_bce', 'val_bce']], original_trace[['train_bce', 'val_bce']])
    temporary = path.with_suffix('.tmp')
    torch.save(dict(state=state, mu=torch.from_numpy(mu), sd=torch.from_numpy(sd)), temporary)
    temporary.replace(path)
    row = dict(arm=arm, encoder_seed=seed, step=selected, val_bce=best, path=str(path))
    write(stamp, dict(identity=identity, selection=row, trace=trace, checkpoint_sha256=sha(path)))
    print('selected', row, flush=True)
    return row, trace


def train():
    rows, traces = [], []
    for family in FAMILIES:
        for seed in SEEDS:
            with np.load(OUT / f'{family}_s{seed}_data.npz') as data:
                for suffix in ('plain', 'fixed5'):
                    row, trace = fit(data, seed, family, suffix)
                    rows.append(row)
                    traces.extend(trace)
    assert len(rows) == 18 and len(traces) == 1800
    pd.DataFrame(traces).to_csv(OUT / 'training_loss.csv', index=False)
    q.immutable(OUT / 'validation_lock.json', dict(selections=rows, prepared_inputs=sha(OUT / 'prepared_inputs.json'),
        heads={row['path']: sha(row['path']) for row in rows}, training_loss=sha(OUT / 'training_loss.csv')))


def predict():
    lock = read(OUT / 'validation_lock.json')
    assert len(lock['selections']) == 18
    parts, members, quality = {}, [], []
    for row in lock['selections']:
        assert sha(row['path']) == lock['heads'][row['path']]
        cp = torch.load(row['path'], map_location='cpu', weights_only=True)
        head = StatePool().eval()
        head.load_state_dict(cp['state'])
        family = row['arm'].rsplit('_', 1)[0]
        with np.load(OUT / f'{family}_s{row["encoder_seed"]}_data.npz') as data, torch.inference_mode():
            for phase, key, label in (('train', 'base', 'y'), ('validation', 'vx', 'vy'), ('test', 'hx', 'hy')):
                values = head((torch.from_numpy(data[key]) - cp['mu']) / cp['sd']).flatten().numpy()
                parts.setdefault((phase, row['arm']), []).append(values)
                quality.append(dict(phase=phase, arm=row['arm'], seed=row['encoder_seed'],
                    auc=float(roc_auc_score(data[label] > 0, values)), **diagnostic(values, data[label])))
                members.extend(dict(phase=phase, date=day, arm=row['arm'], seed=row['encoder_seed'], logit=float(v))
                    for day, v in zip(phases()[phase], values))
    frames = []
    with np.load(PARENT / 'native_s42_data.npz') as data:
        labels = {phase: data[label].copy() for phase, label in (('train', 'y'), ('validation', 'vy'), ('test', 'hy'))}
    for phase in phases():
        frame = pd.DataFrame({arm: np.mean(parts[phase, arm], axis=0) for arm in ARMS}, index=phases()[phase])
        frames.append(frame.rename_axis('date').reset_index().assign(phase=phase))
        for arm in ARMS:
            quality.append(dict(phase=phase, arm=arm, seed=-1, auc=float(roc_auc_score(labels[phase] > 0, frame[arm])),
                                **diagnostic(frame[arm], labels[phase])))
    pd.concat(frames, ignore_index=True).to_csv(OUT / 'signals.csv', index=False)
    pd.DataFrame(members).to_csv(OUT / 'member_logits.csv', index=False)
    pd.DataFrame(quality).to_csv(OUT / 'quality.csv', index=False)


def report():
    import replay_p6_linear_frozen_bce as frozen
    from eval_weekly_architecture import replay
    _, frame, schedule = frozen.evaluation_frame('test')
    days = phases()['test']
    np.testing.assert_array_equal(schedule.date, days)
    books = frozen.baskets(frozen.cases()[n.FAMILY + '_linear'], schedule)
    signals = pd.read_csv(OUT / 'signals.csv', parse_dates=['date']).query('phase=="test"').set_index('date').reindex(days)
    pieces = []
    for arm in ARMS:
        shares = dict(zip(days, signals[arm].gt(0).astype(float)))

        def picker(rows, ln, sn, lw, sw):
            day = rows.date.iloc[0]
            return {(side, symbol): weight / count for side, count, names, weight in
                ((1, 20, books['L20'][day][0], lw), (-1, 10, books['S10'][day][1], sw))
                if weight > 0 for symbol in names}

        for fee, borrow in ((10, .0835), (30, .12)):
            week, _ = replay(frame, days, (20, 10, .5, .5), fee, borrow, long_share_by_date=shares, target_picker=picker)
            week = week.rename(columns={'close_fallback': 'exit_blocked_or_absent'}).merge(schedule, on='date', validate='one_to_one')
            pieces.append(week.assign(arm=arm, trade_bps=fee, borrow_annual=borrow))
    archive = pd.read_parquet(PARENT / 'weekly.parquet')
    for arm in ('old473_frozen', 'fixed50'):
        pieces.append(archive.loc[archive.arm.eq(arm)].drop(columns='rule'))
    weekly = pd.concat(pieces, ignore_index=True)
    assert len(weekly) == 4720 and not weekly.duplicated(['arm', 'trade_bps', 'date']).any()
    np.testing.assert_allclose(weekly.net, weekly.gross_ret - weekly.trading_cost - weekly.borrow_cost, rtol=0, atol=1e-12)
    for suffix in ('plain', 'fixed5'):
        a = weekly.loc[weekly.arm.eq('new_z_' + suffix)].sort_values(['trade_bps', 'date'])
        b = archive.loc[archive.arm.eq('native_' + suffix) & archive.rule.eq('full')].sort_values(['trade_bps', 'date'])
        np.testing.assert_array_equal(a.date, b.date)
        for key in ('net', 'gross_ret', 'trading_cost', 'borrow_cost', 'turnover'):
            np.testing.assert_array_equal(a[key], b[key])
    metrics, years, pairs, cuts = [], [], [], []
    for key, week in weekly.groupby(['arm', 'trade_bps', 'borrow_annual']):
        case = dict(zip(['arm', 'trade_bps', 'borrow_annual'], key))
        for period, selected in (('full', week), ('through2025', week.loc[week.date.dt.year < 2026])):
            metrics.append(dict(**case, period=period, **checked_stats(selected),
                mean_gross_bp=selected.gross_ret.mean() * 10000,
                mean_trading_bp=selected.trading_cost.mean() * 10000,
                mean_borrow_bp=selected.borrow_cost.mean() * 10000))
        for year, selected in week.groupby(week.date.dt.year):
            years.append(dict(**case, year=int(year), partial_year=year == 2026, **checked_stats(selected)))
    for fee, group in weekly.groupby('trade_bps'):
        panel = group.pivot(index='date', columns='arm', values='net').sort_index()
        for suffix in ('plain', 'fixed5'):
            for arm, control in (('new_state_' + suffix, 'new_z_' + suffix),
                                 ('old_z_' + suffix, 'new_z_' + suffix)):
                for period, selected in (('full', panel), ('through2025', panel.loc[panel.index.year < 2026])):
                    pairs.append(dict(arm=arm, control=control, trade_bps=fee, period=period,
                                      **paired(selected[arm].to_numpy(), selected[control].to_numpy())))
                    ranked = (np.log1p(selected[arm]) - np.log1p(selected[control])).sort_values(ascending=False)
                    for count in (0, 1, 3, 5):
                        remaining = selected.drop(index=ranked.index[:count])
                        ar, cr = (np.expm1(np.log1p(remaining[col]).sum()) for col in (arm, control))
                        cuts.append(dict(arm=arm, control=control, trade_bps=fee, period=period, removed=count,
                            weeks=len(remaining), cumulative=float(ar), control_cumulative=float(cr), delta=float(ar - cr)))
        for arm in ARMS:
            pairs.append(dict(arm=arm, control='old473_frozen', trade_bps=fee, period='full',
                              **paired(panel[arm].to_numpy(), panel.old473_frozen.to_numpy())))
    tables = dict(metrics=pd.DataFrame(metrics), yearly=pd.DataFrame(years), paired=pd.DataFrame(pairs), cuts=pd.DataFrame(cuts))
    assert len(tables['metrics']) == 32 and len(tables['yearly']) == 96
    weekly.to_parquet(OUT / 'weekly.parquet', index=False)
    for name, table in tables.items():
        table.to_csv(OUT / f'{name}.csv', index=False)
    lock = read(OUT / 'validation_lock.json')
    quality = pd.read_csv(OUT / 'quality.csv')
    view = tables['metrics'].copy()
    for key in ('cagr', 'max_drawdown', 'cumulative', 'mean_turnover'):
        view[key] *= 100
    text = ['# 固定新P6名单标签的BCE状态通道消融结果',
        '2026-11-24 Asia/Shanghai。complete。[冻结协议](research_20261124_bce_state_channel_protocol.md)。',
        '## 口径与干预',
        '三组均用同一新P6线性名单/标签、443训练/123验证/295已读历史、seed42–44各0/5%。'
        'old_z使用旧表征但按新名单和新标签重训，new_z复现父原生头，new_state增加6维市场、4维状态及5项预测。'
        '所有头共用零初始化附加投影、100步Adam、f10和验证BCE选步。全部18头锁后才计算历史信号。'
        '新增输入改变有效容量，未分离所有容量与信息效应，也未测试端到端重训。',
        '## 净收益与风险', 'CAGR/最大回撤/累计/周均双边换手单位%，2026为部分年度。',
        view[['arm', 'trade_bps', 'period', 'cagr', 'max_drawdown', 'sharpe', 'cumulative', 'mean_turnover',
              'mean_gross_bp', 'mean_trading_bp', 'mean_borrow_bp']].to_markdown(index=False, floatfmt='.4f'),
        '## 同标签概率质量', quality.loc[quality.seed.eq(-1)].to_markdown(index=False, floatfmt='.5f'),
        '## 验证选步', pd.DataFrame(lock['selections'])[['arm', 'encoder_seed', 'step', 'val_bce']].to_markdown(index=False),
        '## 逐年', tables['yearly'].to_markdown(index=False, floatfmt='.5f'),
        '## 配对区间', tables['paired'].to_markdown(index=False, floatfmt='.4f'),
        '## 去最强周敏感性', tables['cuts'].to_markdown(index=False, floatfmt='.5f'),
        '同日期双方共同删除相对log净收益最大的1/3/5周，只列剩余累计，不对不连续删周曲线年化。',
        '## 验收与证据',
        '18头1800步、六个new_z头与父参数/曲线/选步严格复现，基础和增强新向量逐项一致，标签和权重原样复用。'
        '九份状态导出首日完整GPU前向核对及市场+行业+alpha=mu检查通过，缓存第二次归一化的微小误差在预注册容差内。'
        '实际交易共4720周，new_z父周账复现，费用恒等式与独立净值/回撤/日历年化复算通过。'
        '参考账本逐周继承父已验收旧473/固定50，不称同标签重训。',
        f'输入清单SHA256 `{sha(OUT / "input_manifest.json")}`，验证锁SHA256 `{sha(OUT / "validation_lock.json")}`。'
        '源码副本、全部输入输出SHA、导出误差、标准化、头权重与周账见outputs/bce_state_channel_v1。'
        '复现入口 `python scripts/run_bce_state_channel.py --run`。',
        '## 限制与后续',
        '已读历史探索，无新独立样本外证据。保留原样本内表示/名单、日期选择、幸存池、回溯行业/复权、券源与成交估值代理限制。'
        '未调整baseline、未部署、未提交推送；原始产物仅本机、未核异地备份。仍缺严格嵌套OOF、其它投影冻结预算与前瞻验证。']
    RESULT.write_text('\n\n'.join(text) + '\n', encoding='utf8')
    finish_archive(tables['metrics'])
    verify()
    outputs = [OUT / 'prepared_inputs.json', OUT / 'validation_lock.json', OUT / 'training_loss.csv',
               OUT / 'signals.csv', OUT / 'member_logits.csv', OUT / 'quality.csv', OUT / 'weekly.parquet', RESULT]
    outputs += [OUT / f'{name}.csv' for name in tables]
    write(OUT / 'complete.json', dict(status='complete', heads=18, updates=1800, weekly_rows=len(weekly),
        input_manifest=sha(OUT / 'input_manifest.json'), files={str(path): sha(path) for path in outputs},
        archive='INDEX/ledger/tree render and check passed'))


def finish_archive(metrics):
    display = metrics.query('period=="full" and arm.str.endswith("fixed5")', engine='python')
    summary = '；'.join(f'{row.arm} {row.trade_bps}bp年化{100*row.cagr:.2f}%/MDD{100*row.max_drawdown:.2f}%'
                       for row in display.itertuples())
    entry = '固定新P6标签的BCE状态通道消融（2026-11-24完成）：[协议](research_20261124_bce_state_channel_protocol.md) · [全部结果](research_20261124_bce_state_channel_results.md)。' + summary + '。18头1800步、同名单/标签及父new_z六头复现通过。'
    def index(text):
        lines = text.splitlines()
        positions = [i for i, line in enumerate(lines) if line.startswith('固定新P6标签的BCE状态通道消融')]
        assert len(positions) == 1
        lines[positions[0]] = entry
        return '\n'.join(lines) + '\n'
    update_text(ROOT / 'docs/INDEX.md', index)
    update_text(ROOT / 'docs/experiment_ledger.md', lambda text: text.rstrip() + '\n\n## 2026-11-24 BCE状态通道消融完成\n\n' + entry + '\n')
    def tree(text):
        graph = json.loads(text)
        node = next(node for node in graph['nodes'] if node['id'] == 'bce-state-channel')
        node.update(status='complete', status_as_of=pd.Timestamp.now(tz='Asia/Shanghai').isoformat())
        node['notes'].update(结果=summary,验收='18头1800步、9状态导出完整forward、父new_z六头及4720周通过；已读历史，无部署。')
        for kind, path in (('report', RESULT), ('metrics', OUT / 'metrics.csv'), ('lock', OUT / 'validation_lock.json')):
            relative = str(path.relative_to(ROOT)).replace('\\', '/')
            if not any(row['path'] == relative for row in node['sources']):
                node['sources'].append(dict(kind=kind, path=relative))
        graph['queue_as_of'] = node['status_as_of']
        return json.dumps(graph, ensure_ascii=False, indent=2) + '\n'
    update_text(ROOT / 'docs/experiment_tree.json', tree)
    subprocess.run([sys.executable, str(ROOT / 'scripts/render_experiment_tree.py')], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/render_experiment_tree.py'), '--check'], cwd=ROOT, check=True)


def self_check():
    torch.manual_seed(42)
    original = LegPool(False).eval()
    torch.manual_seed(42)
    extended = StatePool().eval()
    for key, value in original.state_dict().items():
        torch.testing.assert_close(extended.state_dict()[key], value, rtol=0, atol=0)
    x = torch.randn(7, 50, 129)
    with torch.inference_mode():
        torch.testing.assert_close(original(x), extended(torch.cat([x, torch.zeros(7, 50, 15)], dim=-1)), rtol=0, atol=0)
        torch.testing.assert_close(original(x), extended(torch.cat([x, torch.randn(7, 50, 15)], dim=-1)), rtol=0, atol=0)
    print('self-check passed: paired original initialization and zero-state outputs exact', flush=True)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    with q.exclusive(OUT / 'supervisor.lock'):
        started = time.monotonic()
        prepare()
        for seed in SEEDS:
            for phase in phases():
                q.state('exporting_states', seed=seed, phase=phase)
                export_state(seed, phase)
        if (OUT / 'prepared_inputs.json').exists():
            q.verify(read(OUT / 'prepared_inputs.json'))
        else:
            q.state('building_fixed_inputs')
            build_inputs()
        q.state('training_heads', heads=18)
        train()
        verify()
        q.state('locked_scoring')
        predict()
        q.state('reporting')
        report()
        q.state('complete', elapsed_seconds=time.monotonic() - started, result=read(OUT / 'complete.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    q.OUT = OUT
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        try:
            if args.self_check:
                self_check()
            elif args.run:
                run()
            else:
                prepare()
        except Exception as error:
            if args.run:
                q.state('failed', error=repr(error))
            raise
