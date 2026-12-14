"""Keep the legacy 473-week BCE task; replace only its stock representation."""
import argparse
import copy
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import time
import traceback

os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
_CUDA_VISIBILITY = os.environ.get('CUDA_VISIBLE_DEVICES')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from attention_followup import LegPool
from quant_mvp.projected_leg_pool import ProjectedLegPool
import run_pretrained_longshort as previous
from run_pretrained_longshort import sha, read, write, immutable, daily_window, quality
from replay_equal_weight_model_books import legacy_inputs
from directional_three_seed import cache_path
import replay_p6_linear_frozen_bce as frozen
from eval_weekly_architecture import replay
from report_rolling_anchor_seeds import checked_stats, paired

OUT = ROOT / 'outputs/pretrained_old_bce128_v1'
PARENT = ROOT / 'outputs/bce_old_roster_vectors_v1'
PRIOR = previous.OUT
PROTOCOL = ROOT / 'docs/research_20261201_pretrained_old_bce128_protocol.md'
FAMILIES = ('old', 'old_adapter', 'kronos', 'chronos')
SEEDS = (42, 43, 44)
PHASES = {'train': 'base', 'validation': 'vx', 'test': 'hx', 'augmentation': 'extra'}
ENGINE = runpy.run_path(str(ROOT / 'outputs/bce_equiv_init_v1/run.py'))['replay']
# The legacy replay import sets this process-wide variable for its CPU-only CLI.
if _CUDA_VISIBILITY is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _CUDA_VISIBILITY
RECOVERY = OUT / 'recovery_01'


def state(status, **values):
    value = dict(status=status, pid=os.getpid(), updated_at=pd.Timestamp.now(tz='Asia/Shanghai').isoformat(), **values)
    write(OUT / 'state.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def rosters():
    r = pd.read_csv(PARENT / 'common_baskets.csv', parse_dates=['date'])
    assert r.groupby('phase').size().to_dict() == dict(augmentation=708, test=295, train=473, validation=123)
    for row in r.itertuples():
        assert len(row.longs.split('|')) == 40 and len(row.shorts.split('|')) == 10
        assert len(set((row.longs + '|' + row.shorts).split('|'))) == 50
    return r


def verify_inputs():
    for path, digest in read(OUT / 'input_manifest.json')['files'].items():
        assert sha(path) == digest, f'Frozen input changed: {path}'


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    old = read(PARENT / 'inputs.json')
    paths = [PROTOCOL, ROOT / 'docs/research_20261201_pretrained_old_bce128_recovery.md',
             ROOT / 'docs/research_20261201_pretrained_old_bce128_baseline_bridge.md',
             ROOT / 'docs/research_20261201_pretrained_old_bce128_attribution.md',
             Path(__file__), ROOT / 'src/quant_mvp/projected_leg_pool.py',
             RECOVERY / 'input_manifest.json', RECOVERY / 'windows.json', RECOVERY / 'task_audit.json',
             PARENT / 'dates.json', PARENT / 'common_baskets.csv', PARENT / 'model_inventory.json',
             PARENT / 'validation_lock.json', PARENT / 'training_loss.csv', PARENT / 'signals.csv', PARENT / 'weekly.parquet',
             PRIOR / 'input_manifest.json', PRIOR / 'window_keys.csv', PRIOR / 'coverage.csv']
    for seed in SEEDS:
        path = PARENT / f'old_s{seed}_data.npz'
        assert sha(path) == old[str(path)]
        paths += [path, cache_path(seed), *[PARENT / f'old_{suffix}_s{seed}.pt' for suffix in ('plain', 'fixed5')]]
    before = read(PRIOR / 'input_manifest.json')
    for family in ('kronos', 'chronos'):
        folder = PRIOR / 'embeddings' / family
        complete = read(folder / 'complete.json')
        assert sha(folder / 'vectors.npy') == complete['vectors_sha256']
        paths += [folder / 'vectors.npy', folder / 'complete.json', folder / 'model_identity.json']
    for path, digest in before['files'].items():
        if ('data\\' in path or 'data/' in path or '/models/' in path.replace('\\', '/')
                or '/vendor/Kronos/' in path.replace('\\', '/')):
            assert sha(path) == digest, path
            paths.append(Path(path))
    baseline = ROOT / 'docs/evidence/20261123_combination_baseline/manifest.json'
    for path, digest in read(baseline)['files'].items():
        assert sha(ROOT / path) == digest, path
        paths.append(ROOT / path)
    paths += [baseline, frozen.OUT / 'weekly.parquet', ROOT / 'outputs/bce_equiv_init_v1/run.py']
    spec = frozen.cases()['P6_MUON_SQRELU_linear']
    paths += [spec['folder'] / f'{book}.parquet' for book in ('L20', 'S10', 'LS50')]
    # Only actual imported local dependencies, not other chats' unrelated new files.
    for module in list(sys.modules.values()):
        file = getattr(module, '__file__', None)
        if file and Path(file).is_file() and Path(file).suffix == '.py' and Path(file).resolve().is_relative_to(ROOT):
            paths.append(Path(file).resolve())
    snapshot = ROOT / 'outputs/dataset_v2/standard_v1/snapshots/history/manifest.json'
    for path, digest in read(snapshot)['sources'].items():
        assert sha(path) == digest
        paths.append(Path(path))
    paths += [snapshot, frozen.TAPE, frozen.TAPE.with_name('eligibility.parquet')]
    files = {str(p.resolve()): sha(p) for p in sorted(set(paths))}
    original = read(RECOVERY / 'input_manifest.json')['files']
    changed = [p for p, digest in original.items() if files[p] != digest]
    assert changed == [str(Path(__file__).resolve())], changed
    for path in (Path(p) for p in files if Path(p).suffix == '.py'):
        target = OUT / 'source' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha(target) == sha(path)
        else:
            shutil.copy2(path, target)
    immutable(OUT / 'input_manifest.json', dict(files=files, versions=before['versions'],
        revisions=before['model_revisions'], families=FAMILIES, seeds=SEEDS,
        devices=dict(old='cpu4', old_adapter='cpu4', kronos='cuda-fp32', chronos='cuda-fp32')))
    immutable(OUT / 'rule_lock.json', dict(train=473, validation=123, history=295, augmentation=708,
        heads=24, steps=100, pca=False, projection=128, freeze_adapter_and_original_proj_after=10,
        select='minimum validation BCE; earliest tie', ensemble='mean raw logits > 0',
        optimizer=dict(name='Adam', lr=.001, weight_decay=.01), fees=[[10, .0835], [30, .12]],
        books=['old20_10', 'current_baseline'], historical_exploratory=True))
    return sha(OUT / 'input_manifest.json')


def audit_task():
    stamp = OUT / 'task_audit.json'
    if stamp.exists():
        assert read(stamp)['input_manifest'] == sha(OUT / 'input_manifest.json')
        return
    state('auditing_original_labels')
    r = rosters()
    data, dates, _, _, _, tr = legacy_inputs()
    registered = read(PARENT / 'dates.json')
    assert dates[tr].astype(str).tolist() == registered['train']
    symbol = pd.Index(data['symbols'])
    gaps, missing = {}, []
    for phase in PHASES:
        values = []
        part = r.loc[r.phase.eq(phase)]
        if phase != 'augmentation':
            assert part.date.astype(str).tolist() == registered[phase]
        for row in part.itertuples():
            t = dates.get_loc(row.date)
            ids = symbol.get_indexer((row.longs + '|' + row.shorts).split('|'))
            assert (ids >= 0).all()
            valid = data['valid'][t, ids] & np.isfinite(data['y'][t, ids])
            returns = np.expm1(np.where(valid, data['y'][t, ids], 0.))
            values.append(np.float32(returns[:40].mean() + returns[40:].mean() + .08 / 52))
            if not valid.all():
                missing.append(dict(phase=phase, date=row.date, variant=row.variant, missing=int((~valid).sum())))
        gaps[phase] = np.array(values)
    with np.load(PARENT / 'old_s42_data.npz') as a:
        for seed in SEEDS:
            with np.load(PARENT / f'old_s{seed}_data.npz') as other:
                for key in ('y', 'vy', 'aug_y', 'aug_w'):
                    np.testing.assert_array_equal(a[key], other[key])
        for got, want in ((gaps['train'], a['y']), (gaps['validation'], a['vy']),
                          (np.r_[gaps['train'], gaps['augmentation']], a['aug_y'])):
            np.testing.assert_array_equal(got > 0, want > 0)
            np.testing.assert_allclose(got, want, atol=2e-7, rtol=1e-6)
        np.testing.assert_allclose(a['aug_w'].sum(), 473, atol=1e-10)
        active = np.flatnonzero(a['aug_w'][:473] < 1)
        assert len(active) == 236
        days = pd.DatetimeIndex(registered['train'])
        for i, day in enumerate(days):
            pos = np.flatnonzero(r.loc[r.phase.eq('augmentation'), 'date'].to_numpy() == day)
            assert len(pos) == (3 if i in active else 0)
            assert abs(a['aug_w'][i] + a['aug_w'][473 + pos].sum() - 1) < 1e-12
    np.save(OUT / 'history_gap.npy', gaps['test'])
    pd.DataFrame(missing).to_csv(OUT / 'missing_returns.csv', index=False)
    write(stamp, dict(status='passed', input_manifest=sha(OUT / 'input_manifest.json'),
        train=473, validation=123, history=295, variants=708, exact_binary_labels=True,
        labels_and_weights_equal_across_three_old_encoders=True, missing_baskets=len(missing),
        history_gap_sha256=sha(OUT / 'history_gap.npy')))


def build_windows(identity):
    stamp = OUT / 'windows.json'
    if stamp.exists():
        saved = read(stamp)
        assert saved['input_manifest'] in (identity, sha(RECOVERY / 'input_manifest.json'))
        for path, digest in saved['files'].items():
            assert sha(path) == digest
        immutable(OUT / 'window_reuse.json', dict(input_manifest=identity, source_input_manifest=saved['input_manifest'],
            windows_sha256=sha(stamp), reason='CUDA visibility recovery only; all source data and window code unchanged'))
        return
    r = rosters()
    pairs = sorted({(row.date, s) for row in r.itertuples() for s in (row.longs + '|' + row.shorts).split('|')})
    keys = pd.DataFrame(pairs, columns=['date', 'symbol'])
    prior = pd.read_csv(PRIOR / 'window_keys.csv', parse_dates=['date'])
    old_index = pd.MultiIndex.from_frame(prior).get_indexer(pd.MultiIndex.from_frame(keys))
    missing = keys.loc[old_index < 0].reset_index(drop=True)
    keys.to_csv(OUT / 'window_keys.csv', index=False)
    missing.to_csv(OUT / 'missing_keys.csv', index=False)
    np.save(OUT / 'prior_index.npy', old_index)
    state('building_missing_windows', total=len(missing), reused=int((old_index >= 0).sum()))
    raw = pd.read_parquet(ROOT / 'data/akshare_580_daily/daily_raw/daily.parquet', columns=['date', 'symbol', 'volume', 'amount'])
    hfq = pd.read_parquet(ROOT / 'data/akshare_580_daily/daily_hfq/daily.parquet', columns=['date', 'symbol', 'open', 'high', 'low', 'close'])
    daily = hfq.merge(raw, on=['date', 'symbol'], validate='one_to_one')
    daily.date = pd.to_datetime(daily.date)
    groups = {s: f.set_index('date').sort_index() for s, f in daily.groupby('symbol')}
    calendar = pd.DatetimeIndex(pd.read_parquet(ROOT / 'data/ashare_v2/calendar/sina_trade_dates.parquet').trade_date)
    arrays = [np.lib.format.open_memmap(OUT / name, mode='w+', dtype=dtype, shape=shape) for name, dtype, shape in
              [('windows.npy', np.float32, (len(missing), 256, 6)), ('observed.npy', bool, (len(missing), 256)),
               ('stamps.npy', np.float32, (len(missing), 256, 5))]]
    coverage = []
    for i, row in enumerate(missing.itertuples(index=False)):
        x, mask, days = daily_window(groups[row.symbol], calendar, row.date)
        arrays[0][i], arrays[1][i] = x, mask
        arrays[2][i] = np.column_stack([days.minute, days.hour, days.weekday, days.day, days.month])
        coverage.append((row.date, row.symbol, int(mask.sum()), int(255 - np.flatnonzero(mask)[-1])))
        if i % 5000 == 0:
            state('building_missing_windows', completed=i, total=len(missing))
    for a in arrays:
        a.flush()
    coverage = pd.concat([prior.assign(i=np.arange(len(prior))).merge(keys, on=['date', 'symbol'])
                          .merge(pd.read_csv(PRIOR / 'coverage.csv', parse_dates=['date']), on=['date', 'symbol'])
                          [['date', 'symbol', 'observed', 'stale']],
                          pd.DataFrame(coverage, columns=['date', 'symbol', 'observed', 'stale'])], ignore_index=True)
    assert len(coverage) == len(keys) and not coverage.duplicated(['date', 'symbol']).any()
    coverage.to_csv(OUT / 'coverage.csv', index=False)
    paths = [OUT / name for name in ('windows.npy', 'observed.npy', 'stamps.npy', 'window_keys.csv', 'missing_keys.csv', 'prior_index.npy', 'coverage.csv')]
    write(stamp, dict(input_manifest=identity, rows=len(keys), missing=len(missing), reused=int((old_index >= 0).sum()),
        min_observed=int(coverage.observed.min()), max_stale=int(coverage.stale.max()), files={str(p): sha(p) for p in paths}))


def extract(family, identity):
    folder = OUT / 'embeddings' / family
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / 'complete.json'
    if complete.exists():
        assert sha(folder / 'vectors.npy') == read(complete)['vectors_sha256']
        return
    state('loading_encoder', family=family)
    encoder = previous.Extractor(family)
    assert encoder.identity == read(PRIOR / 'embeddings' / family / 'complete.json')['model_identity']
    x, masks, stamps = [np.load(OUT / name, mmap_mode='r') for name in ('windows.npy', 'observed.npy', 'stamps.npy')]
    probe = np.array([0, len(x) // 2, len(x) - 1])
    batch = encoder(x[probe], masks[probe], stamps[probe])
    single = np.concatenate([encoder(x[i:i+1], masks[i:i+1], stamps[i:i+1]) for i in probe])
    reverse = encoder(x[probe[::-1]], masks[probe[::-1]], stamps[probe[::-1]])[::-1]
    np.testing.assert_allclose(batch, single, atol=5e-4, rtol=5e-4)
    np.testing.assert_allclose(batch, reverse, atol=5e-4, rtol=5e-4)
    write(folder / 'preflight.json', dict(status='passed', dimension=batch.shape[1],
        batch_error=float(np.abs(batch-single).max()), permutation_error=float(np.abs(batch-reverse).max()),
        frozen_weights=encoder.identity, self_only=True))
    started = time.monotonic()
    for start in range(0, len(x), 256):
        target = folder / f'chunk_{start:06d}.npz'
        meta = target.with_suffix('.json')
        if meta.exists():
            assert sha(target) == read(meta)['sha256'] and read(meta)['input_manifest'] == identity
            continue
        right = min(start + 256, len(x))
        values = np.concatenate([encoder(x[i:min(i+16, right)], masks[i:min(i+16, right)], stamps[i:min(i+16, right)])
                                 for i in range(start, right, 16)])
        temporary = target.with_suffix('.partial.npz')
        np.savez(temporary, vectors=values)
        temporary.replace(target)
        write(meta, dict(input_manifest=identity, sha256=sha(target), start=start, rows=len(values)))
        state('extracting_embeddings', family=family, completed=right, total=len(x), elapsed_s=round(time.monotonic()-started, 1))
    indices = np.load(OUT / 'prior_index.npy')
    old = np.load(PRIOR / 'embeddings' / family / 'vectors.npy', mmap_mode='r')
    target = np.lib.format.open_memmap(folder / 'vectors.npy', mode='w+', dtype=np.float32, shape=(len(indices), batch.shape[1]))
    target[indices >= 0] = old[indices[indices >= 0]]
    missing_positions = np.flatnonzero(indices < 0)
    for start in range(0, len(x), 256):
        with np.load(folder / f'chunk_{start:06d}.npz') as a:
            target[missing_positions[start:start+len(a['vectors'])]] = a['vectors']
    target.flush()
    assert np.isfinite(target).all()
    write(complete, dict(input_manifest=identity, vectors_sha256=sha(folder / 'vectors.npy'), rows=len(indices),
        dimension=batch.shape[1], model_identity=encoder.identity, reused=int((indices >= 0).sum()), encoded=len(x)))
    del encoder, target
    torch.cuda.empty_cache()


def dataset(family, seed, include_history=False):
    with np.load(PARENT / f'old_s{seed}_data.npz') as a:
        data = {k: a[k].copy() for k in ('y', 'vy', 'aug_y', 'aug_w')}
        if family.startswith('old'):
            data.update({k: a[k].copy() for k in ('base', 'vx', 'aug_x')})
            if include_history:
                data['hx'] = a['hx'].copy()
            return data
    keys = pd.read_csv(OUT / 'window_keys.csv', parse_dates=['date'])
    index = pd.MultiIndex.from_frame(keys)
    vectors = np.load(OUT / 'embeddings' / family / 'vectors.npy', mmap_mode='r')
    side = np.array([1.] * 40 + [-1.] * 10, np.float32)
    r = rosters()
    for phase, name in PHASES.items():
        if phase == 'test' and not include_history:
            continue
        positions = np.array([index.get_indexer([(row.date, s) for s in (row.longs + '|' + row.shorts).split('|')])
                              for row in r.loc[r.phase.eq(phase)].itertuples()])
        assert (positions >= 0).all()
        value = np.empty((*positions.shape, vectors.shape[1] + 1), np.float32)
        value[..., :-1] = vectors[positions]
        value[..., -1] = side
        data[name] = value
    data['aug_x'] = np.concatenate([data['base'], data.pop('extra')])
    return data


def model(family, seed, dimension):
    torch.manual_seed(seed)
    core = LegPool(False)
    return core if family == 'old' else ProjectedLegPool(core, dimension, identity=family == 'old_adapter')


def fit(family, seed, suffix, a, device):
    arm = family + '_' + suffix
    path = OUT / 'heads' / f'{arm}_s{seed}.pt'
    meta = path.with_suffix('.json')
    if meta.exists():
        row = read(meta)
        assert sha(path) == row['sha256']
        return row
    state('training', family=family, arm=arm, seed=seed, device=device)
    flat = a['base'].reshape(-1, a['base'].shape[-1])
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    x, y, w = (a['base'], a['y'], np.ones(473)) if suffix == 'plain' else (a['aug_x'], a['aug_y'], a['aug_w'])
    xx = torch.from_numpy((x-mu)/sd).to(device)
    vv = torch.from_numpy((a['vx']-mu)/sd).to(device)
    yy, vy, wt = [torch.tensor(v, dtype=torch.float32, device=device) for v in (y > 0, a['vy'] > 0, w)]
    head = model(family, seed, len(mu)-1).to(device)
    initial = previous.tensor_hash(head)
    opt = torch.optim.Adam(head.parameters(), lr=.001, weight_decay=.01)
    best, trace = np.inf, []
    started = time.monotonic()
    for step in range(1, 101):
        if step == 11:
            if family == 'old':
                head.proj.requires_grad_(False)
            else:
                head.freeze_input()
            frozen_weights = {k: v.clone() for k, v in head.state_dict().items()
                              if k.startswith(('proj.', 'adapter.', 'core.proj.'))}
        opt.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(head(xx).flatten(), yy, reduction='none') * wt).sum() / 473
        loss.backward()
        opt.step()
        with torch.no_grad():
            value = F.binary_cross_entropy_with_logits(head(vv).flatten(), vy).item()
        trace.append(dict(arm=arm, seed=seed, step=step, train_bce=float(loss), val_bce=value))
        if value < best:
            best, selected = value, step
            selected_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    for k, value in frozen_weights.items():
        assert torch.equal(head.state_dict()[k], value), k
    reproduction = None
    if family == 'old':
        ref = torch.load(PARENT / f'{arm}_s{seed}.pt', weights_only=True, map_location='cpu')
        np.testing.assert_array_equal(ref['mu'], mu)
        np.testing.assert_array_equal(ref['sd'], sd)
        reproduction = max(float((v-ref['state'][k]).abs().max()) for k, v in selected_state.items())
        assert reproduction < 2e-6
        curves = pd.read_csv(PARENT / 'training_loss.csv').query('arm==@arm and head_seed==@seed').sort_values('step')
        np.testing.assert_allclose(pd.DataFrame(trace)[['train_bce', 'val_bce']], curves[['train_bce', 'val_bce']], atol=2e-6, rtol=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=selected_state, mu=torch.from_numpy(mu), sd=torch.from_numpy(sd), family=family, seed=seed), path)
    pd.DataFrame(trace).to_csv(path.with_suffix('.csv'), index=False)
    row = dict(family=family, arm=arm, seed=seed, step=selected, val_bce=best, dimension=len(mu)-1,
        device=device, path=str(path), sha256=sha(path), trace_sha256=sha(path.with_suffix('.csv')),
        frozen_after10=True, initial_state=initial, old_max_parameter_error=reproduction, elapsed_s=time.monotonic()-started)
    write(meta, row)
    print('selected', arm, seed, selected, best, flush=True)
    del head, xx, vv
    if device == 'cuda':
        torch.cuda.empty_cache()
    return row


def train(families, device):
    rows = []
    for family in families:
        for seed in SEEDS:
            a = dataset(family, seed)
            for suffix in ('plain', 'fixed5'):
                rows.append(fit(family, seed, suffix, a, device))
            del a
    return rows


def lock_and_predict():
    rows = [read(OUT / 'heads' / f'{family}_{suffix}_s{seed}.json')
            for family in FAMILIES for seed in SEEDS for suffix in ('plain', 'fixed5')]
    assert len(rows) == 24
    for row in rows:
        assert sha(row['path']) == row['sha256']
        assert sha(Path(row['path']).with_suffix('.csv')) == row['trace_sha256']
    immutable(OUT / 'validation_lock.json', dict(input_manifest=sha(OUT / 'input_manifest.json'), selections=rows,
        dates=read(PARENT / 'dates.json'), heads={row['path']: row['sha256'] for row in rows}))
    pd.concat([pd.read_csv(Path(row['path']).with_suffix('.csv')) for row in rows]).to_csv(OUT / 'training_loss.csv', index=False)
    state('locked_scoring', heads=24)
    parts, members, diagnostics = {}, [], []
    dates = read(PARENT / 'dates.json')
    labels = None
    for family in FAMILIES:
        for seed in SEEDS:
            a = dataset(family, seed, include_history=True)
            labels = dict(train=a['y'], validation=a['vy'], test=np.load(OUT / 'history_gap.npy'))
            for row in [r for r in rows if r['family'] == family and r['seed'] == seed]:
                saved = torch.load(row['path'], weights_only=True, map_location='cpu')
                head = model(family, seed, row['dimension']).eval()
                head.load_state_dict(saved['state'])
                for phase, key in (('train', 'base'), ('validation', 'vx'), ('test', 'hx')):
                    with torch.inference_mode():
                        logits = np.concatenate([head((torch.from_numpy(a[key][i:i+32])-saved['mu'])/saved['sd']).flatten().numpy()
                                                 for i in range(0, len(a[key]), 32)])
                    parts.setdefault((row['arm'], phase), []).append(logits)
                    diagnostics.append(dict(arm=row['arm'], seed=seed, phase=phase, **quality(logits, labels[phase])))
                    members += [dict(arm=row['arm'], seed=seed, phase=phase, date=d, logit=float(v)) for d, v in zip(dates[phase], logits)]
            del a
    signals = []
    for (arm, phase), values in parts.items():
        logits = np.mean(values, axis=0)
        diagnostics.append(dict(arm=arm, seed=-1, phase=phase, **quality(logits, labels[phase])))
        signals += [dict(arm=arm, phase=phase, date=d, logit=float(v)) for d, v in zip(dates[phase], logits)]
    for name, value in [('signals', signals), ('member_logits', members), ('quality', diagnostics)]:
        pd.DataFrame(value).to_csv(OUT / f'{name}.csv', index=False)
    control = pd.read_csv(PARENT / 'signals.csv', parse_dates=['date']).set_index('date')
    actual = pd.DataFrame(signals).query('phase=="test"').pivot(index='date', columns='arm', values='logit')
    actual.index = pd.to_datetime(actual.index)
    for suffix in ('plain', 'fixed5'):
        np.testing.assert_allclose(actual['old_'+suffix], control['old_'+suffix], atol=2e-6, rtol=0)
        np.testing.assert_array_equal(actual['old_'+suffix] > 0, control['old_'+suffix] > 0)


def append_leg_returns(weekly, events, fee):
    previous, long_net, short_net = {}, [], []
    groups = dict(tuple(events.groupby('date'))) if not events.empty else {}
    for row in weekly.itertuples():
        entries = list(groups[row.date].itertuples()) if row.date in groups else []
        held = {(int(e.side), e.symbol): float(e.filled) for e in entries if e.filled > 0}
        returns = {(int(e.side), e.symbol): float(e.asset_r) if np.isfinite(e.asset_r) else 0.
                   for e in entries if e.filled > 0}
        by_side = []
        for side in (1, -1):
            turnover = sum(abs(held.get(k, 0.)-previous.get(k, 0.)) for k in sorted(held.keys() | previous.keys()) if k[0] == side)
            gross = sum(side*held[k]*returns[k] for k in sorted(held) if k[0] == side)
            by_side.append(gross-turnover*fee/1e4-(row.borrow_cost if side < 0 else 0.))
        np.testing.assert_allclose(sum(by_side), row.net, atol=1e-12, rtol=0)
        long_net.append(by_side[0]); short_net.append(by_side[1])
        previous = {k: held[k]*(1+returns[k])/(1+row.net) for k in held}
    return weekly.assign(long_net=long_net, short_net=short_net)


def report():
    state('replaying_books')
    _, frame, schedule = frozen.evaluation_frame('test')
    days = pd.DatetimeIndex(read(PARENT / 'dates.json')['test'])
    np.testing.assert_array_equal(schedule.date, days)
    signal = pd.read_csv(OUT / 'signals.csv', parse_dates=['date']).query('phase=="test"').pivot(index='date', columns='arm', values='logit').reindex(days)
    old_data, old_dates, *_ = legacy_inputs()
    scores = pd.concat([pd.DataFrame(dict(date=day, symbol=old_data['symbols'], score_long=old_data['score'][old_dates.get_loc(day)])) for day in days])
    source = frame.merge(scores, on=['date', 'symbol'], validate='one_to_one')
    source['score_short'] = source.score_long
    _, old = ENGINE(source, schedule, signal)
    old = old.loc[old.rule.eq('full')].drop(columns=['rule', 'long_slots']).rename(columns={'fee': 'trade_bps'})
    old = old.merge(schedule, on='date', validate='many_to_one').assign(book='old20_10')
    ref = pd.read_parquet(PARENT / 'weekly.parquet').query('rule=="full"')
    for arm in ('old_plain', 'old_fixed5'):
        both = old.loc[old.arm.eq(arm)].merge(ref.loc[ref.arm.eq(arm)], left_on=['date', 'trade_bps'], right_on=['date', 'fee'], validate='one_to_one')
        assert len(both) == 590
        for c in ('net', 'gross_ret', 'trading_cost', 'borrow_cost', 'turnover'):
            np.testing.assert_allclose(both[c+'_x'], both[c+'_y'], atol=1e-12, rtol=0)
    books = frozen.baskets(frozen.cases()['P6_MUON_SQRELU_linear'], schedule)
    registered = pd.read_csv(frozen.SIGNAL, parse_dates=['date']).set_index('date').fixed_5.reindex(days)
    assert registered.notna().all()
    signal['registered_baseline'] = registered
    def picker(rows, ln, sn, lw, sw):
        day = rows.date.iloc[0]
        return {(s, name): weight/n for s, n, names, weight in
                ((1, 20, books['L20'][day][0], lw), (-1, 10, books['S10'][day][1], sw)) if weight > 0 for name in names}
    pieces = [old]
    for arm in signal:
        for fee, borrow in ((10, .0835), (30, .12)):
            w, events = replay(frame, days, (20, 10, .5, .5), fee, borrow,
                long_share_by_date=dict(zip(days, signal[arm].gt(0).astype(float))), target_picker=picker)
            w = append_leg_returns(w, events, fee)
            pieces.append(w.rename(columns={'close_fallback': 'exit_blocked_or_absent'}).merge(schedule, on='date', validate='one_to_one')
                          .assign(book='current_baseline', arm=arm, trade_bps=fee))
    weekly = pd.concat(pieces, ignore_index=True)
    assert len(weekly) == 10030 and not weekly.duplicated(['book', 'arm', 'trade_bps', 'date']).any()
    archive = pd.read_parquet(frozen.OUT / 'weekly.parquet').query('arm=="P6_MUON_SQRELU_linear" and mode=="frozen_bce"')
    both = weekly.query('book=="current_baseline" and arm=="registered_baseline"').merge(archive, on=['date', 'trade_bps'], validate='one_to_one')
    assert len(both) == 590
    for c in ('net', 'gross_ret', 'trading_cost', 'borrow_cost', 'turnover'):
        np.testing.assert_allclose(both[c+'_x'], both[c+'_y'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(weekly.net, weekly.gross_ret-weekly.trading_cost-weekly.borrow_cost, atol=1e-12, rtol=0)
    metrics, yearly, comparisons, cuts = [], [], [], []
    for (book, arm, fee), g in weekly.groupby(['book', 'arm', 'trade_bps']):
        case = dict(book=book, arm=arm, trade_bps=fee)
        for period, part in [('full', g), ('through2025', g.loc[g.date.dt.year < 2026]), ('post202406', g.loc[g.date >= '2024-07-01'])]:
            metrics.append(dict(**case, period=period, **checked_stats(part), mean_gross_bps=part.gross_ret.mean()*1e4,
                mean_trading_bps=part.trading_cost.mean()*1e4, mean_borrow_bps=part.borrow_cost.mean()*1e4,
                mean_long_net_bps=part.long_net.mean()*1e4, mean_short_net_bps=part.short_net.mean()*1e4))
        for year, part in g.groupby(g.date.dt.year):
            yearly.append(dict(**case, year=int(year), **checked_stats(part)))
    for (book, fee), g in weekly.groupby(['book', 'trade_bps']):
        panel = g.pivot(index='date', columns='arm', values='net').sort_index()
        for family in ('old_adapter', 'kronos', 'chronos'):
            for suffix in ('plain', 'fixed5'):
                arm = family+'_'+suffix
                controls = ['old_'+suffix] + (['old_adapter_'+suffix] if family != 'old_adapter' else [])
                if book == 'current_baseline':
                    controls += ['registered_baseline']
                for control in controls:
                    for period, part in [('full', panel), ('post202406', panel.loc[panel.index >= '2024-07-01'])]:
                        comparisons.append(dict(book=book, trade_bps=fee, arm=arm, control=control, period=period,
                            **paired(part[arm].to_numpy(), part[control].to_numpy())))
                        ranked = (np.log1p(part[arm])-np.log1p(part[control])).sort_values(ascending=False)
                        for n in (0, 1, 3, 5):
                            left = part.drop(index=ranked.index[:n])
                            aa, bb = [float(np.expm1(np.log1p(left[c]).sum())) for c in (arm, control)]
                            cuts.append(dict(book=book, trade_bps=fee, arm=arm, control=control, period=period,
                                             removed=n, candidate_cumulative=aa, control_cumulative=bb, delta=aa-bb))
    weekly.to_parquet(OUT / 'weekly.parquet', index=False)
    for name, value in [('metrics', metrics), ('yearly', yearly), ('paired', comparisons), ('cuts', cuts)]:
        pd.DataFrame(value).to_csv(OUT / f'{name}.csv', index=False)
    return len(weekly)


def run():
    torch.set_num_threads(4)
    previous.state = state
    previous.OUT = OUT
    # Extractor must continue using the pinned weights in the prior batch.
    identity = prepare()
    with previous.exclusive(OUT / 'supervisor.lock'):
        verify_inputs()
        audit_task()
        train(('old', 'old_adapter'), 'cpu')
        build_windows(identity)
        with previous.exclusive(ROOT / 'outputs/dataset_v2/gpu.lock', wait=True):
            verify_inputs()
            previous.OUT = PRIOR
            for family in ('kronos', 'chronos'):
                extract(family, identity)
            train(('kronos', 'chronos'), 'cuda')
        verify_inputs()
        lock_and_predict()
        rows = report()
        verify_inputs()
        files = [OUT / name for name in ('task_audit.json', 'windows.json', 'validation_lock.json', 'training_loss.csv',
                 'signals.csv', 'member_logits.csv', 'quality.csv', 'weekly.parquet', 'metrics.csv', 'yearly.csv', 'paired.csv', 'cuts.csv')]
        write(OUT / 'complete.json', dict(status='complete', heads=24, updates=2400, weekly_rows=rows,
            input_manifest=identity, files={str(p): sha(p) for p in files}))
        state('complete', heads=24, updates=2400, weekly_rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['run', 'verify'])
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=4):
            if args.command == 'run':
                run()
            else:
                verify_inputs()
                done = read(OUT / 'complete.json')
                for path, digest in done['files'].items():
                    assert sha(path) == digest
                print('Input and output hashes verified', flush=True)
    except Exception:
        state('failed', traceback=traceback.format_exc())
        raise
