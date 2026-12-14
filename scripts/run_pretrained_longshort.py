"""Frozen Kronos/Chronos embeddings, matched weekly BCE heads, and stock-book replay."""
import argparse
import copy
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from quant_mvp.pretrained_direction import daily_window, stock_summaries, pool_legs, DirectionBCE

OUT = ROOT / 'outputs/pretrained_longshort_v1'
PARENT = ROOT / 'outputs/p6_linear_native_bce443_v1'
STATE = ROOT / 'outputs/bce_state_channel_v1'
PROTOCOL = ROOT / 'docs/research_20261130_pretrained_longshort_protocol.md'
RESULT = ROOT / 'docs/research_20261130_pretrained_longshort_results.md'
FAMILIES = ('local', 'simple', 'kronos', 'kronos_random', 'kronos_shuffle',
            'chronos', 'chronos_random', 'chronos_shuffle')
SEEDS = (42, 43, 44)
PHASE_KEYS = {'train': 'base', 'validation': 'vx', 'test': 'hx', 'augmentation': 'aug_x'}
MODEL_REVISIONS = {'kronos': '901c26c1332695a2a8f243eb2f37243a37bea320',
                   'tokenizer': '0e0117387f39004a9016484a186a908917e22426',
                   'chronos': '29ec3766d36d6f73f0696f85560a422f50e8498c'}
CHRONOS_SHA = 'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.05)


def immutable(path, value):
    value = json.loads(json.dumps(value))
    if Path(path).exists():
        assert read(path) == value, f'Identity changed: {path}'
    else:
        write(path, value)


def state(status, **values):
    entry = dict(status=status, pid=os.getpid(), updated_at=pd.Timestamp.now(tz='Asia/Shanghai').isoformat(), **values)
    write(OUT / 'state.json', entry)
    print(json.dumps(entry, ensure_ascii=False), flush=True)


@contextmanager
def exclusive(path, wait=False):
    token = dict(pid=os.getpid(), task=OUT.name, started_at=pd.Timestamp.now(tz='Asia/Shanghai').isoformat())
    while True:
        try:
            with Path(path).open('x', encoding='utf8') as stream:
                json.dump(token, stream)
            break
        except FileExistsError:
            if not wait:
                raise RuntimeError(f'Existing lock requires inspection: {path}')
            state('waiting_gpu', owner=read(path))
            time.sleep(15)
    try:
        yield
    finally:
        if Path(path).exists() and read(path) == token:
            Path(path).unlink()


def rosters():
    frame = pd.read_csv(PARENT / 'signal_baskets.csv', parse_dates=['date'])
    frame = frame.loc[frame.family.eq('native')].reset_index(drop=True)
    for phase, count in (('train', 443), ('validation', 123), ('test', 295), ('augmentation', 663)):
        assert len(frame.loc[frame.phase.eq(phase)]) == count
    return frame


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available()
    assert importlib.metadata.version('chronos-forecasting') == '2.3.2'
    commit = subprocess.check_output(['git', '-C', str(OUT / 'vendor/Kronos'), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == '67b630e67f6a18c9e9be918d9b4337c960db1e9a'
    paths = [Path(__file__), ROOT / 'src/quant_mvp/pretrained_direction.py', PROTOCOL,
             PARENT / 'dates.json', PARENT / 'native_s42_data.npz', PARENT / 'signal_baskets.csv',
             PARENT / 'prepared_inputs.json', PARENT / 'validation_lock.json', PARENT / 'signals.csv',
             PARENT / 'weekly.parquet', PARENT / 'complete.json']
    parent = read(PARENT / 'prepared_inputs.json')
    for path in (PARENT / 'native_s42_data.npz', PARENT / 'signal_baskets.csv'):
        assert sha(path) == parent['files'][str(path)]
    snapshot = ROOT / 'outputs/dataset_v2/standard_v1/snapshots/history/manifest.json'
    for path, digest in read(snapshot)['sources'].items():
        assert sha(path) == digest, path
        paths.append(Path(path))
    paths.append(snapshot)
    baseline = ROOT / 'docs/evidence/20261123_combination_baseline/manifest.json'
    for path, digest in read(baseline)['files'].items():
        assert sha(ROOT / path) == digest, path
    paths.append(baseline)
    for phase in ('train', 'validation', 'test'):
        path = STATE / 'exports' / f's42_{phase}.npz'
        assert sha(path) == read(path.with_suffix('.json'))['sha256']
        paths += [path, path.with_suffix('.json')]
    paths += list((OUT / 'models').glob('*/*.safetensors')) + list((OUT / 'models').glob('*/config.json'))
    assert len(list((OUT / 'models').glob('*/*.safetensors'))) >= 2
    # Freeze every local replay dependency so reporting cannot silently change a parent.
    paths += list((ROOT / 'scripts').glob('*.py')) + list((ROOT / 'src/quant_mvp').glob('*.py'))
    paths += list((OUT / 'vendor/Kronos/model').glob('*.py'))
    files = {str(path): sha(path) for path in sorted(set(paths))}
    chronos_weight = OUT / 'models/chronos/model.safetensors'
    if chronos_weight.exists():
        assert sha(chronos_weight) == CHRONOS_SHA
    files[str(chronos_weight)] = CHRONOS_SHA
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'transformers', 'chronos-forecasting', 'numpy', 'pandas', 'scikit-learn', 'huggingface_hub')}
    immutable(OUT / 'input_manifest.json', dict(files=files, versions=versions,
        model_revisions=MODEL_REVISIONS, kronos_commit=commit, families=FAMILIES, seeds=SEEDS))
    for path in (Path(__file__), ROOT / 'src/quant_mvp/pretrained_direction.py', PROTOCOL):
        target = OUT / 'source' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha(target) == sha(path)
        else:
            shutil.copy2(path, target)
    immutable(OUT / 'rule_lock.json', dict(train=443, validation=123, test=295, variants=663,
        families=FAMILIES, seeds=SEEDS, dimension=158, pca=16, history=256,
        pooling=['mean', 'std', 'q10', 'q90'], steps=100, freeze_after=10,
        optimizer=dict(name='Adam', lr=.001, weight_decay=.01),
        select='minimum 123-week validation BCE; earliest tie', threshold=0, fees=[[10, .0835], [30, .12]],
        pretraining_overlap=True, historical_exploratory=True))
    return sha(OUT / 'input_manifest.json')


def verify_inputs():
    for path, digest in read(OUT / 'input_manifest.json')['files'].items():
        assert sha(path) == digest, f'Frozen input changed: {path}'


def build_windows(identity):
    stamp = OUT / 'windows.json'
    if stamp.exists():
        meta = read(stamp)
        assert meta['input_manifest'] == identity
        for path, digest in meta['files'].items():
            assert sha(path) == digest
        return
    r = rosters()
    pairs = sorted({(row.date, name) for row in r.itertuples() for name in
                    row.longs.split('|') + row.shorts.split('|')})
    keys = pd.DataFrame(pairs, columns=['date', 'symbol'])
    keys.to_csv(OUT / 'window_keys.csv', index=False)
    state('building_windows', stock_weeks=len(keys))
    fields = ['open', 'high', 'low', 'close', 'volume', 'amount']
    raw = pd.read_parquet(ROOT / 'data/akshare_580_daily/daily_raw/daily.parquet', columns=['date', 'symbol', 'volume', 'amount'])
    hfq = pd.read_parquet(ROOT / 'data/akshare_580_daily/daily_hfq/daily.parquet', columns=['date', 'symbol', *fields[:4]])
    daily = hfq.merge(raw, on=['date', 'symbol'], validate='one_to_one')
    daily.date = pd.to_datetime(daily.date)
    groups = {name: frame.set_index('date').sort_index() for name, frame in daily.groupby('symbol')}
    calendar = pd.DatetimeIndex(pd.read_parquet(ROOT / 'data/ashare_v2/calendar/sina_trade_dates.parquet').trade_date)
    values = np.lib.format.open_memmap(OUT / 'windows.npy', mode='w+', dtype=np.float32, shape=(len(keys), 256, 6))
    masks = np.lib.format.open_memmap(OUT / 'observed.npy', mode='w+', dtype=bool, shape=(len(keys), 256))
    stamps = np.lib.format.open_memmap(OUT / 'stamps.npy', mode='w+', dtype=np.float32, shape=(len(keys), 256, 5))
    coverage = []
    for i, row in enumerate(keys.itertuples(index=False)):
        x, observed, days = daily_window(groups[row.symbol], calendar, row.date)
        values[i], masks[i] = x, observed
        stamps[i] = np.column_stack([days.minute, days.hour, days.weekday, days.day, days.month])
        coverage.append((row.date, row.symbol, int(observed.sum()), int(255 - np.flatnonzero(observed)[-1])))
        if i % 5000 == 0:
            state('building_windows', completed=i, total=len(keys))
    values.flush(); masks.flush(); stamps.flush()
    scales, simple = stock_summaries(values, masks)
    np.save(OUT / 'scales.npy', scales); np.save(OUT / 'simple.npy', simple)
    pd.DataFrame(coverage, columns=['date', 'symbol', 'observed', 'stale']).to_csv(OUT / 'coverage.csv', index=False)
    paths = [OUT / name for name in ('windows.npy', 'observed.npy', 'stamps.npy', 'scales.npy', 'simple.npy', 'coverage.csv', 'window_keys.csv')]
    write(stamp, dict(input_manifest=identity, stock_weeks=len(keys), files={str(p): sha(p) for p in paths},
        min_observed=int(np.min(masks.sum(1))), max_stale=int(max(row[-1] for row in coverage))))


def tensor_hash(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Extractor:
    def __init__(self, family):
        self.family = family
        self.device = 'cuda'
        torch.manual_seed(61130)
        if family.startswith('kronos'):
            sys.path.insert(0, str(OUT / 'vendor/Kronos'))
            from model import Kronos, KronosTokenizer
            if family.endswith('random'):
                self.tokenizer = KronosTokenizer(**read(OUT / 'models/tokenizer/config.json'))
                self.model = Kronos(**read(OUT / 'models/kronos/config.json'))
            else:
                self.tokenizer = KronosTokenizer.from_pretrained(str(OUT / 'models/tokenizer'))
                self.model = Kronos.from_pretrained(str(OUT / 'models/kronos'))
            self.tokenizer.eval().requires_grad_(False).to(self.device)
            self.model.eval().requires_grad_(False).to(self.device)
            self.identity = dict(model=tensor_hash(self.model), tokenizer=tensor_hash(self.tokenizer))
        else:
            from chronos import Chronos2Pipeline
            from chronos.chronos2.model import Chronos2Model
            from chronos.chronos2.config import Chronos2CoreConfig
            if family.endswith('random'):
                self.model = Chronos2Pipeline(Chronos2Model(Chronos2CoreConfig.from_pretrained(str(OUT / 'models/chronos'))))
                self.model.model.to(self.device)
            else:
                self.model = Chronos2Pipeline.from_pretrained(str(OUT / 'models/chronos'), device_map=self.device)
            self.model.model.eval().requires_grad_(False)
            self.identity = dict(model=tensor_hash(self.model.model))

    def to(self, device):
        self.device = device
        if self.family.startswith('kronos'):
            self.model.to(device); self.tokenizer.to(device)
            # Upstream RoPE caches are plain attributes and do not follow Module.to().
            for root in (self.model, self.tokenizer):
                for module in root.modules():
                    if hasattr(module, 'seq_len_cached'):
                        module.seq_len_cached = module.cos_cached = module.sin_cached = None
        else:
            self.model.model.to(device)

    @torch.inference_mode()
    def __call__(self, x, mask, stamps):
        if self.family.startswith('kronos'):
            normalized = np.clip((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-5), -5, 5)
            tensor = torch.from_numpy(normalized.copy()).to(self.device)
            tokens = self.tokenizer.encode(tensor, half=True)
            _, context = self.model.decode_s1(*tokens, stamp=torch.from_numpy(stamps.copy()).to(self.device))
            result = context[:, -1].cpu().numpy()
        else:
            context = np.swapaxes(x, 1, 2).copy()
            context = np.where(mask[:, None, :], context, np.nan)
            embeddings, _ = self.model.embed(context, context_length=256, batch_size=6 * len(x))
            assert len(embeddings) == len(x) and embeddings[0].shape[1] == 18
            result = np.stack([value[:, -3, :].reshape(-1).numpy() for value in embeddings])
        assert np.isfinite(result).all()
        return result.astype(np.float32)


def extract(family, identity):
    folder = OUT / 'embeddings' / family
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / 'complete.json'
    if complete.exists():
        meta = read(complete)
        assert meta['input_manifest'] == identity
        assert sha(folder / 'vectors.npy') == meta['vectors_sha256']
        return
    state('loading_encoder', family=family)
    if family.startswith('chronos'):
        weight = OUT / 'models/chronos/model.safetensors'
        assert weight.is_file() and sha(weight) == CHRONOS_SHA, 'Pinned Chronos download must finish before extraction'
    encoder = Extractor(family)
    immutable(folder / 'model_identity.json', dict(input_manifest=identity, family=family, **encoder.identity))
    x, masks, stamps = [np.load(OUT / name, mmap_mode='r') for name in ('windows.npy', 'observed.npy', 'stamps.npy')]
    probe = np.array([0, len(x) // 2, len(x) - 1])
    batch = encoder(x[probe], masks[probe], stamps[probe])
    single = np.concatenate([encoder(x[i:i+1], masks[i:i+1], stamps[i:i+1]) for i in probe])
    np.testing.assert_allclose(batch, single, atol=5e-4, rtol=5e-4)
    again = encoder(x[probe[::-1]], masks[probe[::-1]], stamps[probe[::-1]])[::-1]
    np.testing.assert_allclose(batch, again, atol=5e-4, rtol=5e-4)
    encoder.to('cpu')
    cpu = encoder(x[probe[:1]], masks[probe[:1]], stamps[probe[:1]])
    np.testing.assert_allclose(cpu, batch[:1], atol=3e-3, rtol=3e-3)
    encoder.to('cuda')
    write(folder / 'preflight.json', dict(status='passed', batch_max_error=float(np.abs(batch - single).max()),
        permutation_max_error=float(np.abs(batch - again).max()), cpu_cuda_max_error=float(np.abs(cpu - batch[:1]).max()),
        dimension=batch.shape[1], finite=True, self_only=True))
    started = time.monotonic()
    chunk_size = 256
    for start in range(0, len(x), chunk_size):
        target = folder / f'chunk_{start:06d}.npz'
        meta = target.with_suffix('.json')
        if meta.exists():
            assert sha(target) == read(meta)['sha256'] and read(meta)['input_manifest'] == identity
            continue
        parts = []
        for left in range(start, min(start + chunk_size, len(x)), 16):
            right = min(left + 16, start + chunk_size, len(x))
            parts.append(encoder(x[left:right], masks[left:right], stamps[left:right]))
        vectors = np.concatenate(parts)
        temporary = target.with_suffix('.partial.npz')
        np.savez(temporary, vectors=vectors)
        temporary.replace(target)
        write(meta, dict(sha256=sha(target), input_manifest=identity, start=start, rows=len(vectors)))
        done = min(start + chunk_size, len(x))
        state('extracting_embeddings', family=family, completed=done, total=len(x), elapsed_s=round(time.monotonic() - started, 2))
    target = np.lib.format.open_memmap(folder / 'vectors.npy', mode='w+', dtype=np.float32, shape=(len(x), batch.shape[1]))
    for start in range(0, len(x), chunk_size):
        with np.load(folder / f'chunk_{start:06d}.npz') as saved:
            target[start:start+len(saved['vectors'])] = saved['vectors']
    target.flush()
    variance = np.std(target[::max(1, len(x)//2000)], axis=0)
    assert np.count_nonzero(variance > 1e-6) >= 16, 'Collapsed representation'
    write(complete, dict(input_manifest=identity, vectors_sha256=sha(folder / 'vectors.npy'), rows=len(x),
        dimension=batch.shape[1], varying_dimensions=int(np.count_nonzero(variance > 1e-6)), model_identity=encoder.identity))
    del encoder, target
    torch.cuda.empty_cache()


def build_features(family, identity):
    path = OUT / f'{family}_data.npz'
    stamp = path.with_suffix('.json')
    if stamp.exists():
        assert read(stamp)['input_manifest'] == identity and read(stamp)['sha256'] == sha(path)
        return
    state('building_pooled_features', family=family)
    frame = rosters()
    keys = pd.read_csv(OUT / 'window_keys.csv', parse_dates=['date'])
    index = {(row.date, row.symbol): i for i, row in enumerate(keys.itertuples(index=False))}
    ids = {phase: np.array([[index[row.date, name] for name in row.longs.split('|') + row.shorts.split('|')]
            for row in frame.loc[frame.phase.eq(phase)].itertuples()], dtype=np.int64) for phase in PHASE_KEYS}
    scales = np.load(OUT / 'scales.npy')
    with np.load(PARENT / 'native_s42_data.npz') as saved:
        labels = {k: saved[k].copy() for k in ('y', 'vy', 'hy', 'aug_y', 'aug_w')}
        if family == 'local':
            source = {phase: saved[key][..., :128].copy() for phase, key in PHASE_KEYS.items()}
            source['augmentation'] = source['augmentation'][443:]
    if family != 'local':
        original = family.replace('_shuffle', '')
        filename = OUT / 'simple.npy' if family == 'simple' else OUT / 'embeddings' / original / 'vectors.npy'
        vectors = np.load(filename, mmap_mode='r')
        used_ids = {phase: values.copy() for phase, values in ids.items()}
        if family.endswith('_shuffle'):
            for day, group in keys.groupby('date', sort=True):
                rows = group.index.to_numpy()
                rng = np.random.default_rng(np.random.SeedSequence([61130, int(day.strftime('%Y%m%d'))]))
                mapping = dict(zip(rows, rng.permutation(rows)))
                for phase in used_ids:
                    mask = keys.date.iloc[used_ids[phase][:, 0]].eq(day).to_numpy()
                    if mask.any():
                        used_ids[phase][mask] = np.vectorize(mapping.__getitem__)(used_ids[phase][mask])
        source = {phase: vectors[values] for phase, values in used_ids.items()}
    flat = source['train'].reshape(-1, source['train'].shape[-1]).astype(np.float64)
    center, scale = flat.mean(0), np.maximum(flat.std(0), 1e-6)
    pca = PCA(n_components=16, svd_solver='randomized', random_state=61130).fit((flat - center) / scale)
    np.savez(OUT / f'{family}_pca.npz', center=center, scale=scale, components=pca.components_, mean=pca.mean_,
             explained_variance_ratio=pca.explained_variance_ratio_)
    market_by_day = {}
    for phase in ('train', 'validation', 'test'):
        rows = frame.loc[frame.phase.eq(phase)]
        with np.load(STATE / 'exports' / f's42_{phase}.npz') as saved:
            np.testing.assert_array_equal(pd.DatetimeIndex(saved['dates']), pd.DatetimeIndex(rows.date))
            symbols = pd.Index(saved['symbols'])
            for t, row in enumerate(rows.itertuples()):
                positions = symbols.get_indexer(row.longs.split('|') + row.shorts.split('|'))
                current = saved['context'][t, positions, :6]
                np.testing.assert_allclose(current, np.broadcast_to(current[:1], current.shape), rtol=0, atol=1e-7)
                market_by_day[row.date] = current[0].copy()
    pooled = {}
    for phase, values in source.items():
        shape = values.shape
        z = pca.transform((values.reshape(-1, shape[-1]) - center) / scale).reshape(shape[0], 50, 16)
        dates = frame.loc[frame.phase.eq(phase), 'date']
        pooled[PHASE_KEYS[phase]] = pool_legs(z, scales[ids[phase]], np.stack([market_by_day[d] for d in dates]))
    pooled['aug_x'] = np.concatenate([pooled['base'], pooled['aug_x']])
    assert [len(pooled[k]) for k in ('base', 'vx', 'hx', 'aug_x')] == [443, 123, 295, 1106]
    temporary = path.with_suffix('.partial.npz')
    np.savez(temporary, **pooled, **labels)
    temporary.replace(path)
    write(stamp, dict(input_manifest=identity, sha256=sha(path), pca_sha256=sha(OUT / f'{family}_pca.npz'),
        pca_fit_base_rows=443*50, pca_explained_variance=float(pca.explained_variance_ratio_.sum())))


def train(identity):
    selections, traces = [], []
    for family in FAMILIES:
        with np.load(OUT / f'{family}_data.npz') as data:
            mu, sd = data['base'].mean(0), data['base'].std(0) + 1e-6
            for suffix in ('plain', 'fixed5'):
                arm = family + '_' + suffix
                x, y, w = (data['base'], data['y'], np.ones(443)) if suffix == 'plain' else (data['aug_x'], data['aug_y'], data['aug_w'])
                xx, vx = [torch.tensor((v - mu) / sd) for v in (x, data['vx'])]
                yy, vy = [torch.tensor(v > 0, dtype=torch.float32) for v in (y, data['vy'])]
                weights = torch.tensor(w, dtype=torch.float32)
                assert np.isclose(w.sum(), 443)
                for seed in SEEDS:
                    path = OUT / 'heads' / f'{arm}_s{seed}.pt'
                    commit = path.with_suffix('.json')
                    key = dict(input_manifest=identity, data=sha(OUT / f'{family}_data.npz'), seed=seed, arm=arm)
                    if commit.exists():
                        saved = read(commit)
                        assert saved['identity'] == key and saved['sha256'] == sha(path)
                        selections.append(saved['selection']); traces.extend(saved['trace'])
                        continue
                    state('training_bce', arm=arm, seed=seed)
                    torch.manual_seed(seed)
                    head = DirectionBCE()
                    optimizer = torch.optim.Adam(head.parameters(), lr=.001, weight_decay=.01)
                    best, trace = np.inf, []
                    for step in range(1, 101):
                        if step == 11:
                            head[0].requires_grad_(False)
                            frozen = [value.detach().clone() for value in head[0].parameters()]
                        optimizer.zero_grad()
                        loss = (F.binary_cross_entropy_with_logits(head(xx).flatten(), yy, reduction='none') * weights).sum() / 443
                        loss.backward(); optimizer.step()
                        with torch.no_grad():
                            value = F.binary_cross_entropy_with_logits(head(vx).flatten(), vy).item()
                        trace.append(dict(arm=arm, seed=seed, step=step, train_bce=float(loss.detach()), val_bce=value))
                        if value < best:
                            best, chosen, selected = value, step, copy.deepcopy(head.state_dict())
                    assert all(torch.equal(a, b) for a, b in zip(frozen, head[0].parameters()))
                    head.load_state_dict(selected)
                    with torch.inference_mode():
                        check = F.binary_cross_entropy_with_logits(head(vx).flatten(), vy).item()
                    assert check == best
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix('.tmp')
                    torch.save(dict(state=selected, mu=torch.from_numpy(mu), sd=torch.from_numpy(sd)), temporary)
                    temporary.replace(path)
                    row = dict(arm=arm, family=family, seed=seed, step=chosen, val_bce=best, path=str(path))
                    write(commit, dict(identity=key, selection=row, trace=trace, sha256=sha(path)))
                    selections.append(row); traces.extend(trace)
    assert len(selections) == 48 and len(traces) == 4800
    pd.DataFrame(traces).to_csv(OUT / 'training_loss.csv', index=False)
    immutable(OUT / 'validation_lock.json', dict(input_manifest=identity, selections=selections,
        heads={row['path']: sha(row['path']) for row in selections}, trace=sha(OUT / 'training_loss.csv')))


def quality(logits, gap):
    target = np.asarray(gap) > 0
    logits = np.asarray(logits, float)
    correct = (logits > 0) == target
    return dict(weeks=len(gap), bce=float((np.logaddexp(0, logits) - logits * target).mean()),
        auc=float(roc_auc_score(target, logits)), accuracy=float(correct.mean()),
        balanced_accuracy=float(np.mean([correct[target == k].mean() for k in (False, True)])),
        positive_rate=float((logits > 0).mean()), label_positive_rate=float(target.mean()))


def predict():
    lock = read(OUT / 'validation_lock.json')
    assert len(lock['heads']) == 48
    for path, digest in lock['heads'].items():
        assert sha(path) == digest
    frame = rosters()
    dates = {phase: frame.loc[frame.phase.eq(phase), 'date'].to_numpy() for phase in ('train', 'validation', 'test')}
    parts, members, diagnostics = {}, [], []
    for row in lock['selections']:
        saved = torch.load(row['path'], weights_only=True, map_location='cpu')
        head = DirectionBCE().eval(); head.load_state_dict(saved['state'])
        with np.load(OUT / f'{row["family"]}_data.npz') as data, torch.inference_mode():
            for phase, key, label in (('train', 'base', 'y'), ('validation', 'vx', 'vy'), ('test', 'hx', 'hy')):
                values = head((torch.from_numpy(data[key]) - saved['mu']) / saved['sd']).flatten().numpy()
                parts.setdefault((row['arm'], phase), []).append(values)
                diagnostics.append(dict(arm=row['arm'], seed=row['seed'], phase=phase, **quality(values, data[label])))
                members.extend(dict(arm=row['arm'], seed=row['seed'], phase=phase, date=day, logit=float(value)) for day, value in zip(dates[phase], values))
    signals = []
    with np.load(PARENT / 'native_s42_data.npz') as data:
        labels = dict(train=data['y'], validation=data['vy'], test=data['hy'])
    for (arm, phase), values in parts.items():
        logits = np.mean(values, axis=0)
        diagnostics.append(dict(arm=arm, seed=-1, phase=phase, **quality(logits, labels[phase])))
        signals.extend(dict(arm=arm, phase=phase, date=day, logit=float(value)) for day, value in zip(dates[phase], logits))
    for name, rows in (('signals', signals), ('member_logits', members), ('quality', diagnostics)):
        pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False)


def report():
    import replay_p6_linear_frozen_bce as frozen
    from eval_weekly_architecture import replay
    from report_rolling_anchor_seeds import checked_stats, paired
    state('replaying_stock_books')
    _, frame, schedule = frozen.evaluation_frame('test')
    days = pd.DatetimeIndex(rosters().query('phase=="test"').date)
    np.testing.assert_array_equal(schedule.date, days)
    books = frozen.baskets(frozen.cases()['P6_MUON_SQRELU_linear'], schedule)
    signal = pd.read_csv(OUT / 'signals.csv', parse_dates=['date']).query('phase=="test"')
    pieces = []
    def picker(rows, ln, sn, lw, sw):
        day = rows.date.iloc[0]
        return {(side, name): weight / count for side, count, names, weight in
                ((1, 20, books['L20'][day][0], lw), (-1, 10, books['S10'][day][1], sw)) if weight > 0 for name in names}
    for arm, part in signal.groupby('arm', sort=True):
        logits = part.set_index('date').reindex(days).logit
        assert logits.notna().all()
        for fee, borrow in ((10, .0835), (30, .12)):
            week, _ = replay(frame, days, (20, 10, .5, .5), fee, borrow,
                             long_share_by_date=dict(zip(days, logits.gt(0).astype(float))), target_picker=picker)
            pieces.append(week.rename(columns={'close_fallback': 'exit_blocked_or_absent'}).merge(schedule, on='date', validate='one_to_one').assign(arm=arm, trade_bps=fee, borrow_annual=borrow))
        state('replaying_stock_books', completed_arm=arm)
    archive = pd.read_parquet(PARENT / 'weekly.parquet')
    for arm in ('old473_frozen', 'fixed50'):
        pieces.append(archive.loc[archive.arm.eq(arm)].drop(columns='rule'))
    for suffix in ('plain', 'fixed5'):
        pieces.append(archive.loc[archive.arm.eq('native_' + suffix) & archive.rule.eq('full')].drop(columns='rule').assign(arm='native_original_' + suffix))
    weekly = pd.concat(pieces, ignore_index=True)
    assert len(weekly) == 20 * 2 * 295 and not weekly.duplicated(['arm', 'trade_bps', 'date']).any()
    np.testing.assert_allclose(weekly.net, weekly.gross_ret - weekly.trading_cost - weekly.borrow_cost, atol=1e-12, rtol=0)
    metrics, yearly, comparisons, cuts = [], [], [], []
    for key, group in weekly.groupby(['arm', 'trade_bps', 'borrow_annual']):
        case = dict(zip(['arm', 'trade_bps', 'borrow_annual'], key))
        for period, selected in (('full', group), ('through2025', group.loc[group.date.dt.year < 2026]),
                                 ('post202406', group.loc[group.date >= '2024-07-01'])):
            metrics.append(dict(**case, period=period, **checked_stats(selected),
                mean_gross_bps=selected.gross_ret.mean()*10000,
                mean_trading_bps=selected.trading_cost.mean()*10000, mean_borrow_bps=selected.borrow_cost.mean()*10000))
        for year, selected in group.groupby(group.date.dt.year):
            yearly.append(dict(**case, year=int(year), **checked_stats(selected)))
    for fee, group in weekly.groupby('trade_bps'):
        panel = group.pivot(index='date', columns='arm', values='net').sort_index()
        for model in ('kronos', 'chronos'):
            for suffix in ('plain', 'fixed5'):
                arm = model + '_' + suffix
                for control in ('local_' + suffix, 'simple_' + suffix, model + '_random_' + suffix,
                                model + '_shuffle_' + suffix, 'old473_frozen'):
                    for period, selected in (('full', panel), ('post202406', panel.loc[panel.index >= '2024-07-01'])):
                        comparisons.append(dict(arm=arm, control=control, trade_bps=fee, period=period,
                            **paired(selected[arm].to_numpy(), selected[control].to_numpy())))
                        ranked = (np.log1p(selected[arm]) - np.log1p(selected[control])).sort_values(ascending=False)
                        for count in (0, 1, 3, 5):
                            remaining = selected.drop(index=ranked.index[:count])
                            a, b = [float(np.expm1(np.log1p(remaining[column]).sum())) for column in (arm, control)]
                            cuts.append(dict(arm=arm, control=control, trade_bps=fee, period=period,
                                removed=count, candidate_cumulative=a, control_cumulative=b, delta=a-b))
    tables = dict(metrics=pd.DataFrame(metrics), yearly=pd.DataFrame(yearly), paired=pd.DataFrame(comparisons), cuts=pd.DataFrame(cuts))
    weekly.to_parquet(OUT / 'weekly.parquet', index=False)
    for name, table in tables.items():
        table.to_csv(OUT / f'{name}.csv', index=False)
    quality_table = pd.read_csv(OUT / 'quality.csv')
    view = tables['metrics'].copy()
    for field in ('cagr', 'max_drawdown', 'mean_turnover'):
        view[field] *= 100
    text = ['# 冻结外部股票表示的周频全多空BCE对照结果',
        '2026-11-30 Asia/Shanghai。complete。[协议](research_20261130_pretrained_longshort_protocol.md)。',
        '48头4800步，8来源×0/5%×三初始化，同443/123/295、新P6线性40/10信号名单与标签、实际L20/S10。'
        '统一PCA16及两腿mean/std/q10/q90、共同尺度与6市场通道，158→32→1头。'
        '外部每种只有一个编码器，三seed仅头初始化；local为同seed42本地表示接相同新头。',
        '所有历史已读；Kronos预训练截至2024-06，旧验证和早期历史有时间污染，Chronos覆盖未知。'
        'post202406也只是探索性分期，不能称新独立OOS。没有自动升级baseline或实盘部署。',
        '## 同期收益与风险', 'CAGR/MDD/换手单位%，2026部分年度。',
        view[['arm', 'trade_bps', 'period', 'weeks', 'cagr', 'max_drawdown', 'sharpe', 'mean_turnover']].to_markdown(index=False, floatfmt='.4f'),
        '## 概率质量', quality_table.query('seed==-1').to_markdown(index=False, floatfmt='.5f'),
        '## 验证选择', pd.DataFrame(read(OUT / 'validation_lock.json')['selections']).drop(columns='path').to_markdown(index=False),
        '## 证据', f'输入清单SHA `{sha(OUT / "input_manifest.json")}`，验证锁SHA `{sha(OUT / "validation_lock.json")}`。'
        '完整周账、逐年、配对区间、删周、覆盖审计、PCA与逐股缓存位于outputs/pretrained_longshort_v1；'
        '全部模型/预处理/源码固定，负对照完整保留。行情和权重仅本机，未核异地备份。'
        '继承幸存池、回溯复权/行业、样本内名单与本地表示、融券资格/开盘成交代理限制。']
    RESULT.write_text('\n\n'.join(text) + '\n', encoding='utf8')
    return len(weekly)


def run():
    with exclusive(OUT / 'supervisor.lock'):
        identity = prepare()
        if (OUT / 'complete.json').exists():
            verify_inputs()
            for path, digest in read(OUT / 'complete.json')['files'].items():
                assert sha(path) == digest
            print('Completed batch identities verified', flush=True)
            return
        build_windows(identity)
        with exclusive(ROOT / 'outputs/dataset_v2/gpu.lock', wait=True):
            for family in ('kronos', 'kronos_random', 'chronos', 'chronos_random'):
                extract(family, identity)
        for family in FAMILIES:
            build_features(family, identity)
        train(identity)
        predict()
        weekly_rows = report()
        verify_batch()
        verify_inputs()
        paths = [OUT / f'{name}.csv' for name in ('signals', 'member_logits', 'quality', 'training_loss', 'metrics', 'yearly', 'paired', 'cuts')]
        paths += [OUT / 'weekly.parquet', OUT / 'validation_lock.json', RESULT]
        write(OUT / 'complete.json', dict(status='complete', heads=48, steps=4800, weekly_rows=weekly_rows,
            input_manifest=identity, files={str(path): sha(path) for path in paths}))
        state('complete', heads=48, steps=4800, weekly_rows=weekly_rows)


def verify_batch():
    lock = read(OUT / 'validation_lock.json')
    trace = pd.read_csv(OUT / 'training_loss.csv')
    assert len(trace) == 4800 and len(lock['selections']) == 48
    with np.load(PARENT / 'native_s42_data.npz') as original:
        for family in FAMILIES:
            with np.load(OUT / f'{family}_data.npz') as data:
                for key in ('y', 'vy', 'hy', 'aug_y', 'aug_w'):
                    np.testing.assert_array_equal(data[key], original[key])
            info = read(OUT / f'{family}_data.json')
            assert info['sha256'] == sha(OUT / f'{family}_data.npz')
    for row in lock['selections']:
        values = trace.loc[trace.arm.eq(row['arm']) & trace.seed.eq(row['seed'])].sort_values('step')
        assert values.step.tolist() == list(range(1, 101))
        assert int(values.loc[values.val_bce.idxmin(), 'step']) == row['step']
        assert sha(row['path']) == lock['heads'][row['path']]
    members = pd.read_csv(OUT / 'member_logits.csv', parse_dates=['date'])
    signals = pd.read_csv(OUT / 'signals.csv', parse_dates=['date'])
    actual = members.groupby(['arm', 'phase', 'date']).logit.apply(lambda v: float(np.asarray(v, np.float32).mean())).sort_index()
    expected = signals.set_index(['arm', 'phase', 'date']).logit.sort_index()
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=1e-6)
    weekly = pd.read_parquet(OUT / 'weekly.parquet')
    assert len(weekly) == 11800
    reference = pd.read_parquet(PARENT / 'weekly.parquet')
    for arm in ('old473_frozen', 'fixed50'):
        a = weekly.loc[weekly.arm.eq(arm)].sort_values(['trade_bps', 'date'])
        b = reference.loc[reference.arm.eq(arm)].sort_values(['trade_bps', 'date'])
        for key in ('net', 'gross_ret', 'trading_cost', 'borrow_cost', 'turnover'):
            np.testing.assert_array_equal(a[key], b[key])
    write(OUT / 'acceptance.json', dict(status='passed', heads=48, updates=4800,
        same_labels_and_augmentation=True, selections_and_logits=True, reference_weekly_equal=True,
        weekly_rows=len(weekly), validation_lock=sha(OUT / 'validation_lock.json')))


def self_check():
    import pytest
    result = pytest.main(['-q', str(ROOT / 'tests/test_pretrained_direction.py')])
    assert result == 0
    print('pretrained direction self-check passed', flush=True)


def fetch_chronos():
    """Resume a stalled hub transfer in bounded HTTP ranges; verify the hub LFS SHA."""
    from concurrent.futures import ThreadPoolExecutor
    import requests
    folder = OUT / 'models/chronos'
    final = folder / 'model.safetensors'
    if final.exists():
        assert sha(final) == CHRONOS_SHA
        return
    size = 477930472
    partials = list((folder / '.cache/huggingface/download').glob('*.incomplete'))
    prefix = max(partials, key=lambda p: p.stat().st_size) if partials else None
    offset = prefix.stat().st_size if prefix else 0
    target = folder / 'http_chunks'
    target.mkdir(exist_ok=True)
    def chunk(start):
        end = min(start + 4*1024*1024, size)
        path = target / f'{start}.part'
        if path.exists() and path.stat().st_size == end-start:
            return path
        url = f'https://huggingface.co/amazon/chronos-2/resolve/{MODEL_REVISIONS["chronos"]}/model.safetensors?download=true&range_start={start}'
        for attempt in range(5):
            try:
                response = requests.get(url, headers={'Range': f'bytes={start}-{end-1}'}, timeout=(15, 45))
                response.raise_for_status()
                assert response.headers['Content-Range'] == f'bytes {start}-{end-1}/{size}'
                assert len(response.content) == end-start
                path.write_bytes(response.content)
                print('downloaded', start, end, flush=True)
                return path
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1+attempt)
    starts = list(range(offset, size, 4*1024*1024))
    with ThreadPoolExecutor(max_workers=6) as executor:
        chunks = list(executor.map(chunk, starts))
    joined = folder / 'model.joining'
    with joined.open('wb') as stream:
        if prefix:
            with prefix.open('rb') as source:
                shutil.copyfileobj(source, stream)
        for path in chunks:
            with path.open('rb') as source:
                shutil.copyfileobj(source, stream)
    assert joined.stat().st_size == size and sha(joined) == CHRONOS_SHA
    joined.replace(final)
    print('Pinned Chronos weights downloaded and SHA256 verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--fetch-chronos', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        try:
            self_check() if args.self_check else fetch_chronos() if args.fetch_chronos else verify_batch() if args.verify else run() if args.run else parser.print_help()
        except Exception:
            if args.fetch_chronos:
                write(OUT / 'download_failure.json', dict(error=traceback.format_exc()))
            else:
                state('failed', error=traceback.format_exc())
            raise
