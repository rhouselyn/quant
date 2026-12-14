"""Prepare, preflight, train, and report the single-seed grouped-FFN trial."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(os.environ.get('QUANT_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
OUT = ROOT / 'outputs/grouped_ffn_single_seed_v1'
SOURCE = OUT / 'frozen_source'
TRAIN = ROOT / 'outputs/dataset_v2/snapshots/BQ_F0_r2'
STANDARD = ROOT / 'outputs/dataset_v2/standard_v1/snapshots'
TAPE = ROOT / 'outputs/dataset_v2/replay_inputs_full/raw_open.parquet'
ELIGIBILITY = TAPE.with_name('eligibility.parquet')
OOF = ROOT / 'outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed42/oof_source.parquet'
PARENT_RUN = ROOT / 'outputs/p6_muon_seeds_v1/seed42/runs/research_P6_MUON_SQRELU_F0_s42_a1'
PARENT_VALIDATION = ROOT / 'outputs/p6_muon_seeds_v1/seed42/scores/P6_MUON_SQRELU/validation.parquet'
PARENT_TEST = ROOT / 'outputs/p6_muon_seeds_v1/seed42/scores/P6_MUON_SQRELU/test.parquet'
PARENT_LOCK = ROOT / 'outputs/p6_muon_seeds_v1/seed42/selections/P6_MUON_SQRELU/lock.json'
PROTOCOL = ROOT / 'docs/research_20261201_grouped_ffn_single_seed_protocol.md'
CURRENT_CHAIN_DONE = ROOT / 'outputs/dyt_cs_soft_industry_v1/report/complete.json'
PYTHON = ROOT / 'outputs/pretrained_longshort_v1/venv/Scripts/python.exe'
ARMS = ('IND_FFN4_L4', 'GMMBIC_FFN4_L4')
FEATURES = ('ret1 ret2 ret5 ret10 ret20 ret60 oc hl close_pos vol5 vol20 vol60 '
            'mom5 mom20 mom60 vlog vchg volume_z5 volume_z20 volume_z60 range5 '
            'range20 range60 amount_z20 d_on d_in dfront d_onn d_back d_mon score_long').split()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, path)


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError(f'immutable JSON differs: {path}')
    else:
        write_json(path, value)


def immutable_text(path, value):
    path = Path(path)
    if path.exists():
        if path.read_text(encoding='utf-8') != value:
            raise ValueError(f'immutable text differs: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding='utf-8')


def command(script, *args):
    environment = os.environ.copy()
    environment['PYTHONPATH'] = os.pathsep.join((str(SOURCE / 'src'), str(SOURCE / 'scripts')))
    environment['QUANT_PROJECT_ROOT'] = str(ROOT)
    environment['PYTHONDONTWRITEBYTECODE'] = '1'
    argv = [str(PYTHON), '-B', '-u', str(SOURCE / 'scripts' / script), *map(str, args)]
    print(json.dumps(argv, ensure_ascii=False), flush=True)
    subprocess.run(argv, cwd=ROOT, env=environment, check=True)


def build_gmm_routes():
    path = OUT / 'groups/gradient_gmm.json'
    universe_path = TRAIN / 'universe.csv'
    input_hashes = {'oof': sha(OOF), 'universe': sha(universe_path)}
    if path.exists():
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload.get('input_sha256') != input_hashes:
            raise ValueError('frozen GMM routes have different inputs')
        return payload
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    frame = pd.read_parquet(OOF, columns=['date', 'symbol', 'long_r', *FEATURES])
    frame = frame.loc[frame.date.lt(pd.Timestamp('2018-01-01'))].copy()
    frame['target'] = frame.long_r - frame.groupby('date').long_r.transform('mean')
    finite = np.isfinite(frame[['target', *FEATURES]]).all(axis=1)
    frame = frame.loc[finite]
    x = StandardScaler().fit_transform(frame[FEATURES])
    row_gradients = -x * frame.target.to_numpy()[:, None]
    gradients = (pd.DataFrame(row_gradients, columns=FEATURES)
                 .assign(symbol=frame.symbol.to_numpy()).groupby('symbol').mean())
    signatures = StandardScaler().fit_transform(gradients)
    candidates, fitted = [], {}
    for groups in range(1, 30):
        model = GaussianMixture(
            groups, covariance_type='diag', reg_covar=1e-5,
            n_init=10, max_iter=1000, random_state=42).fit(signatures)
        labels = model.predict(signatures)
        counts = np.bincount(labels, minlength=groups)
        candidates.append(dict(k=groups, bic=float(model.bic(signatures)),
                               aic=float(model.aic(signatures)), min_group=int(counts.min()),
                               max_group=int(counts.max()), counts=counts.tolist(),
                               converged=bool(model.converged_), iterations=int(model.n_iter_)))
        fitted[groups] = (model, labels)
    raw = min(candidates, key=lambda item: item['bic'])
    allowed = [item for item in candidates if item['min_group'] >= 20]
    if not allowed:
        raise ValueError('no GMM+BIC candidate satisfies the frozen minimum group size')
    selected = min(allowed, key=lambda item: item['bic'])
    labels = fitted[selected['k']][1]
    universe = pd.read_csv(universe_path)[['symbol', 'industry_id']]
    by_symbol = dict(zip(gradients.index, labels))
    fallback = selected['k']
    route_ids = [int(by_symbol.get(symbol, fallback)) for symbol in universe.symbol]
    if sorted(set(route_ids)) != list(range(fallback + 1)):
        raise ValueError('GMM routes are not contiguous after fallback')
    eligible = universe.symbol.isin(gradients.index)
    actual = np.array([by_symbol[symbol] for symbol in universe.loc[eligible, 'symbol']])
    industry = universe.loc[eligible, 'industry_id'].to_numpy()
    symbol_digest = hashlib.sha256(json.dumps(universe.symbol.tolist()).encode()).hexdigest()
    payload = dict(
        schema_version=1, input_sha256=input_hashes,
        source_rows=int(len(frame)), eligible_stocks=int(len(gradients)),
        features=FEATURES, target='weekly long_r minus same-date cross-sectional mean',
        gradient='mean(-standardized_x * target) at theta0=0 for half squared error',
        signature_scaling='coordinate z-score across eligible stocks',
        covariance_type='diag', reg_covar=1e-5, n_init=10, random_state=42,
        k_range=[1, 29], minimum_fitted_group_size=20,
        unconstrained_bic=raw, constrained_bic=selected, candidates=candidates,
        fallback_group=fallback, fallback_stocks=int((~eligible).sum()),
        n_groups=fallback + 1,
        final_counts=np.bincount(route_ids, minlength=fallback + 1).tolist(),
        industry_ari=float(adjusted_rand_score(industry, actual)),
        industry_ami=float(adjusted_mutual_info_score(industry, actual)),
        symbols_sha256=symbol_digest, group_ids=route_ids)
    write_json(path, payload)
    assignment = universe.copy()
    assignment['gradient_group'] = route_ids
    assignment['has_complete_gradient'] = eligible.to_numpy()
    csv_path = OUT / 'groups/gradient_gmm_assignments.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    assignment.to_csv(csv_path, index=False)
    return payload


def snapshot_files(directory):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    paths = [directory / 'manifest.json']
    for name, digest in manifest['files'].items():
        path = directory / name
        if sha(path) != digest:
            raise ValueError(f'snapshot file differs: {path}')
        paths.append(path)
    return paths


def prepare():
    if not SOURCE.is_dir():
        raise ValueError('run scripts/prepare_grouped_ffn_source.py first')
    if not PROTOCOL.is_file():
        raise ValueError('protocol must exist before preparation')
    parent = yaml.safe_load((PARENT_RUN / 'config.yaml').read_text(encoding='utf-8'))
    required = (parent['seed'], parent['epochs'], parent['d_model'], parent['n_layers'],
                parent['attn_ffn_mult'], parent['optimizer'], parent['temporal_ffn_activation'])
    if required != (42, 8, 128, 4, 3, 'muon', 'squared_relu'):
        raise ValueError(f'unexpected parent configuration: {required}')
    if parent['fit_cutoff'] != '2018-01-01T00:00:00+08:00' or parent['within_group_pair_weight'] != .1:
        raise ValueError('parent training protocol changed')
    routes = build_gmm_routes()
    group_path = OUT / 'groups/gradient_gmm.json'
    configs = {}
    for arm in ARMS:
        grouped = dict(layer=3, neurons=4,
                       routing='industry' if arm.startswith('IND_') else 'file')
        if grouped['routing'] == 'file':
            grouped.update(group_ids_path=str(group_path.resolve()), group_ids_sha256=sha(group_path))
        cfg = dict(parent, temporal_grouped_ffn=grouped)
        config_path = OUT / 'configs' / f'{arm}.yaml'
        immutable_text(config_path, yaml.safe_dump(cfg, sort_keys=False))
        configs[arm] = config_path
    immutable_text(OUT / 'base_dev.yaml', yaml.safe_dump(parent, sort_keys=False))
    rule = dict(seed=42, arms=list(ARMS), epochs=8, layer=3, neurons=4,
                parent='P6_MUON_SQRELU seed42',
                selection='2018-2020 full153 per-leg 10bp net Sharpe; early tie; best+/-1',
                evaluation='2021+ locked history; L20/S10/LS50; 10bp and 8.35% main',
                gmm=dict(k_range=[1, 29], covariance='diag', n_init=10, random_state=42,
                         minimum_fitted_group_size=20, selected_k=routes['constrained_bic']['k'],
                         fallback_group=routes['fallback_group']))
    immutable_json(OUT / 'rule_lock.json', rule)
    paths = [PROTOCOL, ROOT / 'scripts/prepare_grouped_ffn_source.py',
             ROOT / 'scripts/run_grouped_ffn_single_seed.py', OUT / 'frozen_manifest.json',
             OUT / 'rule_lock.json', OUT / 'base_dev.yaml', group_path,
             OUT / 'groups/gradient_gmm_assignments.csv', OOF, TAPE, ELIGIBILITY,
             *configs.values(), PARENT_VALIDATION, PARENT_VALIDATION.with_suffix('.json'),
             PARENT_TEST, PARENT_TEST.with_suffix('.json'), PARENT_LOCK]
    paths += list(SOURCE.rglob('*.py'))
    paths += [PARENT_RUN / name for name in ('config.yaml', 'preprocessing.json', 'training_state.pt',
                                               'train_verification.json', 'training_protocol.json')]
    paths += [PARENT_RUN / f'epoch_{epoch}.pt' for epoch in range(1, 9)]
    paths += snapshot_files(TRAIN)
    paths += snapshot_files(STANDARD / 'validation')
    paths += snapshot_files(STANDARD / 'history')
    manifest = dict(files={str(path.resolve()): sha(path) for path in sorted(set(paths))},
                    source=str(SOURCE.resolve()), parent_run=str(PARENT_RUN.resolve()),
                    arms={arm: str(path.resolve()) for arm, path in configs.items()},
                    gmm=dict(unconstrained=routes['unconstrained_bic'],
                             constrained=routes['constrained_bic'],
                             final_counts=routes['final_counts']))
    immutable_json(OUT / 'input_manifest.json', manifest)
    return manifest


def preflight():
    sys.path.insert(0, str(SOURCE / 'src'))
    from quant_mvp.financial_return import build_model
    from quant_mvp.grouped_ffn import GroupedNeuronFFN
    from quant_mvp.overnight_variants import SquaredReLU, muon_parameter_names
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(7)
    original = nn.Sequential(nn.Linear(8, 12), SquaredReLU(), nn.Linear(12, 8))
    grouped = GroupedNeuronFFN(original, groups=3, neurons=2)
    x0 = torch.randn(9, 5, 8, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    ids = torch.arange(9, dtype=torch.long) % 3
    y0, y1 = original(x0), grouped(x1, ids)
    torch.testing.assert_close(y0, y1, rtol=2e-6, atol=2e-7)
    y0.square().sum().backward(); y1.square().sum().backward()
    torch.testing.assert_close(x0.grad, x1.grad, rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(original[0].weight.grad[:-2], grouped.shared_in.weight.grad,
                               rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(original[2].weight.grad[:, :-2], grouped.shared_out.weight.grad,
                               rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(original[0].weight.grad[-2:],
                               sum(layer.weight.grad for layer in grouped.group_in),
                               rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(original[0].bias.grad[-2:],
                               sum(layer.bias.grad for layer in grouped.group_in),
                               rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(original[2].weight.grad[:, -2:],
                               sum(layer.weight.grad for layer in grouped.group_out),
                               rtol=3e-5, atol=2e-6)
    if not all(layer.weight.grad.abs().sum() > 0 for layer in grouped.group_in):
        raise AssertionError('a routed branch received no gradient')

    cfg = yaml.safe_load((PARENT_RUN / 'config.yaml').read_text(encoding='utf-8'))
    cfg.update(n_features=4, d_model=8, embedding_dim=8, n_layers=1,
               temporal_heads=2, lookback=4, encoder_chunk_size=16,
               dropout=0., activation_checkpointing=False)
    preprocessing = json.loads((PARENT_RUN / 'preprocessing.json').read_text(encoding='utf-8'))
    industries = np.arange(12) // 4
    torch.manual_seed(42); baseline = build_model(cfg, industries, preprocessing).eval()
    derived = dict(cfg, temporal_grouped_ffn=dict(layer=0, neurons=2, routing='industry'))
    torch.manual_seed(42); candidate = build_model(derived, industries, preprocessing).eval()
    baseline.alpha_head.weight.data.normal_(generator=torch.Generator().manual_seed(19))
    candidate.alpha_head.weight.data.copy_(baseline.alpha_head.weight.data)
    windows = torch.randn(2, 12, 4, 4, generator=torch.Generator().manual_seed(11))
    market = torch.randn(2, 6, generator=torch.Generator().manual_seed(13))
    available = torch.ones(2, 12, dtype=torch.bool); available[0, -1] = False
    with torch.no_grad():
        before = baseline(windows, None, market, available)
        after = candidate(windows, None, market, available)
    for key in before:
        if isinstance(before[key], torch.Tensor):
            torch.testing.assert_close(before[key], after[key], rtol=3e-6, atol=3e-7,
                                       equal_nan=True, msg=key)
    extra = sum(p.numel() for p in candidate.parameters()) - sum(p.numel() for p in baseline.parameters())
    expected = (3 - 1) * 2 * (2 * 8 + 1)
    if extra != expected:
        raise AssertionError((extra, expected))
    names = muon_parameter_names(candidate)
    required_names = ('ffn.shared_in.weight', 'ffn.shared_out.weight',
                      'ffn.group_in.0.weight', 'ffn.group_out.0.weight')
    if not all(any(name.endswith(required) for name in names) for required in required_names):
        raise AssertionError(f'Muon route missing grouped matrices: {names}')
    buffer = io.BytesIO(); torch.save(candidate.state_dict(), buffer); buffer.seek(0)
    torch.manual_seed(42); restored = build_model(derived, industries, preprocessing)
    restored.load_state_dict(torch.load(buffer, map_location='cpu', weights_only=True), strict=True)
    report = {'pass': True,
              'bridge': 'step0 full-model outputs plus split-FFN gradient conservation',
              'device': 'cpu', 'layer': 0, 'neurons': 2, 'groups': 3,
              'synthetic_added_parameters': extra, 'muon_grouped_matrices': True,
              'checks': ['FFN output', 'input gradient', 'shared gradients',
                         'sum of routed gradients', 'full financial outputs',
                         'strict checkpoint roundtrip', 'Muon parameter routing']}
    write_json(OUT / 'preflight.json', report)
    print(json.dumps(report), flush=True)


def arm_paths(arm):
    return dict(
        config=OUT / 'configs' / f'{arm}.yaml',
        run=OUT / 'runs' / f'research_{arm}_F0_s42_a1',
        validation=OUT / 'scores' / arm / 'validation.parquet',
        lock=OUT / 'selections' / arm / 'lock.json',
        test=OUT / 'scores' / arm / 'test.parquet',
        complete=OUT / 'arms' / f'{arm}.json')


def train_arm(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    paths = arm_paths(arm)
    cfg = yaml.safe_load(paths['config'].read_text(encoding='utf-8'))
    state = paths['run'] / 'training_state.pt'
    complete = paths['complete']
    if complete.exists():
        payload = json.loads(complete.read_text(encoding='utf-8'))
        for name, digest in payload['artifacts'].items():
            if sha(name) != digest:
                raise ValueError(f'completed arm artifact changed: {name}')
        return
    args = ['train', '--root', OUT, '--dev-data', TRAIN, '--cfg', paths['config'],
            '--run', paths['run'], '--device', 'cuda']
    if state.exists():
        saved = torch.load(state, map_location='cpu', weights_only=True)
        if saved['completed_epochs'] < cfg['epochs']:
            args.append('--resume')
    if not state.exists() or torch.load(state, map_location='cpu', weights_only=True)['completed_epochs'] < cfg['epochs']:
        command('run_weekly_architecture.py', *args)
    saved = torch.load(state, map_location='cpu', weights_only=True)
    if saved['completed_epochs'] != 8 or json.loads(saved['config_json']) != cfg:
        raise ValueError('arm did not commit the frozen eight-epoch config')
    if not paths['validation'].exists():
        command('score_dataset_standard.py', 'validation', '--run', paths['run'],
                '--snapshot', STANDARD / 'validation', '--out', paths['validation'], '--device', 'cuda')
    if not paths['lock'].exists():
        command('evaluate_dataset_three_year.py', 'select', '--run', paths['run'],
                '--scores', paths['validation'], '--snapshot', STANDARD / 'validation',
                '--out', paths['lock'].parent, '--tape', TAPE, '--eligibility', ELIGIBILITY)
    if not paths['test'].exists():
        command('score_dataset_standard.py', 'test', '--run', paths['run'],
                '--snapshot', STANDARD / 'history', '--lock', paths['lock'],
                '--out', paths['test'], '--device', 'cuda')
    artifacts = [state, paths['validation'], paths['validation'].with_suffix('.json'),
                 paths['lock'], paths['test'], paths['test'].with_suffix('.json')]
    write_json(complete, dict(status='complete', arm=arm, seed=42,
                              artifacts={str(path.resolve()): sha(path) for path in artifacts}))


def report():
    stage = OUT / 'report'
    if not (stage / 'metrics.csv').exists():
        args = ['evaluate', '--snapshot', STANDARD / 'history',
                '--validation-snapshot', STANDARD / 'validation', '--out', stage,
                '--tape', TAPE, '--eligibility', ELIGIBILITY,
                '--member', PARENT_RUN, PARENT_VALIDATION, PARENT_LOCK, PARENT_TEST]
        for arm in ARMS:
            paths = arm_paths(arm)
            args += ['--member', paths['run'], paths['validation'], paths['lock'], paths['test']]
        command('evaluate_dataset_three_year.py', *args)
    metrics = pd.read_csv(stage / 'metrics.csv')
    main = metrics.loc[(metrics.phase == 'test') & (metrics.trade_bps == 10)
                       & np.isclose(metrics.borrow_annual, .0835)
                       & (metrics.missing_penalty == 0)
                       & (metrics.coverage_scope == 'full_calendar')]
    columns = ['portfolio', 'book', 'weeks', 'cagr', 'sharpe', 'mean_turnover',
               'max_drawdown', 'missing_filled_positions']
    summary = main[columns].sort_values(['book', 'portfolio']).to_dict('records')
    artifacts = [stage / name for name in ('metrics.csv', 'paired.csv', 'weekly.parquet',
                                            'yearly.csv', 'summary.json', 'report.md')]
    complete = dict(status='complete', seed=42, arms=['P6_MUON_SQRELU', *ARMS],
                    gmm=json.loads((OUT / 'groups/gradient_gmm.json').read_text(encoding='utf-8')),
                    main_test=summary,
                    artifacts={str(path.resolve()): sha(path) for path in artifacts})
    write_json(OUT / 'complete.json', complete)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def publish_jobs():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import durable_research_worker as durable
    manifest = OUT / 'input_manifest.json'
    cwd = SOURCE
    env = dict(QUANT_PROJECT_ROOT=str(ROOT),
               PYTHONPATH=os.pathsep.join((str(SOURCE / 'src'), str(SOURCE / 'scripts'))),
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', USE_TF='0', USE_FLAX='0')
    base = [str(PYTHON), '-B', '-u', str(SOURCE / 'scripts/run_grouped_ffn_single_seed.py')]
    preflight_id = 'grouped_ffn_a001_preflight'
    industry_id = 'grouped_ffn_a001_industry'
    gmm_id = 'grouped_ffn_a001_gmm'
    report_id = 'grouped_ffn_a001_report'
    jobs = [
        dict(id=preflight_id, attempt='grouped-ffn-a001', priority=210, resource='cpu',
             cwd=str(cwd), hash_manifest=str(manifest), resume_safe=True,
             commands=[[*base, 'preflight']], outputs=[str(OUT / 'preflight.json')],
             needs_states=[], order_after_paths=[], env=env),
        dict(id=industry_id, attempt='grouped-ffn-a001', priority=220, resource='gpu',
             cwd=str(cwd), hash_manifest=str(manifest), resume_safe=True,
             commands=[[*base, 'train', '--arm', ARMS[0]]], outputs=[str(OUT / 'arms' / f'{ARMS[0]}.json')],
             needs_states=[preflight_id], order_after_paths=[str(CURRENT_CHAIN_DONE)], env=env),
        dict(id=gmm_id, attempt='grouped-ffn-a001', priority=230, resource='gpu',
             cwd=str(cwd), hash_manifest=str(manifest), resume_safe=True,
             commands=[[*base, 'train', '--arm', ARMS[1]]], outputs=[str(OUT / 'arms' / f'{ARMS[1]}.json')],
             needs_states=[preflight_id], order_after=[industry_id],
             order_after_paths=[str(CURRENT_CHAIN_DONE)], env=env),
        dict(id=report_id, attempt='grouped-ffn-a001', priority=240, resource='cpu',
             cwd=str(cwd), hash_manifest=str(manifest), resume_safe=True,
             commands=[[*base, 'report']], outputs=[str(OUT / 'complete.json')],
             needs_states=[industry_id, gmm_id], order_after_paths=[], env=env),
    ]
    worker_root = ROOT / 'outputs/research_worker_v1'
    for job in jobs:
        durable.publish_job(worker_root, job)
    immutable_json(OUT / 'jobs.json', jobs)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', nargs='?', choices=('preflight', 'train', 'report'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        manifest = prepare()
        jobs = publish_jobs()
        print(json.dumps(dict(status='prepared', files=len(manifest['files']),
                              jobs=[job['id'] for job in jobs]), ensure_ascii=False), flush=True)
        return
    if args.stage == 'preflight':
        preflight()
    elif args.stage == 'train':
        train_arm(args.arm)
    elif args.stage == 'report':
        report()
    else:
        parser.error('choose --prepare or a stage')


if __name__ == '__main__':
    main()
