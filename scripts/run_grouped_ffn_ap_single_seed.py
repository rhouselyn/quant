"""Add one PCA2/Affinity-Propagation gated route to the grouped-FFN trial."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(os.environ.get('QUANT_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
os.environ.setdefault('QUANT_PROJECT_ROOT', str(ROOT))
BASE_SOURCE = ROOT / 'outputs/grouped_ffn_single_seed_v1/frozen_source'
sys.path.insert(0, str(BASE_SOURCE / 'scripts'))
import run_grouped_ffn_single_seed as base


OUT = ROOT / 'outputs/grouped_ffn_ap_single_seed_v1'
ARM = 'APGATE_FFN4_L4'
PROTOCOL = ROOT / 'docs/research_20261201_grouped_ffn_ap_protocol.md'
ROUTE = OUT / 'groups/gradient_ap_gate.json'
CONFIG = OUT / 'configs' / f'{ARM}.yaml'
RUN = OUT / 'runs' / f'research_{ARM}_F0_s42_a1'
VALIDATION = OUT / 'scores' / ARM / 'validation.parquet'
LOCK = OUT / 'selections' / ARM / 'lock.json'
TEST = OUT / 'scores' / ARM / 'test.parquet'
ARM_COMPLETE = OUT / 'arms' / f'{ARM}.json'
FROZEN_RUNNER = OUT / 'frozen_runner' / Path(__file__).name


def fit_ap(frame):
    from sklearn.cluster import AffinityPropagation
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    frame = frame.copy()
    frame['target'] = frame.long_r - frame.groupby('date').long_r.transform('mean')
    frame = frame.loc[np.isfinite(frame[['target', *base.FEATURES]]).all(axis=1)]
    x = StandardScaler().fit_transform(frame[base.FEATURES])
    gradients = (pd.DataFrame(-x * frame.target.to_numpy()[:, None], columns=base.FEATURES)
                 .assign(symbol=frame.symbol.to_numpy()).groupby('symbol').mean())
    signatures = StandardScaler().fit_transform(gradients)
    pca = PCA(n_components=2, random_state=0)
    points = pca.fit_transform(signatures)
    similarities = -((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)
    preference = float(np.quantile(similarities, .03))
    model = AffinityPropagation(
        affinity='euclidean', preference=preference, damping=.90,
        max_iter=500, convergence_iter=30, random_state=0).fit(points)
    if model.n_iter_ >= 500 or model.cluster_centers_indices_ is None:
        raise ValueError('Affinity Propagation did not converge')
    raw = model.labels_
    counts = np.bincount(raw)
    large = np.where(counts >= 10)[0]
    if not len(large):
        raise ValueError('Affinity Propagation produced no expert-sized cluster')
    centers = np.stack([points[raw == cluster].mean(axis=0) for cluster in large])
    distances = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    nearest = distances.argmin(axis=1)
    radii = np.array([
        np.quantile(((points[raw == cluster] - centers[index]) ** 2).sum(axis=1), .95)
        for index, cluster in enumerate(large)])
    routed, details = [], []
    for index, cluster in enumerate(raw):
        if counts[cluster] >= 10:
            route = int(np.where(large == cluster)[0][0])
            decision = 'retained'
        elif distances[index, nearest[index]] <= radii[nearest[index]]:
            route = int(nearest[index])
            decision = 'merged'
        else:
            route = len(large)
            decision = 'fallback'
        routed.append(route)
        details.append(dict(
            symbol=gradients.index[index], raw_cluster=int(cluster), route=route,
            decision=decision, nearest_large=int(large[nearest[index]]),
            nearest_d2=float(distances[index, nearest[index]]),
            target_q95_d2=float(radii[nearest[index]])))
    return dict(
        symbols=gradients.index.tolist(), raw=raw.tolist(), routed=routed,
        details=details, source_rows=int(len(frame)),
        preference=preference, iterations=int(model.n_iter_),
        explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
        raw_counts=np.bincount(raw).tolist(), large_raw_clusters=large.tolist(),
        eligible_route_counts=np.bincount(routed, minlength=len(large) + 1).tolist(),
        n_large=int(len(large)))


def build_routes():
    if ROUTE.exists():
        payload = json.loads(ROUTE.read_text(encoding='utf-8'))
        if payload['input_sha256'] != {'oof': base.sha(base.OOF),
                                       'universe': base.sha(base.TRAIN / 'universe.csv')}:
            raise ValueError('frozen AP routes have different inputs')
        return payload
    from sklearn.metrics import adjusted_rand_score

    columns = ['date', 'symbol', 'long_r', *base.FEATURES]
    frame = pd.read_parquet(base.OOF, columns=columns)
    frame = frame.loc[frame.date.lt(pd.Timestamp('2018-01-01'))]
    full = fit_ap(frame)
    first = fit_ap(frame.loc[frame.date.lt(pd.Timestamp('2014-01-01'))])
    second = fit_ap(frame.loc[frame.date.ge(pd.Timestamp('2014-01-01'))])
    first_raw = pd.Series(first['raw'], index=first['symbols'])
    second_raw = pd.Series(second['raw'], index=second['symbols'])
    first_route = pd.Series(first['routed'], index=first['symbols'])
    second_route = pd.Series(second['routed'], index=second['symbols'])
    common = sorted(set(first['symbols']) & set(second['symbols']))
    universe = pd.read_csv(base.TRAIN / 'universe.csv')[['symbol', 'industry_id']]

    def all_routes(result):
        routes = pd.Series(result['routed'], index=result['symbols'])
        return [int(routes.get(symbol, result['n_large'])) for symbol in universe.symbol]

    by_symbol = pd.Series(full['routed'], index=full['symbols'])
    fallback = full['n_large']
    group_ids = [int(by_symbol.get(symbol, fallback)) for symbol in universe.symbol]
    if sorted(set(group_ids)) != list(range(fallback + 1)):
        raise ValueError('AP gated routes are not contiguous')
    raw_by_symbol = pd.Series(full['raw'], index=full['symbols'])
    detail_by_symbol = {row['symbol']: row for row in full['details']}
    rows = []
    for symbol, industry, route in zip(universe.symbol, universe.industry_id, group_ids):
        detail = detail_by_symbol.get(symbol)
        rows.append(dict(
            symbol=symbol, industry_id=int(industry), gradient_group=route,
            has_complete_gradient=detail is not None,
            raw_cluster=(-1 if detail is None else detail['raw_cluster']),
            decision=('missing_fallback' if detail is None else detail['decision']),
            nearest_d2=(np.nan if detail is None else detail['nearest_d2']),
            target_q95_d2=(np.nan if detail is None else detail['target_q95_d2'])))
    payload = dict(
        schema_version=1,
        input_sha256={'oof': base.sha(base.OOF), 'universe': base.sha(base.TRAIN / 'universe.csv')},
        features=base.FEATURES,
        gradient='same 2010-2017 standardized 31D zero-point half-MSE gradient as GMM arm',
        pca=dict(n_components=2, random_state=0,
                 explained_variance_ratio=full['explained_variance_ratio']),
        affinity_propagation=dict(
            affinity='euclidean', preference_quantile=.03, preference=full['preference'],
            damping=.90, max_iter=500, convergence_iter=30, random_state=0,
            iterations=full['iterations'], raw_counts=sorted(full['raw_counts'])),
        postprocess=dict(min_cluster_size=10, distance='squared PCA2 distance',
                         threshold='target retained cluster in-sample Q95 radius',
                         eligible_counts=full['eligible_route_counts']),
        split_stability=dict(
            common_complete_stocks=len(common),
            raw_ari=float(adjusted_rand_score(first_raw.loc[common], second_raw.loc[common])),
            gated_common_ari=float(adjusted_rand_score(
                first_route.loc[common], second_route.loc[common])),
            gated_all_universe_ari=float(adjusted_rand_score(all_routes(first), all_routes(second))),
            first_raw_counts=sorted(first['raw_counts']),
            second_raw_counts=sorted(second['raw_counts'])),
        n_groups=fallback + 1, fallback_group=fallback,
        fallback_small_outliers=int(sum(row['decision'] == 'fallback' for row in full['details'])),
        fallback_missing=int(len(universe) - len(full['symbols'])),
        final_counts=np.bincount(group_ids, minlength=fallback + 1).tolist(),
        user_reported_raw_counts=[1, 1, 3, 12, 18, 22, 83, 99, 151, 153],
        exact_user_assignment_available=False,
        group_ids=group_ids)
    base.write_json(ROUTE, payload)
    assignment = OUT / 'groups/gradient_ap_gate_assignments.csv'
    assignment.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(assignment, index=False)
    return payload


def freeze_runner():
    FROZEN_RUNNER.parent.mkdir(parents=True, exist_ok=True)
    current = Path(__file__).resolve()
    if FROZEN_RUNNER.exists():
        if base.sha(FROZEN_RUNNER) != base.sha(current):
            raise ValueError('AP runner changed after freeze; use a new attempt')
    else:
        shutil.copy2(current, FROZEN_RUNNER)


def prepare():
    if not PROTOCOL.is_file() or not BASE_SOURCE.is_dir():
        raise ValueError('AP protocol or accepted grouped-FFN source is missing')
    route = build_routes()
    parent_cfg = yaml.safe_load((base.PARENT_RUN / 'config.yaml').read_text(encoding='utf-8'))
    cfg = dict(parent_cfg, temporal_grouped_ffn=dict(
        layer=3, neurons=4, routing='file',
        group_ids_path=str(ROUTE.resolve()), group_ids_sha256=base.sha(ROUTE)))
    base.immutable_text(CONFIG, yaml.safe_dump(cfg, sort_keys=False))
    base.immutable_text(OUT / 'base_dev.yaml', yaml.safe_dump(parent_cfg, sort_keys=False))
    freeze_runner()
    rule = dict(
        arm=ARM, seed=42, epochs=8, layer=3, neurons=4,
        ap=dict(pca_components=2, preference_quantile=.03, damping=.90,
                max_iter=500, convergence_iter=30, random_state=0),
        postprocess=dict(min_cluster_size=10, threshold='target-cluster Q95 squared radius'),
        final_counts=route['final_counts'],
        comparison='parent P6 seed42 plus frozen industry and GMM arms; same validation/history rules')
    base.immutable_json(OUT / 'rule_lock.json', rule)
    parent_manifest = json.loads((base.OUT / 'input_manifest.json').read_text(encoding='utf-8'))
    files = dict(parent_manifest['files'])
    additions = [PROTOCOL, Path(__file__).resolve(), FROZEN_RUNNER, ROUTE,
                 OUT / 'groups/gradient_ap_gate_assignments.csv', CONFIG,
                 OUT / 'base_dev.yaml', OUT / 'rule_lock.json']
    files.update({str(path.resolve()): base.sha(path) for path in additions})
    manifest = dict(
        files=files, source=str(BASE_SOURCE.resolve()), arm=ARM,
        parent_manifest=str((base.OUT / 'input_manifest.json').resolve()),
        route=dict(raw_counts=route['affinity_propagation']['raw_counts'],
                   final_counts=route['final_counts'], split_stability=route['split_stability']))
    base.immutable_json(OUT / 'input_manifest.json', manifest)
    return manifest


def preflight():
    sys.path.insert(0, str(BASE_SOURCE / 'src'))
    from quant_mvp.financial_return import build_model

    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    parent_cfg = yaml.safe_load((base.PARENT_RUN / 'config.yaml').read_text(encoding='utf-8'))
    preprocessing = json.loads((base.PARENT_RUN / 'preprocessing.json').read_text(encoding='utf-8'))
    industries = pd.read_csv(base.TRAIN / 'universe.csv').industry_id.to_numpy()
    torch.manual_seed(42); parent_model = build_model(parent_cfg, industries, preprocessing).eval()
    torch.manual_seed(42); candidate = build_model(cfg, industries, preprocessing).eval()
    generator = torch.Generator().manual_seed(19)
    parent_model.alpha_head.weight.data.normal_(generator=generator)
    candidate.alpha_head.weight.data.copy_(parent_model.alpha_head.weight.data)
    windows = torch.randn(1, len(industries), 4, parent_cfg['n_features'],
                          generator=torch.Generator().manual_seed(11))
    market = torch.randn(1, 6, generator=torch.Generator().manual_seed(13))
    available = torch.ones(1, len(industries), dtype=torch.bool)
    with torch.no_grad():
        before = parent_model(windows, None, market, available)
        after = candidate(windows, None, market, available)
    for key in before:
        if isinstance(before[key], torch.Tensor):
            torch.testing.assert_close(before[key], after[key], rtol=4e-6, atol=4e-7,
                                       equal_nan=True, msg=key)
    routes = json.loads(ROUTE.read_text(encoding='utf-8'))
    counts = torch.bincount(candidate.temporal_group_ids).tolist()
    if counts != routes['final_counts'] or min(counts) < 10:
        raise AssertionError((counts, routes['final_counts']))
    extra = sum(p.numel() for p in candidate.parameters()) - sum(p.numel() for p in parent_model.parameters())
    expected = (routes['n_groups'] - 1) * 4 * (2 * 128 + 1)
    if extra != expected:
        raise AssertionError((extra, expected))
    result = {'pass': True, 'bridge': 'full P6 step0 outputs', 'groups': routes['n_groups'],
              'counts': counts, 'added_parameters': extra,
              'raw_counts': routes['affinity_propagation']['raw_counts'],
              'gated_common_split_ari': routes['split_stability']['gated_common_ari']}
    base.write_json(OUT / 'preflight.json', result)
    print(json.dumps(result), flush=True)


def train():
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    state = RUN / 'training_state.pt'
    if ARM_COMPLETE.exists():
        complete = json.loads(ARM_COMPLETE.read_text(encoding='utf-8'))
        for name, digest in complete['artifacts'].items():
            if base.sha(name) != digest:
                raise ValueError(f'AP completed artifact changed: {name}')
        return
    args = ['train', '--root', OUT, '--dev-data', base.TRAIN, '--cfg', CONFIG,
            '--run', RUN, '--device', 'cuda']
    completed = 0
    if state.exists():
        completed = torch.load(state, map_location='cpu', weights_only=True)['completed_epochs']
        if completed < cfg['epochs']:
            args.append('--resume')
    if completed < cfg['epochs']:
        base.command('run_weekly_architecture.py', *args)
    saved = torch.load(state, map_location='cpu', weights_only=True)
    if saved['completed_epochs'] != 8 or json.loads(saved['config_json']) != cfg:
        raise ValueError('AP arm did not commit the frozen eight-epoch config')
    if not VALIDATION.exists():
        base.command('score_dataset_standard.py', 'validation', '--run', RUN,
                     '--snapshot', base.STANDARD / 'validation', '--out', VALIDATION, '--device', 'cuda')
    if not LOCK.exists():
        base.command('evaluate_dataset_three_year.py', 'select', '--run', RUN,
                     '--scores', VALIDATION, '--snapshot', base.STANDARD / 'validation',
                     '--out', LOCK.parent, '--tape', base.TAPE, '--eligibility', base.ELIGIBILITY)
    if not TEST.exists():
        base.command('score_dataset_standard.py', 'test', '--run', RUN,
                     '--snapshot', base.STANDARD / 'history', '--lock', LOCK,
                     '--out', TEST, '--device', 'cuda')
    artifacts = [state, VALIDATION, VALIDATION.with_suffix('.json'), LOCK,
                 TEST, TEST.with_suffix('.json')]
    base.write_json(ARM_COMPLETE, dict(
        status='complete', arm=ARM, seed=42,
        artifacts={str(path.resolve()): base.sha(path) for path in artifacts}))


def verify_complete(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if payload.get('status') != 'complete':
        raise ValueError(f'non-complete dependency: {path}')
    for name, digest in payload['artifacts'].items():
        if base.sha(name) != digest:
            raise ValueError(f'dependency artifact changed: {name}')
    return payload


def report():
    verify_complete(base.OUT / 'complete.json')
    verify_complete(ARM_COMPLETE)
    stage = OUT / 'report'
    if not (stage / 'metrics.csv').exists():
        args = ['evaluate', '--snapshot', base.STANDARD / 'history',
                '--validation-snapshot', base.STANDARD / 'validation', '--out', stage,
                '--tape', base.TAPE, '--eligibility', base.ELIGIBILITY,
                '--member', base.PARENT_RUN, base.PARENT_VALIDATION, base.PARENT_LOCK, base.PARENT_TEST]
        for arm in base.ARMS:
            paths = base.arm_paths(arm)
            args += ['--member', paths['run'], paths['validation'], paths['lock'], paths['test']]
        args += ['--member', RUN, VALIDATION, LOCK, TEST]
        base.command('evaluate_dataset_three_year.py', *args)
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
    base.write_json(OUT / 'complete.json', dict(
        status='complete', seed=42, arms=['P6_MUON_SQRELU', *base.ARMS, ARM],
        route=json.loads(ROUTE.read_text(encoding='utf-8')), main_test=summary,
        artifacts={str(path.resolve()): base.sha(path) for path in artifacts}))


def publish_jobs():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import durable_research_worker as durable
    manifest = OUT / 'input_manifest.json'
    env = dict(QUANT_PROJECT_ROOT=str(ROOT),
               PYTHONPATH=os.pathsep.join((str(BASE_SOURCE / 'src'), str(BASE_SOURCE / 'scripts'))),
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', USE_TF='0', USE_FLAX='0')
    command = [str(base.PYTHON), '-B', '-u', str(FROZEN_RUNNER)]
    preflight_id = 'grouped_ffn_ap_a001_preflight'
    train_id = 'grouped_ffn_ap_a001_train'
    report_id = 'grouped_ffn_ap_a001_report'
    jobs = [
        dict(id=preflight_id, attempt='grouped-ffn-ap-a001', priority=225, resource='cpu',
             cwd=str(FROZEN_RUNNER.parent), hash_manifest=str(manifest), resume_safe=True,
             commands=[[*command, 'preflight']], outputs=[str(OUT / 'preflight.json')],
             needs_states=['grouped_ffn_a001_preflight'], order_after_paths=[], env=env),
        dict(id=train_id, attempt='grouped-ffn-ap-a001', priority=235, resource='gpu',
             cwd=str(FROZEN_RUNNER.parent), hash_manifest=str(manifest), resume_safe=True,
             commands=[[*command, 'train']], outputs=[str(ARM_COMPLETE)],
             needs_states=[preflight_id], order_after=['grouped_ffn_a001_gmm'],
             order_after_paths=[], env=env),
        dict(id=report_id, attempt='grouped-ffn-ap-a001', priority=250, resource='cpu',
             cwd=str(FROZEN_RUNNER.parent), hash_manifest=str(manifest), resume_safe=True,
             commands=[[*command, 'report']], outputs=[str(OUT / 'complete.json')],
             needs_states=[train_id, 'grouped_ffn_a001_report'], order_after_paths=[], env=env),
    ]
    worker_root = ROOT / 'outputs/research_worker_v1'
    for job in jobs:
        durable.publish_job(worker_root, job)
    base.immutable_json(OUT / 'jobs.json', jobs)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', nargs='?', choices=('preflight', 'train', 'report'))
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        manifest = prepare(); jobs = publish_jobs()
        print(json.dumps(dict(status='prepared', files=len(manifest['files']),
                              jobs=[job['id'] for job in jobs])), flush=True)
    elif args.stage == 'preflight':
        preflight()
    elif args.stage == 'train':
        train()
    elif args.stage == 'report':
        report()
    else:
        parser.error('choose --prepare or a stage')


if __name__ == '__main__':
    main()
