"""Compare fixed-coordinate pair backbones with one vector judge and two schedules."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
import torch
from threadpoolctl import threadpool_limits
import yaml

_visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
from replay_vector_pair_full import Judge, Z, pool, priority, train_step
from replay_tail_rerank import ROOT, STANDARD, TAPE, BOOKS, snapshot, phase_proxy, run_book, yearly_stats, paired
from r1111_common import sha256
if _visibility is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _visibility

OUT = ROOT / 'outputs/pair_backbone_rerank_v1'
NEW_ARMS = ('PAIR_ADD', 'PAIR_REPLACE')
ARMS = ('B0', *NEW_ARMS)
OLD = ROOT / 'outputs/vector_pair_full_v1'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def vector_path(arm, phase):
    return OLD / (phase + '_vectors.parquet') if arm == 'B0' else OUT / arm / 'vectors' / (phase + '.parquet')


def read_vectors(arm, phase):
    path = vector_path(arm, phase)
    manifest_path = OLD / (phase + '_manifest.json') if arm == 'B0' else path.with_suffix('.json')
    manifest = json.loads(manifest_path.read_text())
    encoder = ROOT / 'outputs/tail_rerank_v1/oof_2010' if arm == 'B0' else OUT / arm / 'runs/encoder2010'
    assert manifest['encoder_sha256'] == sha256(encoder / 'epoch_8.pt')
    assert manifest['preprocessing_sha256'] == sha256(encoder / 'preprocessing.json')
    config = yaml.safe_load((encoder / 'config.yaml').read_text())
    assert pd.Timestamp(config['fit_cutoff']) == pd.Timestamp('2010-01-01', tz='Asia/Shanghai')
    directory = Path(config['cache_path']).parent if phase == 'train' else STANDARD / 'snapshots' / (
        'validation' if phase == 'validation' else 'history')
    assert manifest['snapshot_sha256'] == sha256(directory / 'manifest.json')
    assert manifest['output_sha256'] == sha256(path)
    train_manifest_path = OLD / 'train_manifest.json' if arm == 'B0' else vector_path(arm, 'train').with_suffix('.json')
    train_manifest = json.loads(train_manifest_path.read_text())
    assert all(manifest[k] == train_manifest[k] for k in ('encoder_sha256', 'preprocessing_sha256'))
    if phase == 'test' and arm in NEW_ARMS:
        assert all((OUT / candidate / 'report/validation_lock.json').exists() for candidate in NEW_ARMS)
    frame = pd.read_parquet(path)
    frame.date = pd.to_datetime(frame.date)
    assert not frame.duplicated(['date', 'symbol']).any()
    assert np.isfinite(frame[Z].to_numpy()).all()
    assert frame.date.nunique() == {'train': 410, 'validation': 153, 'test': 297}[phase]
    assert len(frame) == manifest['rows']
    return frame


def source(arm, phase):
    directory = STANDARD / 'snapshots' / ('validation' if phase == 'validation' else 'history')
    frame, schedule, _ = phase_proxy(directory, snapshot(directory), TAPE,
                                     TAPE.with_name('eligibility.parquet'), phase=phase)
    vectors = read_vectors(arm, phase)
    frame = frame.merge(vectors, on=['date', 'symbol'], how='left', validate='one_to_one')
    frame['score_long'] = frame.encoder_score
    frame['score_short'] = frame.encoder_score
    assert len(schedule) == (153 if phase == 'validation' else 297)
    return frame, schedule


def aggregate(n, edges):
    if not edges:
        return np.zeros(n)
    rows, columns, values = [], [], []
    rhs = np.zeros(n)
    for (i, j), value in edges.items():
        rows.extend((i, i, j, j))
        columns.extend((i, j, i, j))
        values.extend((1., -1., -1., 1.))
        rhs[i] += value
        rhs[j] -= value
    weight = n / (2 * len(edges))
    laplacian = coo_matrix((values, (rows, columns)), shape=(n, n)).tocsr()
    return spsolve(weight * laplacian + .01 * eye(n, format='csr'), weight * rhs)


def swiss_scores(names, compare):
    n = len(names)
    edges, byes = {}, np.zeros(n, dtype=int)
    scores = np.zeros(n)
    rng = np.random.default_rng(42)
    repeats = 0
    for round_index in range(6):
        pending = list(rng.permutation(n)) if round_index == 0 else sorted(
            range(n), key=lambda i: (-scores[i], names[i]))
        if len(pending) % 2:
            bye = min(pending, key=lambda i: (byes[i], -pending.index(i)))
            pending.remove(bye)
            byes[bye] += 1
        pairs = []
        while pending:
            i = pending.pop(0)
            position = next((k for k, j in enumerate(pending)
                             if tuple(sorted((i, j))) not in edges), 0)
            j = pending.pop(position)
            pair = tuple(sorted((i, j)))
            if pair in edges:
                repeats += 1
            else:
                pairs.append(pair)
        if pairs:
            values = compare(pairs)
            assert len(values) == len(pairs) and np.isfinite(values).all()
            edges.update(zip(pairs, map(float, values)))
        scores = aggregate(n, edges)
    return scores, dict(unique_pairs=len(edges), repeat_requests=repeats, byes=int(byes.sum()))


@torch.no_grad()
def ordered(model, frame, mode):
    frame = frame.sort_values('symbol')
    n = len(frame)
    if n < 2:
        return frame, dict(unique_pairs=0, repeat_requests=0, byes=6 * n)
    if mode == 'full':
        scores = priority(model, frame)
        counts = dict(unique_pairs=n * (n - 1) // 2, repeat_requests=0, byes=0)
    else:
        device = next(model.parameters()).device
        vectors = torch.tensor(frame[Z].to_numpy(), dtype=torch.float32, device=device)
        def compare(pairs):
            indices = torch.tensor(pairs, dtype=torch.long, device=device)
            return model(vectors, indices[:, 0], indices[:, 1]).cpu().numpy()
        scores, counts = swiss_scores(frame.symbol.to_numpy(), compare)
    return frame.assign(priority=scores).sort_values(['priority', 'symbol'], ascending=[False, True]), counts


def rerank(frame, models, book, mode, counts=None, arm=None, phase=None):
    result = []
    for day, rows in frame.groupby('date', sort=True):
        rows = rows.copy()
        longs, lc = ordered(models['long'], pool(rows, 'long'), mode)
        shorts, sc = ordered(models['short'], pool(rows, 'short', longs.symbol.head(BOOKS[book][0])), mode)
        for side, selected, count in (('long', longs, lc), ('short', shorts, sc)):
            if counts is not None:
                counts.append(dict(arm=arm, phase=phase, date=day, book=book, mode=mode, side=side, **count))
            outsiders = rows.loc[np.isfinite(rows.encoder_score) & ~rows.symbol.isin(selected.symbol)].sort_values('symbol')
            names = list(selected.symbol) + list(outsiders.symbol)
            ranks = pd.Series(np.arange(len(names), dtype=float), index=names)
            rows['score_' + side] = rows.symbol.map(ranks) * (1 if side == 'short' else -1)
        result.append(rows)
    return pd.concat(result, ignore_index=True)


def fit(arm, device):
    report = OUT / arm / 'report'
    report.mkdir(parents=True, exist_ok=True)
    lock_path = report / 'validation_lock.json'
    identity_paths = [Path(__file__), vector_path(arm, 'train'), vector_path(arm, 'validation'),
                      ROOT / 'outputs/tail_rerank_v1/oof_source.parquet', ROOT / 'scripts/replay_vector_pair_full.py']
    identity = {str(p): sha256(p) for p in identity_paths}
    manifest = report / 'input_manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == identity
    else:
        write(manifest, identity)
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        assert lock['input_hashes'] == identity and lock['heads_sha256'] == sha256(report / 'heads.pt')
        states = torch.load(report / 'heads.pt', map_location=device, weights_only=True)
        models = {}
        for side, state in states.items():
            models[side] = Judge().to(device)
            models[side].load_state_dict(state)
            models[side].eval()
        return models
    raw = pd.read_parquet(ROOT / 'outputs/tail_rerank_v1/oof_source.parquet')
    raw.date = pd.to_datetime(raw.date)
    vectors = read_vectors(arm, 'train')
    raw = raw.merge(vectors, on=['date', 'symbol'], validate='one_to_one')
    assert len(raw) == len(vectors) and raw.date.nunique() == 410
    validation, schedule = source(arm, 'validation')
    selected, choices, traces = {}, [], []
    for side, sign in (('long', 1), ('short', -1)):
        rows = []
        for day, frame in raw.groupby('date', sort=True):
            assert day < pd.Timestamp('2018-01-01')
            frame = pool(frame, side)
            returns = sign * frame[side + '_r'].to_numpy()
            mature = pd.to_datetime(frame.label_available_at, utc=True).lt(pd.Timestamp('2018-01-01', tz='Asia/Shanghai'))
            returns[~mature] = np.nan
            if np.isfinite(returns).sum() >= 2:
                rows.append((torch.tensor(frame[Z].to_numpy(), dtype=torch.float32),
                             torch.tensor(returns, dtype=torch.float32)))
        assert len(rows) == 408
        torch.manual_seed(42)
        model = Judge().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        other = Judge().to(device)
        best, best_state, best_epoch = -np.inf, None, None
        history, start_epoch = [], 0
        state_path = report / (side + '_training_state.pt')
        if state_path.exists():
            state = torch.load(state_path, map_location=device, weights_only=True)
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'].cpu())
            if device.type == 'cuda':
                torch.cuda.set_rng_state_all([r.cpu() for r in state['cuda_rng']])
            start_epoch, best, best_epoch = state['epoch'], state['best'], state['best_epoch']
            best_state, history = state['best_state'], state['history']
        for epoch in range(start_epoch + 1, 13):
            started = time.monotonic()
            losses = [train_step(model, optimizer, *rows[ix]) for ix in torch.randperm(len(rows)).tolist()]
            assert all(value is not None and np.isfinite(value) for value in losses)
            models = {'long': model if side == 'long' else other, 'short': model if side == 'short' else other}
            book = 'L20' if side == 'long' else 'S10'
            ledger, _ = run_book(rerank(validation, models, book, 'full'), schedule, BOOKS[book], 10, .0835)
            score = yearly_stats(ledger)['sharpe']
            history.append(dict(arm=arm, side=side, epoch=epoch, train_weeks=len(rows),
                                loss=float(np.mean(losses)), validation_sharpe=score))
            if score > best:
                best, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                            best=best, best_epoch=best_epoch, best_state=best_state, history=history), state_path)
            pd.DataFrame(history).to_csv(report / (side + '_training.csv'), index=False)
            print(arm, side, epoch, 'Sharpe', score, 'seconds', time.monotonic() - started, flush=True)
        model.load_state_dict(best_state)
        selected[side] = model.eval()
        choices.append(dict(side=side, epoch=best_epoch, validation_sharpe=best))
        traces.extend(history)
    torch.save({s: m.state_dict() for s, m in selected.items()}, report / 'heads.pt')
    write(lock_path, dict(selections=choices, input_hashes=identity, heads_sha256=sha256(report / 'heads.pt'),
                          selection='full graph validation net Sharpe; same heads for Swiss6'))
    pd.DataFrame(traces).to_csv(report / 'training.csv', index=False)
    return selected


def b0_models(device):
    lock = json.loads((OLD / 'report/validation_lock.json').read_text())
    assert lock['heads_sha256'] == sha256(OLD / 'report/heads.pt')
    states = torch.load(OLD / 'report/heads.pt', map_location=device, weights_only=True)
    models = {}
    for side, state in states.items():
        models[side] = Judge().to(device)
        models[side].load_state_dict(state)
        models[side].eval()
    return models


def replay_all(models):
    stats, years, weeks, comparisons, counts = [], [], [], [], []
    published = pd.read_parquet(ROOT / 'outputs/backbone_pair_v1/report/weekly.parquet')
    b0_reference = pd.read_parquet(OLD / 'report/weekly.parquet')
    for phase in ('validation', 'test'):
        inputs = {arm: source(arm, phase) for arm in ARMS}
        for book, spec in BOOKS.items():
            frames = {}
            for arm, (frame, schedule) in inputs.items():
                frames[arm + '_direct2010'] = frame
                for mode in ('full', 'swiss6'):
                    frames[arm + '_' + mode] = rerank(frame, models[arm], book, mode, counts, arm, phase)
            for fee, borrow in ((10, .0835), (30, .12)):
                ledgers = {arm: run_book(frame, schedule, spec, fee, borrow)[0] for arm, frame in frames.items()}
                for arm in ARMS:
                    ref = published.query('phase == @phase and book == @book and trade_bps == @fee and arm == @arm').copy()
                    assert len(ref) == len(schedule)
                    np.testing.assert_array_equal(ref.date, schedule.date)
                    assert ref.borrow_annual.eq(borrow).all()
                    ledgers[arm + '_published_direct'] = ref
                ref = b0_reference.query('phase == @phase and book == @book and trade_bps == @fee and arm == "vector_full"')
                np.testing.assert_array_equal(ref.date, ledgers['B0_full'].date)
                np.testing.assert_allclose(ref.net, ledgers['B0_full'].net, rtol=0, atol=1e-12)
                for name, ledger in ledgers.items():
                    case = dict(phase=phase, book=book, arm=name, trade_bps=fee, borrow_annual=borrow)
                    np.testing.assert_allclose(ledger.net, ledger.gross_ret - ledger.trading_cost - ledger.borrow_cost, atol=1e-12)
                    stats.append(dict(**case, **yearly_stats(ledger)))
                    weeks.append(ledger.assign(**case))
                    for year, group in ledger.groupby(ledger.date.dt.year):
                        years.append(dict(**case, year=int(year), partial_year=year == 2026, **yearly_stats(group)))
                for arm in ARMS:
                    for mode in ('full', 'swiss6'):
                        name = arm + '_' + mode
                        controls = [arm + '_direct2010', arm + '_published_direct']
                        if arm != 'B0':
                            controls.append('B0_' + mode)
                        if mode == 'swiss6':
                            controls.append(arm + '_full')
                        for control in controls:
                            comparisons.append(dict(phase=phase, book=book, arm=name, control=control, trade_bps=fee,
                                                    **paired(ledgers[name].net.to_numpy(), ledgers[control].net.to_numpy())))
        print(phase, 'all backbones replayed', flush=True)
    report = OUT / 'report'
    report.mkdir(exist_ok=True)
    for name, rows in (('metrics', stats), ('yearly', years), ('paired', comparisons), ('comparisons', counts)):
        pd.DataFrame(rows).to_csv(report / (name + '.csv'), index=False)
    ledger = pd.concat(weeks, ignore_index=True)
    assert not ledger.duplicated(['phase', 'book', 'arm', 'trade_bps', 'date']).any()
    ledger.to_parquet(report / 'weekly.parquet', index=False)
    main_table = pd.DataFrame(stats).query('phase == "test" and book == "LS50"')
    annual_table = pd.DataFrame(years).query('phase == "test" and book == "LS50" and trade_bps == 10')
    columns = ['arm', 'trade_bps', 'cagr', 'max_drawdown', 'sharpe', 'mean_turnover']
    annual_columns = ['year', 'arm', 'cumulative', 'max_drawdown', 'sharpe', 'mean_turnover']
    result = '\n\n'.join([
        '# 配对主干接全池向量精排结果',
        '状态 complete。主干表示固定在2010年前训练完成的检查点，精排使用2010至2017的样本外向量。'
        '全比较与6轮瑞士轮共用各腿按完整153周验证选出的精排权重。',
        'direct2010为同编码器原头，published_direct为此前2018截止完整主干的直接排序。'
        '两者的编码器训练年代不同。B0_full复用此前全池向量精排并逐周核对。',
        '组合Top20/Bottom10各50%预算。10/30bp分别对应年借券8.35%/12%。'
        '收益、回撤和换手为小数，Sharpe无单位，2026年不是全年。',
        '## 全期组合', main_table[columns].to_markdown(index=False, floatfmt='.5f'),
        '## 逐年组合', annual_table[annual_columns].sort_values(['year', 'arm']).to_markdown(index=False, floatfmt='.5f'),
        '完整三本账和两档费用的逐年四项指标见本批report/yearly.csv，'
        '同周8周块区间见paired.csv，比较次数见comparisons.csv。'
        '固定幸存股票池、历史复权、回溯行业、代理成交及券源限制继承。'
        '本批为单种子、已读历史上的探索比较。',
    ])
    (ROOT / 'docs/research_20261118_pair_backbone_rerank_results.md').write_text(result + '\n', encoding='utf-8')
    write(report / 'complete.json', dict(status='complete', weekly_rows=len(ledger),
                                        source_sha256=sha256(Path(__file__))))


def self_check():
    torch.manual_seed(42)
    model = Judge()
    vectors = torch.randn(12, 128)
    i, j = torch.tensor([0, 1, 2]), torch.tensor([5, 6, 7])
    torch.testing.assert_close(model(vectors, i, j), -model(vectors, j, i))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    returns = torch.randn(12) * .03
    train_step(model, optimizer, vectors, returns)
    assert model.pair[-1].weight.grad.abs().sum() > 0
    restored = copy.deepcopy(model)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=.001, weight_decay=.01)
    restored_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    train_step(model, optimizer, vectors, returns)
    train_step(restored, restored_optimizer, vectors, returns)
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for n in (0, 1, 3, 12, 51):
        names = np.array([f's{k:03}' for k in range(n)])
        rank = np.arange(n, dtype=float)
        called = set()
        def compare(pairs):
            assert not called.intersection(pairs)
            called.update(pairs)
            return np.array([rank[a] - rank[b] for a, b in pairs])
        scores, count = swiss_scores(names, compare)
        assert np.isfinite(scores).all()
        assert count['unique_pairs'] + count['repeat_requests'] == 6 * (n // 2)
        if n > 1:
            assert np.argmax(scores) == n - 1
        edges = {(a, b): rank[a] - rank[b] for a in range(n) for b in range(a + 1, n)}
        full = aggregate(n, edges)
        if n:
            np.testing.assert_allclose(full, (rank - rank.mean()) / (1 + .01 * (n - 1) / n), atol=1e-10)
    frame = pd.DataFrame(np.random.default_rng(42).normal(size=(12, 128)), columns=Z)
    frame['symbol'] = [f's{k:03}' for k in range(12)]
    frame['encoder_score'] = np.arange(12, dtype=float)
    frame['amount'], frame['short_ok'] = np.arange(1, 13), True
    frame.loc[0, 'encoder_score'] = np.nan
    frame['long_r'] = np.nan
    eligible = pool(frame, 'long')
    assert len(eligible) == 11 and eligible.long_r.isna().all()
    for mode in ('full', 'swiss6'):
        first, _ = ordered(model, eligible, mode)
        shuffled, _ = ordered(model, eligible.sample(frac=1, random_state=7), mode)
        assert first.symbol.tolist() == shuffled.symbol.tolist()
    print('self-check passed: antisymmetry, gradients, exact optimizer continuation, Swiss no repeated queries, odd/empty graphs, sparse full aggregation', flush=True)


def main(device):
    OUT.mkdir(exist_ok=True)
    if (OUT / 'report/complete.json').exists():
        raise FileExistsError(OUT / 'report/complete.json')
    identities = [Path(__file__), ROOT / 'scripts/replay_vector_pair_full.py',
                  ROOT / 'scripts/prepare_pair_backbone_vectors.py',
                  ROOT / 'outputs/backbone_pair_v1/report/weekly.parquet',
                  OLD / 'report/heads.pt', OLD / 'report/validation_lock.json', OLD / 'report/weekly.parquet']
    identities.extend(vector_path(arm, phase) for arm in ARMS for phase in ('train', 'validation'))
    identity = {str(path): sha256(path) for path in identities}
    identity_path = OUT / 'input_manifest.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity
    else:
        write(identity_path, identity)
    models = {'B0': b0_models(device)}
    for arm in NEW_ARMS:
        models[arm] = fit(arm, device)
    # All new judge locks are committed before new backbone historical vectors are exported.
    from prepare_pair_backbone_vectors import export
    for arm in NEW_ARMS:
        export(arm, 'test', device)
    replay_all(models)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:
            self_check()
        elif args.run:
            lock_path = ROOT / 'outputs/dataset_v2/gpu.lock'
            token = dict(pid=os.getpid(), task='pair_backbone_rerank')
            with lock_path.open('x', encoding='utf-8') as handle:
                json.dump(token, handle)
            try:
                main(torch.device(args.device))
            finally:
                if json.loads(lock_path.read_text()) == token:
                    lock_path.unlink()
        else:
            parser.error('choose --self-check or --run')
