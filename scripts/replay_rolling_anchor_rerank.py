"""Train one rolling-OOF anchor judge per full backbone and compare full/Swiss ranking."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / 'src'))
sys.path.insert(0, str(_root / 'scripts'))
_visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
from replay_pair_backbone_rerank import (Judge, Z, pool, train_step, ordered, swiss_scores,
    aggregate, ROOT, STANDARD, TAPE, BOOKS, snapshot, phase_proxy, run_book,
    yearly_stats, paired, sha256, self_check as previous_self_check)
if _visibility is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _visibility

OUT = ROOT / 'outputs/rolling_anchor_rerank_v1'
ARMS = ('B0', 'PAIR_ADD', 'PAIR_REPLACE')
SOURCE = ROOT / 'outputs/tail_rerank_v1/oof_source.parquet'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def vector_path(arm, phase):
    return OUT / arm / 'vectors' / (phase + '.parquet')


def read_vectors(arm, phase):
    if phase == 'test':
        assert all((OUT / candidate / 'report/validation_lock.json').exists() for candidate in ARMS)
    from prepare_rolling_anchor_vectors import phase_runs, model_identity, cfg_for
    runs = phase_runs(arm, phase)
    assert [pd.Timestamp(cfg_for(run)['fit_cutoff']).year for run in runs] == (
        [2010, 2014] if phase == 'train' else [2018])
    cfg = cfg_for(runs[0])
    directory = Path(cfg['cache_path']).parent if phase == 'train' else STANDARD / 'snapshots' / (
        'validation' if phase == 'validation' else 'history')
    path = vector_path(arm, phase)
    metadata = json.loads(path.with_suffix('.json').read_text())
    identity = dict(models=[model_identity(run) for run in runs],
                    anchor_keys_sha256=sha256(OUT / 'anchor_keys.csv'),
                    snapshot_sha256=sha256(directory / 'manifest.json'),
                    oof_source_sha256=sha256(SOURCE),
                    source_sha256=sha256(ROOT / 'scripts/prepare_rolling_anchor_vectors.py'),
                    representation='128 cosine similarities to fixed pre-2010 input anchors')
    assert all(metadata[key] == value for key, value in identity.items())
    assert metadata['output_sha256'] == sha256(path)
    anchors = pd.read_csv(OUT / 'anchor_keys.csv', parse_dates=['date'])
    assert len(anchors) == 128 and not anchors.duplicated(['date', 'symbol']).any()
    assert anchors.date.lt('2010-01-01').all()
    frame = pd.read_parquet(path)
    frame.date = pd.to_datetime(frame.date)
    assert metadata['rows'] == len(frame) and metadata['weeks'] == frame.date.nunique()
    assert not frame.duplicated(['date', 'symbol']).any()
    assert np.isfinite(frame[Z].to_numpy()).all()
    assert frame.date.nunique() == dict(train=410, validation=153, test=297)[phase]
    cutoffs = pd.to_datetime(frame.fold_cutoff).dt.tz_localize(None)
    expected = np.where(frame.date.lt('2014-01-01'), 2010, 2014) if phase == 'train' else 2018
    assert np.equal(cutoffs.dt.year, expected).all()
    assert cutoffs.dt.month.eq(1).all() and cutoffs.dt.day.eq(1).all()
    assert frame.date.ge(cutoffs).all()
    return frame


def source(arm, phase):
    directory = STANDARD / 'snapshots' / ('validation' if phase == 'validation' else 'history')
    frame, schedule, _ = phase_proxy(directory, snapshot(directory), TAPE,
                                     TAPE.with_name('eligibility.parquet'), phase=phase)
    frame = frame.merge(read_vectors(arm, phase), on=['date', 'symbol'], how='left', validate='one_to_one')
    frame['score_long'] = frame.encoder_score
    frame['score_short'] = frame.encoder_score
    assert len(schedule) == (153 if phase == 'validation' else 297)
    return frame, schedule


def encode_orders(rows, long_order, short_order):
    result = rows.copy()
    valid = np.isfinite(result.encoder_score)
    for side, selected in [('long', long_order), ('short', short_order)]:
        outsiders = result.loc[valid & ~result.symbol.isin(selected.symbol)].sort_values('symbol')
        names = list(selected.symbol) + list(outsiders.symbol)
        ranks = pd.Series(np.arange(len(names), dtype=float), index=names)
        result['score_' + side] = result.symbol.map(ranks) * (1 if side == 'short' else -1)
    return result


def selected_frame(frame, model, side):
    parts = []
    for index, (_, rows) in enumerate(frame.groupby('date', sort=True)):
        eligible = pool(rows, side)
        order, _ = ordered(model, eligible, 'full')
        empty = rows.iloc[:0]
        parts.append(encode_orders(rows, order if side == 'long' else empty,
                                    order if side == 'short' else empty))
        if index % 50 == 0:
            print('validation selection', side, index, flush=True)
    return pd.concat(parts, ignore_index=True)


def load_heads(report, device):
    lock = json.loads((report / 'validation_lock.json').read_text())
    assert lock['heads_sha256'] == sha256(report / 'heads.pt')
    states = torch.load(report / 'heads.pt', map_location=device, weights_only=True)
    models = {}
    for side, state in states.items():
        models[side] = Judge().to(device)
        models[side].load_state_dict(state)
        models[side].eval()
    return models


def fit(arm, device):
    report = OUT / arm / 'report'
    report.mkdir(parents=True, exist_ok=True)
    identity_paths = [Path(__file__), ROOT / 'scripts/prepare_rolling_anchor_vectors.py',
                      ROOT / 'scripts/replay_pair_backbone_rerank.py', ROOT / 'scripts/replay_vector_pair_full.py',
                      SOURCE, OUT / 'anchor_keys.csv']
    identity_paths += [vector_path(arm, phase) for phase in ('train', 'validation')]
    identity_paths += [vector_path(arm, phase).with_suffix('.json') for phase in ('train', 'validation')]
    identity = {str(p): sha256(p) for p in identity_paths}
    manifest_path = report / 'input_manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == identity
    else:
        write(manifest_path, identity)
    if (report / 'validation_lock.json').exists():
        assert json.loads((report / 'validation_lock.json').read_text())['input_hashes'] == identity
        return load_heads(report, device)
    vectors = read_vectors(arm, 'train')
    raw = pd.read_parquet(SOURCE)
    raw.date = pd.to_datetime(raw.date)
    raw = raw.merge(vectors, on=['date', 'symbol'], validate='one_to_one')
    assert len(raw) == len(vectors) and raw.date.nunique() == 410
    validation, schedule = source(arm, 'validation')
    selected, choices, trace = {}, [], []
    for side, sign in [('long', 1), ('short', -1)]:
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
        best, best_state, best_epoch = -np.inf, None, None
        start_epoch, history = 0, []
        state_path = report / (side + '_training_state.pt')
        if state_path.exists():
            state = torch.load(state_path, map_location=device, weights_only=True)
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'].cpu())
            if device.type == 'cuda':
                torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
            start_epoch, best, best_epoch = state['epoch'], state['best'], state['best_epoch']
            best_state, history = state['best_state'], state['history']
        for epoch in range(start_epoch + 1, 13):
            started = time.monotonic()
            losses = []
            for index, ix in enumerate(torch.randperm(len(rows)).tolist()):
                losses.append(train_step(model, optimizer, *rows[ix]))
                if index % 100 == 0:
                    print('training', arm, side, epoch, index, len(rows), flush=True)
            assert all(value is not None and np.isfinite(value) for value in losses)
            model.eval()
            book = 'L20' if side == 'long' else 'S10'
            ledger, _ = run_book(selected_frame(validation, model, side), schedule, BOOKS[book], 10, .0835)
            sharpe = yearly_stats(ledger)['sharpe']
            history.append(dict(arm=arm, side=side, epoch=epoch, train_weeks=len(rows),
                                loss=float(np.mean(losses)), validation_sharpe=sharpe))
            if sharpe > best:
                best, best_epoch, best_state = sharpe, epoch, copy.deepcopy(model.state_dict())
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                            best=best, best_epoch=best_epoch, best_state=best_state, history=history), state_path)
            pd.DataFrame(history).to_csv(report / (side + '_training.csv'), index=False)
            print(arm, side, epoch, 'validation Sharpe', sharpe,
                  'seconds', round(time.monotonic() - started, 2), flush=True)
        model.load_state_dict(best_state)
        selected[side] = model.eval()
        choices.append(dict(side=side, epoch=best_epoch, validation_sharpe=best))
        trace.extend(history)
    torch.save({side: model.state_dict() for side, model in selected.items()}, report / 'heads.pt')
    write(report / 'validation_lock.json', dict(selections=choices, input_hashes=identity,
          heads_sha256=sha256(report / 'heads.pt'), selection='full validation net Sharpe, same head for full and Swiss6'))
    pd.DataFrame(trace).to_csv(report / 'training.csv', index=False)
    return selected


def phase_orders(frame, models, phase, arm, counts):
    result = {(mode, book): [] for mode in ('full', 'swiss6') for book in BOOKS}
    for day_index, (day, rows) in enumerate(frame.groupby('date', sort=True)):
        for mode in ('full', 'swiss6'):
            long_order, lc = ordered(models['long'], pool(rows, 'long'), mode)
            short_orders = {}
            for long_n in (0, 20):
                short_orders[long_n] = ordered(models['short'], pool(rows, 'short', long_order.symbol.head(long_n)), mode)
            for book, spec in BOOKS.items():
                short_order, sc = short_orders[spec[0]]
                result[mode, book].append(encode_orders(rows, long_order, short_order))
                for side, count in [('long', lc), ('short', sc)]:
                    counts.append(dict(arm=arm, phase=phase, date=day, book=book, mode=mode, side=side, **count))
        if day_index % 50 == 0:
            print('ranking', phase, arm, day_index, flush=True)
    return {key: pd.concat(frames, ignore_index=True) for key, frames in result.items()}


def replay_all(models):
    published = pd.read_parquet(ROOT / 'outputs/backbone_pair_v1/report/weekly.parquet')
    stats, years, weeks, comparisons, counts = [], [], [], [], []
    for phase in ('validation', 'test'):
        inputs = {arm: source(arm, phase) for arm in ARMS}
        orders = {}
        for arm, (frame, _) in inputs.items():
            print('start ranking', phase, arm, flush=True)
            orders[arm] = phase_orders(frame, models[arm], phase, arm, counts)
        schedule = inputs['B0'][1]
        for arm in ARMS:
            pd.testing.assert_frame_equal(inputs[arm][1], schedule)
        for book, spec in BOOKS.items():
            for fee, borrow in [(10, .0835), (30, .12)]:
                ledgers = {}
                for arm in ARMS:
                    direct = published.query('phase == @phase and book == @book and arm == @arm and trade_bps == @fee').copy()
                    np.testing.assert_array_equal(direct.date, schedule.date)
                    assert direct.borrow_annual.eq(borrow).all()
                    ledgers[arm + '_direct'] = direct
                    ledgers[arm + '_e8_direct'] = run_book(inputs[arm][0], schedule, spec, fee, borrow)[0]
                    for mode in ('full', 'swiss6'):
                        ledgers[arm + '_' + mode] = run_book(orders[arm][mode, book], schedule, spec, fee, borrow)[0]
                for name, ledger in ledgers.items():
                    case = dict(phase=phase, book=book, arm=name, trade_bps=fee, borrow_annual=borrow)
                    assert len(ledger) == (153 if phase == 'validation' else 297)
                    np.testing.assert_allclose(ledger.net, ledger.gross_ret - ledger.trading_cost - ledger.borrow_cost, atol=1e-12)
                    stats.append(dict(**case, **yearly_stats(ledger)))
                    weeks.append(ledger.assign(**case))
                    for year, group in ledger.groupby(ledger.date.dt.year):
                        years.append(dict(**case, year=int(year), partial_year=year == 2026, **yearly_stats(group)))
                for arm in ARMS:
                    for mode in ('full', 'swiss6'):
                        name = arm + '_' + mode
                        controls = [arm + '_direct', arm + '_e8_direct']
                        if arm != 'B0':
                            controls.append('B0_' + mode)
                        if mode == 'swiss6':
                            controls.append(arm + '_full')
                        for control in controls:
                            comparisons.append(dict(phase=phase, book=book, arm=name, control=control, trade_bps=fee,
                                                    **paired(ledgers[name].net.to_numpy(), ledgers[control].net.to_numpy())))
            print('replayed', phase, book, flush=True)
    report = OUT / 'report'
    report.mkdir(exist_ok=True)
    for name, rows in [('metrics', stats), ('yearly', years), ('paired', comparisons), ('comparisons', counts)]:
        pd.DataFrame(rows).to_csv(report / (name + '.csv'), index=False)
    ledger = pd.concat(weeks, ignore_index=True)
    assert len(ledger) == 32400 and not ledger.duplicated(['phase', 'book', 'arm', 'trade_bps', 'date']).any()
    ledger.to_parquet(report / 'weekly.parquet', index=False)
    primary = pd.DataFrame(stats).query('phase == "test" and book == "LS50"')
    annual = pd.DataFrame(years).query('phase == "test" and book == "LS50" and trade_bps == 10')
    text = '\n\n'.join([
        '# 完整2018主干与滚动样本外锚点精排',
        '状态 complete。三个完整2018截止主干固定第8轮，精排训练使用2010/2014两折滚动样本外模型。'
        '各折分别编码同一128个2010年前历史锚点，使用股票与锚点的余弦相似度作为共同语义坐标。'
        '训练期向量及其锚点编码均来自对应折，最终模型仅编码验证与历史。',
        'direct沿各主干原验证选定三轮融合直接排序，e8_direct是精排表示对应的固定第8轮直接排序。'
        '全比较和Swiss6严格共享各腿选中裁判。',
        '## 全期组合', primary[['arm', 'trade_bps', 'cagr', 'max_drawdown', 'sharpe', 'mean_turnover']].to_markdown(index=False, floatfmt='.5f'),
        '## 逐年组合（10bp）', annual[['year', 'arm', 'cumulative', 'max_drawdown', 'sharpe', 'mean_turnover']].sort_values(['year', 'arm']).to_markdown(index=False, floatfmt='.5f'),
        '收益、MDD和换手以小数记。10/30bp配8.35%/12%年借券，Top20/Bottom10各50%名义预算。'
        '年度按决策年，2026非全年。L20/S10/LS50、双费用及完整验证/历史见CSV。',
        '固定历史锚点消除共同正交变换影响，但不同训练模型的相似关系仍可能变化，漂移诊断仅描述，'
        '未按历史收益调锚点或对齐。单seed42、历史反复暴露，固定幸存池/回溯行业/复权/代理执行与券源限制继承。',
    ])
    (ROOT / 'docs/research_20261118_rolling_anchor_rerank_results.md').write_text(text + '\n', encoding='utf-8')
    write(report / 'complete.json', dict(status='complete', weekly_rows=len(ledger), source_sha256=sha256(Path(__file__)),
          vector_hashes={arm: {phase: sha256(vector_path(arm, phase)) for phase in ('train', 'validation', 'test')}
                         for arm in ARMS}))


def self_check():
    previous_self_check()
    rng = np.random.default_rng(42)
    values, anchors = rng.normal(size=(14, 128)), rng.normal(size=(128, 128))
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)
    rotation = np.linalg.qr(rng.normal(size=(128, 128)))[0]
    np.testing.assert_allclose(values @ anchors.T, (values @ rotation) @ (anchors @ rotation).T, atol=1e-12)
    frame = pd.DataFrame(values @ anchors.T, columns=Z)
    frame['symbol'] = [f's{k:03}' for k in range(len(frame))]
    frame['date'] = pd.Timestamp('2017-01-06')
    frame['encoder_score'] = rng.normal(size=len(frame))
    frame['score_long'], frame['score_short'] = frame.encoder_score, frame.encoder_score
    frame['amount'], frame['short_ok'] = np.arange(1, len(frame) + 1), True
    models = {side: Judge() for side in ('long', 'short')}
    counts = []
    built = phase_orders(frame, models, 'validation', 'synthetic', counts)
    from replay_pair_backbone_rerank import rerank
    for key, result in built.items():
        mode, book = key
        expected = rerank(frame, models, book, mode)
        pd.testing.assert_frame_equal(result, expected)
    print('self-check passed: anchor rotation invariance and cached orders equal original schedules', flush=True)


def main(device):
    OUT.mkdir(exist_ok=True)
    if (OUT / 'report/complete.json').exists():
        raise FileExistsError(OUT / 'report/complete.json')
    paths = [Path(__file__), ROOT / 'scripts/prepare_rolling_anchor_vectors.py',
             ROOT / 'scripts/replay_pair_backbone_rerank.py', ROOT / 'scripts/replay_vector_pair_full.py',
             ROOT / 'outputs/backbone_pair_v1/report/weekly.parquet', SOURCE, OUT / 'anchor_keys.csv']
    paths += [vector_path(arm, phase) for arm in ARMS for phase in ('train', 'validation')]
    paths += [vector_path(arm, phase).with_suffix('.json') for arm in ARMS for phase in ('train', 'validation')]
    identity = {str(p): sha256(p) for p in paths}
    path = OUT / 'input_manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == identity
    else:
        write(path, identity)
    models = {arm: fit(arm, device) for arm in ARMS}
    from prepare_rolling_anchor_vectors import export
    for arm in ARMS:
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
            lock = ROOT / 'outputs/dataset_v2/gpu.lock'
            token = dict(pid=os.getpid(), task='rolling_anchor_rerank')
            with lock.open('x', encoding='utf-8') as handle:
                json.dump(token, handle)
            try:
                main(torch.device(args.device))
            finally:
                if json.loads(lock.read_text()) == token:
                    lock.unlink()
        else:
            parser.error('choose --self-check or --run')
