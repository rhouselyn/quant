"""Equal-weight five-seed rank ensemble, with a shared final long exclusion."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import prepare_rolling_anchor_seed_vectors as seeds
from eval_weekly_architecture import fuse_epochs
from replay_tail_rerank import score_pair

rr, prep = seeds.rr, seeds.prep
OUT = ROOT / 'outputs/rank_ensemble_v1'
MODES = ('direct', 'full', 'swiss6')
SEEDS = seeds.SEEDS
ARMS = seeds.ARMS


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_state(stage, **values):
    prep.write(OUT / 'state.json', dict(status=stage, updated_at=datetime.now(timezone.utc).isoformat(), **values))


def bind(seed):
    seeds.configure(seed)
    if seed == 42:
        prep.OUT = rr.OUT = seeds.OLD


def direct_paths(seed, arm, phase):
    if seed != 42:
        folder = seeds.seed_dir(seed) / arm
        return folder / 'direct_scores' / f'{phase}.parquet', folder / 'direct_selection/lock.json'
    if arm == 'PAIR_REPLACE':
        folder = ROOT / 'outputs/backbone_pair_v1'
        return folder / 'scores/PAIR_REPLACE' / f'{phase}.parquet', folder / 'selections/PAIR_REPLACE/lock.json'
    folder = rr.STANDARD
    name = 'research_B0_F0_s42_a1'
    return folder / 'scores' / name / f'{phase}.parquet', folder / 'selections' / name / 'lock.json'


def load_inputs(seed, arm, phase):
    bind(seed)
    frame, schedule = rr.source(arm, phase)
    score_path, lock_path = direct_paths(seed, arm, phase)
    lock, metadata = read(lock_path), read(score_path.with_suffix('.json'))
    run = seeds.run_path(seed, arm, 2018)
    assert lock['seed'] == seed and lock['budget'] == 8 and lock['validation_weeks'] == 153
    assert lock['config_sha256'] == rr.sha256(run / 'config.yaml')
    assert lock['preprocessing_sha256'] == rr.sha256(run / 'preprocessing.json')
    assert lock['validation_scores_sha256'] == rr.sha256(direct_paths(seed, arm, 'validation')[0])
    assert lock['tape_sha256'] == rr.sha256(rr.TAPE)
    snapshot = rr.STANDARD / 'snapshots' / ('validation' if phase == 'validation' else 'history') / 'manifest.json'
    assert metadata['stage'] == phase and metadata['snapshot_id'] == read(snapshot)['snapshot_id']
    assert metadata['scores_sha256'] == rr.sha256(score_path)
    assert metadata['config_sha256'] == lock['config_sha256']
    assert metadata['preprocessing_sha256'] == lock['preprocessing_sha256']
    for epoch, digest in metadata['checkpoint_sha256'].items():
        assert digest == rr.sha256(run / f'epoch_{epoch}.pt')
    if phase == 'test':
        assert metadata['lock_sha256'] == rr.sha256(lock_path)
    scores = pd.read_parquet(score_path)
    scores.date = pd.to_datetime(scores.date)
    frame = score_pair(frame.drop(columns=['score_long', 'score_short']),
                       fuse_epochs(scores, lock['long_epochs']), fuse_epochs(scores, lock['short_epochs']), schedule)
    known = np.isfinite(frame.encoder_score)
    assert np.array_equal(known, np.isfinite(frame.score_long))
    assert np.array_equal(known, np.isfinite(frame.score_short))
    head_folder = rr.OUT / arm / 'report'
    head_lock = read(head_folder / 'validation_lock.json')
    head_inputs = head_lock['input_hashes']
    if seed != 42:
        assert head_lock['seed'] == head_inputs['seed'] == seed
        head_inputs = head_inputs['files']
    for name, digest in head_inputs.items():
        assert rr.sha256(Path(name)) == digest, name
    models = rr.load_heads(head_folder, torch.device('cpu'))
    assert seeds.prep.cfg_for(run)['seed'] == seed
    return frame, schedule, models


def identity():
    paths = [Path(__file__), ROOT / 'scripts/report_rank_ensemble.py',
             ROOT / 'scripts/report_rolling_anchor_seeds.py', ROOT / 'scripts/r1111_common.py',
             ROOT / 'scripts/prepare_rolling_anchor_seed_vectors.py',
             ROOT / 'scripts/prepare_rolling_anchor_vectors.py',
             ROOT / 'scripts/replay_rolling_anchor_rerank.py',
             ROOT / 'scripts/replay_pair_backbone_rerank.py', ROOT / 'scripts/replay_vector_pair_full.py',
             ROOT / 'scripts/replay_tail_rerank.py', ROOT / 'scripts/evaluate_dataset_three_year.py',
             ROOT / 'scripts/eval_weekly_architecture.py', rr.TAPE, rr.TAPE.with_name('eligibility.parquet'),
             seeds.OUT / 'report/weekly.parquet', seeds.OUT / 'report/complete.json',
             seeds.OUT / 'report/audit_completed.json']
    assert read(seeds.OUT / 'report/audit_completed.json')['status'] == 'pass'
    for seed in SEEDS[1:]:
        committed = read(seeds.seed_dir(seed) / 'report/complete.json')
        for name, digest in committed['input_hashes'].items():
            assert rr.sha256(Path(name)) == digest, name
    for seed in SEEDS:
        bind(seed)
        for arm in ARMS:
            paths += [rr.OUT / arm / 'report/heads.pt', rr.OUT / arm / 'report/validation_lock.json', rr.OUT / 'anchor_keys.csv']
            for phase in ('validation', 'test'):
                vp = rr.vector_path(arm, phase)
                sp, lock = direct_paths(seed, arm, phase)
                paths += [vp, vp.with_suffix('.json'), sp, sp.with_suffix('.json'), lock]
            paths += [seeds.run_path(seed, arm, 2018) / name for name in ('config.yaml', 'preprocessing.json')]
    paths += [rr.STANDARD / 'snapshots' / phase / 'manifest.json' for phase in ('validation', 'history')]
    return {str(path): rr.sha256(path) for path in sorted(set(paths))}


def rank_mean(orders, seed_ids=SEEDS):
    assert len(orders) == len(seed_ids) and len(set(seed_ids)) == len(seed_ids)
    names = pd.Index(sorted(orders[0].symbol))
    assert names.is_unique
    columns = {}
    for seed, order in zip(seed_ids, orders):
        assert order.symbol.is_unique and set(order.symbol) == set(names)
        ranks = pd.Series(np.arange(len(names), dtype=np.int64), index=order.symbol)
        columns[f'rank_{seed}'] = ranks.reindex(names).to_numpy()
    result = pd.DataFrame(columns, index=names)[[f'rank_{seed}' for seed in sorted(seed_ids)]]
    # Sum integer ranks first: seed permutations cannot perturb exact Borda ties.
    result['mean_rank'] = result.sum(axis=1) / (len(orders) * max(len(names)-1, 1))
    result = result.rename_axis('symbol').reset_index()
    return result.sort_values(['mean_rank', 'symbol'], kind='stable').reset_index(drop=True)


def seed_order(frame, model, side, mode):
    if mode == 'direct':
        return frame.sort_values(['score_' + side, 'symbol'], ascending=[side == 'short', True]), None
    return rr.ordered(model, frame, mode)


def build_orders(inputs, arm, phase):
    path = OUT / arm / phase
    path.mkdir(parents=True, exist_ok=True)
    marker = path / 'complete.json'
    if marker.exists():
        for name, digest in read(marker)['files'].items():
            assert rr.sha256(path / name) == digest
        return
    groups = [{day: rows for day, rows in frame.groupby('date', sort=True)} for frame, _, _ in inputs]
    schedule = inputs[0][1]
    for frame, other, _ in inputs:
        pd.testing.assert_frame_equal(other, schedule)
        assert set(frame.date) == set(schedule.date)
    frames = {(mode, book): [] for mode in MODES for book in rr.BOOKS}
    ranks, counts = [], []
    for index, day in enumerate(schedule.date):
        rows = [group[day] for group in groups]
        keys = ['date', 'symbol']
        base = rows[0].drop(columns=rr.Z).copy()
        for other in rows[1:]:
            pd.testing.assert_frame_equal(base[keys].reset_index(drop=True), other[keys].reset_index(drop=True))
            for col in ('amount', 'short_ok'):
                pd.testing.assert_series_equal(base[col].reset_index(drop=True), other[col].reset_index(drop=True))
        for mode in MODES:
            longs = []
            for seed, row, (_, _, models) in zip(SEEDS, rows, inputs):
                order, count = seed_order(rr.pool(row, 'long'), models['long'], 'long', mode)
                longs.append(order)
                if count is not None:
                    counts.append(dict(date=day, mode=mode, side='long', long_n=0, seed=seed, **count))
            long = rank_mean(longs)
            ranks.append(long.assign(date=day, mode=mode, side='long', long_n=0))
            shorts = {}
            for long_n in (0, 20):
                orders = []
                for seed, row, (_, _, models) in zip(SEEDS, rows, inputs):
                    pool = rr.pool(row, 'short', long.symbol.head(long_n))
                    order, count = seed_order(pool, models['short'], 'short', mode)
                    orders.append(order)
                    if count is not None:
                        counts.append(dict(date=day, mode=mode, side='short', long_n=long_n, seed=seed, **count))
                short = rank_mean(orders)
                if long_n:
                    assert not set(short.symbol) & set(long.symbol.head(long_n))
                ranks.append(short.assign(date=day, mode=mode, side='short', long_n=long_n))
                shorts[long_n] = short
            for book, spec in rr.BOOKS.items():
                frames[mode, book].append(rr.encode_orders(base, long, shorts[20 if spec[0] else 0]))
        if index % 25 == 0:
            print('ensemble ranking', arm, phase, index, len(schedule), flush=True)
    for (mode, book), pieces in frames.items():
        pd.concat(pieces, ignore_index=True).to_parquet(path / f'{mode}_{book}.parquet', index=False)
    pd.concat(ranks, ignore_index=True).to_parquet(path / 'ranks.parquet', index=False)
    pd.DataFrame(counts).to_csv(path / 'comparison_counts.csv', index=False)
    files = [f'{mode}_{book}.parquet' for mode in MODES for book in rr.BOOKS] + ['ranks.parquet', 'comparison_counts.csv']
    prep.write(marker, dict(files={name: rr.sha256(path / name) for name in files}))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seeds.immutable_json(OUT / 'input_manifest.json', identity())
    seeds.immutable_json(OUT / 'rule_lock.json', dict(seeds=list(SEEDS), arms=list(ARMS), modes=list(MODES),
             rule='equal normalized ranks, integer Borda sums, symbol ties; rerank short after ensemble long exclusion',
             no_training=True, no_selection=True, device='cpu'))
    weeks = []
    for arm in ARMS:
        for phase in ('validation', 'test'):
            write_state('ranking', arm=arm, phase=phase)
            inputs = [load_inputs(seed, arm, phase) for seed in SEEDS]
            build_orders(inputs, arm, phase)
            schedule = inputs[0][1]
            for mode in MODES:
                for book, spec in rr.BOOKS.items():
                    frame = pd.read_parquet(OUT / arm / phase / f'{mode}_{book}.parquet')
                    for fee, borrow in ((10, .0835), (30, .12)):
                        case = dict(phase=phase, book=book, arm=arm+'_'+mode, trade_bps=fee, borrow_annual=borrow,
                                    member_count=5)
                        ledger_path = OUT / 'ledgers' / f'{arm}_{phase}_{mode}_{book}_{fee}.parquet'
                        ledger_path.parent.mkdir(exist_ok=True)
                        if ledger_path.exists():
                            ledger = pd.read_parquet(ledger_path)
                        else:
                            ledger = rr.run_book(frame, schedule, spec, fee, borrow)[0].assign(**case)
                            ledger.to_parquet(ledger_path, index=False)
                        assert len(ledger) == (153 if phase == 'validation' else 297)
                        np.testing.assert_array_equal(ledger.date, schedule.date)
                        for key, value in case.items():
                            assert ledger[key].eq(value).all()
                        np.testing.assert_allclose(ledger.net, ledger.gross_ret-ledger.trading_cost-ledger.borrow_cost, atol=1e-12)
                        weeks.append(ledger)
                print('ensemble replayed', arm, phase, mode, flush=True)
            del inputs
    report = OUT / 'report'
    report.mkdir(exist_ok=True)
    weekly = pd.concat(weeks, ignore_index=True)
    assert len(weekly) == 16200 and not weekly.duplicated(['phase','book','arm','trade_bps','date']).any()
    weekly.to_parquet(report / 'weekly.parquet', index=False)
    write_state('publishing')
    from report_rank_ensemble import publish
    publish(OUT)
    write_state('complete')


def self_check():
    orders = [pd.DataFrame(dict(symbol=names)) for names in [('a','b','c'),('c','b','a'),('b','a','c'),('a','c','b'),('c','a','b')]]
    expected = rank_mean(orders)
    pd.testing.assert_frame_equal(expected, rank_mean(list(reversed(orders)), tuple(reversed(SEEDS))))
    assert list(rank_mean([orders[0]], (42,)).symbol) == ['a','b','c']
    assert len(rank_mean([pd.DataFrame(dict(symbol=[]))]*5)) == 0
    assert rank_mean([pd.DataFrame(dict(symbol=['x']))]*5).mean_rank.iloc[0] == 0
    try:
        rank_mean([orders[0], pd.DataFrame(dict(symbol=['a','b']))], (42,43))
    except AssertionError:
        pass
    else:
        raise AssertionError('missing member ranks accepted')
    tied = rank_mean([orders[0],orders[1]], (42,43))
    assert list(tied.symbol) == ['a','b','c']
    print('self-check passed: rank direction, exact seed permutation invariance, ties, missing/empty/singleton pools', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:
            self_check()
        else:
            try:
                main()
            except BaseException as error:
                write_state('failed', error=repr(error))
                raise
