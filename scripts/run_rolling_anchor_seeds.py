"""Five paired training seeds with causal, seed-specific rolling anchor judges."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from prepare_rolling_anchor_seed_vectors import (ROOT, OUT, OLD, ARMS, SEEDS,
    seed_dir, configure, prepare, direct_scores, immutable_json, run_path,
    prep, rr, self_check as prep_check)
from rolling_anchor_seed_judge import fit, self_check as judge_check
from eval_weekly_architecture import fuse_epochs
from replay_tail_rerank import score_pair


def state(stage, **values):
    prep.write(OUT / 'state.json', dict(status=stage, updated_at=datetime.now(timezone.utc).isoformat(),
                                     pid=os.getpid(), **values))


def freeze():
    paths = [Path(__file__), ROOT / 'scripts/prepare_rolling_anchor_seed_vectors.py',
             ROOT / 'scripts/rolling_anchor_seed_judge.py',
             ROOT / 'scripts/report_rolling_anchor_seeds.py',
             ROOT / 'scripts/prepare_rolling_anchor_vectors.py',
             ROOT / 'scripts/replay_rolling_anchor_rerank.py',
             ROOT / 'scripts/replay_pair_backbone_rerank.py', ROOT / 'scripts/replay_vector_pair_full.py',
             ROOT / 'scripts/score_dataset_standard.py', ROOT / 'scripts/evaluate_dataset_three_year.py',
             ROOT / 'scripts/replay_tail_rerank.py', ROOT / 'scripts/run_weekly_architecture.py',
             OUT / 'reuse_audit.json', OLD / 'anchor_keys.csv', rr.SOURCE,
             OLD / 'report/complete.json', OLD / 'report/weekly.parquet',
             *sorted((ROOT / 'src/quant_mvp').glob('*.py'))]
    paths += [rr.STANDARD / 'snapshots' / phase / 'manifest.json' for phase in ('validation', 'history')]
    paths += [prep.cfg_for(run_path(42, 'B0', 2018))['snapshot_manifest']]
    identity = {str(path): rr.sha256(Path(path)) for path in paths}
    immutable_json(OUT / 'input_manifest.json', identity)


def all_locked():
    return all((seed_dir(seed) / arm / 'report/validation_lock.json').is_file()
               and (seed_dir(seed) / arm / 'direct_selection/lock.json').is_file()
               for seed in SEEDS[1:] for arm in ARMS)


def direct_source(seed, arm, phase, frame, schedule):
    folder = seed_dir(seed) / arm
    scores = pd.read_parquet(folder / 'direct_scores' / f'{phase}.parquet')
    scores.date = pd.to_datetime(scores.date)
    lock = json.loads((folder / 'direct_selection/lock.json').read_text(encoding='utf-8'))
    base = frame.drop(columns=['score_long', 'score_short'], errors='ignore')
    return score_pair(base, fuse_epochs(scores, lock['long_epochs']), fuse_epochs(scores, lock['short_epochs']), schedule)


def replay_seed(seed):
    configure(seed)
    report = seed_dir(seed) / 'report'
    report.mkdir(exist_ok=True)
    marker = report / 'complete.json'
    paths = [OUT / 'input_manifest.json']
    for arm in ARMS:
        paths += [seed_dir(seed) / arm / 'report/validation_lock.json',
                  seed_dir(seed) / arm / 'report/heads.pt',
                  seed_dir(seed) / arm / 'direct_selection/lock.json']
        paths += [seed_dir(seed) / arm / 'vectors' / f'{phase}.parquet' for phase in ('validation', 'test')]
        paths += [seed_dir(seed) / arm / 'direct_scores' / f'{phase}.parquet' for phase in ('validation', 'test')]
    identity = {str(path): rr.sha256(path) for path in paths}
    immutable_json(report / 'input_manifest.json', identity)
    if marker.exists():
        value = json.loads(marker.read_text(encoding='utf-8'))
        assert value['input_hashes'] == identity
        assert value['weekly_sha256'] == rr.sha256(report / 'weekly.parquet')
        return
    models = {a: rr.load_heads(seed_dir(seed) / a / 'report', torch.device('cuda')) for a in ARMS}
    weeks, counts = [], []
    for phase in ('validation', 'test'):
        for arm in ARMS:
            frame, schedule = rr.source(arm, phase)
            original = direct_source(seed, arm, phase, frame, schedule)
            # Cache completed per-case ledgers; a replay restart cannot refit or reselect a judge.
            sources = {'direct': original, 'e8_direct': frame}
            order_folder = report / 'orders' / phase / arm
            order_folder.mkdir(parents=True, exist_ok=True)
            order_files = {(mode, book): order_folder / f'{mode}_{book}.parquet'
                           for mode in ('full', 'swiss6') for book in rr.BOOKS}
            count_file = order_folder / 'comparisons.csv'
            if all(path.exists() for path in order_files.values()) and count_file.exists():
                orders = {key: pd.read_parquet(path) for key, path in order_files.items()}
                counts.extend(pd.read_csv(count_file).to_dict('records'))
            else:
                local_counts = []
                orders = rr.phase_orders(frame, models[arm], phase, arm, local_counts)
                for key, path in order_files.items():
                    temporary = path.with_suffix('.partial.parquet')
                    orders[key].to_parquet(temporary, index=False)
                    temporary.replace(path)
                pd.DataFrame(local_counts).to_csv(count_file, index=False)
                counts.extend(local_counts)
            for book, spec in rr.BOOKS.items():
                for mode in ('direct', 'e8_direct', 'full', 'swiss6'):
                    source = sources[mode] if mode in sources else orders[mode, book]
                    for fee, borrow in ((10, .0835), (30, .12)):
                        case = dict(seed=seed, phase=phase, book=book, arm=arm + '_' + mode,
                                    trade_bps=fee, borrow_annual=borrow)
                        path = report / 'ledgers' / f'{phase}_{book}_{arm}_{mode}_{fee}.parquet'
                        path.parent.mkdir(exist_ok=True)
                        if path.exists():
                            ledger = pd.read_parquet(path)
                        else:
                            ledger = rr.run_book(source, schedule, spec, fee, borrow)[0].assign(**case)
                            temporary = path.with_suffix('.partial.parquet')
                            ledger.to_parquet(temporary, index=False)
                            temporary.replace(path)
                        assert len(ledger) == (153 if phase == 'validation' else 297)
                        np.testing.assert_array_equal(ledger.date, schedule.date)
                        for key, value in case.items():
                            assert ledger[key].eq(value).all()
                        np.testing.assert_allclose(ledger.net, ledger.gross_ret-ledger.trading_cost-ledger.borrow_cost, atol=1e-12)
                        weeks.append(ledger)
                print('replayed', seed, phase, arm, book, flush=True)
    weekly = pd.concat(weeks, ignore_index=True)
    assert len(weekly) == 21600 and not weekly.duplicated(['seed','phase','book','arm','trade_bps','date']).any()
    weekly.to_parquet(report / 'weekly.parquet', index=False)
    pd.DataFrame(counts).assign(seed=seed).to_csv(report / 'comparisons.csv', index=False)
    prep.write(marker, dict(status='complete', seed=seed, weekly_rows=len(weekly),
                           weekly_sha256=rr.sha256(report / 'weekly.parquet'), input_hashes=identity))


def reuse_discovery():
    report = seed_dir(42) / 'report'
    report.mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(OLD / 'report/weekly.parquet')
    weekly = old.loc[old.arm.str.startswith(('B0_', 'PAIR_REPLACE_'))].assign(seed=42)
    assert len(weekly) == 21600
    weekly.to_parquet(report / 'weekly.parquet', index=False)
    prep.write(report / 'complete.json', dict(status='complete', seed=42, reused=True,
               source_sha256=rr.sha256(OLD / 'report/weekly.parquet'), weekly_rows=len(weekly),
               weekly_sha256=rr.sha256(report / 'weekly.parquet')))


def direct_self_check():
    import tempfile
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        arm = folder / 'B0'
        (arm / 'direct_scores').mkdir(parents=True)
        (arm / 'direct_selection').mkdir()
        day = pd.Timestamp('2019-01-04')
        scores = pd.DataFrame([dict(date=day, symbol=symbol, epoch=epoch, score=value)
                              for epoch in (1, 2, 3) for symbol, value in [('a', 1.), ('b', -1.)]])
        scores.to_parquet(arm / 'direct_scores/validation.parquet', index=False)
        (arm / 'direct_selection/lock.json').write_text(json.dumps(dict(long_epochs=[1,2,3], short_epochs=[1,2,3],
                       note='UTF8 – selection'), ensure_ascii=False), encoding='utf-8')
        frame = pd.DataFrame(dict(date=[day,day],symbol=['a','b'],score_long=[99.,99.],score_short=[99.,99.]))
        with patch(__name__ + '.seed_dir', return_value=folder):
            result = direct_source(43, 'B0', 'validation', frame, pd.DataFrame(dict(date=[day])))
        assert result.score_long.iloc[0] > result.score_long.iloc[1]
        assert not any(c.endswith(('_x','_y')) for c in result.columns)
    print('self-check passed: existing score columns replaced by locked direct scores; UTF8 lock', flush=True)


def main(device):
    assert device.type == 'cuda'
    OUT.mkdir(parents=True, exist_ok=True)
    freeze()
    lock = ROOT / 'outputs/dataset_v2/gpu.lock'
    token = dict(pid=os.getpid(), task='rolling_anchor_seeds_v1')
    while lock.exists():
        state('waiting_gpu', lock=json.loads(lock.read_text(encoding='utf-8')))
        time.sleep(30)
    with lock.open('x', encoding='utf-8') as handle:
        json.dump(token, handle)
    try:
        for seed in SEEDS[1:]:
            state('preparing_and_fitting', seed=seed)
            prepare(seed, device)
            for arm in ARMS:
                state('fitting_judge', seed=seed, arm=arm)
                fit(arm, device, seed, rr)
        assert all_locked()
        prep.write(OUT / 'all_validation_locked.json', {
            f'{seed}/{arm}/{kind}': rr.sha256(seed_dir(seed) / arm / kind / 'lock.json'
                if kind == 'direct_selection' else seed_dir(seed) / arm / 'report/validation_lock.json')
            for seed in SEEDS[1:] for arm in ARMS for kind in ('direct_selection', 'report')})
        for seed in SEEDS[1:]:
            configure(seed)
            state('exporting_history', seed=seed)
            for arm in ARMS:
                assert all_locked()
                prep.export(arm, 'test', device)
                direct_scores(seed, arm, 'test', device)
            state('replaying', seed=seed)
            replay_seed(seed)
        reuse_discovery()
    finally:
        if lock.exists() and json.loads(lock.read_text(encoding='utf-8')) == token:
            lock.unlink()
    state('aggregating')
    from report_rolling_anchor_seeds import publish
    publish(OUT)
    state('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:
            prep_check()
            rr.self_check()
            judge_check(rr)
            direct_self_check()
        else:
            try:
                main(torch.device('cuda'))
            except BaseException as error:
                state('failed', error=repr(error))
                raise
