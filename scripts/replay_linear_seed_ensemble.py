"""Original bounded linear reranker, seed-specific OOF scores and rank ensemble."""
import argparse
import copy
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
import replay_tail_rerank as tail
import replay_rank_ensemble as ranks
import prepare_rolling_anchor_seed_vectors as seeds

OUT = ROOT / 'outputs/linear_seed_ensemble_v1'
SEEDS = seeds.SEEDS
FEATURES = seeds.prep.cfg_for(seeds.run_path(42, 'B0', 2018))['feature_names']
TRAIN_WEEKLY = Path(seeds.prep.cfg_for(seeds.run_path(42, 'B0', 2018))['cache_path'])
SOURCE = seeds.rr.SOURCE


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    seeds.prep.write(path, value)


def state(status, **values):
    write(OUT / 'state.json', dict(status=status, updated_at=datetime.now(timezone.utc).isoformat(), **values))


def immutable(path, value):
    seeds.immutable_json(path, value)


def bind(seed):
    ranks.bind(seed)


def inputs_identity():
    paths = [Path(__file__), ROOT / 'scripts/report_linear_seed_ensemble.py', Path(tail.__file__),
             Path(ranks.__file__), ROOT / 'scripts/report_rolling_anchor_seeds.py',
             ROOT / 'scripts/prepare_rolling_anchor_seed_vectors.py',
             ROOT / 'scripts/prepare_rolling_anchor_vectors.py',
             ROOT / 'scripts/replay_rolling_anchor_rerank.py',
             ROOT / 'scripts/eval_weekly_architecture.py', ROOT / 'scripts/evaluate_dataset_three_year.py',
             SOURCE, SOURCE.with_name('oof_manifest.json'), TRAIN_WEEKLY,
             tail.TAPE, tail.TAPE.with_name('eligibility.parquet'),
             seeds.OUT / 'report/weekly.parquet', seeds.OUT / 'report/complete.json',
             seeds.OUT / 'report/audit_completed.json',
             ranks.OUT / 'report/weekly.parquet', ranks.OUT / 'report/complete.json',
             ROOT / 'outputs/tail_rerank_v1/report/heads.pt',
             ROOT / 'outputs/tail_rerank_v1/report/validation_lock.json',
             ROOT / 'outputs/tail_rerank_v1/report/weekly.parquet']
    assert read(seeds.OUT / 'report/audit_completed.json')['status'] == 'pass'
    for seed in SEEDS:
        bind(seed)
        for year in (2010, 2014, 2018):
            run = seeds.run_path(seed, 'B0', year)
            assert seeds.prep.cfg_for(run)['seed'] == seed
            assert pd.Timestamp(seeds.prep.cfg_for(run)['fit_cutoff']).year == year
            paths += [run / name for name in ('epoch_8.pt', 'config.yaml', 'preprocessing.json')]
        vector = seeds.rr.vector_path('B0', 'train')
        paths += [vector, vector.with_suffix('.json')]
        for phase in ('validation', 'test'):
            score, lock = ranks.direct_paths(seed, 'B0', phase)
            paths += [score, score.with_suffix('.json'), lock]
    for phase in ('validation', 'history'):
        folder = tail.STANDARD / 'snapshots' / phase
        paths += [folder / 'manifest.json', folder / 'weekly.parquet']
    return {str(path): tail.sha256(path) for path in sorted(set(paths))}


def training_source(seed):
    folder = OUT / f'seed{seed}'
    folder.mkdir(exist_ok=True)
    bind(seed)
    vectors = seeds.rr.read_vectors('B0', 'train')[['date', 'symbol', 'encoder_score']]
    old = pd.read_parquet(SOURCE)
    old.date = pd.to_datetime(old.date)
    frame = old.drop(columns=['score_long', 'score_short']).merge(vectors, on=['date', 'symbol'],
                    how='left', validate='one_to_one')
    assert len(frame) == len(old) == 237800 and frame.date.nunique() == 410
    assert np.isfinite(frame.encoder_score).sum() == len(vectors) == 147358
    assert np.array_equal(np.isfinite(frame.encoder_score), np.isfinite(old.score_long))
    for col in ('score_long', 'score_short'):
        # Preserve the original float64 arithmetic before per-date normalization.
        frame[col] = frame.encoder_score.astype(np.float64)
        frame[col] = frame.groupby('date')[col].transform(tail.zscore)
        if seed == 42:
            expected = old.groupby('date')[col].transform(tail.zscore)
            np.testing.assert_array_equal(frame[col], expected)
    frame = tail.attach_features(frame, TRAIN_WEEKLY, FEATURES)
    assert np.isfinite(frame.loc[np.isfinite(frame.encoder_score), FEATURES]).all().all()
    path = folder / 'oof_source.parquet'
    if path.exists():
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path))
    else:
        temporary = path.with_suffix('.partial.parquet')
        frame.to_parquet(temporary, index=False); temporary.replace(path)
    return frame


def source(seed, phase):
    folder = tail.STANDARD / 'snapshots' / ('validation' if phase == 'validation' else 'history')
    frame, schedule, _ = tail.phase_proxy(folder, tail.snapshot(folder), tail.TAPE,
                                         tail.TAPE.with_name('eligibility.parquet'), phase=phase)
    score, lock_path = ranks.direct_paths(seed, 'B0', phase)
    lock, meta = read(lock_path), read(score.with_suffix('.json'))
    run = seeds.run_path(seed, 'B0', 2018)
    assert lock['seed'] == seed and lock['budget'] == 8 and lock['validation_weeks'] == 153
    assert lock['config_sha256'] == meta['config_sha256'] == tail.sha256(run / 'config.yaml')
    assert lock['preprocessing_sha256'] == meta['preprocessing_sha256'] == tail.sha256(run / 'preprocessing.json')
    assert lock['validation_scores_sha256'] == tail.sha256(ranks.direct_paths(seed, 'B0', 'validation')[0])
    assert lock['tape_sha256'] == tail.sha256(tail.TAPE)
    assert meta['scores_sha256'] == tail.sha256(score)
    assert meta['stage'] == phase and meta['snapshot_id'] == read(folder / 'manifest.json')['snapshot_id']
    if phase == 'test':
        assert meta['lock_sha256'] == tail.sha256(lock_path)
    for epoch, digest in meta['checkpoint_sha256'].items():
        assert digest == tail.sha256(run / f'epoch_{epoch}.pt')
    scores = pd.read_parquet(score)
    scores.date = pd.to_datetime(scores.date)
    frame = tail.score_pair(frame, ranks.fuse_epochs(scores, lock['long_epochs']),
                            ranks.fuse_epochs(scores, lock['short_epochs']), schedule)
    return tail.attach_features(frame, folder / 'weekly.parquet', FEATURES), schedule


def load_heads(seed):
    folder = OUT / f'seed{seed}'
    lock = read(folder / 'validation_lock.json')
    assert lock['seed'] == seed and lock['heads_sha256'] == tail.sha256(folder / 'heads.pt')
    checkpoint = torch.load(folder / 'heads.pt', map_location='cpu', weights_only=True)
    assert (folder / 'training.csv').exists()
    verify_original(seed, checkpoint, lock['selections'])
    fitted = {}
    for side, item in checkpoint.items():
        model = tail.model_for('linear', len(FEATURES)+3).eval()
        model.load_state_dict(item['state'])
        fitted[side] = model, item['center'].numpy(), item['scale'].numpy()
    return fitted


def verify_original(seed, checkpoint, choices):
    if seed != 42:
        return
    original = torch.load(ROOT / 'outputs/tail_rerank_v1/report/heads.pt', map_location='cpu', weights_only=True)['linear']
    for side, item in checkpoint.items():
        for key in ('center', 'scale'):
            torch.testing.assert_close(item[key], original[side][key], rtol=0, atol=0)
        for key, value in item['state'].items():
            torch.testing.assert_close(value, original[side]['state'][key], rtol=0, atol=0)
    assert [choice['epoch'] for choice in choices] == [2,1]
    print('seed42 original linear head/scaler/epochs reproduced exactly', flush=True)


def fit(seed):
    folder = OUT / f'seed{seed}'
    train = training_source(seed)
    identity = dict(seed=seed, global_manifest=tail.sha256(OUT / 'input_manifest.json'),
                    oof_source_sha256=tail.sha256(folder / 'oof_source.parquet'))
    immutable(folder / 'input_manifest.json', identity)
    if (folder / 'validation_lock.json').exists():
        assert read(folder / 'validation_lock.json')['input_hashes'] == identity
        return load_heads(seed)
    validation, schedule = source(seed, 'validation')
    selected, choices, traces = {}, [], []
    for side in tail.SIDES:
        raw = tail.training_rows(train, FEATURES, side)
        center, scale, rows = tail.scale_rows(raw)
        assert len(rows) == 408 and len(center) == 33
        torch.manual_seed(seed)
        model = tail.model_for('linear', len(center))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        best, best_state, best_epoch, start, history = -np.inf, None, None, 0, []
        path = folder / f'{side}_training_state.pt'
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            assert saved['input_hashes'] == identity
            np.testing.assert_array_equal(center, saved['center'].numpy())
            np.testing.assert_array_equal(scale, saved['scale'].numpy())
            model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['rng'])
            best, best_state, best_epoch = saved['best'], saved['best_state'], saved['best_epoch']
            start, history = saved['epoch'], saved['history']
        book = 'L20' if side == 'long' else 'S10'
        for epoch in range(start+1, 13):
            model.train(); losses = []
            for ix in torch.randperm(len(rows)).tolist():
                loss = tail.loss_for(model, rows[ix])
                assert torch.isfinite(loss)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                losses.append(float(loss.detach()))
            model.eval()
            ordered = tail.reranked(validation, FEATURES, {side:(model, center, scale)}, book)
            ledger, _ = tail.run_book(ordered, schedule, tail.BOOKS[book], 10, .0835)
            sharpe = tail.yearly_stats(ledger)['sharpe']
            history.append(dict(seed=seed, side=side, epoch=epoch, train_weeks=len(rows),
                                loss=float(np.mean(losses)), validation_sharpe=sharpe))
            if sharpe > best:
                best, best_epoch, best_state = sharpe, epoch, copy.deepcopy(model.state_dict())
            temporary = path.with_suffix('.tmp')
            torch.save(dict(input_hashes=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                       rng=torch.get_rng_state(), epoch=epoch, best=best, best_epoch=best_epoch,
                       best_state=best_state, history=history, center=torch.tensor(center), scale=torch.tensor(scale)), temporary)
            temporary.replace(path)
            pd.DataFrame(history).to_csv(folder / f'{side}_training.csv', index=False)
            print('linear training', seed, side, epoch, 'validation Sharpe', sharpe, flush=True)
        model.load_state_dict(best_state)
        selected[side] = model.eval(), center, scale
        choices.append(dict(side=side, epoch=best_epoch, validation_sharpe=best, train_weeks=len(rows)))
        traces.extend(history)
    checkpoint = {side:dict(state=model.state_dict(), center=torch.tensor(center), scale=torch.tensor(scale))
                  for side,(model,center,scale) in selected.items()}
    verify_original(seed, checkpoint, choices)
    temporary = folder / 'heads.tmp'
    torch.save(checkpoint, temporary); temporary.replace(folder / 'heads.pt')
    pd.DataFrame(traces).to_csv(folder / 'training.csv', index=False)
    write(folder / 'validation_lock.json', dict(seed=seed, selections=choices, input_hashes=identity,
               heads_sha256=tail.sha256(folder / 'heads.pt'), epochs=12, rho=.25))
    return selected


def eligible(frame, side, exclude=()):
    known = frame.loc[np.isfinite(frame.score_long) & np.isfinite(frame.score_short)]
    if side == 'short':
        liquid = known.loc[np.isfinite(known.amount) & known.amount.gt(0)]
        known = liquid.loc[liquid.amount.rank(pct=True).gt(.6) & liquid.short_ok & ~liquid.symbol.isin(exclude)]
    return known


def full_order(frame, side, fitted, exclude=()):
    pool = tail.candidates(frame, side, exclude)
    chosen = tail.order(pool, side, FEATURES, fitted.get(side))
    outsiders = eligible(frame, side, exclude)
    outsiders = outsiders.loc[~outsiders.symbol.isin(chosen.symbol)].sort_values(
                   ['score_'+side, 'symbol'], ascending=[side == 'short', True])
    return pd.DataFrame(dict(symbol=[*chosen.symbol, *outsiders.symbol]))


def ensemble_orders(frames, fitted, phase, kind):
    groups = [{day: rows for day, rows in frame.groupby('date', sort=True)} for frame in frames]
    output = {book:[] for book in tail.BOOKS}; evidence = []
    for index, day in enumerate(sorted(groups[0])):
        rows = [group[day] for group in groups]
        for other in rows[1:]:
            pd.testing.assert_frame_equal(rows[0][['date','symbol']].reset_index(drop=True),
                                          other[['date','symbol']].reset_index(drop=True))
        long = ranks.rank_mean([full_order(row, 'long', head) for row,head in zip(rows,fitted)])
        evidence.append(long.assign(date=day, side='long', long_n=0))
        shorts = {}
        for long_n in (0,20):
            short = ranks.rank_mean([full_order(row, 'short', head, long.symbol.head(long_n))
                                    for row,head in zip(rows,fitted)])
            assert not set(short.symbol) & set(long.symbol.head(long_n))
            evidence.append(short.assign(date=day, side='short', long_n=long_n))
            shorts[long_n] = short
        base = rows[0].copy(); base['encoder_score'] = base.score_long
        for book,spec in tail.BOOKS.items():
            output[book].append(seeds.rr.encode_orders(base, long, shorts[20 if spec[0] else 0]))
        if index % 50 == 0:
            print('linear ensemble ranking', phase, kind, index, flush=True)
    folder = OUT / 'orders' / phase / kind
    folder.mkdir(parents=True, exist_ok=True)
    for book,pieces in output.items():
        output[book] = pd.concat(pieces, ignore_index=True)
        output[book].to_parquet(folder / f'{book}.parquet', index=False)
    pd.concat(evidence, ignore_index=True).to_parquet(folder / 'ranks.parquet', index=False)
    return output


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    immutable(OUT / 'input_manifest.json', inputs_identity())
    immutable(OUT / 'rule_lock.json', dict(seeds=list(SEEDS), features=FEATURES, epochs=12,
                linear='33->1, .25*tanh, original tail_rerank loss/scaling/candidates/selection',
                ensemble='five equal complete-pool integer ranks; shared ensemble long exclusion', device='cpu'))
    heads = {}
    for seed in SEEDS:
        state('training', seed=seed)
        heads[seed] = fit(seed)
    write(OUT / 'all_validation_locked.json', {str(seed):tail.sha256(OUT / f'seed{seed}/validation_lock.json') for seed in SEEDS})
    archive = pd.read_parquet(seeds.OUT / 'report/weekly.parquet')
    prior_ensemble = pd.read_parquet(ranks.OUT / 'report/weekly.parquet')
    original = pd.read_parquet(ROOT / 'outputs/tail_rerank_v1/report/weekly.parquet')
    weekly = []
    for phase in ('validation','test'):
        state('replaying', phase=phase)
        loaded = [source(seed, phase) for seed in SEEDS]
        schedule = loaded[0][1]
        for _, other in loaded:
            pd.testing.assert_frame_equal(schedule, other)
        for seed,(frame,_) in zip(SEEDS,loaded):
            for book,spec in tail.BOOKS.items():
                refined = tail.reranked(frame, FEATURES, heads[seed], book)
                for fee,borrow in ((10,.0835),(30,.12)):
                    for kind,data in [('direct',frame),('linear',refined)]:
                        ledger = tail.run_book(data,schedule,spec,fee,borrow)[0]
                        control = archive.loc[archive.seed.eq(seed)&archive.phase.eq(phase)&archive.book.eq(book)
                                              &archive.arm.eq('B0_direct')&archive.trade_bps.eq(fee)]
                        if kind == 'direct':
                            np.testing.assert_array_equal(ledger.date,control.date)
                            for column in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
                                np.testing.assert_allclose(ledger[column],control[column],rtol=0,atol=1e-12)
                        if seed == 42 and kind == 'linear':
                            old = original.loc[original.phase.eq(phase)&original.book.eq(book)&original.arm.eq('linear')&original.trade_bps.eq(fee)]
                            np.testing.assert_array_equal(ledger.date,old.date)
                            np.testing.assert_allclose(ledger.net,old.net,rtol=0,atol=1e-12)
                        weekly.append(ledger.assign(phase=phase,book=book,arm='B0_'+kind,seed=seed,ensemble=False,
                                                    trade_bps=fee,borrow_annual=borrow))
            print('linear single replayed',phase,seed,flush=True)
        for kind in ('direct','linear'):
            ordered = ensemble_orders([v[0] for v in loaded], [heads[s] if kind=='linear' else {} for s in SEEDS], phase, kind)
            for book,spec in tail.BOOKS.items():
                for fee,borrow in ((10,.0835),(30,.12)):
                    ledger = tail.run_book(ordered[book],schedule,spec,fee,borrow)[0]
                    if kind == 'direct':
                        old = prior_ensemble.loc[prior_ensemble.phase.eq(phase)&prior_ensemble.book.eq(book)
                                                 &prior_ensemble.arm.eq('B0_direct')&prior_ensemble.trade_bps.eq(fee)]
                        np.testing.assert_array_equal(ledger.date,old.date)
                        for column in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
                            np.testing.assert_allclose(ledger[column],old[column],rtol=0,atol=1e-12)
                    weekly.append(ledger.assign(phase=phase,book=book,arm='B0_'+kind,seed=-1,ensemble=True,
                                                trade_bps=fee,borrow_annual=borrow))
            print('linear ensemble replayed',phase,kind,flush=True)
    report = OUT / 'report'; report.mkdir(exist_ok=True)
    merged = pd.concat(weekly,ignore_index=True)
    assert len(merged)==32400 and not merged.duplicated(['phase','book','arm','seed','trade_bps','date']).any()
    np.testing.assert_allclose(merged.net,merged.gross_ret-merged.trading_cost-merged.borrow_cost,rtol=0,atol=1e-12)
    merged.to_parquet(report/'weekly.parquet',index=False)
    from report_linear_seed_ensemble import publish
    state('publishing'); publish(OUT); state('complete')


def self_check():
    tail.self_check(); ranks.self_check()
    rng=np.random.default_rng(42)
    frame=pd.DataFrame(dict(date=pd.Timestamp('2017-01-06'),symbol=[f's{i:03}' for i in range(200)],
                  score_long=rng.normal(size=200),score_short=rng.normal(size=200),amount=np.arange(1,201),short_ok=True))
    for feature in FEATURES:
        if feature not in frame:
            frame[feature]=rng.normal(size=len(frame))
    for side in tail.SIDES:
        desired=eligible(frame,side,['s199']).sort_values(['score_'+side,'symbol'],ascending=[side=='short',True])
        assert list(full_order(frame,side,{},['s199']).symbol)==list(desired.symbol)
        assert list(desired.head(tail.SIDES[side][2]).symbol)==list(tail.candidates(frame,side,['s199']).symbol)
    print('self-check passed: old zero-residual full ranking and original candidate/pool semantics',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--self-check',action='store_true'); args=parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:
            self_check()
        else:
            try:
                main()
            except BaseException as error:
                state('failed',error=repr(error)); raise
