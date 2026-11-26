"""Validation-selected mixture of two frozen five-seed Borda rank scores."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import replay_linear_seed_ensemble as linear
from report_rolling_anchor_seeds import checked_stats

ROOT = linear.ROOT
OUT = ROOT / 'outputs/rank_blend_v1'
SEEDS = linear.SEEDS
QUARTERS = (0, 1, 2, 3, 4)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    linear.write(path, value)


def state(status, **values):
    write(OUT / 'state.json', dict(status=status, updated_at=datetime.now(timezone.utc).isoformat(), **values))


def identity():
    previous = linear.inputs_identity()
    assert previous == read(linear.OUT / 'input_manifest.json')
    assert read(linear.OUT / 'report/audit_completed.json')['status'] == 'pass'
    paths = [Path(__file__), ROOT / 'scripts/report_rank_blend.py',
             ROOT / 'scripts/report_rolling_anchor_seeds.py',
             linear.OUT / 'input_manifest.json', linear.OUT / 'rule_lock.json',
             linear.OUT / 'all_validation_locked.json', linear.OUT / 'report/complete.json',
             linear.OUT / 'report/weekly.parquet', linear.OUT / 'report/audit_completed.json']
    for seed in SEEDS:
        folder = linear.OUT / f'seed{seed}'
        lock = read(folder / 'validation_lock.json')
        assert lock['seed'] == seed and lock['epochs'] == 12 and lock['rho'] == .25
        assert lock['input_hashes'] == read(folder / 'input_manifest.json')
        assert lock['input_hashes']['global_manifest'] == linear.tail.sha256(linear.OUT / 'input_manifest.json')
        assert lock['input_hashes']['oof_source_sha256'] == linear.tail.sha256(folder / 'oof_source.parquet')
        assert lock['heads_sha256'] == linear.tail.sha256(folder / 'heads.pt')
        paths += [folder / name for name in ('heads.pt', 'validation_lock.json', 'input_manifest.json',
                                             'oof_source.parquet', 'training.csv')]
    previous.update({str(path): linear.tail.sha256(path) for path in paths})
    return previous


def component_ranks(rows, heads, side, exclude=()):
    direct = linear.ranks.rank_mean([linear.full_order(row, side, {}, exclude) for row in rows])
    refined = linear.ranks.rank_mean([linear.full_order(row, side, head, exclude) for row, head in zip(rows, heads)])
    direct = direct.set_index('symbol').sort_index()
    refined = refined.set_index('symbol').sort_index()
    pd.testing.assert_index_equal(direct.index, refined.index)
    result = pd.DataFrame(index=direct.index)
    for seed in SEEDS:
        result[f'direct_rank_{seed}'] = direct[f'rank_{seed}']
        result[f'linear_rank_{seed}'] = refined[f'rank_{seed}']
    result['direct_rank_sum'] = direct[[f'rank_{s}' for s in SEEDS]].sum(axis=1).astype(np.int64)
    result['linear_rank_sum'] = refined[[f'rank_{s}' for s in SEEDS]].sum(axis=1).astype(np.int64)
    denominator = 5 * max(len(result)-1, 1)
    result['direct_mean_rank'] = result.direct_rank_sum / denominator
    result['linear_mean_rank'] = result.linear_rank_sum / denominator
    return result.reset_index()


def mix(component, quarter):
    assert quarter in QUARTERS
    result = component.copy()
    result['mix_numerator'] = (4-quarter)*result.direct_rank_sum + quarter*result.linear_rank_sum
    result['mean_rank'] = result.mix_numerator / (20*max(len(result)-1, 1))
    result['linear_weight'] = quarter/4
    return result.sort_values(['mix_numerator', 'symbol'], kind='stable').reset_index(drop=True)


def build_orders(phase, loaded, heads):
    folder = OUT / 'orders' / phase
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'complete.json'
    if marker.exists():
        for name, digest in read(marker)['files'].items():
            assert linear.tail.sha256(folder / name) == digest, name
        return
    groups = [{day: rows for day, rows in frame.groupby('date', sort=True)} for frame, _ in loaded]
    schedule = loaded[0][1]
    for _, other in loaded:
        pd.testing.assert_frame_equal(schedule, other)
    output = {(q,book):[] for q in QUARTERS for book in linear.tail.BOOKS}
    evidence = []
    for index, day in enumerate(schedule.date):
        rows = [group[day] for group in groups]
        base = rows[0].copy(); base['encoder_score'] = base.score_long
        for other in rows[1:]:
            pd.testing.assert_frame_equal(base[['date','symbol']].reset_index(drop=True),
                                          other[['date','symbol']].reset_index(drop=True))
        long_components = component_ranks(rows, heads, 'long')
        short_components = component_ranks(rows, heads, 'short')
        excluded_cache = {}
        for q in QUARTERS:
            long = mix(long_components, q)
            names = tuple(sorted(long.symbol.head(20)))
            if names not in excluded_cache:
                excluded_cache[names] = component_ranks(rows, heads, 'short', names)
            short0, short20 = mix(short_components, q), mix(excluded_cache[names], q)
            assert not set(short20.symbol) & set(names)
            for side, long_n, ranked in [('long',0,long), ('short',0,short0), ('short',20,short20)]:
                evidence.append(ranked.assign(date=day, side=side, long_n=long_n))
            for book, spec in linear.tail.BOOKS.items():
                output[q,book].append(linear.seeds.rr.encode_orders(base, long, short20 if spec[0] else short0))
        if index % 50 == 0:
            print('blend ranking', phase, index, len(schedule), flush=True)
    files = []
    for (q,book), pieces in output.items():
        name = f'q{q}_{book}.parquet'; files.append(name)
        temporary = folder / (name + '.partial')
        pd.concat(pieces, ignore_index=True).to_parquet(temporary, index=False)
        temporary.replace(folder / name)
    name = 'ranks.parquet'; files.append(name)
    temporary = folder / (name + '.partial')
    pd.concat(evidence, ignore_index=True).to_parquet(temporary, index=False)
    temporary.replace(folder / name)
    write(marker, dict(files={name:linear.tail.sha256(folder/name) for name in files}))


def replay_phase(phase, loaded, parent):
    folder = OUT / 'orders' / phase
    schedule = loaded[0][1]
    weekly = []
    for q in QUARTERS:
        for book, spec in linear.tail.BOOKS.items():
            frame = pd.read_parquet(folder / f'q{q}_{book}.parquet')
            for fee, borrow in ((10,.0835),(30,.12)):
                ledger = linear.tail.run_book(frame, schedule, spec, fee, borrow)[0]
                np.testing.assert_array_equal(ledger.date, schedule.date)
                assert len(ledger) == (153 if phase=='validation' else 297)
                np.testing.assert_allclose(ledger.net, ledger.gross_ret-ledger.trading_cost-ledger.borrow_cost, rtol=0,atol=1e-12)
                if q in (0,4):
                    arm = 'B0_direct' if q==0 else 'B0_linear'
                    original = parent.loc[parent.ensemble & parent.arm.eq(arm) & parent.phase.eq(phase)
                                          &parent.book.eq(book)&parent.trade_bps.eq(fee)].sort_values('date')
                    np.testing.assert_array_equal(ledger.date, original.date)
                    for column in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
                        np.testing.assert_allclose(ledger[column],original[column],rtol=0,atol=1e-12)
                weekly.append(ledger.assign(phase=phase,book=book,linear_weight=q/4,
                                            trade_bps=fee,borrow_annual=borrow))
        print('blend replayed',phase,q/4,flush=True)
    return pd.concat(weekly,ignore_index=True)


def selection(validation):
    inputs = dict(input_manifest_sha256=linear.tail.sha256(OUT/'input_manifest.json'),
                  rule_lock_sha256=linear.tail.sha256(OUT/'rule_lock.json'),
                  validation_ledger_sha256=linear.tail.sha256(OUT/'validation_weekly.parquet'))
    rows = []
    for weight, ledger in validation.loc[validation.book.eq('LS50')&validation.trade_bps.eq(10)].groupby('linear_weight',sort=True):
        result = checked_stats(ledger.sort_values('date'))
        assert result['weeks']==153 and np.isfinite(result['sharpe'])
        rows.append(dict(linear_weight=float(weight), **{k:float(result[k]) for k in ('cagr','max_drawdown','sharpe','mean_turnover')}))
    eligible = [row for row in rows if row['linear_weight'] in (.25,.5,.75)]
    assert len(rows)==5 and len(eligible)==3
    selected = sorted(eligible,key=lambda row:(-row['sharpe'],row['linear_weight']))[0]['linear_weight']
    value = dict(selected_weight=selected, eligible_weights=[.25,.5,.75],
                 objective='validation LS50 net Sharpe at 10bp and 8.35% borrow; exact ties choose lower linear weight',
                 validation_weeks=153, candidate_metrics=rows, **inputs)
    linear.immutable(OUT/'selection_lock.json',value)
    print('validation selected linear weight',selected,flush=True)
    return selected


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    linear.immutable(OUT/'input_manifest.json',identity())
    linear.immutable(OUT/'rule_lock.json',dict(linear_weights=[q/4 for q in QUARTERS],
        eligible_weights=[.25,.5,.75], selection='validation LS50 10bp net Sharpe; exact tie lower weight',
        mixture='original mean normalized seed rank scores; integer weighted sums; no ensemble ordinal reranking',
        short_rule='rerank both methods after shared mixed long20 exclusion',seeds=list(SEEDS),device='cpu',training=False))
    heads = [linear.load_heads(seed) for seed in SEEDS]
    parent = pd.read_parquet(linear.OUT/'report/weekly.parquet')
    phases = []
    for phase in ('validation','test'):
        if phase=='test':
            assert (OUT/'selection_lock.json').exists()
            assert read(OUT/'selection_lock.json')['selected_weight'] in (.25,.5,.75)
        state('ranking',phase=phase)
        loaded = [linear.source(seed,phase) for seed in SEEDS]
        build_orders(phase,loaded,heads)
        state('replaying',phase=phase)
        ledger = replay_phase(phase,loaded,parent)
        if phase=='validation':
            ledger.to_parquet(OUT/'validation_weekly.parquet',index=False)
            selection(ledger)
        phases.append(ledger)
        del loaded
    report = OUT/'report';report.mkdir(exist_ok=True)
    weekly = pd.concat(phases,ignore_index=True)
    assert len(weekly)==13500 and not weekly.duplicated(['phase','book','linear_weight','trade_bps','date']).any()
    weekly.to_parquet(report/'weekly.parquet',index=False)
    state('publishing')
    from report_rank_blend import publish
    publish(OUT);state('complete')


def self_check():
    rows = pd.DataFrame(dict(symbol=['a','b','c','d'],direct_rank_sum=[0,5,10,15],linear_rank_sum=[15,10,5,0]))
    for seed in SEEDS:
        rows[f'direct_rank_{seed}']=np.arange(4)
        rows[f'linear_rank_{seed}']=np.arange(4)[::-1]
    assert list(mix(rows,0).symbol)==['a','b','c','d']
    assert list(mix(rows,4).symbol)==['d','c','b','a']
    assert list(mix(rows.sample(frac=1,random_state=7),2).symbol)==['a','b','c','d']
    for q in QUARTERS:
        mixed=mix(rows,q).set_index('symbol')
        expected=(1-q/4)*rows.set_index('symbol').direct_rank_sum/15+(q/4)*rows.set_index('symbol').linear_rank_sum/15
        np.testing.assert_allclose(mixed.mean_rank.sort_index(),expected.sort_index(),rtol=0,atol=1e-15)
    assert len(mix(rows.iloc[:0],1))==0
    one=rows.iloc[:1].copy();one[['direct_rank_sum','linear_rank_sum']]=0
    assert mix(one,3).mean_rank.iloc[0]==0
    print('self-check passed: integer mixture equals weighted normalized ranks, endpoints, ties, permutation, empty/singleton',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:self_check()
        else:
            try:main()
            except BaseException as error:
                state('failed',error=repr(error));raise
