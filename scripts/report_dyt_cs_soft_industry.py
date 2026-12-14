"""Replay the pooling 2x2 and export bounded-attention concentration diagnostics."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import run_dyt_cs_soft_industry as worker
sys.path.insert(0, str(worker.SOURCE/'src'))

import numpy as np
import pandas as pd
import report_p4_muon_seeds as r


PAIRS = {
    'ENTMAX15_SOFTPOOL_G0': 'ENTMAX15',
    'ENTMAX15_SOFTPOOL_G1': 'ENTMAX15_G1',
}


def pooling_diagnostics(spec, phase):
    path = spec['validation_scores' if phase == 'validation' else 'test_scores']
    frame = pd.read_parquet(path)
    required = {'date', 'symbol', 'epoch', 'effective_group', 'industry_pool_weight', 'available'}
    if not required.issubset(frame):
        raise ValueError(f'missing pooling diagnostics: {required-set(frame)}')
    frame.date = pd.to_datetime(frame.date)
    frame = frame.loc[frame.available & frame.industry_pool_weight.notna()
                      & frame.effective_group.ge(0)].copy()
    lock = worker.q.read(spec['lock'])
    rows = []
    for leg in ('long', 'short'):
        epochs = lock[f'{leg}_epochs']
        selected = frame.loc[frame.epoch.isin(epochs), list(required)].copy()
        if set(selected.epoch) != set(epochs):
            raise ValueError('missing selected pooling epoch')
        selected = selected.groupby(['date', 'symbol', 'effective_group'], as_index=False)[
            'industry_pool_weight'].mean()
        for (date, group), values in selected.groupby(['date', 'effective_group']):
            weight = values.industry_pool_weight.to_numpy(dtype=float)
            if not np.isclose(weight.sum(), 1., atol=2e-5):
                raise ValueError('industry pooling weights do not sum to one')
            n = len(weight)
            effective_n = 1 / np.square(weight).sum()
            rows.append(dict(phase=phase, arm=spec['arm'], seed=spec['seed'], leg=leg,
                date=date, effective_group=int(group), n=n, effective_n=effective_n,
                effective_ratio=effective_n/n, max_weight=weight.max(),
                entropy=-np.sum(weight*np.log(np.clip(weight, 1e-30, None))),
                collapse=effective_n/n < .25))
    return pd.DataFrame(rows)


def main():
    worker.bind()
    q = worker.q
    q.verify(q.read(worker.OUT/'input_manifest.json'))
    q.verify(q.read(worker.OUT/'control_manifest.json'))
    specs = q.read(worker.OUT/'specs.json')
    report = worker.OUT/'report'
    report.mkdir(exist_ok=True)
    validation = []
    for spec in specs:
        training = pd.read_csv(Path(spec['run'])/'training_metrics.csv')
        validation.append(training.iloc[-1].to_dict() | dict(arm=spec['arm'], seed=spec['seed']))
    pd.DataFrame(validation).to_csv(report/'fixed_epoch8_validation.csv', index=False)

    weeks, diagnostics = [], []
    for phase in ('validation', 'test'):
        directory = q.STANDARD/('validation' if phase == 'validation' else 'history')
        base, schedule, _ = r.phase_proxy(directory, r.snapshot(directory), r.TAPE,
                                          r.TAPE.with_name('eligibility.parquet'), phase=phase)
        for spec in specs:
            frame = r.source(spec, phase, base, schedule)
            for book, budget in r.BOOKS.items():
                for fee, borrow in r.FEES:
                    week = r.run_book(frame, schedule, budget, fee, borrow)[0]
                    weeks.append(week.assign(phase=phase, arm=spec['arm'], seed=spec['seed'],
                        ensemble=False, book=book, trade_bps=fee, borrow_annual=borrow))
            if spec['arm'] in worker.NEW_ARMS:
                diagnostics.append(pooling_diagnostics(spec, phase))

    weekly = pd.concat(weeks, ignore_index=True)
    weekly.to_parquet(report/'weekly.parquet', index=False)
    metrics, years = r.calculate(weekly)
    metrics.to_csv(report/'metrics.csv', index=False)
    years.to_csv(report/'yearly.csv', index=False)

    pairs = []
    for (phase, book, fee, borrow, seed), group in weekly.groupby(r.KEYS+['seed']):
        for arm, control in PAIRS.items():
            a = group.loc[group.arm.eq(arm)].sort_values('date')
            b = group.loc[group.arm.eq(control)].sort_values('date')
            assert a.date.tolist() == b.date.tolist()
            pairs.append(dict(phase=phase, book=book, trade_bps=fee, borrow_annual=borrow,
                seed=seed, arm=arm, control=control,
                **r.paired(a.net.to_numpy(), b.net.to_numpy())))
    pd.DataFrame(pairs).to_csv(report/'paired.csv', index=False)

    shared, interactions = [], []
    for case, group in weekly.groupby(r.KEYS):
        values = group.pivot(index='date', columns=['arm', 'seed'], values='net').sort_index()
        for arm, control in PAIRS.items():
            shared.append(dict(zip(r.KEYS, case), arm=arm, control=control,
                **r.paired(values[arm].mean(axis=1).to_numpy(),
                           values[control].mean(axis=1).to_numpy())))
        for seed in worker.SEEDS:
            interaction = ((values['ENTMAX15_SOFTPOOL_G1', seed]-values['ENTMAX15_SOFTPOOL_G0', seed])
                           -(values['ENTMAX15_G1', seed]-values['ENTMAX15', seed]))
            interactions.append(dict(zip(r.KEYS, case), seed=seed,
                mean=float(interaction.mean()), median=float(interaction.median()),
                positive_rate=float(interaction.gt(0).mean()), weeks=len(interaction)))
    pd.DataFrame(shared).to_csv(report/'paired_shared_dates.csv', index=False)
    pd.DataFrame(interactions).to_csv(report/'interaction.csv', index=False)

    diagnostic = pd.concat(diagnostics, ignore_index=True)
    diagnostic.to_parquet(report/'pooling_diagnostics.parquet', index=False)
    diagnostic_summary = diagnostic.groupby(['phase', 'arm', 'seed', 'leg'], as_index=False).agg(
        industry_weeks=('effective_ratio', 'size'), median_effective_ratio=('effective_ratio', 'median'),
        p10_effective_ratio=('effective_ratio', lambda x: x.quantile(.1)),
        mean_max_weight=('max_weight', 'mean'), collapse_rate=('collapse', 'mean'),
        mean_entropy=('entropy', 'mean'))
    diagnostic_summary['collapse_flag'] = diagnostic_summary.collapse_rate.gt(.25)
    diagnostic_summary.to_csv(report/'pooling_diagnostic_summary.csv', index=False)

    view = metrics.query('phase=="test" and book=="LS50" and trade_bps==10')
    validation_diag = diagnostic_summary.query('phase=="validation"')
    result = ROOT/'docs/research_20261201_soft_industry_pool_results.md'
    result.write_text('# P6 软行业注意力池化结果\n\n'
        '2026-12-01 Asia/Shanghai。complete。'
        '[协议](research_20261201_soft_industry_pool_protocol.md)。'
        'bounded soft pool 两臂各三 seed 八轮；mean G0/G1 复用父批，全部新验证锁先于新历史评分。\n\n'
        '## 主费用 LS50\n\n' + view.to_markdown(index=False)
        + '\n\n## 验证期池化机制诊断\n\n' + validation_diag.to_markdown(index=False)
        + '\n\n## 限制\n\n历史已读；固定存活池、回溯行业、代理成交及假设券费限制继承父批。'
        'attention 权重是行业表示的聚合权重，不是股票 alpha、因果重要性或最终持仓。\n',
        encoding='utf8')
    q.write(report/'complete.json', dict(status='complete', members=len(specs),
        weekly_rows=len(weekly), diagnostic_rows=len(diagnostic),
        artifacts={str(p): q.sha(p) for p in report.iterdir()
                   if p.is_file() and p.name != 'complete.json'}))
    print(view.to_string(index=False))


if __name__ == '__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        main()
