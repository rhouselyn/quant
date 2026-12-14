"""Replay G0/G05/G1 and export within/across-industry diagnostics."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import run_dyt_cs_industry as worker
sys.path.insert(0, str(worker.SOURCE/'src'))

import numpy as np
import pandas as pd
import report_p4_muon_seeds as r


PAIRS = {
    'ENTMAX15_G05': ('ENTMAX15',),
    'ENTMAX15_G1': ('ENTMAX15', 'ENTMAX15_G05'),
}


def component_source(spec, phase, base, schedule, column):
    path = spec['validation_scores' if phase == 'validation' else 'test_scores']
    frame = pd.read_parquet(path)
    frame.date = pd.to_datetime(frame.date)
    if column not in frame:
        raise ValueError(f'missing {column}')
    lock = worker.q.read(spec['lock'])

    def fused(epochs):
        selected = frame.loc[frame.epoch.isin(epochs), ['date', 'symbol', 'epoch', column]]
        if set(selected.epoch) != set(epochs):
            raise ValueError('missing component epoch')
        return selected.groupby(['date', 'symbol'], as_index=False)[column].mean().rename(columns={column: 'score'})

    return r.score_pair(base, fused(lock['long_epochs']), fused(lock['short_epochs']), schedule)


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

    weeks, components = [], []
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
        for spec in (s for s in specs if s['arm'] == 'ENTMAX15_G1'):
            for component, column in (('within', 'cs_within_log'), ('industry', 'cs_industry_log')):
                frame = component_source(spec, phase, base, schedule, column)
                for book, budget in r.BOOKS.items():
                    for fee, borrow in r.FEES:
                        week = r.run_book(frame, schedule, budget, fee, borrow)[0]
                        components.append(week.assign(phase=phase, component=component, seed=spec['seed'],
                            book=book, trade_bps=fee, borrow_annual=borrow))

    weekly = pd.concat(weeks, ignore_index=True)
    weekly.to_parquet(report/'weekly.parquet', index=False)
    metrics, years = r.calculate(weekly)
    metrics.to_csv(report/'metrics.csv', index=False)
    years.to_csv(report/'yearly.csv', index=False)

    pairs = []
    for (phase, book, fee, borrow, seed), group in weekly.groupby(r.KEYS+['seed']):
        for arm, controls in PAIRS.items():
            a = group.loc[group.arm.eq(arm)].sort_values('date')
            for control in controls:
                b = group.loc[group.arm.eq(control)].sort_values('date')
                assert a.date.tolist() == b.date.tolist()
                pairs.append(dict(phase=phase, book=book, trade_bps=fee, borrow_annual=borrow,
                    seed=seed, arm=arm, control=control,
                    **r.paired(a.net.to_numpy(), b.net.to_numpy())))
    pd.DataFrame(pairs).to_csv(report/'paired.csv', index=False)
    shared = []
    for case, group in weekly.groupby(r.KEYS):
        values = group.pivot(index='date', columns=['arm', 'seed'], values='net').sort_index()
        for arm, controls in PAIRS.items():
            for control in controls:
                shared.append(dict(zip(r.KEYS, case), arm=arm, control=control,
                    **r.paired(values[arm].mean(axis=1).to_numpy(),
                               values[control].mean(axis=1).to_numpy())))
    pd.DataFrame(shared).to_csv(report/'paired_shared_dates.csv', index=False)

    component_weekly = pd.concat(components, ignore_index=True)
    component_weekly.to_parquet(report/'component_weekly.parquet', index=False)
    component_metrics, conditions = [], []
    keys = ['phase', 'book', 'trade_bps', 'borrow_annual', 'seed']
    for case, group in component_weekly.groupby(keys):
        values = group.pivot(index='date', columns='component', values='net').sort_index()
        assert list(values) == ['industry', 'within'] and not values.isna().any().any()
        stats = {name: r.checked_stats(group.loc[group.component.eq(name)])
                 for name in ('within', 'industry')}
        for name in stats:
            component_metrics.append(dict(zip(keys, case), component=name, **stats[name]))
        sw, sg = stats['within']['sharpe'], stats['industry']['sharpe']
        rho = float(values.corr().loc['within', 'industry'])
        positive = values['within'].mean() > 0 and values['industry'].mean() > 0 and sw > 0
        ratio = float(sg/sw) if sw != 0 else np.nan
        conditions.append(dict(zip(keys, case), sr_within=sw, sr_industry=sg, rho=rho,
            sr_ratio=ratio, positive_mean_assumption=bool(positive),
            inequality_holds=bool(ratio <= rho) if positive and np.isfinite(ratio) else None,
            nonadditive_topk_diagnostic=True))
    pd.DataFrame(component_metrics).to_csv(report/'component_metrics.csv', index=False)
    pd.DataFrame(conditions).to_csv(report/'component_condition.csv', index=False)

    view = metrics.query('phase=="test" and book=="LS50" and trade_bps==10')
    diagnostic = pd.DataFrame(conditions).query('phase=="validation" and book=="LS50" and trade_bps==10')
    result = ROOT/'docs/research_20261201_dyt_cs_industry_results.md'
    result.write_text('# P6 截面行业分量增量结果\n\n'
        '2026-12-01 Asia/Shanghai。complete。'
        '[协议](research_20261201_dyt_cs_industry_protocol.md)。G05/G1各三seed八轮；'
        'G0复用父批，全部新验证锁先于新历史评分。\n\n## 主费用LS50\n\n'
        + view.to_markdown(index=False) + '\n\n## 验证期分量诊断\n\n'
        + diagnostic.to_markdown(index=False) + '\n\n## 限制\n\n'
        'within/industry分量周账由G1锁定轮次零训练导出；离散TopK不满足论文连续线性组合的精确加法，'
        'Sharpe不等式只作机制诊断。历史已读；固定存活池、回溯行业、代理成交及假设券费限制继承父批。\n',
        encoding='utf8')
    q.write(report/'complete.json', dict(status='complete', members=len(specs), weekly_rows=len(weekly),
        component_weekly_rows=len(component_weekly), artifacts={str(p): q.sha(p) for p in report.iterdir()
        if p.is_file() and p.name != 'complete.json'}))
    print(view.to_string(index=False))


if __name__ == '__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        main()
