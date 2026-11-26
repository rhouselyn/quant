"""Audit frozen rank-blend ledgers; selection is validation-only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from report_rolling_anchor_seeds import ROOT, checked_stats, paired, sha, write_json

OUT = ROOT / 'outputs/rank_blend_v1'
WEIGHTS = (0., .25, .5, .75, 1.)
ELIGIBLE = (.25, .5, .75)
BASE = ['phase', 'book', 'trade_bps', 'borrow_annual']
KEYS = [*BASE, 'linear_weight']


def calculate(frame, selected):
    frame = frame.copy()
    frame.date = pd.to_datetime(frame.date)
    assert len(frame) == 13500
    assert set(frame.linear_weight) == set(WEIGHTS)
    assert set(frame.phase) == {'validation', 'test'}
    assert set(frame.book) == {'L20', 'S10', 'LS50'}
    assert set(frame.trade_bps) == {10, 30}
    assert not frame.duplicated([*KEYS, 'date']).any()
    np.testing.assert_allclose(frame.borrow_annual, frame.trade_bps.map({10: .0835, 30: .12}), atol=0, rtol=0)
    np.testing.assert_allclose(frame.net, frame.gross_ret-frame.trading_cost-frame.borrow_cost, atol=1e-12, rtol=0)
    assert np.isfinite(frame[['net', 'turnover', 'gross_ret', 'trading_cost', 'borrow_cost']]).all().all()
    metrics, years, schedules = [], [], {}
    for key, ledger in frame.groupby(KEYS, sort=True):
        case = dict(zip(KEYS, key))
        ledger = ledger.sort_values('date')
        assert len(ledger) == {'validation': 153, 'test': 297}[case['phase']]
        if case['phase'] not in schedules:
            schedules[case['phase']] = ledger.date.to_numpy()
        np.testing.assert_array_equal(ledger.date, schedules[case['phase']])
        case['selected_bool'] = case['linear_weight'] == selected
        metrics.append(dict(**case, **checked_stats(ledger)))
        for year, part in ledger.groupby(ledger.date.dt.year):
            years.append(dict(**case, year=int(year), partial_year=year == 2026, **checked_stats(part)))
    assert len(metrics) == 60 and len(years) == 270
    return frame, pd.DataFrame(metrics), pd.DataFrame(years)


def validation_winner(metrics):
    candidates = metrics.query('phase == "validation" and book == "LS50" and trade_bps == 10')
    candidates = candidates.loc[candidates.linear_weight.isin(ELIGIBLE)]
    assert len(candidates) == 3 and np.isfinite(candidates.sharpe).all()
    return float(candidates.sort_values(['sharpe', 'linear_weight'], ascending=[False, True]).iloc[0].linear_weight)


def comparisons(metrics, annual=False):
    keys = [*BASE, *(['year'] if annual else [])]
    rows = []
    for key, group in metrics.groupby(keys, sort=True):
        case = dict(zip(keys, key))
        values = group.set_index('linear_weight')
        assert values.index.is_unique and set(values.index) == set(WEIGHTS)
        for weight in ELIGIBLE:
            a = values.loc[weight]
            for control in (0., 1.):
                b = values.loc[control]
                row = dict(**case, linear_weight=weight, control_weight=control, selected_bool=bool(a.selected_bool),
                           cagr_delta=a.cagr-b.cagr, sharpe_delta=a.sharpe-b.sharpe,
                           mdd_improvement=b.max_drawdown-a.max_drawdown,
                           turnover_reduction=b.mean_turnover-a.mean_turnover)
                if annual:
                    row['cumulative_delta'] = a.cumulative-b.cumulative
                rows.append(row)
    return pd.DataFrame(rows)


def paired_tables(weekly, selected, annual=False):
    frame = weekly.assign(year=weekly.date.dt.year) if annual else weekly
    keys = [*BASE, *(['year'] if annual else [])]
    rows = []
    for key, group in frame.groupby(keys, sort=True):
        case = dict(zip(keys, key))
        values = group.pivot(index='date', columns='linear_weight', values='net').sort_index()
        assert values.notna().all().all() and set(values.columns) == set(WEIGHTS)
        for weight in ELIGIBLE:
            for control in (0., 1.):
                rows.append(dict(**case, linear_weight=weight, control_weight=control,
                                 selected_bool=weight == selected,
                                 **paired(values[weight].to_numpy(), values[control].to_numpy())))
    return pd.DataFrame(rows)


def display(frame, annual=False):
    fields = (['year'] if annual else []) + ['linear_weight', 'selected_bool',
              'cumulative' if annual else 'cagr', 'max_drawdown', 'sharpe', 'mean_turnover']
    shown = frame[fields].copy()
    shown.linear_weight = shown.linear_weight.map(lambda v: f'{v:.0%}')
    for name in ('cagr', 'cumulative', 'max_drawdown', 'mean_turnover'):
        if name in shown:
            shown[name] = shown[name].map(lambda v: f'{v*100:.2f}%')
    shown.sharpe = shown.sharpe.map(lambda v: f'{v:.3f}')
    return shown.to_markdown(index=False)


def publish(out=OUT):
    out = Path(out)
    report = out / 'report'
    path = report / 'weekly.parquet'
    lock_path = out / 'selection_lock.json'
    selection = json.loads(lock_path.read_text(encoding='utf-8'))
    selected = float(selection['selected_weight'])
    assert selected in ELIGIBLE
    weekly, metrics, years = calculate(pd.read_parquet(path), selected)
    assert validation_winner(metrics) == selected, 'Selection lock disagrees with validation-only rule'
    deltas = comparisons(metrics)
    annual_deltas = comparisons(years, annual=True)
    blocks = paired_tables(weekly, selected)
    annual_blocks = paired_tables(weekly, selected, annual=True)
    assert len(deltas) == len(blocks) == 72
    assert len(annual_deltas) == len(annual_blocks) == 324
    tables = [('metrics', metrics), ('yearly', years), ('comparisons', deltas),
              ('yearly_comparisons', annual_deltas), ('paired', blocks), ('yearly_paired', annual_blocks)]
    for name, table in tables:
        table.to_csv(report / (name + '.csv'), index=False)
    focus = 'phase == "test" and book == "LS50" and trade_bps == 10'
    main = metrics.query(focus).sort_values('linear_weight')
    a, direct, linear = (main.set_index('linear_weight').loc[w] for w in (selected, 0., 1.))
    conclusions = (
        f'验证仅在25%/50%/75%中按LS50、10bp净Sharpe选出线性权重{selected:.0%}；并列取较小权重。'
        '0%为B0直接五seed排名集成，100%为旧线性精排五seed排名集成，均只作对照，不参与选择。',
        f'锁定权重历史CAGR {a.cagr:.2%}、MDD {a.max_drawdown:.2%}、Sharpe {a.sharpe:.3f}、'
        f'周均换手{a.mean_turnover:.2%}。相对直接CAGR差{(a.cagr-direct.cagr)*100:+.2f}个百分点，'
        f'相对线性MDD改善{(linear.max_drawdown-a.max_drawdown)*100:+.2f}个百分点。'
        f'“收益高于直接且回撤低于线性”：{"达到" if a.cagr > direct.cagr and a.max_drawdown < linear.max_drawdown else "未达到"}；'
        f'“回撤低于直接”：{"达到" if a.max_drawdown < direct.max_drawdown else "未达到"}。'
        '这些判断是同一已读历史期的描述，不能据此重新选权重。')
    inputs = [path, lock_path, out / 'input_manifest.json', out / 'rule_lock.json', Path(__file__),
              ROOT / 'scripts/report_rolling_anchor_seeds.py', ROOT / 'scripts/replay_tail_rerank.py',
              ROOT / 'docs/research_20261119_rank_blend_protocol.md']
    inputs += [ROOT / 'scripts/replay_rank_blend.py']
    assert all(p.exists() for p in inputs), 'Missing frozen input/source/protocol'
    hashes = {str(p): sha(p) for p in inputs + [report / (name+'.csv') for name, _ in tables]}
    text = ['# B0直接与旧线性五seed排名集成的加权混合：结果',
        '日期：2026-11-19 Asia/Shanghai。状态：complete（13500周、60全期、270年度，独立指标复算通过）。'
        '协议：[固定混合及验证选择](research_20261119_rank_blend_protocol.md)。'
        '父批：[旧线性五seed](research_20261119_linear_seed_ensemble_results.md)。',
        '## 验证选择与结论', *conclusions,
        '## 方法和数据边界',
        'seed42–46全部保留，各自在共同事前候选池内归一化完整排名q=(r-1)/(N-1)，最佳r=1，N=1时q=0。'
        '先分别得到直接和线性五seed平均秩分数qD、qL，再以q=(1−λ)qD+λqL升序选股；'
        '不先把两端最终集成位置二次排名。λ固定为0%、25%、50%、75%、100%，并列按symbol。'
        '每个λ先选混合Top20，再在共同排除这20只股票后的空池内重算各seed直接和线性完整空侧排名，'
        '混合后取10；S10无多头排除。不能混合两端分别排除不同多头的旧空池缓存。',
        '仅复用各seed对应冻结主干和旧线性头，头由其对应2010/2014滚动样本外数据训练；'
        '沿原408成熟训练周、12轮预算与原验证选轮锁，没有新增训练、重新选头、改seed或候选规则。'
        '一个验证选定λ用于两腿、所有年份、三种book及双费用，历史不参与选择。'
        '2018–2020验证153周；2021-01-08起历史297周，最后决策2026-10-23、退出11月2日。',
        'L20/S10各全资本，LS50为多20/空10各50%名义资本。10bp交易费加8.35%年借券；'
        '压力30bp加12%。数据划分、事前池、执行和缺失估值沿父批run_book。'
        'CAGR按实际entry/exit日历，年度收益为当年累计净收益，MDD含初始净值1，'
        'Sharpe按周sqrt52，周均换手为实际连续权重绝对变化之和。年度换手保留年界持仓变化，2026非全年。',
        '## 验证LS50：10bp全部权重',
        display(metrics.query('phase == "validation" and book == "LS50" and trade_bps == 10').sort_values('linear_weight')),
        '## 历史LS50：10bp全部权重', display(main),
        '## 历史逐年四指标：10bp', display(years.query(focus).sort_values(['year','linear_weight']), annual=True),
        '## 压力费用LS50：30bp交易、12%年借券',
        display(metrics.query('phase == "test" and book == "LS50" and trade_bps == 30').sort_values('linear_weight')),
        '## 配对不确定性：10bp历史LS50',
        blocks.query(focus)[['linear_weight','control_weight','selected_bool','mean_delta_bps','mean_lo_bps',
                            'mean_hi_bps','tail10_delta_bps','tail10_lo_bps','tail10_hi_bps']].to_markdown(index=False, floatfmt='.3f'),
        '区间复用5000次、8周移动块配对重抽样，候选/对照在同日期共同抽样，单位bp/周。'
        '三中间权重对两端的全期/逐年CAGR差、Sharpe差、MDD改善、换手减少另见comparisons和yearly_comparisons；'
        '这些差值正数均表示候选较好。逐年另有累计收益差，完整与年度配对区间见paired/yearly_paired。'
        '区间未校正多重比较，不以区间或历史收益修改验证权重。',
        '## 验收与复现',
        '60组全期153/297周日历逐项一致，无重复，net=gross−trading−borrow通过；'
        '所有全期/年度指标从周账本重算，并独立校验累计收益、CAGR、MDD、Sharpe和换手。'
        '本报告的指标复算不能替代主程序的同池排名、端点精确复现、输入身份和选择锁边界审计。'
        '复现：`python scripts/report_rank_blend.py --out outputs/rank_blend_v1`；'
        '`--self-check`仅验证合成统计、验证选择与差值符号。CSV包含验证/历史、L20/S10/LS50、双费用全部结果。',
        '### SHA256', *[f'- `{p}`：`{h}`' for p,h in hashes.items()],
        '## 限制',
        '父批历史已经读过，本次属于探索性历史复检；验证选权重也不能恢复历史独立性。'
        '五seed共用同一市场路径，排名混合非平均持仓，不保证降低回撤。'
        '固定幸存池、回溯行业/复权、代理成交/估值以及历史资格不等于真实券源等限制继承。'
        '未验证新未读市场期或真实成交，仅本机、未异地归档，未部署、未扩训练队列。']
    doc = ROOT / 'docs/research_20261119_rank_blend_results.md'
    doc.write_text('\n\n'.join(text)+'\n', encoding='utf-8')
    write_json(report / 'complete.json', dict(status='complete', weekly_rows=len(weekly), metrics_rows=len(metrics),
               yearly_rows=len(years), selected_weight=selected, source_sha256=sha(Path(__file__)),
               independent_metrics_audit='pass', evidence_sha256=hashes, results_sha256=sha(doc)))
    print('complete: five blend weights, validation lock verified, independent metrics and paired comparisons passed', flush=True)
    return metrics, years, deltas


def self_check():
    dates = pd.date_range('2021-01-01', periods=24, freq='W-FRI')
    base = pd.DataFrame(dict(date=dates, net=np.resize([.02,-.03,.01,.005],24), turnover=np.linspace(.5,1,24),
                            entry_at=dates+pd.Timedelta(days=3), exit_at=dates+pd.Timedelta(days=10)))
    case = dict(phase='validation', book='LS50', trade_bps=10, borrow_annual=.0835)
    ledgers, metrics = [], []
    for weight in WEIGHTS:
        ledger = base.assign(net=base.net+weight*.0001, turnover=base.turnover-weight*.1,
                             linear_weight=weight, **case)
        ledgers.append(ledger)
        metrics.append(dict(**case, linear_weight=weight, selected_bool=weight == .75, **checked_stats(ledger)))
    frame = pd.DataFrame(metrics)
    assert validation_winner(frame) == .75
    tied = frame.assign(sharpe=1.)
    assert validation_winner(tied) == .25
    deltas = comparisons(frame)
    assert len(deltas) == 6
    match = deltas.query('linear_weight == .5 and control_weight == 0').iloc[0]
    assert match.cagr_delta > 0 and match.turnover_reduction > 0
    np.testing.assert_allclose(match.turnover_reduction,.05,atol=1e-12)
    blocks = paired_tables(pd.concat(ledgers), .75)
    assert len(blocks) == 6 and blocks.selected_bool.sum() == 2
    np.testing.assert_allclose(blocks.query('linear_weight == .5 and control_weight == 0').iloc[0].mean_delta_bps,.5,atol=1e-10)
    assert comparisons(frame.assign(year=2021), annual=True).cumulative_delta.notna().all()
    print('self-check passed: independent stats, validation-only winner/ties, deltas and paired blocks', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    self_check() if args.self_check else publish(args.out)
