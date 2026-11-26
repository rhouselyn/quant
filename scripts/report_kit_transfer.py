"""Report locked scores and filled-book outcomes from the KiT input trial."""
import json
from pathlib import Path
import sys

import pandas as pd

from eval_weekly_architecture import fuse_epochs
from r1111_common import sha256


def report(batch):
    root = batch.parents[1]
    standard = root/'outputs/dataset_v2/standard_v1'
    result = batch/'report'
    summary = json.loads((result/'summary.json').read_text(encoding='utf-8'))
    catalog = batch/'catalog.json'
    assert summary['catalog_sha256'] == sha256(catalog)
    members = json.loads(catalog.read_text(encoding='utf-8'))['members']
    arms = {r['id']: r['arm'] for r in members}
    raw = pd.read_csv(result/'metrics.csv')
    main = raw.query('book == "L20" and trade_bps == 10 and borrow_annual == .0835 and missing_penalty == 0 and coverage_scope == "full_calendar"')
    comparisons = pd.read_csv(result/'paired.csv').query('book == "L20" and control_book == "L20" and missing_penalty == 0')
    paired = comparisons.query('trade_bps == 10 and borrow_annual == .0835')
    stress = comparisons.query('trade_bps == 30 and borrow_annual == .12').set_index(['phase','portfolio','control'])
    assert len(main) == 8 and len(paired) == 12
    primary = paired.query('phase == "validation"').assign(arm=lambda x: x.portfolio.map(arms), peer=lambda x: x.control.map(arms))
    primary = primary.query('arm == "KITCANDLE" and peer in ["KITDAILY", "B0"]')
    assert len(primary) == 2
    if (primary.mean_delta_bps > 0).all() and (stress.loc[list(primary.set_index(['phase','portfolio','control']).index)].mean_delta_bps > 0).all():
        decision = '蜡烛输入通过预登记方向闸门，可考虑配对补种子及顺序消融。单种子结果仍为探索性。'
    else:
        decision = '蜡烛输入未通过预登记经济闸门。保持 B0 为对照，此批止于首轮，不补种子或扩大模型。'

    details = []
    trades = pd.read_parquet(result/'trade_events.parquet').query('book == "L20" and filled > 0')
    for phase, score_file, split in [('validation','validation_scores','validation'), ('test','test_scores','history')]:
        labels = pd.read_parquet(standard/'snapshots'/split/'labels.parquet', columns=['date','symbol','ret','valid'])
        dates = pd.DatetimeIndex(trades.loc[trades.phase.eq(phase), 'date'].unique())
        n = summary['coverage'][phase]['weeks']
        assert len(dates) == n
        for member in members:
            name = member['id']
            lock = summary['members'][name]
            scores = pd.read_parquet(member[score_file])
            scores.date = pd.to_datetime(scores.date)
            fused = fuse_epochs(scores[scores.date.isin(dates)], lock['long_epochs'])
            scored = fused.merge(labels[labels.valid], on=['date','symbol'], validate='one_to_one').dropna(subset=['score','ret'])
            rankic = scored.groupby('date')[['score','ret']].apply(lambda g: g.score.corr(g.ret,method='spearman')).mean()
            ranks = fused.set_index(['date','symbol']).groupby('date').score.rank(method='first',ascending=False)
            held = trades.loc[trades.phase.eq(phase)&trades.portfolio.eq(name), ['date','symbol']]
            names = held.groupby('date').symbol.agg(set).reindex(dates.sort_values())
            assert names.notna().all()
            entries = [(date, sym) for date, later, earlier in zip(names.index[1:], names.iloc[1:], names.iloc[:-1])
                       for sym in sorted(later-earlier)]
            edge_pct = ranks.reindex(pd.MultiIndex.from_tuples(entries)).between(16,30).mean()
            details.append(dict(phase=phase, portfolio=name, rankic=rankic, entries=len(entries)/(n-1),
                                boundary_entries=edge_pct, long_epochs=','.join(map(str,lock['long_epochs']))))
    extra = pd.DataFrame(details)
    extra.to_csv(batch/'input_diagnostics.csv', index=False)
    phase_name = {'validation':'验证','test':'已读历史'}
    lines = ['# KiT 日线表示对照结果', '',
             '2026-11-16 实验登记，Asia/Shanghai。状态 complete。', '',
             '按[预登记](research_20261116_kit_transfer_protocol.md)执行。零训练波动结论见[风险诊断](research_20261116_kit_risk_results.md)。', '',
             decision, '',
             '| 阶段 | 模型 | 多头轮窗 | L20 净 CAGR | Sharpe | 最大回撤 | 周换手 | 周交易成本 bp | RankIC | 周新入股数 | 新入股打分排名 16–30 占比 |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in main.merge(extra, on=['phase','portfolio']).itertuples():
        lines.append(f'| {phase_name[r.phase]} | {r.arm} | {r.long_epochs} | {r.cagr:.2%} | {r.sharpe:.3f} | '
                     f'{r.max_drawdown:.2%} | {r.mean_turnover:.2%} | {r.mean_trading_cost*1e4:.2f} | {r.rankic:.4f} | '
                     f'{r.entries:.2f} | {r.boundary_entries:.1%} |')
    lines += ['', '| 阶段 | L20 对照 | 净差 bp/周 | 8 周块 95% 区间 | 30bp 压力净差 bp/周 |',
              '| --- | --- | ---: | ---: | ---: |']
    for r in paired.itertuples():
        high = stress.loc[(r.phase,r.portfolio,r.control),'mean_delta_bps']
        lines.append(f'| {phase_name[r.phase]} | {arms[r.portfolio]} − {arms[r.control]} | {r.mean_delta_bps:+.2f} | '
                     f'[{r.delta_L8_lo_bps:+.2f}, {r.delta_L8_hi_bps:+.2f}] | {high:+.2f} |')
    manifest = json.loads((batch/'registry/pipeline_inputs.json').read_text(encoding='utf-8'))
    lines += ['', '三个新增臂使用同一训练前缀、seed42、8 轮和相同参数量。真实尺寸 CUDA 检查确认三臂候选与监督掩码等于 B0，两日臂逐位置观测掩码相同，零门初始评分等于 B0。切分为 153 周三年验证和 297 周已读历史。仅按三年验证独立锁定每腿轮窗。费用主档为每边 10bp 和年借券 8.35%，表中压力档为每边 30bp 和 12%。RankIC 使用当前候选且有已成熟真实标签的股票。边界占比用当期评分排名及实际填充组合首周以后的新入股。', '',
              '相关证据保存在 [机器主表](../outputs/kit_transfer_v1/report/metrics.csv)、[配对表](../outputs/kit_transfer_v1/report/paired.csv)、[逐年](../outputs/kit_transfer_v1/report/yearly.csv)、[诊断](../outputs/kit_transfer_v1/input_diagnostics.csv)、[选轮与身份](../outputs/kit_transfer_v1/report/summary.json)、[冻结清单](../outputs/kit_transfer_v1/registry/pipeline_inputs.json)。机器表包含 S10、LS50、LONG_CASH 和其他费用压力情景。', '',
              f'冻结训练源码 `{manifest["source_sha256"]}`。固定幸存股池、回溯行业与执行代理限制继承标准批次。生成模型仍缺少组合路径风险可用性的证据。本批原始权重及产物仅本机。', '']
    doc = root/'docs/research_20261116_kit_transfer_results.md'
    temp = doc.with_suffix('.tmp')
    temp.write_text('\n'.join(lines), encoding='utf-8')
    temp.replace(doc)
    index = doc.with_name('INDEX.md')
    nav = index.read_text(encoding='utf-8')
    if doc.name not in nav:
        phrase = '日线对照实际进度由'
        if phrase in nav:
            nav = nav.replace(phrase, f'[日线对照结果]({doc.name})。执行证据由', 1)
            index.write_text(nav, encoding='utf-8')
    ledger = doc.with_name('experiment_ledger.md')
    if doc.name not in ledger.read_text(encoding='utf-8'):
        with ledger.open('a', encoding='utf-8') as f:
            f.write(f'\n## 2026-11-16：KiT 日线表示对照\n\n{decision} [结果]({doc.name})。\n')
    print(doc)


if __name__ == '__main__':
    report(Path(sys.argv[1]).resolve())
