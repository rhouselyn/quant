# JACK 已在开盘前封存 304 周目标

2026-12-14，Asia/Shanghai。jack-lock-v1，本轮完成。[冻结方案](research_20261214_jack_lock_protocol.md) · [机读汇总](evidence/20261214_jack_lock/summary.json) · [验收回执](evidence/20261214_jack_lock/receipts.json) · [证据清单](evidence/20261214_jack_lock/archive.json) · [改进合集](improvement_candidates.md)

[单独可调用的 JACK 决策](../scripts/root_jack.py)依赖 [ROOT 简化模块](../scripts/root_slim.py)。每个时点只读取原 50 只股票输入、两侧交易名单、慢趋势、已知下行序列和三套原 ROOT 参数。完整输入、删除一只后的 50 套平均分方向和本周原保护份额确定最终目标。[逐周锁定程序](../scripts/run_jack_lock.py)不读取新增价格或未来收益。

- 上海 2026-12-14 08:00:30.401922 完成签档，早于 09:30 开盘和 18:00 标签门。末九周反向顺序计算与正序逐股一致。295 周 JACK 目标对原封存最大误差 6.94×10⁻¹⁸ 以下。304 周伴随复算 SPLIT 与原锁最大差 2.09×10⁻¹⁷ 以下。逐股唯一，满额合计在 10⁻¹² 内。
- [四个前缀摘要](evidence/20261214_jack_lock/locked.json)对应 295、302、303、304 周。原始目标仅存于本地封存目录。12 月 4 日信号在入场后补锁，12 月 11 日信号有入场前锁。没有结算新周，不更改此前任何封存、研究基准及交易系统。
