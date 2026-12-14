# 四套简化规则投前目标已封存

2026-12-14，Asia/Shanghai。plain-lock-v1，本轮完成。[冻结方案](research_20261214_plain_lock_protocol.md) · [机读汇总](evidence/20261214_plain_lock/summary.json) · [验收回执](evidence/20261214_plain_lock/receipts.json) · [证据清单](evidence/20261214_plain_lock/archive.json) · [改进合集](improvement_candidates.md)

上海时间 2026-12-14 07:08:33.124490，早于当日开盘。四个账户各 304 周，295、302、303、304 前缀的逐股汇总 SHA-256 见[目标签档](evidence/20261214_plain_lock/locked.json)。使用已核对的 295 周和[双窗批次](research_20261214_dual_lock_results.md)封存的九周输入，删除两情景预测、方向标记和上周状态后按日期独立处理。

- 末九周倒序复算，结果与正序完全一致。PULSE 与 XBOTH 的逐股最大差为零，后者只在生成目标之后参与对账。四套均已校验每周每股唯一和满额，未改变早先的两套双窗、十四套原账户。原始持仓仅留在本地冻结目录。
- 规则先登记，封存时本组已读历史结果已产生，此处仍按登记全部封存，不根据表现替换。2026-12-04 是入场后补锁。2026-12-11 是首次入场前锁定的末次决策，暂无其收益。本批无新计价。
- [实现](../scripts/run_plain_lock.py)的三个作业正常退出，交付封存哈希与时钟。完整策略的收益判定由[原同窗实验](research_20261214_plain_guard_protocol.md)和后续补算分别完成。
