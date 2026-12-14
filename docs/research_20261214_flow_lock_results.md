# FLOWSP 独立锁定 304 周目标

2026-12-14，Asia/Shanghai。flow-lock-v1，本轮完成。[冻结方案](research_20261214_flow_lock_protocol.md) · [机读汇总](evidence/20261214_flow_lock/summary.json) · [验收回执](evidence/20261214_flow_lock/receipts.json) · [证据清单](evidence/20261214_flow_lock/archive.json) · [改进合集](improvement_candidates.md)

2026-12-14 上海时间 11:13:40 封存唯一候选 FLOWSP，当天 09:30 退出之后、18:00 标签时钟之前。取截至 12 月 11 日的已封存分差输入与行情，未读取 12 月 14 日未成熟行情。该时间不能支持声称事前选定、可按开盘交易或独立样本。未改原任何批次。

[锁与确认时间](evidence/20261214_flow_lock/locked.json) · [来源](evidence/20261214_flow_lock/ready.json) · [生成程序](../scripts/run_flow_lock.py)

- 重新计算原 [295 周](research_20261214_liquid_six_results.md)的两份交易篮子、成交额排序、保护额和方向。目标权重逐股误差 0。另 9 周逐日截断重算，倒序与正序同值。合计 304 周，无重复证券侧别，总绝对敞口均为一。
- 只公布指纹。先按 [302 周方案](research_20261214_flow_extension_protocol.md)截至 11-27，后依 [303 周方案](research_20261214_flow_close_protocol.md)受 18 时与新行情证据约束。12-11 只封存，不导出目标或计算未来回报。

| 目标周次 | SHA-256 |
|---|---|
| 295 | f60ccc273f5f5968f30d6132e930a5cc9fd80c92c32f43928ba86f0a425d40e7 |
| 302 | 9bfb7f8d1b166aa9201b791f708f282a55516a9994250ddba871621df146b94e |
| 303 | 808b5597795bbd85d3e63c02a0ded19b92abd25b91c76559bb466db04ca7ec05 |
| 304 | 4efda89afc54079ca82edf2b9d7e2f8097754ffce5dac5f1c5e9a43466da8783 |

整个封存文件 SHA-256 为 7bf84e14650c7fbf9e74f8c3d06662b7f5ff95ed25a7efc300b033ab10916092。
