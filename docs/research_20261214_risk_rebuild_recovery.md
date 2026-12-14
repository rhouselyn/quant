# 下行保护删年表修复

2026-12-14，Asia/Shanghai。risk-rebuild-v1/a001 已完成两段的下单锁、结算与每日路径，审核阶段拼接逐年删除表时，周均和夏普的绝对值与相对值复用 bp、sharpe 两个键而中止。报告被依赖阻断。[原六步完成及失败、阻塞证据](evidence/20261214_risk_rebuild_recovery/a001.json)，SHA-256 为 92e2af15947fc17b2bdb0bf535326c394e892645576a636d567f23d3d33a0c48。原尝试不作为新结论。

a002 保留绝对值名称，差额用 delta_bp、delta_sharpe。加入合成两年测试，核对删除前后绝对值、差与复合临界费用。沿用[原协议](research_20261214_risk_rebuild_protocol.md)、信号、名单、结算、阈值及日期，无额外试验臂。从预检开始完整运行 python -B scripts/run_risk_rebuild.py publish a002。验收后核对两次前六步的核心产物。
