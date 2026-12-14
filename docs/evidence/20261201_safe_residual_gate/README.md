# safe-residual-gate-v1 轻量证据

归档时间：2026-12-01 22:44 Asia/Shanghai。有效批次 `a003`，结论为验证门失败并锁定 `lambda=0`；2021+ SAFE逐周净收益与换手精确复现BASE。

版本库保留：冻结协议、结果页、实现与测试的SHA256，以及本机 attempt、规则锁、worker终态和小型机器指标的路径/哈希。清单见 [manifest.json](manifest.json)。核心滚动折和锁后数值已写入 [结果页](../../research_20261201_safe_residual_gate_results.md)。

完整输入分数、订单、逐周Parquet及 `outputs/` 原件未复制进Git，也没有跨机器备份；因此本目录支持判决审计和本机原件核对，不是可在新克隆独立运行的完整数据包。协议、结果、源码和测试属于本次版本化归档；INDEX、台账、经验与实验树为共享索引，会随其它实验继续更新，不在本清单中固定哈希。

验收时两个集中worker state均为 `done`、退出码0、缺失产物为空；16项相关测试通过，实验树为209节点/355关系并通过render check。
