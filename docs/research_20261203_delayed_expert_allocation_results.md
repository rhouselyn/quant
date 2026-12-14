# 按已成熟的历史净值分仓减小回撤，周均收益落后

2026-12-03，Asia/Shanghai。五个影子账户跟踪指数、宽度、海外波动、纯多和纯空。按已结算净值分仓的WEALTH使验证主费回撤降至9.49%，Sharpe升至2.244，主费周均却低3.90 bp。周收益波动下降，复合年化略高与算术周均偏低可以同时发生。 [冻结协议及各臂定义](research_20261203_delayed_expert_allocation_protocol.md) · [完整分年](../outputs/delayed_expert_allocation_v1/a001/validation_metrics.csv)

## 153周验证

| 方案 | 主费净年化 / 周bp / 回撤 / Sharpe | 压力费净年化 / 周bp / 回撤 / Sharpe |
|---|---|---|
| BASE | 34.52% / 64.74 / 24.04% / 1.280 | 14.68% / 33.39 / 33.49% / 0.663 |
| WEALTH | 35.09% / 60.84 / 9.49% / 2.244 | 19.98% / 37.56 / 12.36% / 1.383 |
| CALIB | 27.86% / 49.81 / 11.37% / 1.962 | 12.49% / 24.69 / 14.77% / 0.972 |
| CALIB_HARD | 32.47% / 62.31 / 34.50% / 1.183 | 15.62% / 35.64 / 38.53% / 0.677 |

验证锁回到正式组合，295周只复核基线。

WEALTH相对基线的净周均差，8周分块的95%配对区间（bp/周）为10 bp费档 [-60.46, 51.77]，30 bp费档 [-51.11, 59.52]，取自验证期。集中worker共3个阶段退出0，独立从成交逐笔复算1,814条周账，最大绝对误差1.8e-15。原件仅本机，异地备份未核验。[验收](evidence/20261203_delayed_expert_allocation/acceptance.json) · [选择锁](../outputs/delayed_expert_allocation_v1/a001/selection.json) · [冻结源与输入哈希](../outputs/delayed_expert_allocation_v1/a001/manifest.json)
