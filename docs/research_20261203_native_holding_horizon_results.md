# 四期标签优于一期标签，分四批持有未胜过单周换仓

2026-12-03，Asia/Shanghai。三位成员分别在706、714、720个共同成熟周拟合一期及四期收益。每周重置时，四期预测的主费年化22.24%，一期12.38%；把四期预测同时用于四批持有时降到7.70%。四臂均未通过153周验证。输入中的ret5、ret20、vol20都是已观察周频字段，冻结协议的日跨度表述已纠正。[频率勘误](research_20261203_native_factor_units.md) [方法、输入和各指标规则](research_20261203_native_holding_horizon_protocol.md) · [完整分年及区间](../outputs/native_holding_horizon_v1/a001/validation_metrics.csv)

## 153周验证

| 方案 | 主费净年化 / 周bp / 回撤 / Sharpe | 压力费净年化 / 周bp / 回撤 / Sharpe |
|---|---|---|
| BASE | 34.52% / 64.74 / 24.04% / 1.280 | 14.68% / 33.39 / 33.49% / 0.663 |
| H1_REPLACE | 12.38% / 29.33 / 36.72% / 0.582 | -0.33% / 5.86 / 42.71% / 0.116 |
| H4_REPLACE | 22.24% / 46.36 / 27.99% / 0.882 | 9.32% / 24.48 / 31.68% / 0.466 |
| H1_LADDER | -0.39% / 4.08 / 33.05% / 0.094 | -4.70% / -4.54 / 36.16% / -0.105 |
| H4_LADDER | 7.70% / 19.83 / 27.48% / 0.436 | 3.31% / 11.70 / 28.79% / 0.257 |

选择锁回到正式组合，295周仅复核基线。独立成交重算2,120条周账，最大绝对误差1.6e-15。中央worker各阶段退出0。原件仅本机，异地备份未核验。[独立验收](evidence/20261203_native_holding_horizon/acceptance.json) · [选择锁](../outputs/native_holding_horizon_v1/a001/selection.json) · [代码配置和输入指纹](../outputs/native_holding_horizon_v1/a001/manifest.json)
