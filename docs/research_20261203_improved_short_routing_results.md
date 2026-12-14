# 改良纯空进入择时后，完整组合的验证收益未过门

2026-12-03，Asia/Shanghai。把已通过的80%空头与PAIR多头重新逐股估价。INDEX、OFF及二者均分均未过组合验证。均分在主费减小回撤，但每周少9.84 bp。纯腿复算与母批在两个费用档、153个日期一致。 [方法、输入和各指标规则](research_20261203_improved_short_routing_protocol.md) · [完整分年及区间](../outputs/improved_short_routing_v1/a001/validation_metrics.csv)

## 153周验证

| 方案 | 主费净年化 / 周bp / 回撤 / Sharpe | 压力费净年化 / 周bp / 回撤 / Sharpe |
|---|---|---|
| BASE | 34.52% / 64.74 / 24.04% / 1.280 | 14.68% / 33.39 / 33.49% / 0.663 |
| INDEX | 29.09% / 56.60 / 21.18% / 1.124 | 15.06% / 34.02 / 28.87% / 0.677 |
| OFF | 26.30% / 53.15 / 20.65% / 0.993 | 18.30% / 40.30 / 23.58% / 0.754 |
| DUAL | 28.72% / 54.90 / 14.82% / 1.201 | 17.64% / 37.24 / 17.93% / 0.815 |
| PURE | 24.04% / 48.48 / 23.84% / 0.980 | 8.81% / 22.83 / 28.57% / 0.461 |

选择锁回到正式组合，295周仅复核基线。独立成交重算2,120条周账，最大绝对误差1.3e-15。中央worker各阶段退出0。原件仅本机，异地备份未核验。[独立验收](evidence/20261203_improved_short_routing/acceptance.json) · [选择锁](../outputs/improved_short_routing_v1/a001/selection.json) · [代码配置和输入指纹](../outputs/improved_short_routing_v1/a001/manifest.json)
