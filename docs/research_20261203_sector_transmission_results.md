# 行业领先关系改善收益估计，尚未胜过完整择时

2026-12-03，Asia/Shanghai。用1,346个决策日、13,460个行业标签训练三组网络各200步，最后标签2017-12-29到期。按滞后相关传递信息的GRAPH，主费年化比行业自身模型高约4.7个百分点；换Student-t似然后回撤降低。三者均未达到双费收益风险门。十行业共享市场冲击，训练行业行数不等于独立观察次数。 [预登记及方法](research_20261203_sector_transmission_protocol.md) · [验证分年及配对区间](../outputs/sector_transmission_v1/a001/validation_metrics.csv)

## 153周验证

| 方案 | 主费净年化 / 周bp / 回撤 / Sharpe | 压力费净年化 / 周bp / 回撤 / Sharpe |
|---|---|---|
| BASE | 34.52% / 64.74 / 24.04% / 1.280 | 14.68% / 33.39 / 33.49% / 0.663 |
| LOCAL | 26.12% / 52.97 / 25.18% / 0.983 | 17.71% / 39.39 / 26.86% / 0.733 |
| GRAPH | 30.83% / 60.03 / 25.18% / 1.124 | 21.82% / 45.97 / 26.86% / 0.865 |
| STUDENT | 30.19% / 59.14 / 22.08% / 1.102 | 19.16% / 41.72 / 27.36% / 0.781 |

验证锁回到BASE，历史仅复核正式组合。

独立以成交和漂移复算1,814条周账，最大绝对误差1.3e-15。集中worker各阶段退出0。原始产物仅本机，异地备份未核验。[独立验收](evidence/20261203_sector_transmission/acceptance.json) · [验证锁](../outputs/sector_transmission_v1/a001/selection.json) · [冻结源与输入](../outputs/sector_transmission_v1/a001/manifest.json)
