# 单个可学习 attention token 的三 seed 对照未过晋级门

2026-12-03 Asia/Shanghai，complete。对照为P6直接多空组合，seed42–44各八轮；每个候选仅在序列前加1个128维可学习token。正式五seed加精排及BCE的研究组合仍保留。验证主费两只seed的净周均增量为正，三seed均值+1.38bp/周，但固定epoch8概率NLL与RankIC都变差。按预登记停止，不扩seed或token数。[协议](research_20261202_attention_sink_protocol.md) · [最终判决](../outputs/attention_sink_v1/attempts/a005/report/gate.json)

| LS50同周配对 | 主费周均差及8周块95%区间 | 压力费周均差及区间 |
| --- | ---: | ---: |
| 153周验证 | +1.38bp [−6.30, 7.58] | +1.41bp [−6.18, 7.61] |
| 297周已读历史 | +2.04bp [−5.31, 9.22] | +2.05bp [−5.35, 9.30] |

epoch8验证NLL由−1.442410升至−1.441121，RankIC由0.073118降至0.068523。历史仅作描述。训练/验证与历史评分完成在a004（seed42复用a003完整训练），a004原始报告把字符串日期和datetime直接联结导致失败。a005沿原评价器的日期转换重新回放，两个阶段六个规格共12次真实首周预检通过；没有重复训练。独立检查了两档费用、三种组合、三个seed、两臂两阶段的16,200行，七十二组净CAGR/回撤/Sharpe，score/lock绑定和三个完整八轮训练状态，复算原验证结论。产物仅本机。[恢复说明](research_20261203_attention_sink_report_recovery.md) · [原始结果](../outputs/attention_sink_v1/attempts/a005/report/complete.json)
