# P6 与 B0 冻结 BCE 首周规则前瞻验证

2026-11-21，北京时间。[B0 前瞻登记](research_20261120_short_ranknet_prospective_protocol.md) · [P6 历史迁移结果](research_20261120_p4_p6_short_ranknet_results.md)。将原 P6 和仅加空侧跨界 RankNet 的 P6 各 seed43–46 纳入前瞻。沿用各自原验证选轮、三轮原单位融合与已有权重。P6 三组固定同 seed 原 P6 多头，原版始终用原空腿，全程新空腿在所有 BCE 选空的周使用新空腿，首周组只在前一有效周全多、本周全空时使用新空腿。

方向共享 B0 已登记冻结的旧三个编码器和三个固定 5% BCE 头。平均 logit 大于零全多，其余全空。Q1 只读取截至决策周的特征，旧 BCE 用既有 580 股票和旧 path6 特征。两家族各按 20 多、10 空目标及原流动性、券源和冲突排除规则，由现金起算，逐周独立计仓位漂移与费用。单边交易费 10/30 bp 分别对应 8.35%/12% 年券费。使用共同交易日历，退出日 18:00 后且数据供应覆盖退出才结算。

B0 原登记从 11 月 20 日起。P6 登记发生在 11 月 20 日收盘后，若在 11 月 23 日开盘前完成，同周可签真实时间戳的先行预测，单独结算。正式共同序列从首个登记后收盘的 11 月 27 日起，11 月 30 日入场、12 月 7 日退出。先行周与共同前瞻序列分别从现金起算。所有早于各自冻结的历史决策周只用于历史诊断。收益发生前保存预测和名单，净收益成熟后再算累计净收益、最大回撤、配对周差及触发次数，26 个连续成熟周作首次阶段比较。签档缺口与缺少成熟数据的周逐期披露。

冻结入口 `python scripts/prospective_p6_short_ranknet.py freeze`。签档使用原 B0 脚本生成当周方向与名单，随后用 `python scripts/prospective_p6_short_ranknet.py sign --date <周五> --q1 <收盘Q1>` 签 P6。结算入口 `python scripts/prospective_p6_short_ranknet.py settle --q1 <成熟Q1> --tape <原价开盘parquet>`，11 月 20 日先行周加 `--pilot` 另算。批次目录为 `outputs/p6_short_ranknet_prospective_v1/`。预测与结算分别存档，结算只读取已签名单。
