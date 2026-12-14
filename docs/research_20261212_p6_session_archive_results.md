# P6 骨干、真实收益建模和多空组合研究汇总

2026-12-12，Asia/Shanghai。会话结论归档，含同期五种子实验交叉参照。研究基线仍为 [P6 五种子双腿线性精排＋旧 fixed_5 BCE](combination_baseline.md)。本页汇总既有结果，不新增训练、选模或部署。

## 哪些改进超过原组合

验证为 2018–2020 年 153 周，已读历史为 2021-01-08 至 2026-10-09 共 295 周。主费为单边 10 bp、年券费 8.35%，压力费为单边 30 bp、年券费 12%。每格依次为净日历年化、周均净收益（bp）、最大回撤。12 项为两段、两费、三指标，按未舍入值逐一比较。

| 方案 | 验证主费 | 验证压力费 | 历史主费 | 历史压力费 |
|---|---:|---:|---:|---:|
| 原组合 | 34.52% / 64.74 / 24.04% | 14.68% / 33.39 / 33.49% | 60.01% / 100.64 / 24.96% | 33.45% / 64.92 / 31.96% |
| 原名单只加尾损调权 | 35.97% / 67.00 / 22.43% | 15.77% / 35.41 / 32.41% | 61.03% / 101.90 / 24.55% | 34.18% / 66.00 / 31.49% |
| 原名单尾损＋缓冲 | 36.91% / 68.35 / 21.72% | 16.86% / 37.24 / 31.67% | 60.27% / 100.98 / 24.83% | 33.89% / 65.59 / 31.72% |
| 同期另批 SERIAL_ID 只换多腿 | 37.36% / 68.58 / 19.37% | 17.00% / 37.07 / 27.89% | 61.48% / 102.82 / 24.81% | 34.66% / 67.08 / 26.85% |

本会话两种调权都严格改善 12 项。只加尾损在历史主费下多赚 1.26 bp/周，优先保留为研究候选。合用缓冲在两段双费下同时保住毛收益、降低费用，历史主费净增 0.34 bp/周。单加缓冲与原等权逐笔相同。[原名单调权](research_20261212_p6_long_weights_results.md)

两种调权依赖少数做多周。只加尾损去掉相对原组合贡献最大的五个做多周后，历史主费落后 0.22 bp/周。合用缓冲去掉前两个即落后 0.28 bp/周。缓冲在 225 个历史做多周中有 96 周省费却损失毛收益，其中 94 周净拖累。两组全段净收益差的配对区间均跨零。[逐年、删周和个股归因](research_20261212_p6_long_robustness_results.md)

同期五种子 SERIAL_ID 只换多腿也对 P6 双腿原组合严格改善 12 项，历史主费增量 2.17 bp/周的 95% 配对区间为 [−8.41, +11.91]。该组未纳入上面的删周复核。另一套 B0 多头＋P6 空头＋旧信号的历史双费年化为 63.00% 和 42.71%，表中候选均未全面超过这套混合对照。[五种子单腿迁移](research_20261212_p6_transfer_results.md) · [混合对照](research_20261204_hybrid_benchmark_results.md)

## 纯多空专家与组合迁移

- 43 号纯多的尾损训练加缓冲相对同名单等权，历史主费和压力费分别多赚 2.59、3.14 bp/周，新增六周均落后。[尾损训练](research_20261204_pure_long_net_training_results.md) · [纯多执行](research_20261204_pure_tail_long_execution_results.md) · [六周延伸](research_20261204_pure_tail_long_extension_results.md)
- 日线卷积 72% 纯空相对原 80% 纯空，历史双费分别多赚 8.47、11.56 bp/周。压力费净年化仍为 −1.74%，新增两周落后。[纯空执行及同额对照](research_20261204_pure_backbone_execution_results.md) · [两周延伸](research_20261204_pure_backbone_extension_results.md)
- 保留原 BCE，换 43 号尾损多腿、卷积空腿、两腿同时换，依次通过 10、5、10 项。仅换多腿在历史主费落后 2.15 bp/周，主要来自名单更换造成的毛收益损失。这推动了原名单调权复核。[组合迁移](research_20261212_frozen_sleeve_transfer_results.md) · [名单与权重分解](research_20261212_long_sleeve_steps_results.md)
- G05 只换空腿通过 11 项，历史压力费回撤扩大 5.27 个百分点，主要由选股毛损失造成。DyT＋SELF 换空腿后历史双费收益下降。重新输入 BCE 空篮子与概率收益择向均未过门。[八组对照与逐笔归因](research_20261210_fixed_short_specialists_results.md)

## 骨干与损失函数

架构实验通常使用直接多空各半的 LS50，历史为 297 周。下列数值各自对应父批对照，不能与正式择向组合的增量相加。

- P6 DyT＋逐股 SELF 相对 SELF 在验证主费增加 12.16 bp/周，三种子均正。DyT＋Entmax 相对 DyT＋SELF 少 2.06 bp/周。显式符号幅度分解、逐股分支内部再换 DyT 都退步。[首轮](research_20261201_dyt_cs_results.md) · [交叉消融](research_20261201_dyt_cs_followup_results.md) · [分支归一化](research_20261210_p6_self_norm_results.md)
- G1 相对 G0 在验证主费增加 3.12 bp/周，软行业池化两组都退步。后续四个成熟周 DyT＋SELF 和 G1 分别相对各自对照落后 55.29、17.13 bp/周，均未获独立确认。[行业残差](research_20261201_dyt_cs_industry_results.md) · [软行业](research_20261201_soft_industry_pool_results.md) · [四周验收](research_20261204_dyt_cs_independent_extension_results.md)
- 额外一个可学习 token 在验证、历史主费分别增加 1.38、2.04 bp/周，验证 NLL 和 RankIC 退步。分组 FFN 的行业分组仅获单种子弱增量，GMM 和 AP 未通过。[Token 实验](research_20261203_attention_sink_results.md) · [分组 FFN](research_20261202_grouped_ffn_results.md)
- 单 P6 真实收益回归的绝对、市场分解、行业分解验证主费分别为 −10.17、12.43、14.12 bp/周。共同冲击联合似然微调达到 20.60 bp/周，仍低于原组合的 64.74 bp/周，按验证锁封存历史。R32 减少 12.36% 方向头系数，账本完全持平。独立于旧 BCE 的收益择向目标仍待解决。[收益分解](research_20261203_single_p6_returns_results.md) · [条件分布](research_20261203_single_p6_law_results.md) · [联合似然](research_20261203_single_p6_joint_results.md) · [方向头压缩](research_20261203_rank_reduced_heads_results.md) · [多空择时与损失汇总](research_20261203_independent_timing_review.md)

## 证据范围

回放均基于已读样本。此页的优先级属于研究判断，原登记判决见各批结果页。原始权重、成交和机器表仅本机保存，未做异地归档。原名单调权与稳健性复核的 complete.json SHA-256 分别为 `1eaa37a385256c5e06ef846b68b1b86156a544393c0170c23f8a1590d965d553`、`6d71769d733d7a689c72148b62f94a80ae63c724ded011b9ee61e96a82ab5945`。[调权清单](../outputs/p6_long_weights_v1/a001/complete.json) · [稳健性清单](../outputs/p6_long_robustness_v1/a001/complete.json)
