# 多任务股票层完成三组 2018 年前逐股预训练

2026-12-14，Asia/Shanghai。native-rank-v1，本轮完成。[冻结方案](research_20261214_native_rank_protocol.md) · [机读汇总](evidence/20261214_native_rank/summary.json) · [验收回执](evidence/20261214_native_rank/receipts.json) · [证据清单](evidence/20261214_native_rank/archive.json) · [改进合集](improvement_candidates.md)

## 可复现的起点

输入只读 [native-panel](research_20261214_native_panel_results.md) 观测、早期逐股标签及校验文件。2002-07-19 至 2017-12-15 共 776 周 216554 个样本，最晚在 2017-12-25 上海时间 18 时成熟。所有成员都使用 10 轮末步。下表为相对收益平滑 L1 加四分之一上涨二元交叉熵的训练均值，仅用于确认模型在学习，无样本外含义。

| seed | 首轮损失 | 末轮损失 | CUDA 中断续训差 | 参数指纹前 16 位 |
|---:|---:|---:|---:|---|
| [42](evidence/20261214_native_rank/s42.json) | 0.537703 | 0.517365 | 0 | 0dc42e50fa19c8de |
| [43](evidence/20261214_native_rank/s43.json) | 0.534396 | 0.516470 | 0 | 6777d090d1e0bc94 |
| [44](evidence/20261214_native_rank/s44.json) | 0.539157 | 0.517318 | 0 | 601c83044381f434 |

本机 NVIDIA GeForce RTX 4060 Laptop GPU。同一架构 37370 个参数。三组 CUDA 预检重复前后向、对比断点续训与连续第二步的参数和优化器矩，逐值一致。验收重新载入每个成员，核对每轮记录及最终模型与完整状态。权重驻留 outputs/native_rank_v1/a001，下一阶段只加载自己这一份模型，在线完成当周选择；未提供任何预先排序列表或另一个主干的监督。另见[联合学习](research_20261214_native_tokens_protocol.md)。
