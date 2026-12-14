# B0 DyT 与截面行业残差：锁定测试期对比协议

日期：2026-12-07（Asia/Shanghai）  
批次：`outputs/b0_dyt_cs_adapter_test_v1/attempts/a001`  
状态：planned  
父实验：[B0 DyT 与截面行业残差适配结果](research_20261207_b0_dyt_cs_adapter_results.md)

## 目的与解释边界

用户明确要求补充四臂在测试期的完整对比。本批固定父实验已经产生的验证选择锁，比较 `SELF`、`DYT_SELF`、`ENTMAX_G0`、`ENTMAX_G1` 在 2021-01-08 之后历史上的表现。

该区间已被项目内既往研究反复查看，不能再称为严格未见测试集。本批结果标记为“锁定后的描述性历史外推”，不得用于重新选择 epoch、调整 DyT `alpha`、调整 `lambda_g`、阈值或其它结构参数，也不推翻父实验预注册的验证门判决。

## 冻结输入

- 训练权重：seed42 复用 `b0_dyt_cs_adapter_v1/attempts/a002`，seed43/44 复用 `attempts/a004`。
- 验证分数和选择锁：完全复用 a004 的十二套选择结果；测试评分器只加载各 lock 中 `long_epochs ∪ short_epochs`。
- 验证快照：`outputs/dataset_v2/standard_v1/snapshots/validation`，物理截止 2021-01-08。
- 测试/历史外推快照：`outputs/dataset_v2/standard_v1/snapshots/history`，截止 2026-11-03。
- replay tape 与 eligibility 使用现有冻结 Q1 资产，并进入本批输入 manifest。

## 对比矩阵

四臂 × seed42/43/44 全部评分。按验证锁分别融合 long/short 的相邻三轮，再形成单 seed 组合和三 seed ensemble。

主要描述口径：

- phase=`test`；
- `trade_bps=10`、`borrow_annual=0.0835`、`missing_penalty=0`；
- `coverage_scope=full_calendar`；
- 同时报告 L20、S10、LS50、LONG_CASH；
- 配对为 `DYT_SELF−SELF` 与 `ENTMAX_G1−ENTMAX_G0`。

另外保留评估器原生的 10/30 bp、8.35%/12% 券费和 missing penalty 0/0.2 全部压力情景，不按其中最优结果选择结论。

## 输出与验收

- 十二套锁定测试分数及 sidecar 哈希；
- 原生 `metrics.csv`、`weekly.parquet`、`yearly.csv` 和回放报告；
- 单 seed/ensemble 的全成本配对表；
- 三 seed 平均差、正 seed 数及主要口径摘要；
- 完成文件明确记录 `test_history_read=true` 和测试日期范围。

执行继续使用隐藏的集中 `QuantResearchWorker`，冻结 attempt、唯一 job id、显式依赖、输入 manifest 和输出验收；不打开命令窗口，不重新训练模型。
