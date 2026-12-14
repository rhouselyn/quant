# B0 DyT 与截面行业残差评分恢复 a003

日期：2026-12-06（Asia/Shanghai）  
父批：`outputs/b0_dyt_cs_adapter_v1/attempts/a002`  
恢复批：`outputs/b0_dyt_cs_adapter_v1/attempts/a003`

## 事件与根因

`a001` 在训练前失败：wrapper 预先创建 run 目录，而底层训练器按保护规则拒绝写入已存在目录。`a002` 修复该问题后，四个 seed42 臂均完整训练 8 轮并完成冻结验证评分，但在选择阶段失败。

第二次失败的根因是 wrapper 错解 `score_dataset_standard.py --out` 的接口：该参数是最终文件路径，不是输出目录。`a002` 传入 `scores/SELF_s42` 后，评分器正确生成了无扩展名的 parquet 文件 `scores/SELF_s42` 及 `scores/SELF_s42.json`；wrapper 随后却读取不存在的 `scores/SELF_s42/validation.parquet`。

这不是模型、数据、CUDA、checkpoint 或评分计算失败。四个 seed42 运行均有完整 `epoch_1.pt` 至 `epoch_8.pt`、`training_state.pt`、验证分数和分数哈希；失败发生在只读选择步骤。

## 恢复范围

`a003` 不重训 seed42，不改父配置、模型源码、checkpoint、分数或原验证协议。它只读复用 `a002` 的四套权重及实际分数文件，完成：

1. 四臂 2018–2020 L20/S10 选择与锁；
2. 原预注册的 seed42 配对 gate；
3. 仅对通过 gate 的配对训练 seed43/44；
4. 汇总 `DYT_SELF−SELF` 与 `G1−G0`。

新 seed 的评分输出显式写为 `scores/<arm>_s<seed>.parquet`，选择步骤读取同一路径。预检逐文件核对 a002/a003 的模型、训练、评分和评价源码哈希，并核验四份父分数的 schema、八轮覆盖、唯一键及元数据哈希。

继续保持 2021+ 历史不可读；最终只报告已暴露的 2018–2020 Q1 验证。集中隐藏 worker、冻结 manifest、显式依赖、可恢复训练状态和完成门不变。
