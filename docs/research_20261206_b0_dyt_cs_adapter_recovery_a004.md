# B0 DyT 与截面行业残差评估恢复 a004

日期：2026-12-06（Asia/Shanghai）  
父训练批：`outputs/b0_dyt_cs_adapter_v1/attempts/a002`  
失败恢复批：`outputs/b0_dyt_cs_adapter_v1/attempts/a003`  
当前批：`outputs/b0_dyt_cs_adapter_v1/attempts/a004`

## 恢复原因

`a003` 已正确识别并复用 `a002` 的四组 seed42 checkpoint 与验证分数，但冻结评估器从其自身 `r1111_common.py` 推导项目根，因而把默认 replay 输入错误解析为 `a003/source/outputs/...`，在读取任何回测结果前退出。单独改变工作目录不足以改变该模块常量。

`a004` 将子进程和队列任务的工作目录固定为项目根目录，并通过评估器已有的 `--tape`、`--eligibility` 接口显式传入项目根下的冻结 replay 资产，同时继续把 `PYTHONPATH` 固定到本批冻结源码。模型实现、配置、父 checkpoint、父验证分数、数据快照、选择规则和 seed42 扩展门均不改变。

## 验收与门控

- 先核对四臂各 8 个 checkpoint、训练状态、验证分数 schema 与哈希。
- 仅使用 2018–2020 冻结验证集进行 L20/S10 checkpoint 选择。
- 分别计算 `DYT_SELF − SELF` 与 `ENTMAX_G1 − ENTMAX_G0`。
- 只有 seed42 的 L20 `mean_bps` 与 `Sharpe` 两项差值都为正时，该配对才扩展 seed43/44。
- 未通过的配对生成显式 skip marker，不占用 GPU。
- 本批不读取 2021 年后的测试历史。

## 耐久执行

本批登记到现有隐藏的 `QuantResearchWorker`，使用冻结 manifest、唯一 job id、显式依赖、输出验收和可恢复状态。不会打开可见命令窗口，也不会重训已完成的 seed42。
