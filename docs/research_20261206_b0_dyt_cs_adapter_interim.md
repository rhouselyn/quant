# B0 DyT 与完整行业残差：seed42 独立门控结果

日期：2026-12-06（Asia/Shanghai）  
执行批：`outputs/b0_dyt_cs_adapter_v1/attempts/a004`  
范围：2018–2020 冻结验证集，153 周；未读取 2021+ 测试历史。

## 结果

| 臂 | L20 选择 epoch | mean bps/周 | Sharpe | turnover |
|---|---:|---:|---:|---:|
| SELF | 2 | 38.4791 | 0.7055 | 1.3571 |
| DYT_SELF | 1 | 40.0815 | 0.7293 | 1.1604 |
| ENTMAX_G0 | 2 | 37.9669 | 0.6865 | 1.4064 |
| ENTMAX_G1 | 1 | 43.4076 | 0.7856 | 0.8442 |

- `DYT_SELF − SELF`：`+1.6024 bp/周`，Sharpe `+0.02387`，通过预注册 seed42 门。
- `ENTMAX_G1 − ENTMAX_G0`：`+5.4407 bp/周`，Sharpe `+0.09913`，通过预注册 seed42 门。

因此两组配对都扩展 seed43/44。当前结果只是继续训练的筛选证据，不是三 seed 确认结论；最终判断仍按三 seed 平均差值为正且至少 2/3 seed 为正。

## 执行状态

四个 seed42 训练直接复用 `a002` 的完整 checkpoint 与验证分数。`a004` 只修复恢复评估器的 replay 资产定位，并已由隐藏的集中 `QuantResearchWorker` 接管后续 GPU 训练。完整事实源为本批 `gate.json`、队列 state、日志与最终 report，不能仅凭本文档的时间点快照判断是否仍在运行。

