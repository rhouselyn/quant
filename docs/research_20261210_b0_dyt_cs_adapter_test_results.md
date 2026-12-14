# B0 DyT 与截面行业残差：锁定测试期结果

归档日期/时区：2026-12-10，Asia/Shanghai  
执行完成：2026-12-07 15:10，Asia/Shanghai  
状态：complete  
协议：[锁定测试期对比协议](research_20261207_b0_dyt_cs_adapter_test_protocol.md)  
父实验：[B0 验证期结果](research_20261207_b0_dyt_cs_adapter_results.md)  
批次：`outputs/b0_dyt_cs_adapter_test_v1/attempts/a001`

## 结论

测试历史为 2021-01-08 至 2026-11-03 前的 297 个成熟周，十二套验证 lock 全部固定，没有重新选轮或训练。结果不是“DyT/G1 整体都好”，而是明显的分腿效应：

- DyT 对 L20 没有稳定单 seed 增益，但对 S10 和 LS50 均为 3/3 seed 正向；主要口径分别提高 `+8.3216` 和 `+4.0709 bp/周`，平均 Sharpe 差 `+0.12265` 和 `+0.05750`。
- G1 对 L20 为 3/3 seed 正向，主要口径提高 `+11.1459 bp/周`、Sharpe `+0.25019`；但 S10 降低 `−5.4087 bp/周`、Sharpe `−0.10873`，仅 1/3 seed 正向。
- G1 的 LS50 平均收益差为 `+2.6374 bp/周`，但只有 1/3 seed 正向且平均 Sharpe 差为 `−0.01846`，不能视为稳定的整体多空升级。

因此，测试历史支持的新假设是“DyT 用于 short/long-short 分支，G1 只用于 long 分支”，而不是全模型统一替换。由于这段历史已被项目内既往研究查看，该结论只能支持新的预注册分腿实验，不能直接据此调参并宣称未见样本外提升。

## 主要口径

口径：10 bp 交易成本、8.35% 年化券费、missing penalty=0、full calendar。下表为三 seed 平均；正 seed 数按周均收益差计。

| 配对 | 组合 | 平均增量 bp/周 | 正 seed | 平均 Sharpe 差 | 平均 CAGR 差 pp |
|---|---|---:|---:|---:|---:|
| DYT_SELF − SELF | L20 | −0.1743 | 1/3 | −0.01342 | −0.2197 |
| DYT_SELF − SELF | LONG_CASH | −0.0873 | 1/3 | −0.01341 | −0.0765 |
| DYT_SELF − SELF | S10 | **+8.3216** | **3/3** | **+0.12265** | **+4.3337** |
| DYT_SELF − SELF | LS50 | **+4.0709** | **3/3** | **+0.05750** | **+2.2769** |
| G1 − G0 | L20 | **+11.1459** | **3/3** | **+0.25019** | **+7.2739** |
| G1 − G0 | LONG_CASH | **+5.5693** | **3/3** | **+0.25005** | **+3.2454** |
| G1 − G0 | S10 | **−5.4087** | 1/3 | **−0.10873** | **−3.8879** |
| G1 − G0 | LS50 | +2.6374 | 1/3 | −0.01846 | +1.3467 |

三 seed ensemble 的主要口径更强，但它是先融合分数再构造组合，不能替代单 seed 稳定性：DyT 的 S10/LS50 分别为 `+12.0617/+8.2327 bp/周`，G1 的 L20/S10/LS50 分别为 `+16.1086/−13.5659/+1.2526 bp/周`。

## 压力情景

正式评估覆盖五种费用/缺失组合。结论的符号稳定性如下：

- DyT S10：5/5 情景为正，三 seed 平均增量范围 `+8.0968` 至 `+8.5126 bp/周`，每个情景均 3/3 seed 正向。
- DyT LS50：5/5 情景为正，范围 `+3.9587` 至 `+5.0209 bp/周`，每个情景均 3/3 seed 正向。
- G1 L20：5/5 情景为正，范围 `+11.1459` 至 `+24.5056 bp/周`，每个情景均 3/3 seed 正向。
- G1 S10：5/5 情景为负，范围 `−5.4087` 至 `−3.6041 bp/周`，每个情景仅 1/3 seed 正向。
- G1 LS50：收益差在 5/5 情景为正，但主要口径 Sharpe 与初始化稳定性未通过；不能用较高成本下的改善反向选择情景。

## 验收与限制

- 15 个耐久节点全部 `done`，退出码均为 0，无缺失输出和残留实验进程。
- 统一评估记录 validation 153 周、test 297 周、16 个组合。
- `complete.json` 明确记录 `no_reselection=true`、`test_history_read=true`。
- 2021+ 是已暴露历史，不是干净的最终测试集；固定存活池、静态行业、代理成交和借券假设等限制不变。
- 父批“验证门未确认”的判决不被测试历史反向改写；本页只记录分腿外推现象。

## 证据

- 正式完成文件：`outputs/b0_dyt_cs_adapter_test_v1/attempts/a001/report/complete.json`
- 主要口径：`outputs/b0_dyt_cs_adapter_test_v1/attempts/a001/report/test_pair_primary.csv`
- 全成本配对：`outputs/b0_dyt_cs_adapter_test_v1/attempts/a001/report/test_pair_all_costs.csv`
- 三 seed 汇总：`outputs/b0_dyt_cs_adapter_test_v1/attempts/a001/report/test_pair_seed_summary.csv`
- 原始指标与周账：`outputs/b0_dyt_cs_adapter_test_v1/attempts/a001/report/evaluation/{metrics.csv,weekly.parquet}`
- 输入 manifest SHA256：`71bca47746ef82f9de975d11eae0af9723e5e579211b5542596aeeceffc62659`
- jobs SHA256：`c5a863798b1853b92f63ed288172000400d100029eb6b79ccc2dff0db7ed11c2`
- metrics SHA256：`196e14c8d9f5812b20e7485a49c4db0414d07d9158be8ffd0fb8dd0784dfde5f`
- weekly SHA256：`f45750bdd173b42aee04ff6adb97f6de35a30c3d6f9dbb651ce7806e5f9868d4`

原始分数、周账和日志仅保存在本机 `outputs/`，未做跨机器备份。

