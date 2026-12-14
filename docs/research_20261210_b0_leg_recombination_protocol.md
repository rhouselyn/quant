# B0 G1-long × DyT-short 分腿重组协议

日期：2026-12-10（Asia/Shanghai）  
批次：`outputs/b0_leg_recombination_v1/attempts/a001`  
状态：planned  
父证据：[B0 锁定测试期结果](research_20261210_b0_dyt_cs_adapter_test_results.md)

## 研究目的

父实验显示 DyT 的稳定增量集中在 S10/LS50，而完整行业残差 G1 的增量集中在 L20、同时伤害 S10。本批不立刻修改或重训模型，而是复用十二套冻结预测，按 long/short 腿重组，回答两项已有信号是否能在同一组合中叠加。

这是双头结构的低成本可行性筛选，不等于已训练的双头网络。由于设计依据已经查看过的 2021+ 历史，本批全部结果均为描述性研究，不产生新的未见测试证据。

## 冻结输入

- 复用 `b0_dyt_cs_adapter_test_v1/attempts/a001` 的 catalog、十二套验证 lock、验证分数和锁定测试分数；不重新选 epoch。
- 验证期：2018–2020，153 个成熟周。
- 历史外推期：2021-01-08 至 2026-11-03 前，297 个成熟周。
- 每个来源先按原 lock 融合 epoch；三 seed ensemble 继续使用逐日标准化后的等权分数融合。
- replay tape、eligibility、费用和组合构造与父批完全一致。

## 2×2 分腿矩阵

| 重组臂 | Long 分数 | Short 分数 | 作用 |
|---|---|---|---|
| BASE_SPLIT | ENTMAX_G0 | SELF | 分腿匹配基线 |
| DYT_S | ENTMAX_G0 | DYT_SELF | 只替换 short 来源 |
| G1_L | ENTMAX_G1 | SELF | 只替换 long 来源 |
| COMBO | ENTMAX_G1 | DYT_SELF | 同时使用两个候选 |

主要配对：

1. `DYT_S − BASE_SPLIT`：DyT short 的边际贡献；
2. `G1_L − BASE_SPLIT`：G1 long 的边际贡献；
3. `COMBO − BASE_SPLIT`：组合总贡献；
4. 交互项：`COMBO − DYT_S − G1_L + BASE_SPLIT`。

## 评价

- 四本组合：L20、S10、LS50、LONG_CASH；主判读为 LS50。
- 主成本：10 bp、8.35% 年化券费、missing penalty=0、full calendar。
- 压力情景：父评估器原生五种费用/缺失组合。
- 单 seed 与三 seed ensemble 分开报告。
- LS50 主口径计算配对周差、Newey–West t 和固定区块 bootstrap CI；其它组合与压力情景报告收益差、Sharpe 差和正 seed 数。

描述性可行标准：`COMBO − BASE_SPLIT` 在验证期与历史外推期的 LS50 三 seed 平均均为正，且各期至少 2/3 seed 正向；同时两项边际贡献不能依靠同一个单 seed 才成立。满足只表示值得实现并训练真正双头，不允许直接替换 baseline。

## 执行与停止线

仅 CPU 回放，不训练、不评分 GPU、不改变任何父产物。使用隐藏集中 `QuantResearchWorker`、冻结 attempt、输入 manifest、显式依赖、原子结果目录和完成验收。若重组不满足可行标准，不新增权重网格或路由；若满足，再单独登记真正双头训练协议。
