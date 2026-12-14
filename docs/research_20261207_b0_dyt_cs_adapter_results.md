# B0 DyT 与截面行业残差适配结果

日期/时区：2026-12-07，Asia/Shanghai  
状态：complete，两个候选均未通过三 seed 确认门  
协议：[B0 DyT 与截面行业残差适配协议](research_20261204_b0_dyt_cs_adapter_protocol.md)  
有效执行批：`outputs/b0_dyt_cs_adapter_v1/attempts/a004`  
父训练恢复批：`outputs/b0_dyt_cs_adapter_v1/attempts/a002`

## 结论

将 P6 上的两个候选迁移到 B0 后，seed42 都给出正增量并触发扩展，但三 seed 结果均未确认：

- `DYT_SELF − SELF`：平均 `−0.0589 bp/周`，2/3 seed 为正，平均 Sharpe 差 `−0.01659`。虽然正 seed 数满足要求，但平均收益差不为正，因此停止，不替换 B0 的活跃 LayerNorm。
- `ENTMAX_G1 − ENTMAX_G0`：平均 `−2.8607 bp/周`，仅 1/3 seed 为正，平均 Sharpe 差 `−0.01803`。完整保留跨行业残差没有在 B0 上稳定优于行业内残差，因此不采纳 G1。

这说明 seed42 的 `+1.6024 bp/周` 与 `+5.4407 bp/周` 都是初始化敏感的筛选信号，不足以作为结构升级证据。当前 B0 baseline 不变。本批也不据此导出或读取 2021+ 测试分数。

## 方法与三 seed 结果

四臂均训练 8 epoch；验证范围为 2018–2020 冻结 Q1 账本的 153 周，L20、单边 10 bp。每臂按验证规则锁定单 epoch。seed42 的四臂复用 a002 已完成且哈希核验通过的 checkpoint 与分数；seed43/44 在 a004 训练。

| 臂 | seed | 选择 epoch | mean bp/周 | Sharpe | turnover |
|---|---:|---:|---:|---:|---:|
| SELF | 42 | 2 | 38.4791 | 0.7055 | 1.3571 |
| SELF | 43 | 1 | 36.6194 | 0.6891 | 1.2563 |
| SELF | 44 | 1 | 47.4893 | 0.8292 | 1.3229 |
| DYT_SELF | 42 | 1 | 40.0815 | 0.7293 | 1.1604 |
| DYT_SELF | 43 | 2 | 39.8690 | 0.7245 | 1.2764 |
| DYT_SELF | 44 | 8 | 42.4606 | 0.7201 | 1.4268 |
| ENTMAX_G0 | 42 | 2 | 37.9669 | 0.6865 | 1.4064 |
| ENTMAX_G0 | 43 | 5 | 44.8210 | 0.7360 | 1.3899 |
| ENTMAX_G0 | 44 | 1 | 39.9872 | 0.7249 | 1.3382 |
| ENTMAX_G1 | 42 | 1 | 43.4076 | 0.7856 | 0.8442 |
| ENTMAX_G1 | 43 | 8 | 33.6499 | 0.6467 | 0.9107 |
| ENTMAX_G1 | 44 | 5 | 37.1355 | 0.6610 | 1.0146 |

配对差值：

| 配对 | seed42 bp | seed43 bp | seed44 bp | 三 seed 平均 bp | 正 seed | 平均 Sharpe 差 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| DYT_SELF − SELF | +1.6024 | +3.2496 | −5.0287 | −0.0589 | 2/3 | −0.01659 | not_confirmed |
| ENTMAX_G1 − ENTMAX_G0 | +5.4407 | −11.1711 | −2.8517 | −2.8607 | 1/3 | −0.01803 | not_confirmed |

G1 的 turnover 三个 seed 都低于 G0，但收益与 Sharpe 没有同步改善；因此只能说完整行业残差改变了持仓稳定性，不能把较低换手解释为 alpha 改善。

## 验收与偏差

- a004 的 15 个队列节点全部为 `done`，最终 report 节点在 2026-12-07 03:56（Asia/Shanghai）完成。
- `report/complete.json`、`validation_metrics.csv`、`pair_summary.csv` 均存在且由队列输出验收。
- `complete.json` 明确记录 `test_history_read=false`；验证范围是 `2018-2020 exposed Q1`。
- a001/a002/a003 的失败均属于恢复编排问题：run 目录预创建、评分文件路径误解、冻结评估器默认 replay 根定位。a004 通过显式 `--tape` 与 `--eligibility` 修复；没有修改模型、checkpoint、分数、验证规则或阶段门。
- 三个 seed 只检验初始化稳定性，不是三段独立市场；固定存活池、静态行业与代理成交等既有限制仍然存在。

## 判决与下一步

按预注册停止线结束，不补 DyT 的 `alpha` 网格，不为 G1 追加 `lambda_g=0.5`，也不读取测试期寻找例外。若以后重开，应提出与本批不同、可单独归因的新机制，并重新登记协议；不能把 seed42 结果当作已确认先验。

## 证据与复现

- 阶段门：`outputs/b0_dyt_cs_adapter_v1/attempts/a004/gate.json`
- 最终验收：`outputs/b0_dyt_cs_adapter_v1/attempts/a004/report/complete.json`
- 三 seed 明细：`outputs/b0_dyt_cs_adapter_v1/attempts/a004/report/validation_metrics.csv`
- 配对汇总：`outputs/b0_dyt_cs_adapter_v1/attempts/a004/report/pair_summary.csv`
- 输入 manifest SHA256：`c761ea131be3c9ec510beda8de3ca2fd2eb11b17c5c26246067a7613293bafa0`
- jobs SHA256：`34a367943aea4d090b9893a48cf86794f90ac4c73d8e59bc1ba121a2a5ec4cd7`
- 完成报告记录的 preflight SHA256：`2da9eccd6de382963c8b7c101e649710f4c20d496fd763430b29148ec2610837`
- 完成报告记录的 gate SHA256：`83f3667c9e13c0d1bf6fb4c50a2c90ebb0e884cb4c612c50325cf14554366d2b`

原始训练、分数、锁、日志和权重仅保存在本机 `outputs/`，未做跨机器备份；本结果页保留核心数值、判决与哈希。

