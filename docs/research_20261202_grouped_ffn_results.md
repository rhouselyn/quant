# P6 固定路由分组 FFN 单 seed 结果

日期/时区：2026-12-02 Asia/Shanghai。状态：complete。父协议：[固定路由分组 FFN](research_20261201_grouped_ffn_single_seed_protocol.md)；AP补充：[Affinity Propagation 门控](research_20261201_grouped_ffn_ap_protocol.md)；执行恢复：[a002](research_20261202_grouped_ffn_queue_recovery.md)。

## 结论

最后一层替换4/384个FFN神经元的固定路由结构可以稳定训练，但三种分组没有建立可晋级的稳健收益：

- **行业分组是三者中最好，但只算单 seed 弱信号。** 验证 LS50 主费年化由15.13%升至17.30%，历史由21.39%升至21.89%；然而历史 Sharpe 1.567降至1.558、最大回撤13.90%升至14.71%，候选对父模型仅+0.89bp/周，8周分块区间 `[-8.05,+6.12]`。年度差异三正三负，去掉绝对差最大的2024后剩余均值为−2.36bp/周，不能据此替换父P6。
- **GMM+BIC没有收益增量。** 验证优于父模型，但历史年化20.52%，低0.88个百分点；Sharpe降0.087。最大回撤改善1.64个百分点，但这不是本轮预注册的收益胜出，且逐周区间跨零。
- **AP-gated应否决。** 验证和历史均退步；历史年化17.92%，比父模型低3.48个百分点，逐周差−5.63bp，8周分块区间 `[-13.89,-0.73]` 完全低于零。30bp压力费下净年化为−0.58%。这与其半期ARI近零的结构不稳定诊断一致。

因此当前baseline不改，不从已读历史反向调AP preference、距离门、GMM K、替换神经元数或层数；按协议停止在单 seed 可行性检验，不扩多 seed。

## 主结果

固定 seed42、2018–2020验证153周、2021+历史297周；LS50、10bp交易费、8.35%年借券费、无缺失惩罚，均为完整日历口径。

| 模型 | 验证年化 | 验证Sharpe | 验证MDD | 历史年化 | 历史Sharpe | 历史MDD | 历史周换手 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 父P6 | 15.13% | 1.243 | 17.96% | 21.39% | 1.567 | 13.90% | 168.97% |
| 行业29组 | **17.30%** | **1.401** | **14.74%** | **21.89%** | 1.558 | 14.71% | **166.27%** |
| GMM-BIC四路 | 16.86% | 1.362 | 16.18% | 20.52% | 1.480 | **12.26%** | 168.39% |
| AP门控八路 | 13.72% | 1.134 | 18.18% | 17.92% | 1.319 | 14.73% | 166.60% |

候选对同seed父P6的逐周净收益配对复算：

| 候选 | 验证年化差 | 验证bp/周［L8 95%区间］ | 历史年化差 | 历史bp/周［L8 95%区间］ | 历史MDD差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 行业29组 | +2.17pp | +3.65 `[-7.31,+8.95]` | +0.49pp | +0.89 `[-8.05,+6.12]` | +0.81pp |
| GMM-BIC四路 | +1.73pp | +2.94 `[-0.02,+8.10]` | −0.88pp | −1.34 `[-5.61,+1.88]` | −1.64pp |
| AP门控八路 | −1.41pp | −2.39 `[-9.73,+1.81]` | −3.48pp | −5.63 `[-13.89,−0.73]` | +0.83pp |

30bp压力交易费的历史年化依次为：父P6 2.11%、行业2.81%、GMM 1.43%、AP −0.58%。行业相对父模型仍仅+1.44bp/周，L8区间 `[-7.50,+6.71]`，且最大回撤高2.61个百分点。

## 训练与选轮

三条候选均完成八轮训练。行业和GMM的多头best为epoch5、空头best为epoch3；AP多头best为epoch6、空头best为epoch3。分别固定best±1连续三轮；锁、checkpoint、验证和历史分数均由完整marker绑定。

## 验收与偏差

五个a002队列作业均为`done`、真实退出码0、三条arm JSON和两份根`complete.json`可读，日志已停止写入，GPU lease已交给后续attention-sink任务。父批和AP指标表大小分别为54,999和73,366字节；此处“完整”指报告字段与费用情景齐备，不是声称有数万行指标。

自动生成的`paired.csv`实际只包含各模型`LS50 vs LONG_CASH`，没有实现报告文字所称的候选对父模型配对。为避免用错误对照作判决，新增独立只读验收 [audit_grouped_ffn_results.py](../scripts/audit_grouped_ffn_results.py)，直接从36,000行周账按日期匹配候选与父P6，并用项目标准NW统计及8周分块bootstrap重算；结果写入`candidate_vs_parent.csv/json`。自动原表保留，不覆盖。

## 证据与复现

- 父批完成标记：`outputs/grouped_ffn_single_seed_v1/complete.json`，SHA256 `7273dd7bbfa48723bab847464418ad9b7af8e5499ae67a5e2fad6339dea0278b`。
- AP综合完成标记：`outputs/grouped_ffn_ap_single_seed_v1/complete.json`，SHA256 `beabfe436f1a902c47e08933d84c5609ee8fe991d6b12ca0173d13339c19125e`。
- 完整指标：`outputs/grouped_ffn_ap_single_seed_v1/report/metrics.csv`，SHA256 `8bcbda458274fd833354d1a28bddb1429381db4fd04bcab27a6badf31e80d793`。
- 独立候选对父表：`outputs/grouped_ffn_ap_single_seed_v1/report/candidate_vs_parent.csv`，SHA256 `09384933acce71252d48e3ef11541ada1b9e2814c66943803065aa492f98334a`。
- 独立验收JSON：`outputs/grouped_ffn_ap_single_seed_v1/report/candidate_vs_parent.json`，SHA256 `a3454feeab4ad4622350911d7520fa6f12bcc6f1643bb7e0331532993b48adeb`。

这些输出仅在本机`outputs/`保存，未形成独立异机备份。历史为已读研究代理，固定Q1幸存股池，券源、真实涨跌停和受阻退出成交仍不完整；单seed结果不能解释为论文定理的凸优化保证或长期稳定的MoE专家发现。
