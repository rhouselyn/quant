# P6 分组 FFN · AP-gated 补充臂运行交接

2026-12-01 20:07 Asia/Shanghai。状态：`waiting`。协议见 [research_20261201_grouped_ffn_ap_protocol.md](research_20261201_grouped_ffn_ap_protocol.md)。本页是带时间的运行快照，不是训练结果。

## 已冻结

- 批次：`outputs/grouped_ffn_ap_single_seed_v1`；输入清单395项。直接复用已通过桥接门的 `outputs/grouped_ffn_single_seed_v1/frozen_source`，没有修改父 a001 行业/GMM attempt。
- 唯一新增臂：`APGATE_FFN4_L4`，seed42、八轮、最后block替换4/384个FFN神经元。
- 在父批同一31维梯度签名上，PCA2解释方差29.63%/17.35%；AP preference=-87.6890，86轮收敛，原11簇 `[1,1,3,3,15,23,48,81,89,137,142]`。
- 七个规模≥10的主体簇保留；8只小簇股票均超过目标主体簇内Q95平方半径，和37只缺签名股票进入fallback。最终8路 `[81,48,142,23,89,137,15,45]`，无小于10的专家；相对原P6仅增加7,196参数。
- 半期共同完整股票450只：原AP ARI=-0.00785，门控后ARI=-0.00726；全580只含共同fallback时0.02388会被缺失机制抬高，不作稳定性证据。

用户给出的10簇规模没有在父批冻结签名上复现。本批不为了凑类别数继续调整preference；若需精确复现用户版本，需要580股票顺序的assignment或完整梯度预处理原件。

## 门与队列

同一冻结命令的一次性CPU预检已通过：完整P6 step-0输出一致、路由计数一致、参数增量7,196。集中worker的正式preflight receipt在20:07仍等待已有集中作业空档。

已发布：

1. `grouped_ffn_ap_a001_preflight`：依赖父批preflight done；
2. `grouped_ffn_ap_a001_train`：GPU，排在 `grouped_ffn_a001_gmm` 终态之后；
3. `grouped_ffn_ap_a001_report`：依赖本臂及父批综合report均done，最终统一比较父P6、行业、GMM和AP。

最终结果入口为 `outputs/grouped_ffn_ap_single_seed_v1/complete.json` 与 `report/metrics.csv`。当前没有验证或历史收益，不得按聚类规模或step-0门预判胜负。

## 2026-12-02 a002 恢复

13:33 Asia/Shanghai：父批外部资源排序哨兵因无关 DyT 恢复链失败而不会出现。按 [a002 恢复记录](research_20261202_grouped_ffn_queue_recovery.md)，AP 的冻结 manifest 复核通过；未启动的 `grouped_ffn_ap_a001_train/report` 已保留为被替代状态，新增 `grouped_ffn_ap_a002_train/report`。AP 训练保持排在新 GMM 和父批 report 后，当前尚未启动，也没有正式收益。

16:36最终更新：AP训练与综合报告均`done`、退出码0。AP验证与历史均退步，历史LS50主费年化17.92%对父P6 21.39%，逐周差−5.63bp且L8区间完全低于零；完整判决见 [research_20261202_grouped_ffn_results.md](research_20261202_grouped_ffn_results.md)。
