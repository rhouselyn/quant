# P6 DyT、稀疏截面与显式符号增量协议

状态：queued。登记：2026-12-01 Asia/Shanghai。父批次：[DyT/截面首轮](research_20261201_dyt_cs_protocol.md)。本批由用户在父批仍运行时明确授权排到同一 GPU 后；这是对父批“不得自动扩展”的显式覆盖，不修改父批源码、锁或产物。登记时已有 `pretrained_old_bce128_v1` 等待同一 GPU，因此保持先来顺序：父批释放后先让既有等待者运行，本批随后接锁，避免抢占也避免 GPU 空档。

## 问题与已有依据

父批 seed42 的验证期选择结果只作启动依据、不是效果结论：DYT_LN 相对 BASE 的 L20/S10 Sharpe 为 0.72/0.54 对 0.69/0.47；ENTMAX15 相对 SELF 为 0.79/0.44 对 0.72/0.38；普通 SOFTMAX 为 0.71/0.30。三 seed 尚未完成，不能据此宣布胜出，但 DyT 与稀疏截面均已有一个配对 seed 的继续训练信号。

本批不依赖父批最终赢家。它补齐两个正交因素的交互，并检验用户提出的显式符号参数化：

| 新臂 | 单股票归一化 | 截面映射 | 截面输出 |
| --- | --- | --- | --- |
| DYT_SELF | DyT | 逐股票同容量 MLP | raw scalar |
| DYT_ENTMAX15 | DyT | entmax-1.5 | raw scalar |
| ENTMAX15_SIGNMAG | LayerNorm | entmax-1.5 | tanh(direction) × softplus(magnitude) |
| DYT_ENTMAX15_SIGNMAG | DyT | entmax-1.5 | tanh(direction) × softplus(magnitude) |

复用父批 LN+SELF、LN+ENTMAX15、DYT_LN 和 BASE 的各 seed 锁与分数。这样可分别比较 DyT 在 SELF/ENTMAX 下的边际作用、截面信息在 DyT 下相对 SELF 的作用、显式符号在 LN/DyT 下的作用，以及最终 bundle。sign-magnitude 只改变末端 128→1 为 128→2，注意力、行业中心化和风险路径不变。

## 固定训练与模型

seed42/43/44；每臂八轮；四个新臂共12次训练。继承 P6 Muon＋SquaredReLU、faithful mean NLL、行业内 pair 权重0.1、训练快照、预处理、batch及学习率。截面层仍为1层、d128、4头、FFN256、dropout0.1、date chunk4，无股票槽位位置编码。

截面输出为：

\[
r_i=\gamma\,\tanh(u_i)\,\operatorname{softplus}(v_i)
\]

其中 \((u_i,v_i)=W(h_i-z_i)+b\)，再加入个股项并做行业内中心化。它显式区分方向和正幅度，但不改变最终收益均值可正可负的语义。ENTMAX15 已提供依 logits 决定的精确零支持；本批不再加入 hard top-p。

## 选择、评分与比较

沿用父批完整153周验证：每 seed 多空分别按10bp净 Sharpe 选单轮，平局取早，取 best±1 三轮；全部12个新锁冻结后才评分已读历史。主费用10bp＋年借券8.35%，压力30bp＋12%；L20、S10、LS50同原执行规则。

主要配对：DYT_SELF−SELF；DYT_ENTMAX15−ENTMAX15；DYT_ENTMAX15−DYT_SELF；ENTMAX15_SIGNMAG−ENTMAX15；DYT_ENTMAX15_SIGNMAG−DYT_ENTMAX15；DYT_ENTMAX15_SIGNMAG−ENTMAX15_SIGNMAG。报告逐 seed、共同日期均值、8周移动块区间、固定 epoch8 验证及各自锁定选择；不同 seed 不是独立市场样本。

## 停止线与明确不做

本批完成后不自动扩展层数、Q/K DyT、MultiMax、hard top-p、行业 pooling 或完全移除行业结构。若 sign-magnitude 相对 raw 在三 seed 周净差均值不为正或不足2/3同向，停止该参数化；若 DYT_ENTMAX15 相对 ENTMAX15/DYT_SELF 均无增量，不因 bundle 的单一历史点估计继续扩展。

历史2021+已暴露，所有历史结果只作探索性复检，不能恢复为独立样本外证据。固定存活池、回溯行业、代理成交和假设券费限制继承父批。

## 产物与恢复

输出：`outputs/dyt_cs_followup_v1`。入口：`scripts/run_dyt_cs_followup.py`；CUDA排队后自检：`scripts/check_dyt_cs_followup.py`；报告：`scripts/report_dyt_cs_followup.py`。新批使用独立冻结源码、输入 manifest、父对照 manifest、rule lock、validation locks、state、完整训练恢复点和全局 `outputs/dataset_v2/gpu.lock`。只有退出码、state 和 `report/complete.json` 一致时才可写 complete。
