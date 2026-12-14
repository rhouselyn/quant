# P6 截面 Transformer 行业内/跨行业增量协议

状态：queued。登记：2026-12-01 Asia/Shanghai。父对照：[DyT与截面首轮](research_20261201_dyt_cs_protocol.md)；文献边界：[行业中性一手证据](research_20261201_sector_neutrality_evidence.md)。用户明确授权执行。本批不修改父批及已排队的 DyT/sign-magnitude 批，按先来顺序在 `dyt_cs_followup_v1` 释放 GPU 后运行。

## 假设与分解

父批将截面残差 `r_i` 全部放入个股项后做行业内中心化，相当于只保留行业内分量。令

\[
r_g=\frac1{n_g}\sum_{i\in g}r_i,\qquad
r_m=\frac{\sum_g n_gr_g}{\sum_g n_g},
\]

\[
r_i^W=r_i-r_{g(i)},\qquad r_i^G=r_{g(i)}-r_m.
\]

本批固定 `lambda_w=1`、不引入公共市场分量，比较

\[
\mu_i=\mu_i^{base}+r_i^W+\lambda_g r_i^G,
\qquad \lambda_g\in\{0,0.5,1\}.
\]

`lambda_g=1` 在当周股票排名上与完整 `r_i` 等价，只相差公共常数 `r_m`；NLL 上不等价。`r^G` 按股票数加权全市场和为零，避免把新行业残差混入市场项。原 P6 市场头、行业头、个股头和风险路径全部保留；新增 `r^G` 是对原行业预测的残差修正。

## 训练臂与复用

固定 LayerNorm、1层 d128/4头/FFN256 ENTMAX15、raw scalar、Muon＋SquaredReLU、faithful mean NLL、行业内 pair 权重0.1、seed42/43/44、每臂八轮。

| 臂 | lambda_g | 训练 |
| --- | ---: | --- |
| ENTMAX15_G0 | 0 | 精确复用父批 ENTMAX15 |
| ENTMAX15_G05 | 0.5 | 新训3 seed |
| ENTMAX15_G1 | 1 | 新训3 seed |

只新增6次训练。G0 新实现必须与父批在共享参数、共享输出、损失、梯度和一次 HybridMuon 更新上零容差一致；诊断列增加不算模型输出语义变化。

## 选择、评分与诊断

沿用完整153周验证：每 seed 多空分别按10bp净 Sharpe 选单轮，平局取早，取 best±1 三轮；全部6个新锁冻结后才评分已读历史。主费用10bp＋年借券8.35%，压力30bp＋12%；L20、S10、LS50同原执行规则。

主比较：G05−G0、G1−G0、G1−G05，报告逐 seed、共同日期平均、8周移动块区间、固定epoch8验证和各自锁定选择。模型额外导出未经 `lambda_g` 缩放的 `cs_within_log`、`cs_industry_log`。用 G1 锁定轮次零训练构造 within-only 与 industry-only TopK 周账，报告两分量 Sharpe、相关和 `SR_G/SR_W <= rho` 诊断。

该 Sharpe 条件在本项目的离散 TopK 分量组合上不具论文中的精确加法前提，因此只作机制诊断，不作为自动选臂规则；实际判决仍看预注册主组合配对结果。纯多、纯空、多空、换手和费用压力分别报告。

## 停止线与限制

若 G05/G1 相对 G0 的三 seed 周净差均值均不为正或不足2/3同向，则保持 G0，不扩行业门控。若 G1 有值而 G05 更稳，可把固定收缩作为候选，但不根据已读历史回头选档。本批不加入 DyT、sign-magnitude、MultiMax、hard top-p、第二层、可学习 lambda 或完全移除原行业头。

历史2021+已暴露，只作探索性复检。固定存活池、回溯行业、代理成交和假设券费限制继承父批。

## 产物

输出：`outputs/dyt_cs_industry_v1`。入口：`scripts/run_dyt_cs_industry.py`；CUDA与G0桥接：`scripts/check_dyt_cs_industry.py`；报告：`scripts/report_dyt_cs_industry.py`。只有退出码、state、锁、分数和 `report/complete.json` 一致时才可写 complete。
