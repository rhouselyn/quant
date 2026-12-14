# P6 梯度行业族与固定路由 FFN 容量对照运行状态

日期/时区：2026-12-02 18:47 Asia/Shanghai。状态：complete。协议：[梯度行业族与固定路由 FFN 容量对照](research_20261202_industry_cluster_moe_protocol.md)；最终判决：[完整结果](research_20261202_industry_cluster_moe_results.md)。

## 有效执行

有效 attempt 为 `industry_cluster_moe_v1/a002`。CPU preflight、CUDA preflight、`IC2_FFN4_L4`、`IC2_FFN64_L4`、`IC2_FFN384_L4` 和报告共六个集中 worker job 均为 `done`、退出码 0、无缺失输出；三条训练各完成八轮，最终 `complete.json` 可读。CUDA 的 4/64/384 初始输出最大误差为 `1.19e-7/2.98e-7/2.38e-7`，梯度均有限。

## 最终结果

行业梯度签名的 Ward 聚类锁定 K2：21/8 个行业、420/160 只股票，silhouette `.234336`，2010–2013 对 2014–2017 的 ARI `.206535`，说明分组跨期不稳定。

LS50、10bp 交易费、8.35% 年借券费下，验证/历史年化依次为：父 P6 `15.13%/21.39%`，FFN4 `16.77%/20.77%`，FFN64 `14.86%/20.14%`，完整 FFN MoE `13.12%/12.45%`。历史最大回撤为 `13.90%/13.31%/15.77%/19.91%`；完整 MoE 在 30bp 压力费下历史年化 `−5.01%`、回撤 `41.41%`。

结论是整层 FFN 固定专家工程可行，但没有收益支持；4 个专属神经元不是本轮瓶颈，容量增大反而退步。相同宽度 4 下，K2 聚合也未优于旧 29 行业分组。baseline 不改，不继续完整 Transformer block、多层 MoE 或多 seed 晋级。

## 失败与边界

`outputs/industry_cluster_moe_v1_attempt_a000_failed` 和 `...a001_failed` 均在发布训练前停止，分别是冻结 ARI 常量抄写错误和队列 API 层级错误，没有训练或评分，不进入科学结果。2021+ 历史已经暴露，本批为单 seed 探索；固定幸存股池和回溯行业限制不变。

版本化验收见 [acceptance.json](evidence/20261202_industry_cluster_moe/acceptance.json)。本机原件位于 `outputs/industry_cluster_moe_v1/`，未形成独立异机备份。
