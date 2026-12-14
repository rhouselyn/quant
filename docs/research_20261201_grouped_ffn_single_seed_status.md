# P6 固定路由分组 FFN 单 seed · 运行交接

2026-12-01 19:13 Asia/Shanghai。状态：`waiting`。协议见 [research_20261201_grouped_ffn_single_seed_protocol.md](research_20261201_grouped_ffn_single_seed_protocol.md)。本页是带时间的运行快照，不代表训练结果。

## 已完成

- 冻结源码：`outputs/grouped_ffn_single_seed_v1/frozen_source`；输入清单冻结 387 项。实现为最后一个 Transformer block 的真实 `380 shared + 4 routed` FFN 拆分，不是 rank-4/LoRA 叠加。
- CPU 桥接门已由集中 worker 完成，状态 `grouped_ffn_a001_preflight=done`：step-0 全模型输出、共享梯度、分组梯度求和、严格 checkpoint 回读、Muon 矩阵路由通过。另做了 activation checkpointing + 完整金融损失 backward + HybridMuon 单步检查。
- GMM 分组已冻结：训练期 142,943 行、543 只有完整签名的股票、31 维。无约束 BIC 选 K=15 且最小组为 1；最小拟合组 20 的预注册约束下选 K=3，拟合组 195/45/303，缺签名 37 只为 OTHER，最终四路。与申万行业 ARI=0.00625、AMI=0.03050。
- 实验树、INDEX 与台账已登记；结构化实验树重新渲染并通过 `--check`（206 nodes / 347 links）。

## 已发布作业

集中队列 `outputs/research_worker_v1` 中：

1. `grouped_ffn_a001_preflight`：done。
2. `grouped_ffn_a001_industry`：GPU，等待 `outputs/dyt_cs_soft_industry_v1/report/complete.json`。
3. `grouped_ffn_a001_gmm`：GPU，排在行业臂终态之后。
4. `grouped_ffn_a001_report`：CPU，仅在两臂都 done 后运行。

19:13 核对时，原恢复链仍在 `dyt_cs_followup_v1` 的 `DYT_SELF seed43` 验证阶段，随后还有已登记的 follow-up、industry 与 soft-industry 作业。本批没有抢锁或启动第二个等待 supervisor。

## 结果与恢复边界

当前没有行业臂或 GMM 臂的验证/历史收益，不能把分组相似度或 CPU 门写成训练胜负。最终结果入口将是 `outputs/grouped_ffn_single_seed_v1/complete.json` 与 `report/metrics.csv`；只有该 marker、两臂状态及命令 receipt 同时通过后才能写结果页。

若系统/会话中断，无需重发作业。集中 worker 会核对冻结 manifest；训练命令看到完整 `training_state.pt` 时从已提交 epoch 恢复。失败修订必须使用新 attempt/job ID，不覆盖 a001。

## 2026-12-02 a002 恢复

13:33 Asia/Shanghai：原 DyT→industry→soft-industry 链在全部 DyT 训练后因说明文档哈希变化停止，没有生成仅用于资源排序的 soft-industry marker。本批不依赖该链的数据或模型；冻结源码、配置、数据和三条训练 input manifest 重新核验通过，三条 arm 输出均不存在。按 [a002 恢复记录](research_20261202_grouped_ffn_queue_recovery.md)发布新 ID，并把从未进入命令执行的旧消费者保留为 `BLOCKED/superseded_by`，防止未来重复训练。

当前 `grouped_ffn_a002_industry=running`，由集中 worker 持有 `grouped-ffn-a002` GPU lease；实际 CUDA 子进程、29组 Muon 矩阵路由和100% GPU利用率已观察到。后续自动串行执行 `grouped_ffn_a002_gmm → grouped_ffn_a002_report → grouped_ffn_ap_a002_train → grouped_ffn_ap_a002_report`。此处仍没有收益结论。

16:36最终更新：父批industry、GMM与report及AP train/report全部`done`、退出码0。完整结果与不晋级判决见 [research_20261202_grouped_ffn_results.md](research_20261202_grouped_ffn_results.md)；本页前述waiting/running内容保留为带时间的运行快照。
