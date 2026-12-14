# P6 单可学习 attention-sink 三 seed 对照协议

日期：2026-12-02 Asia/Shanghai。记录 ID：`attention-sink-v1`。状态：waiting。父实验为 [P6 Muon 与 Squared ReLU 五 seed](research_20261120_p6_muon_seeds_protocol.md)，方法来源核验见 [attention sink / vision register 证据](research_20261202_attention_sink_register_evidence.md)。批次根为 `outputs/attention_sink_v1`，当前冻结 attempt 为 `a002`。

修订：`a001` 的 CPU preflight 在任何训练前失败并终止，原因是错误要求零初始化 P6 均值头的第一次反传就给 encoder sink 非零梯度；当时所有后续 job 均被中央 worker 标为 `BLOCKED`。`a002` 保留旧 attempt、日志和回执，只把该门修正为先完成一次头部更新、再在第二步核对 sink 梯度；模型、数据、seed、预算、选轮和晋级门均未改变。

## 问题与唯一改动

检验在当前 P6 因果周序列注意力前增加 **1 个从头学习的 sink token**，是否相对同 seed 的 `P6_MUON_SQRELU` 改善概率预测与扣费后的股票选择。该 token 位于真实周 token 之前，后续周可因果地关注它；最终仍读取最后一个真实周 token，逐周输出不包含 sink。

候选臂 `SINK1` 只设置 `attention_sink_token: true`。其余模型、数据、损失、优化器、batch、八轮预算、选轮、费用和回放规则全部继承父 P6：四层、`d_model=128`、4 heads、lookback 40、Muon＋SquaredReLU、`faithful_mean_nll + 0.1 * within_group_pair`。每个模型只增加 128 个参数，输入序列由 40 增至 41。

## 对照、seed 与复用

比较 seed 42/43/44。BASE 复用 `outputs/p6_muon_seeds_v1/seed{seed}` 中已经完成的八轮权重、验证分数、选择锁和历史分数，不重训；SINK1 为三个新八轮训练。复用成立必须先通过冻结源的严格桥接：关闭 sink 时，旧源与候选源的参数、前向、损失、梯度及一次 HybridMuon 更新逐位一致；打开 sink 时除 `encoder.sink_token` 外的初始参数与 BASE 逐位一致。

冻结源码从 `outputs/optimizer_activation_v1/frozen_source` 复制，只应用本协议的 `model.py` 与 `financial_return.py` 两处 sink 接线，不吸收当前脏工作区中的 DyT、截面、行业池化或其它改动。BASE 复用身份、数据 snapshot、配置、预处理、checkpoint、锁和评分文件全部进入 attempt manifest。

## 数据、选择与历史边界

- 训练仍为 BQ_F0_r2，`fit_cutoff=2018-01-01`，原 939 个训练日索引和标签成熟规则不变。
- 完整验证为 2018–2020 共 153 周。每 seed、每腿按 10bp 净 Sharpe 选择单轮，平局取更早轮，再固定 best±1 三轮。
- 三个 SINK1 验证锁全部冻结并写入 `validation_locks.json` 后，才允许生成 2021-01-08 至 2026-10-23 的 297 周历史分数。
- 历史期已经被大量既有实验读取，只作探索诊断；不用于改 token 数、位置、初始化、轮数、门槛或 seed。

## 指标与晋级门

主表报告 L20、S10、LS50，单边 10bp＋年借券 8.35%，以及 30bp＋12% 压力档；逐 seed 报 CAGR、Sharpe、最大回撤、换手和逐年结果，另按共同日期对三个 seed 的周净收益取均值后做 8 周移动块 5,000 次配对区间。预测诊断使用固定 epoch 8 的 `val_nll` 与 `val_rank_ic`，避免用测试期或候选自己的最优轮回头挑指标。

只有同时满足以下验证门，结果才标记为“可提交用户讨论是否晋级”，不会自动替换 baseline：

1. 10bp LS50 的三 seed 共同日期平均周净收益差 `SINK1-BASE > 0`，且至少 2/3 seed 同方向；
2. 30bp LS50 的三 seed 共同日期平均周净收益差不为负；
3. 固定 epoch 8 的三 seed 平均 `val_nll` 不高于 BASE，且平均 `val_rank_ic` 不低于 BASE。

任一门失败即保留负结果并停止，不扩 seed45/46、不试 2/4 token、不改位置或学习率。即使全部通过，也必须先完整报告历史稳定性、成本和尾部，再由用户明确决定是否新建 baseline 登记；本批自身绝不修改 `combination_baseline.md`、baseline 配置或部署。

## 耐久执行与队列位置

attempt 拆为 CPU bridge、CUDA preflight、三个串行训练/验证锁、统一历史评分和 CPU 报告。所有 GPU job 使用中央 `outputs/research_worker_v1` 与共享 lease，训练每轮原子保存 `training_state.pt`，重启后只从完整轮恢复。CUDA preflight 和新训练排在已登记的 `grouped_ffn_ap_a001_report` 终态之后；这是资源顺序，不是科学依赖，前序失败不会被当作本实验通过。

登记时另有 `C:\Users\14815\Projects\quant-aris-lab\workspace\research-runs\bce-mechanism-20261202` 占用同一 GPU。runner 在分配 CUDA 前同时核对该队列终态与 `nvidia-smi` 空闲，不能只凭本项目 lease 文件启动。预计三次训练约 1.9 小时，含三 seed 验证/历史评分、preflight 和报告约 2.5–3.5 小时；实际以资源日志为准。

完成门为：所有 job 真实退出码 0、manifest 复核通过、三份八轮完整状态、三份验证锁先于历史评分、六个成员评分可读、报告账本/指标/配对表可复算、锁释放且无子进程。权重和 outputs 仅本机，尚未异地备份。

## 命令与产物

准备与发布：

```powershell
outputs\pretrained_longshort_v1\venv\Scripts\python.exe scripts\run_attention_sink_experiment.py prepare
outputs\pretrained_longshort_v1\venv\Scripts\python.exe scripts\run_attention_sink_experiment.py publish
```

冻结执行入口为 `outputs/attention_sink_v1/attempts/a002/source/scripts/run_attention_sink_experiment.py`。主要产物为 `preflight_cpu.json`、`preflight_cuda.json`、`runs/SINK1_s*/training_state.pt`、`validation_locks.json`、`history_complete.json`、`report/{weekly.parquet,metrics.csv,paired.csv,paired_shared_dates.csv,predictive_epoch8.csv,gate.json,complete.json}`。失败的 `a001` 保留在相邻 attempt 目录及中央 queue state 中。
