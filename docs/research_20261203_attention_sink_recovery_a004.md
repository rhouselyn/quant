# Attention-sink a004：补齐训练末端台账依赖并复用已完成seed42

日期：2026-12-03 Asia/Shanghai。有效attempt `attention-sink-a004`，替代a003执行器；科学方案完整继承[原协议](research_20261202_attention_sink_protocol.md)，保留[前次等待器修订](research_20261202_attention_sink_recovery_a003.md)。BASE、模型、损失、数据、三个seed、八轮、费用、选轮和晋级门均不变。

## 已核实的失败

a003 CPU/CUDA门均退出0。seed42在2026-12-02 17:16实际完成八轮；`training_state.pt.completed_epochs=8`、`metrics.json.status=validation_complete`、epoch1–8权重和resources均已原子提交。随后旧CLI的`log_trial()`读取批次`base_dev.yaml`时失败，该文件在准备阶段遗漏；退出1使seed43/44、历史评分和报告BLOCKED。不能把八轮已提交误说成整批完成，也不能重复训练seed42。

进一步静态核对发现报告调用的配对统计返回`mean_delta_bps`，而执行器读取`mean_bps`。a004显式适配此字段，仍沿用既有8周移动块、5000次抽样算法和单位，不改变统计结果或晋级阈值。

## 执行修订与复用门

- 准备阶段复制父BASE seed42配置到新attempt的`base_dev.yaml`，纳入manifest。CPU门调用真实`log_trial()`验证训练末端台账路径，同时核对全部候选数据路径和评分入口。
- seed42继续只读使用a003原run，配置、预处理、分布、完整状态、八轮权重、训练指标、resources进入a004输入manifest。新源的全部`src/quant_mvp/*.py`哈希必须与其训练identity逐文件完全一致，配置必须与新seed42候选一致，完整提交门和评分身份门通过后才复用。新验证分数与锁写入a004，不改旧run。
- seed43/44从头按原配置训练；seed42不增加优化器更新。CPU门额外检验配对统计返回字段和bp单位，报告仅读固定的三seed与原费用。
- 新作业前缀`attention_sink_a004_`，由现有中央worker调度，排在当前活跃GPU job之后；旧失败回执不覆盖。

## 恢复与完成

入口为`python scripts/run_attention_sink_experiment.py prepare`及`publish`，冻结cwd为`outputs/attention_sink_v1/attempts/a004/source`。三个验证锁全部齐备并冻结后才允许历史评分。最终必须核七job真实退出码、八轮完整状态、评分与锁哈希、16200条周账和报告门，不能仅以running或一次预检通过结束验收。模型结果仍待实验完成，baseline不变。
