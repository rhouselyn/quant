# P6 DyT与全截面首轮运行交接

2026-12-01 00:25 Asia/Shanghai，running。[冻结协议](research_20261201_dyt_cs_protocol.md) · [设计提案](research_20261130_dyt_cross_sectional_transformer_proposal.md)。

已实现并启动12个八轮新训练：seed42–44，各DYT_LN/SELF/SOFTMAX/ENTMAX15；BASE复用各seed当前P6 Muon SquaredReLU。后台supervisor PID39392，首个DYT_LN seed42已进入epoch1、日志推进到batch25/49，GPU100%约2866MiB。以上是带时间快照，实时查state/log/PID和产物。

验收：`python -m pytest tests/test_cross_section.py tests/test_financial_return.py -q`，29 passed。完整128维四层P6桥接与原冻结源参数、输出、NLL+pair、梯度、一次HybridMuon更新逐项零容差相同；四个候选真实580股CUDA前向/反向均finite。DYT参数756155（11 DyT）；SELF888626；softmax/entmax888754。[preflight证据](../outputs/dyt_cs_v1/preflight.json)。

修正形状细节：Q/K RMSNorm调用在转置之前，实际为`[C,40,4,32]`，转置后attention为`[C,4,40,32]`；均为channels-last32，DyT广播结论不变。单股LN仍只作用最后一维128。

原始文件仅本机：[state](../outputs/dyt_cs_v1/state.json) · [stdout](../outputs/dyt_cs_v1/supervisor.stdout.log) · [stderr](../outputs/dyt_cs_v1/supervisor.stderr.log) · [冻结输入与源码](../outputs/dyt_cs_v1/input_manifest.json) · [规则锁](../outputs/dyt_cs_v1/rule_lock.json)。每轮checkpoint及完整training_state在`outputs/dyt_cs_v1/runs`。

入口`python scripts/run_dyt_cs.py --run`，先确认原PID已退出、无活跃子进程，再检查本批supervisor.lock及共享GPU锁，不能重复启动。新manifest于训练前冻结；纯prepare阶段旧manifest保留为`input_manifest.preflight_v0.json`，未进入训练，当前有效文件为`input_manifest.json`。

预计全批8–10小时。尚未完成新臂八轮或历史评分，暂无效果结论。队列先锁全部新验证选择，再导出历史，自动生成回放表和results页。未自动扩层数、符号头、Q/K DyT或top-p；最终报告和实验树complete须在退出码与产物一致后核对。
