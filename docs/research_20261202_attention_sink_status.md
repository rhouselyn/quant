# P6 attention-sink 对照运行状态

最终更新（2026-12-03 13:53 Asia/Shanghai）：六组评分、a005双阶段报告及独立核验已完成。验证周均有正增量，NLL及RankIC退步，未晋级。下文为旧运行快照。[最终结果](research_20261203_attention_sink_results.md)

更新时间：2026-12-03 00:43 Asia/Shanghai。协议：[三 seed 对照与晋级门](research_20261202_attention_sink_protocol.md)；执行修订：[a003 等待条件恢复](research_20261202_attention_sink_recovery_a003.md)、[a004台账恢复](research_20261203_attention_sink_recovery_a004.md)。当前状态：**running，seed42训练/验证/锁全部完成，seed43正在第7/8轮，seed44排队**；baseline 未修改。

## 冻结与预检

- 有效 attempt：`outputs/attention_sink_v1/attempts/a004`，432项输入已冻结，七作业已发布，完整inbox依赖图通过。00:43再次复核manifest全部通过，SHA-256为`4bf89fd2561b02e6b743cd6a26416dab0f0df915ea6d6400e298e31a872f7b06`。
- a003 CPU/CUDA两门均已done。seed42于12月2日17:16完成8轮完整训练，却在旧CLI末端写台账时因缺`base_dev.yaml`退出1，后序全部BLOCKED；此后没有继续训练。
- a004准备阶段补齐并冻结`base_dev.yaml`，只读复用a003 seed42原run；CPU门新增真实log_trial调用、原训练source/config和全部checkpoint提交身份校验，补配对报告`mean_delta_bps`字段适配。a003原件及失败回执保留。
- a004 CPU/CUDA预检均真实退出0并done；台账调用、seed42旧源逐文件身份、评分入口与统计返回字段均通过。seed42验证8轮评分和153周选轮锁已done：L20为4/5/6，S10为2/3/4。seed43日志已推进到第7/8轮batch40/49；epoch1–6已完整提交，seed44尚未启动。历史和最终报告尚无产物。
- `attention_sink_a002_preflight_cpu` 已由中央 worker 真实执行并 `done`：关闭 sink 的旧/新冻结源在参数、输出、损失、梯度和一次 HybridMuon 更新逐位一致；候选只增加 128 个参数，共享初始化逐位一致，零初始化预测头完成一次更新后的第二步 sink 梯度有限且非零。
- `a001` 在任何训练前因错误的首步 sink 梯度断言失败；其余 job 已被标为 `BLOCKED`。旧 attempt、日志和回执保留，没有原地改写。
- 16:36 的 a002 CUDA job 实际在空等：外部状态为 `complete`、设备 446MiB/0%，而等待器漏认 `complete`。已只终止该空等 runner，worker 收集退出码15、释放 lease，旧消费者 BLOCKED。新 a003 修正终态兼容并通过11项回归，CPU/CUDA门将重新执行。

## 已发布作业

| 顺序 | job | 资源 | 当前状态 |
| --- | --- | --- | --- |
| 1 | `attention_sink_a004_preflight_cpu` | CPU | done |
| 2 | `attention_sink_a004_preflight_cuda` | GPU | done |
| 3 | `attention_sink_a004_train_42` | GPU | done；复用已完成八轮，补完评分/锁 |
| 4 | `attention_sink_a004_train_43` | GPU | running；第7/8轮 |
| 5 | `attention_sink_a004_train_44` | GPU | queued |
| 6 | `attention_sink_a004_history` | GPU | queued；三份验证锁齐备后才会运行 |
| 7 | `attention_sink_a004_report` | CPU | queued |

CUDA preflight 显式 `order_after=grouped_ffn_ap_a002_report`，该前序实际已done。a004在既有P6输入作业完成后已由同一worker接续；当前GPU持有者为`attention-sink-a004`的seed43真实训练进程。

## 下一动作与完成定义

接下来先完成seed43训练/验证锁，再训练seed44并锁定。三锁全部冻结才生成历史分数，最终报告按协议验证NLL、RankIC、10/30bp LS50门。任何门的通过都只写`promotion_eligible_for_user_review`，不会改baseline；是否晋级必须另由用户确认。00:43时只能确认执行恢复和上述进度，整批仍未完成，尚无晋级结论。

实时状态以 `outputs/research_worker_v1/queue/state/attention_sink_a004_*.json`、worker heartbeat、日志、GPU 进程和 attempt 产物交叉核对。本页是带时间快照，不代替实时检查。
