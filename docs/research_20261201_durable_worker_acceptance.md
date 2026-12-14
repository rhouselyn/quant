# 集中耐久worker首轮验收

2026-12-01 Asia/Shanghai。用于多视图桥接批，遵守[耐久执行政策](durable_execution_policy.md)。本轮没有迁移或中断原行业/soft-pool训练；新任务以其状态作为资源先后，不消费其研究产物。

## 已通过的门

- 系统宿主：Windows计划任务`QuantResearchWorker`，当前用户Interactive/Limited，独立于Codex交互进程；登录触发＋每分钟唤醒，已有实例IgnoreNew，另配异常重启设置，无执行时限。计划任务直接启动冻结host_a001中的worker和原集中队列助手。登录会话退出后的行为尚未实测，不宣称硬件或OS永不停止。
- 真正的宿主恢复试验：空闲worker PID22100被有意终止，没有人工Start恢复；系统在下一次唤醒重建PID10560，约2.14秒，heartbeat继续。旧lease归档，进程启动时间不同，未错误复用PID。另一个由系统worker执行的CPU探针真实退出0、输出环境为既有venv和Chronos2.3.2。
- CPU测试：模型16项、管线3项、集中worker8项、旧队列6项，共33项通过。含连续/中断训练权重与轨迹恒等、step0残差回退、mask实例统计、worker中断后活跃子进程接管且只启动一次、失败消费者BLOCKED、无关任务继续、资源先后允许failed但不消费产物、旧GPU锁不碰、PID复用/live子进程/未知stale GPU锁保护。
- 锁/心跳：worker与GPU分别持有lease，含PID、create_time、attempt、子进程和heartbeat；读取大manifest与执行命令时均持续更新。新GPU锁依共享锁和显式资源顺序排他；旧/不明锁不自动删除，stale GPU锁需核实进程树及CUDA信息。系统常驻CUDA服务不被当作必须关闭的研究任务。
- 真执行闭环：每个job固定源码/数据/环境manifest、冻结cwd；单独命令receipt记录真实退出码，完成还检查产物与进程退出。训练每步原子提交完整状态，编码逐块提交。不是每批一个常驻supervisor，也不把一枚complete marker单独当成系统验收。

## 首轮实际故障也通过状态机隔离

多视图a001冻结代码的字符串ROOT替换破坏字面量，在首preflight失败，剩余真实消费者全部BLOCKED，没有误训练/评分。a002进一步在入队前导入门发现旧回放runpy的相对动态代码依赖，不发布作业。a003以独立attempt冻结三枚依赖和AST路径绑定，compile/真实导入及训练恢复门通过。旧attempt和日志保留，没改父manifest追哈希，没清原GPU锁来强行推进。

## 证据及使用方式

本机：`outputs/research_worker_v1/host_restart_probe.json`、`host_execution_probe.json`、`scheduled_task.xml`、`host_a001/manifest.json`、`queue/lease_history`、`queue/state`和`queue/commands`。当前多视图以`outputs/multiview_bridge_v1/current_attempt.json`选择a003，旧根jobs.json是a001原件，不能当当前状态。

新job只向集中inbox发布，不另起等待器。`needs_states`只接受done；`order_after`/`order_after_paths`只管先后。failed修订用新attempt/job ID，原终态保留；恢复需先核对真实进程、receipt和checkpoint。周期唤醒时已有实例按IgnoreNew，不能只看某一次计划任务LastTaskResult判进程死亡，应核对heartbeat与创建时间。

还未完成的系统级证明：登录用户退出/系统重启恢复、硬盘突然断电，以及真实GPU训练时强杀宿主后的同设备完整数值恢复。这些不通过虚构绿色状态补齐；本批已具备CPU等价恢复、真实活跃命令接管与系统宿主自动重建的证据。GPU实际前反向门在取得资源后独立执行。
