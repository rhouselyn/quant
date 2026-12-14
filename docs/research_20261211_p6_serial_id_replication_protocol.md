# P6 串行分半 FFN 首步恒等的配对复验

2026-12-11，北京时间。执行编号 `p6_dec_design_v1/width/a002_serial_id`，继承[五题协议](research_20261210_p6_dec_queue_protocol.md)的本机 CUDA 版本。第五题的首步恒等臂 SERIAL_ID 在已读 seed42 验证的直接 S10 相对父臂提升 13.72/14.86 bp（主费/压力费），双激活 SERIAL 提升 5.03/4.89 bp，两者均通过各自的首轮 S10 门。此次新增 seed43、44，每个种子各训练一次 SERIAL_ID，验其增量是否在相同随机初始化下重现。两种子使用的市场周完全重合。

结构保留外宽 128，串行内部 192→192，首步只作仿射，第二步平方 ReLU，拼接后返回外宽。对照 A 是同 seed 的父 P6 Muon/SqReLU；机制对照是同 seed、相同参数数量的双激活 SERIAL，仅第一步激活不同。复用两份父控制、原 seed42 与已在运行或等待的 SERIAL 对照。保留原型代码、Muon 路由、CPU/CUDA 预检及本机设备。训练基于 `BQ_F0_r2` 的 779 个监督锚，拟合截至 2018-01-01，仅消费截止前成熟标签；每种子 batch 16、8 轮。按原推理可用池在已曝光的 2018–2020 年全体 153 周验证。历史与新周均不参与本批。

分别在 L20、S10、LS50 按原意向资本分母（前两者各满预算，后者各腿一半）核对主费 10 bp＋年借券 8.35%、压力费 30 bp＋年借券 12%。并列各臂独立选锁、共用父 A 选轮窗口和相同第八轮。每个 seed 的主效应为同周 SERIAL_ID 减 A；激活效应为 SERIAL_ID 减 SERIAL。按连续 8 周移动块、5,000 次、随机数种子 42 给两项周均差各自的区间，MDD 在完整时间顺序上计算。

沿[原候选判定](research_20261210_p6_dec_queue_protocol.md)记录三 seed 的两费 S10 锁窗差均值及符号：每档平均增量大于零且每档至少 2/3 seed 为正。把相同符号门另用于机制对照，单独报告；已读 seed42 的大小与 seed43/44 分列。达到门也仅作探索证据。本批止于两次新训练及配对报告，不自动增加其他种子或历史回放。

执行入口 `python -B scripts/p6_serial_id_replication.py publish` 冻结协议、配置、来源哈希与环境。每个种子由本机集中 worker 执行训练→评分→选轮→对 A 的比较，最终报告显式依赖两组 SERIAL_ID 比较和旧队列的同 seed SERIAL 比较。CPU/CUDA 合格状态及 seed42 收据为前置条件。GPU 由同一 worker 租约串行调度，训练每轮原子提交完整状态；评分、选轮和报告沿原幂等发布规约。父臂历时约每臂 38 分钟，实际随设备占用与性能而变。冻结登记见[作业表](../outputs/p6_dec_design_v1/width/a002_serial_id/jobs.json)，输出目录 `outputs/p6_dec_design_v1/width/a002_serial_id`。
