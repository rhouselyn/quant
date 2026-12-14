# P6 五种子单腿对照的 SCCNet 执行登记

2026-12-12，北京时间。批次 `p6_transfer_v1/a001`。[冻结研究协议](research_20261212_p6_transfer_protocol.md) · [全批 17 项作业依赖](../outputs/p6_transfer_v1/a001/plan.json) · [最新已分配的作业号](../outputs/p6_transfer_v1/monitor/jobs-live.json)

十个补训任务分别是 T2 seed43–46、F432 seed43–46、SERIAL_ID seed45–46。T2 seed42 复用上次研究的 BW 版本，F432 seed42 与 SERIAL_ID seed42–44 复用本机版本。三类各自检查硬件、数值有限性和断点恢复；逐成员保存验证锁、历史分数与两档费用独立组合周账。三个 CPU 回放分别接同模型全部五个成员，各自重建只换一条腿的正式账户。最后一个汇总作业依赖三个 CPU 回放。

| 首批作业 | Slurm 作业号 |
|---|---|
| T2、F432、SERIAL_ID 设备预检 | 1405443、1405444、1405445 |
| T2 seed43、44、45、46 | 1405448、1405449、1405450、1405451 |
| F432 seed43、44、45 | 1405452、1405453、1405454 |

01:05 核对时，华中一区 `hx1hdtest` 账户已有十个在队作业，达到平台同时提交上限。三个设备预检等待优先级，七个成员等待各自预检成功。当时调度器给出的预估启动时间为当日 18:46，北京时间，可能因回填变化。超算登录节点已实测本批提交器独立接续，首次定时任务执行后登记了下一次检查。名额释放后自动递交余下三项训练、三项账户回放和总报告。Windows 静默任务可补交，两个提交器共用同一把锁和逐作业收据。[超算接续实测](../outputs/p6_transfer_v1/admission/at-first-observations.txt) · [调度状态](../outputs/p6_transfer_v1/admission/state.json)

正式混合基准固定 B0 多、P6 线性空及旧方向。另报 11 月 P6 双腿线性精排原组合。五个原线性精排头的原始股票名次、153 周验证和 295 周历史双费逐周净收益、毛收益、换手、交易费、借券费、多空敞口已复现，容差 1e−12。最终比较按账户实际换仓结算，含两段、两费、六个单腿替换及独立五种子汇总。汇总完成并验收后，本机回传程序生成 `outputs/p6_transfer_v1/a001/report/结果.md` 与 `docs/research_20261212_p6_transfer_results.md`。[原账户验收](../outputs/p6_transfer_v1/a001/book_results/parent_audit/complete.json) · [回传状态](../outputs/p6_transfer_v1/delivery/state.json)

Slurm 在作业退出时释放 BW 卡。腾讯云按作业身份记录终态，批次专属监控完成后自动退出。腾讯云主机同时承载其他服务。独立的本批监控已核实首批十个作业的 ID 和名称。[腾讯云观测](../outputs/p6_transfer_v1/monitor/monitor-latest.json) · [监控登记](../outputs/p6_transfer_v1/monitor/sync-latest.json)

01:10 已在 SCNet 逐文件核验训练包、复用分数及正式回放输入，远端计划 SHA-256 为 `a63c5b0bc28335f49e14dc107742d67d1ea65484b18d393195ab06a119cbd966`。腾讯端已独立从超算工作目录发现并核实首批十个作业，后续发现、监控和释放确认可在本机离线时继续。验收后的本地报告随工作站在线自动回传生成。[远端准备与调度记录](../outputs/p6_transfer_v1/a001/remote-preparation.txt) · [腾讯独立发现回执](../outputs/p6_transfer_v1/monitor/cloud-discovery-latest.json)

01:13 已核实独立续提交器 v2 自行登记下一次检查。Slurm 控制器可能在已完成作业退出五分钟后清除其 ID。晚提交的下游若遇到这种情况，适配器仅在同批作业、成功退出、释放锁和全部产物哈希均一致时确认这项依赖已满足；仍在调度器内的依赖继续使用 afterok。三类阶段、已失败和哈希错误的拒绝路径已验证。[超算实测记录](../outputs/p6_transfer_v1/admission/at-v2-first-observations.txt) · [依赖校验测试](../outputs/p6_transfer_v1/admission/v2-fixture-results.json)
