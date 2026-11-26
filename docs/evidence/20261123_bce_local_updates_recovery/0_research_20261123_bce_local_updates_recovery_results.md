# BCE逐更新细扫：故障核对与恢复

2026-11-23，Asia/Shanghai，partial/running。协议：[132—156逐更新](research_20261121_bce_local_updates_protocol.md)。本页不是绩效验收。

## 已确认状态

原supervisor38984在2026-11-21 23:49因训练后核验StopIteration退出。BASE42、DROP42均已完成156更新；核验错误把父批46等不在本批保存集合内的端点当成已保存，导致后续10轨迹和600头未跑。无scan_selection_lock、validation_curve、测试metrics或complete，不存在可列出的八个选中更新次数或新295周测试结果。不能据此判定旧方案的优势是邻域平台还是少数尖点。

## 本轮修复与证据

仅把权重核验对象改成两批已保存端点交集，训练器、配置、批次流、损失、seed、候选和验证选择规则不变。9种计划组合断言保留共同144及138/153/147原第三轮关键端点。DROP42修复后48/96/138/144与父批权重逐张量相等，无需重训前两条；原CPU模型/EMA/优化器/RNG前缀检查仍有效，本次没有把修复自检称新训练。

新增完整候选validation_logits.csv与validation_curve.csv相邻更新换向周数输出，不更改选模。原600头集成验证BCE选八组共同更新次数，锁后才算八组和旧基准的295周测试。原已读历史的51.41/31.97%及25.98→45.69%不是新细扫结果。

故障时源码/manifest/state/log保存在outputs/bce_local_updates_v1/recovery_20261123。修订后的源/manifest重新登记，旧证据不覆盖。恢复supervisor53616，依原共享GPU锁顺序执行；实时state是training，不再waiting。恢复日志recovery_20261123.stdout.log/stderr.log。当前2/12轨迹已完成，600头与新测试尚未开始，其余须查实时产物；不再依旧INDEX等待快照判断进度。

最终验收仍须列八组所选更新及±邻域验证BCE、相邻方向变化、原BCE同口径宽档/全切换10/30bp全指标。未选候选不按测试收益排名；若原best三seed(3/2/6)不全在第三轮邻域，本批也不能证明其全部best邻域稳定。仅本机，未核异地备份，不自动Git提交。
