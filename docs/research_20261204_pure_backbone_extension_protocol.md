# 用已归档订单延伸通过验收的纯空骨干

2026-12-04，Asia/Shanghai，pure-backbone-extension-v1/a001。完成153及295周双费验收后，固定CONV_LIST两种子、S_CASH80名单、原权重内调节和0.90总额乘数。再检验10月16日和23日两个此前未将该模型接入的决策周。原纯空在这两周的成绩已经公开，且只有两周会放大偶然波动。[已核验纯空](research_20261204_pure_backbone_execution_results.md) · [原纯空两周](research_20261203_pure_short_extension_results.md)

重建原580股日线特征至10月23日，拟合时间仍截至2017年。新旧面板的已有日期、股票、标准化因子和缺失标记要求逐值相同。逐一验证此前295周新网络的名义订单；两模型均从原初现金开始回放297周，要求此前295周的净值、费用、换手、空名义、毛收益逐周一致，原S_CASH80要额外复现两周已有账。使用真实开盘成交、牌照资格证据、漂移、10/30 bp费用和对应的8.35%/12%年券费。报告延伸两周净收益和累计。11月另外四周的完整同名单对照需要此前两组M6成员的锁定权重恢复。[未完的四周输入](research_20261203_short_extension_scores_recovery_a002.md)

CPU持久worker独立预检和回放，预计1–6分钟。输出目录 `outputs/pure_backbone_extension_v1/a001`。入口 `python -B scripts/run_pure_backbone_extension.py publish`。依赖已经通过的原年代同口径回放，全部版本由manifest冻结。

