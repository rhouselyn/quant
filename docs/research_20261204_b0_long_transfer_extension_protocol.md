# B0单边调权接入完整基准的六周延伸复核

2026-12-04，Asia/Shanghai。b0-long-transfer-extension-v1/a001。历史的B0单腿增量复账已完成。此次固定原B0多、P6空和旧fixed_5方向，比较原等权B0与已经锁定的纯多尾损权重。查2026-10-16至11-20六个已经成熟的决策周，延续2021-01-08起的295周原账户。新增P6/P6两腿结算和部分其它策略结果此前可见。本候选接入组合后六周的逐周净额未用于选择权重或本规则，六周观察数有限。 [历史单腿复账](research_20261204_b0_long_transfer_protocol.md) · [B0新增订单](research_20261204_b0_weight_extension_a002.md) · [原固定方向与P6延伸](research_20261203_p6_reference_extension_results.md)

从已审计混合账户读取此前295周签档。纯多的20只股票、成交标识、标价相同，保留原意向满仓，候选使用固定L_TAIL40权重。空周照录签档P6真实订单。新增六周只读取恢复后B0纯多两侧账本的多方逐笔事件、原P6延伸的空方逐笔事件和原三头方向，保留实际开盘、碰到缺值沿既有估值和借券时长。第一新增周使用前295周的实际残仓继续核算。费用与主基准相同，双费核对295周逐项及全部历史诊断指标后输出301周与新增六周。六周主要检查两费净复利是否同增，同报每周差值和由名义、毛收益、换手、券费分解的来源，不用六周指标重新选调权。11月27日的结算尚未成熟。

CPU持久worker，真实依赖 `b0_weight_extension_a002_replay`、`p6_reference_extension_a002_replay` 和 `hybrid_weight_bridge_a001_history`。在登记时固定B0上游的manifest及jobs，待B0实际产物通过队列验收再按其 `complete.files` 核对内容。已生成的其它输入直接冻结哈希，先验签再结算。命令 `python -B scripts/run_b0_long_transfer_extension.py publish`，预计1–2分钟。
