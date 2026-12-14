# 独立多空研究阶段汇总

截至 2026-12-03 23:08，Asia/Shanghai。基线是五种子P6精排下单、旧三骨干BCE另给方向。本轮从当时实验树全部244个节点及64份标准单腿机器指标入手，并重算4个代表模型的3,600条周记录。沿原基线的153周验证、295周已读历史、两档费用持续训练与检验。下表中的完整组合未出现双阶段双费四指标均优者。纯空的一项改善已在两个阶段复现。[模型筛选及单种子对照](research_20261203_side_experts_evidence.md) · [正式组合定义](combination_baseline.md)

## 哪些融合值得保留，哪些验证优势消失

仅列通过各自预登记验证门并锁定进入295周历史的完整可交易候选。各格为净复合年化／净周均bp／周最大回撤／Sharpe。主费为单边10bp与年借券8.35%，压力费为30bp与12%。底层名单、损失和资金分配各不相同，差额须用实际持仓单独复算。

| 方案 | 153周主费 | 295周主费 | 295周压力费 |
|---|---|---|---|
| 正式组合 | 34.52% / 64.74 / 24.04% / 1.280 | 60.01% / 100.64 / 24.96% / 1.762 | 33.45% / 64.92 / 31.96% / 1.136 |
| [日线分组宽度](research_20261203_breadth_payoffs_results.md) | 40.85% / 74.69 / 23.75% / 1.386 | 5.17% / 18.13 / 37.89% / 0.323 | -6.70% / -5.22 / 47.63% / -0.093 |
| [日历分年投票](research_20261203_calendar_payoffs_results.md) | 46.04% / 81.67 / 20.15% / 1.528 | 13.23% / 31.37 / 50.07% / 0.607 | -1.52% / 4.07 / 60.62% / 0.079 |
| [境外月线与三组短期信号各半](research_20261203_horizon_votes_results.md) | 42.44% / 73.69 / 11.89% / 1.801 | 18.50% / 38.24 / 23.42% / 0.864 | 5.98% / 16.38 / 29.65% / 0.369 |
| [各两个多／空专家与收益择时](research_20261203_side_specialist_blends_results.md) | 48.29% / 84.64 / 15.90% / 1.585 | 12.64% / 32.60 / 34.15% / 0.543 | -1.72% / 5.99 / 43.33% / 0.099 |
| [上交所融资资金流](research_20261203_margin_flows_results.md) | 55.29% / 94.82 / 21.69% / 1.657 | 12.75% / 32.96 / 66.35% / 0.547 | 2.04% / 13.52 / 71.15% / 0.223 |

原独立多／空名单事后每周总能选对一侧时，验证平均330.3 bp；按当时信息估计上涨概率再选边只有71.23 bp。对两个锁定历史失败者，固定名单与固定方向交叉重算，日线宽度和日历的历史择时损失分别为64.82、59.50 bp/周，名单差额为17.69、9.77 bp/周。这能区分损失来源，也说明反复微调相同名单的收益上限。[可实现与事后上限](research_20261203_side_experts_results.md) · [六组完整账本归因](research_20261203_side_book_attribution_results.md)

## 单边结果

纯多验证中，PAIR五种子集成主费23.83%年化、25.21%回撤；P6线性精排seed46达29.27%、22.75%，压力费年化却从16.18%降到9.68%。股票排序平均、连续入选加权、换手预算、逐只股票的历史尾损约束均未给出两档费用四项都提升的纯多锁后结果。[纯多空融合](research_20261203_side_specialist_blends_results.md) · [换手预算](research_20261203_specialist_turnover_budget_results.md) · [尾损分配](research_20261203_constituent_tail_results.md)

纯空将M6集成与DyT seed44各占半数，对连续入选股票加倍后归一，将总空仓固定80%。与验证选出的原纯空M6集成相比，153周和295周双费四指标均改善。历史主费毛收益差为−1.07 bp/周，交易费和借券费分别少4.20和3.27 bp。主费周均差+6.40 bp的八周分块95%区间为[−11.04,27.82]，额外两个已归档周的主费合计收益11.49%，原M6为12.91%。DyT单种子历史年化与Sharpe仍高于该融合，回撤也更深。[双费、种子、成本分解](research_20261203_specialist_risk_budget_results.md) · [两周连续持仓检查](research_20261203_pure_short_extension_results.md)

| 295周纯空 | 主费 | 压力费 |
|---|---|---|
| M6集成 | 2.08% / 16.44 / 65.34% / 0.240 | -16.92% / -23.71 / 79.97% / -0.347 |
| DyT seed44 | 14.08% / 39.34 / 53.04% / 0.546 | -6.87% / -0.31 / 66.16% / -0.004 |
| 80%连续入选加权 | 7.82% / 22.83 / 49.29% / 0.411 | -7.65% / -7.43 / 59.50% / -0.134 |

## 架构和损失留下的具体证据

- 同源三个骨干各自根据自己20多／10空个股向量估值，用预期收益、错边机会损失或分仓做决策。按收益择时的验证主费31.05%，回撤18.94%。后来在共同40多／10空上训练逐股和按腿损失，798个成熟周的两个模型都在153个验证周全选多，最接近原训练日期的按腿模型只做空1周。训练记录能逐股还原两个收益输出。[原生名单估值](research_20261203_native_sleeves_results.md) · [同源双腿与训练日期对照](research_20261203_native_twins_results.md)
- 尾部、净值和持有期分别检验。可微TopK直接优化成本后财富或下尾，按股逐级预测25／50／75 expectile，最差年份错边代价树，以及四期持有与每周重估，都有原件可继续复核；这些候选未通过组合验证。[净值损失](research_20261203_net_wealth_books_results.md) · [非对称平方损失](research_20261203_native_expectiles_results.md) · [决策树](research_20261203_native_policy_trees_results.md) · [持有期](research_20261203_native_holding_horizon_results.md)
- 三种预测分仓曾获43.06%验证年化、12.80%回撤，但2018–19子期每周少9.26 bp。跟踪成熟专家净值的分仓回撤9.49%，周均比基线少3.90 bp。把表现改善的S_CASH80接上独立择时，三种验证年化均低于基线。[三预测分仓](research_20261203_expert_consensus_results.md) · [延迟专家净值](research_20261203_delayed_expert_allocation_results.md) · [改良空头接入](research_20261203_improved_short_routing_results.md)
- 公司财务、行业传递、境外隐波、境外权益相对收益、当前名单相似期及境内期货为不同信息来源。期限结构在压力费验证年化19.82%、回撤24.90%，主费年化29.00%，原版为34.52%。两份冻结方案曾把ret5、ret20、vol20记为日跨度，现已根据周行情生成逻辑更正，原拟合和账本用的始终是周字段。[财务](research_20261203_characteristic_books_results.md) · [行业传递](research_20261203_sector_transmission_results.md) · [境外隐波](research_20261203_overseas_risk_results.md) · [境外权益](research_20261203_offshore_equity_results.md) · [名单相似期](research_20261203_roster_analogs_results.md) · [境内期货](research_20261203_index_futures_curve_results.md) · [单位勘误](research_20261203_native_factor_units.md)

八类架构的十三份独立多／空名单均已逐项复账。虽然持股交集经常很小，它们与相应原纯腿验证主费净收益的相关系数为多头0.899–0.974、空头0.844–0.972。只在原名单内按认同度调权，纯多主费历史年化从23.99%到24.20%，回撤从27.35%到27.75%，压力费收益下降。用真实财报首次披露日期后的价格反应调整纯空，历史主费毛收益多1.07bp/周，净多1.06bp，回撤从49.29%到50.52%。把增量做市场beta中性仍有50.53%回撤。[八类架构及十三份名单](research_20261203_architecture_ballots_results.md) · [实际披露字段核查](research_20261203_financial_release_dates.md) · [事件调权](research_20261203_announcement_drift_results.md) · [风险约束复核](research_20261203_active_risk_projection_results.md)

同源40多／10空上，事后知道下周哪条腿赢的交易日更多，验证主费222.29bp/周；事后知道整周净机会为285.38bp/周。用3,932个成熟训练锚提前预测，多数次数的两种分布只得到8.28、9.88bp/周。原生473周分年份拟合并寻找相似历史案例也未改善验证；此前旧40/10方向表示中的理论空名单与实际可下单空名单平均只重合5.08只。[多数与金额](research_20261203_session_majority_results.md) · [历史案例](research_20261203_native_case_returns_results.md)

核对新增四周推理依赖时，11月19日清理清单确认M6的43、44号两名成员六份锁定空腿权重及两份上游GRU第8轮已删除。本地20份同尺寸候选无相同SHA。历史收益可凭既有评分及成交逐股复算，要对新行情沿用原模型还需重建原SHA。已另登记10月30日至11月20日四个成熟决策，先验原580只股票双行情重叠和老周特征，再从原持仓连续评估。[恢复协议](research_20261203_m6_member_recovery_protocol.md) · [新行情登记](research_20261203_weekly_extension_protocol.md) · [四周评分与核验](research_20261203_short_extension_scores_recovery_a002.md)

原295周已被大量既有研究查看。新试验的选择先锁在验证阶段，同一已知历史的分期复现不能作为独立的未来证据。固定幸存股票池、历史数据修订、可借代理以及受阻成交估值仍限制外推。两周扩展也已经归档。新批以冻结协议、实际周账及成交重算收据为准。[实验导航](INDEX.md)

[实际择时机会](research_20261203_direction_opportunity_results.md)在295周和153周的集中度明显不同；[逐股配对](research_20261203_matched_opportunities_results.md)比同名单半仓控制多7.19 bp/周，主费区间跨零。[模型家族认同度](research_20261203_family_conviction_results.md)及[纯多替换表决](research_20261203_incumbent_challenges_results.md)均未晋级。已登记[极端机会分布预测](research_20261203_tail_opportunity_protocol.md)与[逐股配对拆腿](research_20261203_matched_single_sides_protocol.md)。

2026-12-03 已登记[五个曾通过验证的实际组合跨策略融合](research_20261203_winner_portfolios_protocol.md)和[按连续26周回撤训练仓位](research_20261203_window_drawdowns_protocol.md)。

[配对拆腿](research_20261203_matched_single_sides_results.md)的可学习增量集中在原生空名单，[在强单边上重估](research_20261203_specialist_refits_results.md)没有保住双阶段四指标。原生方向头从旧到实际名单的[逐腿归因](research_20261203_native_roster_shift_results.md)及[完整账户](research_20261203_self_priced_accounts_results.md)已核验。[上证期权活动](research_20261203_option_demand_results.md)与[极端机会分头拟合](research_20261203_tail_opportunity_results.md)均未晋级。

[原生成员名单的方向排序](research_20261203_native_axis_ordering_results.md)验证AUC为0.480，单改阈值缺少依据。已登记[强纯多固定费用储备](research_20261203_long_specialist_reserve_protocol.md)、[旧获胜组合的股票模型拆到纯腿](research_20261203_residual_specialists_protocol.md)及[实施分红的独立信息](research_20261203_yield_specialists_protocol.md)。

[五个账户融合](research_20261203_winner_portfolios_results.md)验证51.21%年化、历史12.64%；[直接回撤损失](research_20261203_window_drawdowns_results.md)降低风险而未增加周均收益。[纯多费用储备](research_20261203_long_specialist_reserve_results.md)双档全期四项略优，但截至2025未过。[强腿盯市](research_20261203_marked_sleeves_results.md)、[股票模型拆腿](research_20261203_residual_specialists_results.md)和[实施分红](research_20261203_yield_specialists_results.md)均已复账。[新增四周数据](research_20261203_weekly_extension_results.md)已逐包核验。另登记[同源条件收益差与逐股敏感性](research_20261203_native_payoff_margin_protocol.md)。

2026-12-03 登记[原三编码器四周输入](research_20261203_legacy_extension_protocol.md)与[正式基准四周回放](research_20261203_p6_reference_extension_protocol.md)，须先逐股桥接三个已有周，并重建此前297周。另登记[银行间期限结构择时](research_20261203_funding_curve_protocol.md)，预训练流动性期限分项的收益差，按实际强纯多、纯空订单执行。

2026-12-03 [九账户收益来源](research_20261203_portfolio_exposures_results.md)显示五组合融合的295周行业内个股项少49.53 bp/周，市场敞口项少23.35 bp/周。[Shibor期限结构](research_20261203_funding_curve_results.md)四组未过验证。新批次检验[实际持仓追踪原生篮子](research_20261203_tracking_baskets_protocol.md)和[固定P6选股的市场/行业内收益状态](research_20261203_p6_payoff_states_protocol.md)。

2026-12-03 [原始三编码器](research_20261203_legacy_extension_results.md)完整恢复了新增四周股票表示；[同源收益差](research_20261203_native_payoff_margin_results.md)和[固定P6股票的四状态](research_20261203_p6_payoff_states_results.md)均未过验证。另登记[逐券融资融券上下尾](research_20261203_stock_lending_risk_protocol.md)。[正式基准四周账本](research_20261203_p6_reference_extension_replay_a002.md)已桥接模型与订单，延伸回放重用同一签档。

2026-12-04 用户指定[B0多＋P6空＋旧信号](research_20261204_hybrid_benchmark_results.md)为完整策略必须超过的组合；295周两费分别104.19、77.98 bp/周，153周73.97、53.00 bp/周。已实训[股票原型专家](research_20261204_factor_codebook_results.md)与[行业日内隔夜网络](research_20261204_sector_path_network_results.md)，均未通过。原基准[新增四周](research_20261203_p6_reference_extension_results.md)与[原生持仓追踪](research_20261203_tracking_baskets_results.md)另见各自账本。
