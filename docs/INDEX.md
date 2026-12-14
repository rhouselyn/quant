# 项目文档导航

用途：新会话的单一阅读入口。维护导航，不在此复制所有结论。更新日期：2026-12-14。

## 接手顺序

先查[持续维护的改进合集](improvement_candidates.md)、[双费同窗对比](strategy_comparison.html)及[独立择向研究接续](independent_direction_plan.md)。每次研究更新须同步候选判决。

1. 读本页，明确任务属于研究、数据、训练恢复还是实盘。研究基线与已部署策略不是同一个对象。
2. 读 [研究经验](research_lessons.md)，写文件时再读 [记录与归档规则](research_recording.md)。
3. 从下表选择对应协议和实现，只加载相关章节；用 `rg -n "关键词" docs scripts src tests` 查旧实验，避免无差别读完大台账。
4. 操作前核对目标批次的配置、数据 manifest、选轮 lock、queue/state 和实际进程。完成标准：能说明范围、对照、数据边界、下一动作，以及哪些结论仍不确定。

## 按任务查找

2026-12-14　[同主干四任务的双费账户和分项归因](research_20261214_native_account_protocol.md)。预先固定 25 个账户，主看 ALT 联合更新。先封存两段，再比较交易收益、风险、逐股调权及方向判断。

2026-12-14　[同主干的可决策名单与四任务联合注意力](research_20261214_native_tokens_protocol.md)。一次前向内先选股、后取同一批股票结果训练。交替、同时和屏蔽交流各有整网和冻结股票层版本，按成熟时钟重做。

2026-12-14　[多任务股票层完成三组 2018 年前逐股预训练](research_20261214_native_rank_results.md)。每个成员同结构 37370 个参数、776 周、10 轮，无标签选轮。云端未使用。进入同主干阶段。

2026-12-14　[同一主干的可见全池、可借代理及成熟回报已分开验收](research_20261214_native_panel_results.md)。1397 周五 × 580 股，216554 个成熟逐股标签。2018-04 起 435 周可选两侧。2020 首周前仅 88 周已成熟。

2026-12-14　[两份尾损网络能否换成逐股可加项](research_20261214_clear_legs_results.md)。CLEAR 在 295 周年化 65.68% / 45.49%，周回撤 19.75% / 22.11%。相对 FLOWSP 保留原方案容差，相对 SPLIT 的 Sharpe 未达容差。旧名单对照。 [日线可加对照的风险输入类型恢复](research_20261214_clear_legs_recovery.md)。a001 在验证计划构建时拒绝 NumPy 标量。保留失败回执，a002 只把趋势转成同值 Python 双精度数。

2026-12-14　[换成实际名单后旧方向映射失衡](research_20261214_input_proxy_results.md)。多侧平均重合 18.05 / 20，空侧仅 2.76 / 10。仅换输入，主多变为 138 / 140，验证年化由 43.62% 降至 27.02%。

2026-12-14　[P6 十五轮按近期表现调票未胜过等权](research_20261214_epoch_short_results.md)。上周调轮数和种子的 PEH_W1 主费 62.51%，只调轮数 62.94%，原等权 65.05%。五周、四周及上月均未通过验证。 [P6 逐轮调权的风险输入类型恢复](research_20261214_epoch_short_recovery.md)。a001 在验证计划构建时拒绝 NumPy 标量。保留失败回执，a002 只把趋势转成同值 Python 双精度数。

2026-12-14　[不用预制名单的整链复算](research_20261214_market_origin_protocol.md)。从 580 股特征、模型和历史券源资格重建七条规则的逐股目标，按五档券量与原归档外连接。 [整链复算的三个精度比较](research_20261214_market_origin_precision.md)。在计算前分别列清同源预测、跨源旧分和订单阈值。

2026-12-14　[把上期多仓改成整户计划金额](research_20261214_buffer_long_results.md)。ONBOOK 对 BASE 三窗过全面，295 周净年化 66.66% 与 46.22%，验证未胜 SPLIT。FRESH 未过简化门。

2026-12-14　[按日线逐一复算多腿权重](research_20261214_b0_origin_results.md)。455 周、9100 个目标逐值相同。虚拟多腿在前一期全空的 64 周之后，平均移动多腿 5.22%。

2026-12-14　[从原始参数和行情重做 T2 空侧](research_20261214_t2_origin_protocol.md)。为双名单独立执行核验第二套空头。只复查 442 个已结清有效周的原始预测、顺序和名单。

2026-12-14　[从行情和 30 份参数重建交易名单](research_20261214_rank_origin_protocol.md)。重做 442 个已结算有效周的 B0 和 P6，先封存名次再核入选、顺序和分数。

2026-12-14　[逐年加入已成熟样本未能超过固定等权](research_20261214_annual_root_results.md)。年初重训，按旧代理和成交两腿监督分别改 20、2 周，验证主费年化 21.43% 和 35.58%，均低于静态 FLAT 的 40.87%。

2026-12-14　[同周同步扰动后的择向证据](research_20261214_paired_dates_results.md)。选步 ROOT 减 BCE 295 周主费 +0.36 bp/周，同步区间 [−0.35, +1.08]。非劣 12/18，等效 6/18。两头标签贡献未过同步稳健门。

2026-12-14　[三次推迟换边都少赚，半量也未改善](research_20261214_sign_delay_results.md)。三步、全票各 8、10 个敏感周，触发 3、5 次干预。四臂换手都省、最大回撤都未降，停在验证。

2026-12-14　[只改共同周的交易胜负监督](research_20261214_label_link_results.md)。195 周旧新同向 169 周。只动 5.38% 训练权重，软化和替换在验证分别损失 12.95 和 15.24 bp/周，均停。

2026-12-14　[FLOWSP 的逐券限制与独立周决策包](research_20261214_flow_supply_results.md)。54 档中 46 档五项均优，只有低成交额五只时简化容差六项都失败。455 周仓位和交易复核通过。

2026-12-14　[全训练轨迹均值头压缩到三份权重，未通过](research_20261214_path_average_results.md)。AVGS 主费 295 周年化 62.48%、联合回撤 23.90%，仅历史通过风险门。与 300 票等权只分歧一周，也未在收益容差内。

2026-12-14　[FLOWSP 成交额调权单空侧连续 303 周](research_20261214_flow_close_protocol.md)。与接续七周同一目标，开盘后登记。成熟后单独事后补账，禁止读取 12 月 11 日待结算回报。

2026-12-14　[FLOWSP 连续 302 周的表现和限制](research_20261214_flow_extension_results.md)。主费年化 71.25%，净周均 112.54 bp，联合回撤 24.77%。双费五项仍好于 BASE，新增七周主费累计落后 4.75 个百分点。

2026-12-14　[FLOWSP 独立锁定 304 周目标](research_20261214_flow_lock_results.md)。11:13:40 完成，前 295 周零误差，后九周截断重放一致。晚于退出开盘，12 月 4 日只作补记。

2026-12-14　[只有一套空头时的成交额调权与保护](research_20261214_liquid_six_results.md)。FLOWSP 三窗全面门及简化容差均过，295 周主费年化 66.02%、联合回撤 24.77%，相对 PLAIN6 增加 1.31 bp/周，区间跨零。

2026-12-14　[从收盘、方向与逐只可借量到六种仓位](research_20261214_pair_kit_results.md)。455 周、391352 笔逐股目标对齐。PLAIN6 的 54 项压力有 50 项在简化容差内，仅可借涨幅高组时历史四项超限。

2026-12-14　[PLAIN6 独立补账至 303 周](research_20261214_lite_close_protocol.md)。18 时后核验成熟数据、原控制组、本组 302 周和 SPLIT 后，才可复算一周。已过退出开盘，不能称盲测。

2026-12-14　[PLAIN6 保留简化容差，302 周降为风险备选](research_20261214_lite_extension_results.md)。年化 70.47% / 49.50%、联合回撤 25.23% / 27.48%，净周均比 BASE 少 0.46 / 0.08 bp。保留简化和降险，不再称五项同优。

2026-12-14　[PLAIN6 目标在退出开盘后单独封存](research_20261214_lite_lock_results.md)。上海时间 10:39:07，304 周目标、9 个追加前缀和前 295 周身份已验，最大权重差 6.94×10⁻¹⁸。新价格未读。

2026-12-14　[同样借五只，双窗 XBOTH 跨四种名单保持点值优势](research_20261214_name_supply_results.md)。相对同名单 BASE，XBOTH 在四项压力共 24 组五项同优，周差最小 +1.30 bp，区间均跨零。SPLIT 20/24、JACK 18/24。

2026-12-14　[用交易两腿表示和胜负取代 40/10 输入未通过](research_20261214_direct_legs_results.md)。验证主费 SIGN20 年化 23.73%、SIZE20 10.73%，同期 BASE 41.02%。两方向头都扩大回撤，停止。

2026-12-14　[同净敞口的配对与留现](research_20261214_cash_cover_results.md)。两种留现规则在验证 10 个保护周都放弃配对。省费不足弥补毛收益差，低于事后同仓，2020 两费周均也低于基准，停止。

2026-12-14　[每周只用已知标签选 BCE 与 ROOT 训练步](research_20261214_walk_head_results.md)。验证主费年化 BCE 15.52%、ROOT 10.66%，一个方向差就让替代容差失败。2021 年首次决策前均已可选原三步。

2026-12-14　[按近期表现给 39 组 ROOT 账户分配资金未过门](research_20261214_fresh_pool_results.md)。验证期等权年化 27.90%，上周调权 28.21%，其余 27.23%–27.50%，低于 BASE 41.02%。周回撤变小，Sharpe 降低，停止。

2026-12-14　[ROOT 券量受限版在空目录与原周账对齐](research_20261214_reserve_kit_results.md)。455 周输入，300 个窗口与执行组合，435,320 条逐股目标，16 次合法与 4 次拒绝测试通过。

2026-12-14　[去掉 T2 的单空侧保护 PLAIN6 通过简化门](research_20261214_lite_guard_results.md)。三窗双费相对 BASE 五项都优。295 周主费年化 65.05%、联合回撤 25.23%。相对 SPLIT 年化降 1.18 个百分点，在简化容差内。

2026-12-14　[从日线逐周重算 ROOT，五种策略目标一致](research_20261214_day_root_results.md)。457 周、444 次有效主方向、2,285 个账户周的 45,495 项逐股目标均过门。无需旧 BCE，仍复用上游模型和选股结果。

2026-12-14　[多头、空头与保护时点的分项检验](research_20261214_sleeve_attribution_results.md)。多侧对周均 39 组全过，空侧限额未过验证。SPLIT 在当期仓位基础上降险，相对等量保护提高周均，未证实各段都能减少回撤。

2026-12-14　[投票保护的五档券源与净方向检查](research_20261214_range_supply_results.md)。五种静态和滚动方案均保留同档双费五项优势。302 周等票主费年化随供给 100%、50%、0% 从 71.88% 降到 53.66%、36.19%。

2026-12-14　[敏感周保护的缺券复核](research_20261214_jack_supply_results.md)。JACK 在五档均跨窗同优，但无券会有 30 个主空周变净多。保持净方向后仅足额和 75% 同优。

2026-12-14　[双窗保护在半额和无券时仍优于同档基准](research_20261214_dual_supply_results.md)。XBOTH 及保留净方向的 CASH_XBOTH 五档各过三窗双费五项，最弱周差 +2.94 和 +1.48 bp，区间均跨零。XSYNC 不升格。

2026-12-14　[三百票保护五账户的 303 周接续](research_20261214_range_close_protocol.md)。不依据历史名次挑选窗口。五个原账户连续复算，核对两费五项，短段只看实得。

2026-12-14　[五套保护调权的 302 周连续核验](research_20261214_range_extension_results.md)。五组维持双费全面和风险门。等权年化 71.88% / 50.81%，联合回撤 26.88% / 29.02%。四种近期调权的净收益和风险都没赢等权。

2026-12-14　[去掉初值和选步，直接逐股加和没有通过](research_20261214_convex_head_results.md)。直接凸 ROOT / 平方的验证主费年化仅 12.63% / 19.09%，回撤均大于 30%，不打开历史账户。

2026-12-14　[三百票保护五账户在开盘前完成补锁](research_20261214_range_lock_results.md)。08:49:07 完成全部 304 周补锁。88,500 项原影子收益及反向票权完全对回。

2026-12-14　[三百票只分配保护金额的核验](research_20261214_range_vote_results.md)。五个账户两费三窗过 BASE。与等权 RANGE 相比，四种调权改善不足。相对 SPLIT 的最高增益为 0.43 bp/周且联合回撤更大。

2026-12-14　[独立 ROOT 也依赖编码器和初值的配对](research_20261214_root_cross_results.md)。五种另配三窗各 0/5 兼容原组。ROOT 相对同配对 BCE 三窗过门两组，九格平均止于验证。

2026-12-14　[单股敏感周保护的 303 周接续](research_20261214_jack_close_protocol.md)。成熟后只加一周，保持 JACK，不按 302 周成绩换账户。

2026-12-14　[JACK 的 302 周续账及相对风险](research_20261214_jack_extension_results.md)。两费五项同优仍成立，但主费净周差只余 0.28 bp，七周主费累计少于 BASE 约 2.89 个百分点。

2026-12-14　[JACK 已在开盘前封存 304 周目标](research_20261214_jack_lock_results.md)。上海 08:00:30 封存，295 周 JACK、304 周 SPLIT 逐股误差均低于 3×10⁻¹⁷。

2026-12-14　[固定每组方向后，SPLIT 的增量跨初值重现](research_20261214_many_root_results.md)。39 组中相对自身等权，选步和末步 295 周分别 38 及 36 组双费五项同优，只有两组年化超过固定 BASE。

2026-12-14　[ROOT 单股敏感周有盈利，JACK 的降险代价](research_20261214_fragile_root_results.md)。41 个历史敏感周 SPLIT 主费有 28 周盈利。额外保护使联合回撤降至 24.38%，周均对 SPLIT 少 0.91 bp。

2026-12-14　[ROOT 三百票按成熟净收益调权未改善原账户](research_20261214_root_steps_results.md)。W1 未进历史，W4、W5、M1 在 295 周较等权分别少 7.17、9.52、4.51 bp/周。 [ROOT 调权延续费用归因更正](research_20261214_root_steps_recovery.md)。a001 在验证归因错误要求两周后换手差归零，四阶段阻塞。a002 锁原三百票、目标和账本，不改收益及准入。

2026-12-14　[SPLIT 在五档同额券量下的双费对照](research_20261214_plain_supply_results.md)。原样 SPLIT 每档点值全面胜同档基准，所有周差区间跨零。无券有 27 周翻向，留现可防翻向但无一致增量。

2026-12-14　[ROOT 简化保护的单文件策略包](research_20261214_plain_kit_results.md)。四个账户 35,366 项目标、21,750 次单股删除、双费净账及日路径核验通过。主干独立表示与代理监督仍沿用原版。

2026-12-14　[独立简化保护通过账户的 303 周接续](research_20261214_plain_close_protocol.md)。只以原三窗通过且预先固定的账户接续，核查第八周补算及连续账户，不读十二月十一日新仓。

2026-12-14　[简化保护接续七周及连续 302 周](research_20261214_plain_extension_results.md)。三种新增账户中 SPLIT 仍全面同向，年化 71.66% / 50.61%，联合回撤 25.63% / 27.87%。UNION、DEPTH 降为风险优先。

2026-12-14　[四套简化规则投前目标已封存](research_20261214_plain_lock_results.md)。07:08:33 固定四套 304 周目标。末九周反序计算完全一致，PULSE 与 XBOTH 最大逐股差为零。

2026-12-14　[独立双窗通过账户的 303 周接续](research_20261214_dual_close_protocol.md)。只以原三窗通过且预先固定的账户接续，核查第八周补算及连续账户，不读十二月十一日新仓。

2026-12-14　[独立双窗与常规保护延伸 302 周](research_20261214_dual_extension_results.md)。XBOTH 两费五项维持改善，XSYNC 两费周均转弱，降为风险候选。七周均落后，名单原样留至 303 周。

2026-12-14　[简化的独立 ROOT 保护策略](research_20261214_plain_guard_results.md)。三窗双费同优。SPLIT 主费 66.23%、106.26 bp/周、Sharpe 2.114、周结 21.12%、联合 25.63%。UNION 联合 22.72%。历史区间和删周风险仍在。

2026-12-14　[双窗 ROOT 的十二月目标封存](research_20261214_dual_lock_results.md)。上海时间 06:59:49 封存两套 304 周研究目标，未动原 14 户。原目标、独立复算与截短检查通过。

2026-12-14　[用独立 ROOT 重放双窗及叠加常规保护](research_20261214_sync_guard_results.md)。XBOTH 重现原 BOTH，XSYNC 两费三窗也全面胜 BASE。XSYNC 比 XTREND 压力联合回撤深 1.07 个百分点，未过升级门。

2026-12-14　[用未收复跌幅设定保护的结果](research_20261214_path_guard_results.md)。MONTH 历史主费 63.96%、102.78 bp/周、Sharpe 2.180、周回撤 19.29%、联合 23.00%。验证通过全面门，历史只通过风险门。

2026-12-14　[给保护票按实际胜负调权，增量未过门](research_20261214_vote_guard_results.md)。五账户三窗双费五项点值升，联合改善不足一百分点。上一自然月相对等票在 295 周主费只多 0.106 bp/周，验证略负。

2026-12-14　[可独立运行的 ROOT 单周策略包](research_20261214_root_kit_results.md)。448 周、六种账户、51,158 项非零仓位全部核对，五种权重精确一致。三例可离线运行及导出历史周。

2026-12-14　[ROOT 跨初值兼容旧 BCE，验证训练贡献仍偏弱](research_20261214_root_pairs_results.md)。主选步三窗同时兼容 31/39，真标签在验证双费胜错配仅 24/39。固定末步是另列对照。

2026-12-14　[原初值与编码器的配对明显影响业绩](research_20261214_seed_cross_results.md)。BCE、SQUARE 五种换配在三窗各自均为 0/5 通过；九项均分两臂都止于验证。

2026-12-14　[研究账户的可借量压力测试](research_20261214_borrow_stress_results.md)。330 行复核。XJOINT 三窗两费到半额仍胜同期受限基准，完全无券未过，295 周主费年化降至 34.60%。

2026-12-14　[原始日线独立重放旧 BCE 的 435 次选择](research_20261214_source_replay_results.md)。原股票输入、顺序和全部 435 周方向都在规定误差内重建。仅证明冻结数据下可以按可见前缀重放，不证明初值或收益稳定。 [恢复从 2018 首个决策周起的日线重建](research_20261214_source_replay_recovery.md)。a001 的 939 周训练前缀与零基索引比较写错，未产生推理。保留 448 周、训练区间、参数和原门，a002 重做。

2026-12-14　[多方案比较下的周均和回撤优势](research_20261214_family_review_results.md)。295 周的 61 个账户中有三个双费五项改善，但多方案周均差带均未过。302 周 TAIL 仅部分块长通过周均。

2026-12-14　[SQUARE 换初值复验与三个集成账户](research_20261214_paired_heads_results.md)。39 组双费兼容在验证 25 组、历史 28 组，未满足各段至少 26。三种集成验证均未过门。

2026-12-14　[篮子下行损失贡献调权的验证](research_20261214_downside_contribution_results.md)。140 次历史下行风险均下降，下一期四格均未胜过原尾损调权，按协议停在 153 周。

2026-12-14　[新增 12 月 4 日决策周及连续账本核验](research_20261214_close_ledger_protocol.md)。仅在正式数据门通过后结算至 12 月 14 日退出，固定 302 周前缀并重算 303 周双费账户，12 月 11 日仍删失。

2026-12-14　[ROOT 和 13 个对照账户的 302 周连续复账](research_20261214_candidate_extension_results.md)。七个接续周 ROOT 仍与旧头同向，XJOINT 五项保留但主费仅 +0.09 bp/周。XVOTE 主费 −1.04 bp/周，降为对照。

2026-12-14　[按结算时钟核实 12 月 14 日日线及一周标签](research_20261214_q1_close_protocol.md)。本地时钟达到 12 月 14 日 18 时且研究目标完成封存后才核查。580 股同源增量、原 1406 周特征及原成熟标签不变，单一新周严格验收。

2026-12-14　[十四个连续研究账户的两次目标封存](research_20261214_december_lock_results.md)。原九项四段摘要全部相同。新增 ROOT、XTAIL、XBUDGET、XJOINT、XVOTE，均在 12 月 14 日开盘前封存，未加入新收益。

2026-12-14　[ROOT 方向与风险保护的完整账户](research_20261214_matched_portfolio_corrected_results.md)。XJOINT 和 XVOTE 通过三窗双费全面门，历史联合回撤分别约省 0.06 和 0.50 个百分点。XTREND 降险更大但周均落后。

2026-12-14　[逐侧删股多数票及资金调整均未过验证](research_20261214_roster_stability_results.md)。SQUARE 的 400 种删股组合在 19 周有分歧，多数票只改一周，当周净差 −11.59 个百分点。四种规则均止于验证。

2026-12-14　[ROOT 有界胜负差独立替换旧 BCE](research_20261214_matched_loss_results.md)。原样本 634 条增强下，ROOT 在 435 个有效周与旧头同向，三窗两费完全复现，损失可换。SQUARE、PROB 在历史未过。

2026-12-14　[逐股可加分差与完整回归的替换检验](research_20261214_linear_margin_results.md)。LINE 与 CURVE 验证通过，历史主费较 BASE 分别少 7.49 和 3.31 bp/周。CURVE 仅两周变号，2026-05-22 一周差 −1033.19 bp。

2026-12-14　[将通过替换验收的独立头接入调权和下行保护](research_20261214_brier_portfolio_protocol.md)已搁置。brier-switch-v1 的 compatible 为空。未提交，没有新账户。

2026-12-14　[按已结算表现动态调整 300 票](research_20261214_online_steps_results.md)。W4、W5 验证追平基准。按预登记复核 W5，295 周相对等票少 6.30 / 6.10 bp，触发五次额外翻向且当周均落后。 [300 票验证时钟列的封存修正](research_20261214_online_steps_recovery.md)。a001 静态对照的无记录时间戳混入动态账户后，读回精度类型不同。未进入计费，暂不收录。a002 保留 840 行原决策并逐项复查。

2026-12-14　[删去最差一日再判断保护的结果](research_20261214_repeated_loss_results.md)。两种删日规则均不收录。叠加版历史少于原保护 1.11 bp/周，主费联合回撤加深 4.51 个百分点。

2026-12-14　[旧头跨名单迁移与扣费贡献](research_20261214_bce_transfer_results.md)。旧目标与实际胜负在验证、历史分别有 82.9%、84.1% 同向，平衡准确率 54.0%、56.0%。历史扣费超同年配比 47.89 / 44.97 bp/周，市场成分单独占优未通过。

2026-12-14　[按 epoch 和种子表现调原名单的份额](research_20261214_member_tilt_results.md)。仅上月逆向进入 295 周。相对原名单尾损调权，毛利少且换手高，净周均低 0.49 / 0.78 bp。

2026-12-14　[同时确认近五日及二十日的下行风险](research_20261214_risk_release_results.md)。BOTH 两窗双费全面门通过。历史主费 67.25%、107.85 bp/周、Sharpe 2.085、周回撤 22.91%、联合 28.20%。仍用旧 BCE，周差区间跨零。

2026-12-14　[不用旧权重的概率平方误差方向头](research_20261214_brier_switch_results.md)。RATIO 未过验证，RESID 验证 140 次决策全同，历史仅 4 周翻向却少 3.30 / 3.74 bp/周。替换与升级门均未过，保留可复算的方向解释。

2026-12-14　bce-retrain-null-v1 [原版样本身份更正](research_20261214_bce_retrain_null_recovery.md)。a001 复现后期 708 增强版，未通过原头身份门，账本阻止。a002 改为原版有效 634 份，前置验明参数和信号。

2026-12-14　[旧 BCE 的训练信号和初始化依赖](research_20261214_bce_retrain_null_results.md)。原 435 个方向完整复现。历史两费对 199 次训练标签打乱上尾均为 0.50%，39 个新初值中两费同胜 31 组，验证 24 组未过门。换初值后历史主费净年化中位 40.62%，低于原版 63.00%。

2026-12-14　[分腿相似度扩大做空过多，三臂均未过门](research_20261214_angular_head_results.md)。在旧的 40/10 股票表示上重新拟合核岭，收益差路线的验证年化仅 33.34% / 14.43%，回撤也加深。

2026-12-14　[方向头按上月择优有增益，但不稳定](research_20261214_head_rotation_results.md)。16 个轮换均未过门。月度择优只改 8 周，双费验证年化提高，2019 年回退，2020 年零差，压力费联合回撤更大。

2026-12-14　[两期收益估值通过验证，历史未能代替旧头](research_20261214_next_value_results.md)。独立 PLAN 验证双费各五项和分期均通过，但 295 周仅 36.59% / 22.11%，联合回撤 35.58% / 42.58%，不收录。

2026-12-14　[旧头跨名单有择时价值，验证段未过强证据门](research_20261214_bce_timing_results.md)。同年保留多空与切换次数重做一万条净账。主名单历史上尾 0.40%，验证 6.97%，两费判断相同。

2026-12-14　[24 种轮换中只有一项微增收益，均未全面改善](research_20261214_member_rotation_results.md)。近一周按 seed 排名主费每周多 0.30 bp，回撤加深。近五周选 epoch 降险但收益下降。未入历史。

2026-12-14　[下行保护的回撤优势保留，延伸后年化优势减弱](research_20261214_risk_rebuild_results.md)。TREND 连续 302 周主费 68.32%，低于基准 69.24%，联合回撤 24.45% 对 33.12%。删掉 2024 年仍节省 6.52 个百分点。

2026-12-13　[简化净敞口保护改善五项，但对固定配比优势有限](research_20261213_net_exposure_results.md)。NET 两段五项优于基准，历史周均落后同额对照。SCALED 通过历史风险观察，CLEAN 验证止步。

2026-12-13　[逐年等权估值有潜力，最坏删年保护失效](research_20261213_year_panel_results.md)。独立 AVERAGE 验证主费年化 48.15%，压力费 2020 年未过分期。PANEL、CONSENSUS 双费落后，原 ONLY_YEAR 收盘回撤已补。

2026-12-13　[慢趋势确认的下行保护显著缩小历史回撤](research_20261213_downside_guard_results.md)。TREND 主费周回撤 19.34%，联合回撤 24.45%，年化 63.31%，Sharpe 2.159。两费年化略高但周均低于基准，列风险优先。

2026-12-13　[机会损失对冲降低历史风险，收益代价超限](research_20261213_regret_hedge_results.md)。REGRET 联合回撤少约 2 个百分点，双费年化下降 3.10 / 2.21 个百分点；独立 FREE 未过验证。

2026-12-13　[交叉更换名单表示和监督后，独立估值未通过](research_20261213_matched_value_results.md)。195 周四格对照与 355 周估计均未胜基准，原代理的估值在本比较中更好。

2026-12-13　[单周决策实现与 302 周成本复核](research_20261213_policy_rebuild_results.md)。独立重建八个账户。JOINT 主费 Sharpe 2.108，但周均成本余量仅 0.074 bp，BUDGET 有 3.624 bp。

2026-12-13　[往返保护没有过门，跨年敏感性对照值得复验](research_20261213_return_guard_results.md)。ONLY_YEAR 独立决策验证双费四项优于 BASE，2020 明显落后，未进入历史。

2026-12-13　[高水位限额错过恢复，净值回撤加深](research_20261213_equity_guard_results.md)。影子高水位触发 26 周，留现与配反向均未胜事后同均值对照。

2026-12-13　[相似周分仓有成本改善，独立择向未通过](research_20261213_analogue_policy_results.md)。可见价量在验证主费为 31.34%，换手和券费高，不进入历史。

2026-12-13　[空头分歧限额与重新估值的对冲通过双费点比较](research_20261213_joint_budget_results.md)。JOINT 双段两费五项均优，历史 Sharpe 2.038 / 1.556，日收盘回撤仅省 0.063 / 0.068 个百分点。

2026-12-13　[直接学回撤和换手约束的多仓函数未过门](research_20261213_direct_policy_results.md)。六项有效斜率降低部分回撤，双费均未超固定训练均值。

2026-12-13　[近期最坏持仓损失限额未通过验证](research_20261213_stress_budget_results.md)。140 个有仓周中 28 周触发保护，三项正式方案都落后于同方向同均值对照，按门槛停止。

2026-12-13　[BOUND 加入每日收盘后的改善量](research_20261213_candidate_paths_results.md)。原周四项达标，历史联合回撤仅减轻 0.0068 / 0.0133 个百分点。反向保护牺牲了部分 TAIL 的毛收益。

2026-12-13　[空头分歧限额提高组合收益，单独收益仍集中](research_20261213_short_disagreement_results.md)。BUDGET 两段双费周指标超过 BASE，历史主费年化 66.49%、夏普 1.900。相对 TAIL 删五个最佳周后仍转负。

2026-12-13　[四个周指标同步改善的路径复核](research_20261213_paired_risk_results.md)。历史两费四项同时改善的八周块路径占比，TAIL 58.16%，TAIL_T2 31.34%，QUORUM 20.74%。无方案获全部区间支持。

2026-12-13　[周结与日收盘联合回撤复核](research_20261213_daily_marks_results.md)。八个账户均未在两段两费严格降低联合回撤。295 周 BASE 33.12% / 33.92%，TAIL 33.28% / 34.06%。

2026-12-13　[逐年 P6 精排得到 355 个合格训练周](research_20261213_rolling_short_results.md)。五种子共 35 个逐年训练头已验收，2011–17 共 358 周，355 个符合训练覆盖要求。真实历史券源仍缺证。

2026-12-13　[按分歧、实际换仓与情景风险分配反向份额](research_20261213_net_hedge_results.md)。BOUND 达到两段双费四项周指标改善，历史主费年化 64.66%，Sharpe 2.020，周回撤 25.71%。净增量区间跨零，依赖旧择向。

2026-12-13　[跨年敏感性定仓首次验证](research_20261213_mean_policy_results.md)。独立 STEP、UTILITY 未胜基准。旧头加四分之一 UTILITY 得到 39.16% / 24.05% 年化和 13.58% / 14.49% 周回撤，保留为验证期风险候选。

2026-12-13　[可加调权的收益改善与回撤代价](research_20261213_additive_weights_results.md)。REAL 与 TRACE 的混合账户历史收益和夏普高于 BASE，回撤均加深。独立于原调权网络的 REAL 保留为解释性候选。

2026-12-13　[全截面状态估值未达到替换要求](research_20261213_market_state_results.md)。VISIBLE 验证不做空，ENCODED 复用旧股票表示但不读 BCE，验证回撤降为 17.30% / 19.56%，年化仅 26.54% / 14.45%。

2026-12-13　[延长至 302 周，最新完成周原名单调权少亏](research_20261213_december_book_results.md)。11-27 多头周 TAIL 双费少亏 2.13 和 2.99 bp，未增加完整做空周。

2026-12-13　[580 股与国证 A 指日线更新至 12 月 11 日](research_20261213_q1_december_results.md)。1,160 份行情原件通过前缀一致性检查，1,406 周可用。11-27 决策已成熟，12-04、12-11 仍无完整退出。

2026-12-13　[独立日线估值未触发做空](research_20261213_daily_edge_results.md)。140 个可交易周始终选多，主费验证年化 21.22%，回撤 24.28%。停止在验证。

2026-12-13　[冲突时留现金未胜分侧同仓位对照](research_20261213_conflict_cash_results.md)。验证冲突半仓主费年化 39.61%，回撤 15.04%。两规则均落后各自同仓位净收益，历史未放行。

2026-12-13　[T2 换空在接续的两个做空周均落后](research_20261213_tail_t2_extension_results.md)。六周 TAIL_T2 累计 34.34% / 31.97%，低于只做调权 35.27% / 32.85%。

2026-12-13　[B0 调权与 T2 换空在双段双费下同向改善](research_20261213_sleeve_factorial_results.md)。TAIL_T2 历史年化 67.01% / 46.58%，回撤 25.88% / 26.89%。删五周净差转负，旧头未变。

2026-12-13　[快慢信号冲突限额降低双费回撤，历史年化略降](research_20261213_horizon_mandate_results.md)。QUORUM 历史主费 61.48% / 101.13 bp / Sharpe 1.938 / 回撤 23.56%，保留风险候选，仍依赖旧头。

2026-12-13　[独立市场情景配比改善 Sharpe，未达替换门](research_20261213_scenario_budget_results.md)。连续配比加 B0 调权的验证 Sharpe 1.575，主费年化 35.34%，回撤 20.09%，双费收益仍不足。

2026-12-13　[独立择向首轮](research_20261213_hybrid_oof_results.md) · [同窗对照](hybrid_independent_20261213.html)。五种子两折恢复完成。独立规则验证主费年化 18.55%，旧头 41.02%，回撤加深。未放行历史。

2026-12-12　[混合基准旧 BCE 逐周贡献](research_20261212_hybrid_bce_audit_results.md)。主费历史年内择向贡献 49.33 bp/周，腿差最大的 30 周占 75.7%。[改进合集](improvement_candidates.md)已接入跨会话维护。

2026-12-12　[组合基准与实验同窗对照](baseline_review_20261212.html) · [复核结论与证据](research_20261212_baseline_review_results.md)。B0 原名单尾损调权相对混合对照，295 周双费净周均 +2.83 / +3.17 bp。补记 B0 纯多及组合六周延伸和两项 P6 纯空判决，更新 12 月 4 日登记状态。

2026-12-12　[T2 双尾加权 P6 自训 BCE 全多空](research_20261212_p6_t2_self_bce_results.md)。第 42 号种子自训单头在 295 周中做空 230 周，保留旧 BCE。附双费、逐年与同训练周对照。

2026-12-12　[P6 骨干、真实收益建模与多空组合会话归档](research_20261212_p6_session_archive_results.md)。原名单尾损及尾损加缓冲均严格改善对 P6 双腿原组合的 12 项，历史主费优势分别在删前五、前两个贡献做多周后消失。同期 SERIAL_ID 换多腿另列。 [联合似然验证结论](research_20261203_single_p6_joint_results.md) · [DyT 与 G1 四周验收补记](research_20261204_dyt_cs_independent_extension_results.md)

2026-12-12　[AllocFlow 与总仓位控制研究汇总](research_20261212_allocflow_gross_summary.md)。汇集九份结果、三类对照和删周复核。保留单周当前与多周当前两个研究候选，原满仓组合仍为基准。

2026-12-12　[P6 五题研究总览与模型取舍](research_20261212_p6_session_results.md)汇总首轮、五种子复验及两个组合基准的结论。当前混合组合保留原方案，T2 换空作为收益候选。[正式组合 48 项配对结果](research_20261212_p6_transfer_results.md)

2026-12-12　[原多头名单调权的逐年与极端周复核](research_20261212_p6_long_robustness_results.md)。历史主费下，只加尾损剔除贡献最大的 5 个做多周后由 +1.26 降至 −0.22 bp/周。尾损加缓冲剔除第一个后仅余 +0.001 bp/周，剔除前两个后为 −0.28 bp/周。缓冲在 96 个做多周省费但损失毛收益。

2026-12-12　[原多头名单的尾损调权与缓冲](research_20261212_p6_long_weights_results.md)。固定原名单、原 BCE 和原空腿，尾损调权与尾损调权加缓冲均严格改善双段双费全部 12 项。仅两者合用还在两段双费下同时保住毛收益并降低交易费。单加缓冲逐笔等同原组合，12 项持平。

2026-12-12　[固定原 BCE 的多腿分步归因结果](research_20261212_long_sleeve_steps_results.md)。5 个候选均未通过全部 12 项。完整多腿通过 10 项，其余各通过 9 项。历史主费下，换名单使净收益减少 4.28 bp/周，尾损调权追回 2.02 bp/周，加限仓和缓冲再追回约 0.11 bp/周，最终落后 2.15 bp/周。

2026-12-12　[训练期锁定多空固定仓位的复验](research_20261212_gross_train_lock_results.md)。191 周压力费下仅多动态年化 37.42%，超过训练锁双固定的 28.91%，低于双动态的 42.95%。相对双固定删前十贡献周后三项均落后。

2026-12-12　[做多动态、做空固定的三账户回放](research_20261212_gross_long_dynamic_results.md)。191 周压力费下新账户年化 43.50%、Sharpe 1.713、回撤 15.62%。去掉相对双边固定贡献最大的五周，三项仍优于固定；去掉前十周，收益和 Sharpe 落后。

2026-12-12　[单周当前仓位的多空与集中度复核](research_20261212_gross_week_concentration_results.md)。压力费下 295/191 周段的增量主要来自做多周，去掉前五贡献周后仅余 +2.84/+1.60 bp/周，后者的 Sharpe 和回撤优势消失。

2026-12-12　[固定原 BCE 的纯腿迁移结果](research_20261212_frozen_sleeve_transfer_results.md)。仅换多腿与双腿替换各通过 10/12 项，均在历史主费下的年化和周均落后。仅换空腿通过 5/12 项。三种替换均未满足双段双费的完整标准。

2026-12-12　完成[总仓位分方向配平归因](research_20261212_gross_side_results.md)。191 周压力费下，方向内逐周调仓占四种方案净周收益增量的 77%–87%；295 周相应占比约 −34% 至 58%。多周无记忆在 295 周双费下较分向固定同时增加收益、提高 Sharpe 并降低回撤。

2026-12-12　完成[真实方向与名单的仓位复验](research_20261212_gross_real_results.md)。191 周压力费两个单周方案同时提高同额收益与 Sharpe、降低回撤；双费联合门均未通过。

2026-12-12　登记 [T2、F432 与 SERIAL_ID 五种子正式组合单腿对照](research_20261212_p6_transfer_protocol.md)，按原验证锁补十个种子，六个单腿替换与原组合并排回放双费。[作业登记与追踪](research_20261212_p6_transfer_registration.md)

2026-12-12　完成 [P6 五题全量历史测试](research_20261212_p6_all_history_results.md)。40 个配置、双费共 200 组。多空各半的温和尾部加权与常规宽 FFN 主费年化约 25.8%、回撤约 9%。首步恒等串行 FFN 的纯空三种子周均增量均为正；压力费下全部纯空年化均为负。

2026-12-11　完成[固定多空方向的总仓位控制](research_20261211_gross_window_results.md)。四臂均未晋级。压力费下多周＋账户记忆净年化 8.87%、Sharpe 0.999、最大回撤 6.85%，同平均仓位固定对照为 9.35%、1.054、8.03%。

2026-12-11　[P6 五题验证结果与 SCNet 故障恢复](research_20261211_p6_bw_results.md)收录九组 BW 完整对照、两个多头篮子的实际风险及串行 FFN 三种子复验。

2026-12-11　P6 五题补跑分为 [SCNet BW 上的宽度与硬尾部对照](research_20261211_p6_bw_protocol.md)和[本机串行 FFN 首步恒等的跨种子复验](research_20261211_p6_serial_id_replication_protocol.md)。[作业号与已有效果](research_20261211_p6_bw_registration.md)

2026-12-10　P6 市场标签、容量、尾部与双多头的[研究推导](research_20261210_p6_market_capacity_long_tail_mlp_review.md)、[验证队列协议](research_20261210_p6_dec_queue_protocol.md)和[执行登记](research_20261210_p6_dec_queue_registration.md)。

2026-12-11 完成[同一模仿检查点的奖励与蒸馏对照](research_20261211_allocflow_factor_results.md)。固定 Sharpe 减六周的压力费净收益，平均蒸馏开关后纯多 −0.42、纯空 +1.37 bp/周；蒸馏主效应 +0.01/−0.05 bp/周。六项 Holm 主检验均未达标，两侧均未超过强基准。

2026-12-11 [AllocFlow 教师、微调与生成噪声追加验证](research_20261211_allocflow_mechanism_results.md)完成 12 本新回放。压力费下直接教师已落后强基准，多/空分别少 6.53/17.69 bp 每周。空侧双路径比原单路径多 0.56 bp 每周，仍低于高斯。

2026-12-11 [AllocFlow三轮完整结果与教训](research_20261211_allocflow_transfer_results.md)：共30个唯一小头、120本独立账本验收，三轮均未过门。FLOW主费L 17.08%→16.48%，S 16.33%→17.14%→17.16%，强基准20.19%/27.92%。同源信息使拟合容易，放宽S域后140活跃周集成仍未越旧盒；flow未胜高斯，候选均未入历史。本批完成，无在跑任务；后续重点是强配置教师的因果OOF及真实名单/状态支持。

2026-12-10 [G05 与 DyT+SELF 接入正式组合](research_20261210_fixed_short_specialists_results.md)完成八臂正式回放与逐笔验收。G05 固定原方向通过验证，历史压力费回撤扩大 5.27 个百分点，主要来自空篮子毛收益。全部候选均未通过双段标准。[协议](research_20261210_fixed_short_specialists_protocol.md)

2026-12-10 [P6 逐股 SELF 分支内的 DyT 消融](research_20261210_p6_self_norm_results.md)完成。相对原 DYT_SELF seed42，锁定 LS50 两费净周均少 3.06 和 3.24 bp，两档回撤均扩大，未通过扩展门。[协议](research_20261210_p6_self_norm_protocol.md)

2026-12-10 [AllocFlow 与前置研究的系统中文讲解](research_20261210_allocflow_review.md)完成文献研究：串联直接组合学习、AlphaGen/AlphaForge/AlphaSAGE、Kronos 与生成式策略奖励优化，核对主结果、成本/收益口径和公开实现边界；[金融前置证据笔记](research_20261210_allocflow_precursors_evidence.md)补充原生实验与代码版本差异。未复现训练、未执行本项目回测。

2026-12-07 [B0 DyT 与截面行业残差最终结果](research_20261207_b0_dyt_cs_adapter_results.md)完成：`DYT_SELF−SELF` 三 seed 平均 `−0.0589 bp/周`（2/3 为正），entmax `G1−G0` 平均 `−2.8607 bp/周`（1/3 为正），均未通过预注册确认门；不替换 B0 LayerNorm，不采纳完整行业残差，未读取 2021+ 测试期。[seed42 中间结果](research_20261206_b0_dyt_cs_adapter_interim.md)仅解释扩展依据，不再作为当前判决。[冻结协议](research_20261204_b0_dyt_cs_adapter_protocol.md)不变。

2026-12-10 [B0 DyT 与截面行业残差锁定测试期结果](research_20261210_b0_dyt_cs_adapter_test_results.md)已验收：固定十二套验证 lock，在 2021–2026 的 297 周历史中，DyT 对 S10/LS50 为 `+8.3216/+4.0709 bp/周` 且均 3/3 seed 正向；G1 对 L20 为 `+11.1459 bp/周`、3/3 正向，但对 S10 为 `−5.4087 bp/周`。全部压力情景维持“DyT利空腿、G1利多腿且伤空腿”的方向。该历史已暴露，只支持新的预注册分腿实验，不反向改写父批验证门。[协议](research_20261207_b0_dyt_cs_adapter_test_protocol.md)

2026-12-04 [P6大亏分解](research_20261204_pure_p6_market_residual.md)确认历史压力周兼有广谱市场上涨和名单相对上涨。已登记[纯空双风险头](research_20261204_pure_p6_factor_risk_protocol.md)，与等平均仓位对照。

2026-12-04 [P6同名单排序上界](research_20261204_pure_p6_rank_capacity.md)完成。原P6毛亏超过5%的28周，事后最优调权仍全部亏损，均值由−8.91%缩到−4.88%。

2026-12-04 [仅替换B0多腿的独立组合复账](research_20261204_b0_long_transfer_results.md)历史双费四项改善。净年化65.31%/44.99%对照63.00%/42.71%，回撤25.88%/26.89%。已登记[六周同规则复验](research_20261204_b0_long_transfer_extension_protocol.md)，等待原B0新增订单。

2026-12-04 已登记[原P6纯空的普涨条件专家](research_20261204_pure_p6_regime_experts_protocol.md)。固定原580股、原P6候选名单及100%资金，在同CNN下比较一套输出与按市场普涨概率融合的两情景输出。

2026-12-04 [原P6固定满仓尾部约束](research_20261204_pure_p6_upside_budget_results.md)主费年化10.86%、回撤63.71%，原6.17%、60.31%，未晋级。[名单内注意力](research_20261204_pure_short_context_training_results.md)收益落后卷积对照。[固定旧方向的完整组合归因](research_20261204_hybrid_weight_bridge_results.md)锁定方案历史57.77%/40.60%，低于63.00%/42.71%。[B0新增六周](research_20261204_b0_weight_extension_a002.md)以原五成员恢复评分接续。

2026-12-04 [按最大概率执行三状态头](research_20261204_payoff_argmax_results.md)完成：空仓19次、双赚等权5次；双亏判断0/19命中，真实9个双亏全漏掉。153周主费年化仅空仓26.07%、再等权25.09%，均低于混合BASE41.02%，回撤也上升；双费均未晋级，候选不进历史。

2026-12-04 [B0与P6原名单的单边骨干迁移](research_20261204_pure_hybrid_rosters_results.md)完成。B0同股纯多主费32.44%、27.30%回撤，两窗通过；P6同股满仓纯空验证通过、历史回撤退步，额外六周净收益也弱。[新增周逐笔归因](research_20261204_pure_recent_deltas.md)已核验。另登记[纯空名单注意力](research_20261204_pure_short_context_training_protocol.md)和[固定方向的组合归因](research_20261204_hybrid_weight_bridge_protocol.md)。

2026-12-04 [尾损纯多六周延伸](research_20261204_pure_tail_long_extension_results.md)完结，新−1.92%/−2.65%，43号−1.63%/−2.40%；全301周新模型仍优。[两个达标纯空的融合](research_20261204_pure_short_verified_blend_results.md)净收益未优于卷积原单臂。

2026-12-04 [两套通过双阶段的纯空权重融合](research_20261204_pure_short_verified_blend_protocol.md)已登记。最新纯多延伸a002[恢复原股票顺序](research_20261204_pure_tail_long_extension_a002.md)，保持原精度阈值。

2026-12-04 [尾损纯多加换手缓冲](research_20261204_pure_tail_long_execution_results.md)通过双阶段、双费用。295周主费净年化26.97%、回撤23.40%，原43号25.27%和23.92%。[六周延伸](research_20261204_pure_tail_long_extension_protocol.md)已冻结。

2026-12-04 [成对换股优势网络](research_20261204_pure_swap_network_results.md)完成，纯空压力费有所改善，两侧均未通过双费验收。

2026-12-04 [风格组时序Transformer](research_20261204_pure_style_transformer_results.md)结束。神经风格组均未晋级；静态市值空侧截至2025退步。[纯多尾损权重的成交缓冲](research_20261204_pure_tail_long_execution_protocol.md)已经登记。

2026-12-04 [纯多通过扣费反传](research_20261204_pure_long_net_training_results.md)结算。尾损损失将主费净年化升到26.79%，压力费40.70 bp/周仍低于43号41.30，未晋级。

2026-12-04 [纯空原池可加和上涨尾部对照](research_20261204_pure_short_underwater_results.md)完成，固定72%双窗通过，主费12.45%、回撤45.77%。已登记[纯多直接通过真实周费用训练](research_20261204_pure_long_net_training_protocol.md)。

2026-12-04 [纯多持续性监督](research_20261204_pure_long_persistence_results.md)已完成。多周模型降低纯多回撤，较高交易费下仍未保住43号收益。

2026-12-04 [新骨干纯空后续两周](research_20261204_pure_backbone_extension_results.md)实际9.82%/9.25%，低于原11.49%/10.84%，全297周仍占优。[纯多四参照股网络](research_20261204_pure_landmark_ranker_results.md)止于验证。[财报与持有成本融合](research_20261204_pure_short_signals_results.md)未通过历史回撤条件。[持续性纯多](research_20261204_pure_long_persistence_protocol.md)已登记。

2026-12-04 [原580股新骨干的纯空双窗胜出](research_20261204_pure_backbone_execution_results.md)完成。主费295周净年化12.91%、回撤46.28%，原7.82%、49.29%；压力费−1.74%、52.90%，原−7.65%、59.50%。同样72%仓位，骨干增加10.75/10.81 bp/周。[两个新增决策周](research_20261204_pure_backbone_extension_protocol.md)已登记。

2026-12-04 换手约束a001因满仓资金精度中止，未签验证锁。[a002资金精度修订](research_20261204_pure_backbone_execution_a002.md)已登记，仍用同一模型和窗口。

2026-12-04 [原580股骨干和损失交叉训练](research_20261204_pure_daily_backbone_results.md)完成。卷积加排序的纯空验证双费59.71/33.65 bp，但回撤加深；纯多压力费掉队。已冻结[显式换手惩罚和同股留存](research_20261204_pure_backbone_execution_protocol.md)。

2026-12-04 [原池与池外训练同结构实测](research_20261204_pure_external_stocks_results.md)。纯空主费59.06与59.04 bp/周；池外没有带来验证增量，纯空原池名次权重在回撤上仍弱。已另登记[原580股两尺度上涨尾部网络](research_20261204_pure_short_underwater_protocol.md)。

2026-12-04 登记[原580股从日线端到端训练的股票骨干](research_20261204_pure_daily_backbone_protocol.md)。纯多和纯空各自比较全连接与因果卷积，并交叉比较稳健收益损失及截面收益排序损失。池外训练支线保留已完成的验证，历史工作已撤出队列。

2026-12-04 [16个真实成员的128轮权重](research_20261204_pure_checkpoint_members_results.md)完成。多侧主要损失在新增交易费，空侧主要损失在毛收益，八个单边组合均止于验证。

2026-12-04 新纯多实验直接把门槛提高到43号原纯多，检验[四只参照股票的成对比较网络](research_20261204_pure_landmark_ranker_protocol.md)。两套旧日期前缀分别导出原骨干表示，按真实个股收益差训练六个新头。

2026-12-04 [43号与五种子在四个新增周的独立纯多复账](research_20261204_pair43_extension_results.md)完成。四周主费累计−1.36%与−3.97%，六周−1.63%与−2.46%；完整301周43号年化24.37%、回撤23.92%、Sharpe 0.931。

2026-12-04 纯空新增[财报反应与持有成本树的逐股融合](research_20261204_pure_short_signals_protocol.md)，检验两个各有收益的信号合在同一S_CASH80账户后能否同时压低回撤。

2026-12-04 [PAIR_REPLACE 43号纯多](research_20261204_pure_pair43_results.md)在153/295周双费四项均超过同架构五种子，历史主费年化25.27%、回撤23.92%；随后两周累计−0.27%，对照+1.58%。已登记[四个新增周的原模型检验](research_20261204_pair43_extension_protocol.md)与[池外股票的可解释选股训练](research_20261204_pure_external_stocks_protocol.md)。

2026-12-04 两个[纯账户的逐周回撤归因](research_20261204_pure_drawdowns.md)共复核1,792条净收益。空侧压力费的交易与借券合计55.50 bp/周；已登记[换股净优势的成对网络](research_20261204_pure_swap_network_protocol.md)，逐笔估计保留现有股票或换入新股的收益差。

2026-12-04 用户指定后续聚焦纯多和纯空。已分别登记[16个骨干成员的八轮权重](research_20261204_pure_checkpoint_members_protocol.md)与[风格组上下行预测网络](research_20261204_pure_style_transformer_protocol.md)，并[接续逐股两融数据](research_20261204_stock_lending_resume.md)。前一阶段[替换空腿](research_20261204_hybrid_specialist_ablation_results.md)未越过组合基准，[六周最大回撤](research_20261204_hybrid_drawdown.md)全部持多，[境内外历史案例](research_20261204_context_books_results.md)未通过验证。

2026-12-04 [混合baseline的双亏空仓与双赚等权](research_20261204_payoff_gate_results.md)完成：a002全部14任务成功，140个可预测验证周两类概率均未达0.60，空仓/等权均0次；双费账本逐周持平混合BASE，概率交叉熵0.979弱于常数0.701，未晋级，候选不进入已读历史。

2026-12-04 用户指定[B0多＋P6空＋旧信号](research_20261204_hybrid_benchmark_results.md)为完整策略必须超过的组合；295周两费分别104.19、77.98 bp/周，153周73.97、53.00 bp/周。已实训[股票原型专家](research_20261204_factor_codebook_results.md)与[行业日内隔夜网络](research_20261204_sector_path_network_results.md)，均未通过。原基准[新增四周](research_20261203_p6_reference_extension_results.md)与[原生持仓追踪](research_20261203_tracking_baskets_results.md)另见各自账本。

2026-12-03 [原始三编码器](research_20261203_legacy_extension_results.md)完整恢复了新增四周股票表示；[同源收益差](research_20261203_native_payoff_margin_results.md)和[固定P6股票的四状态](research_20261203_p6_payoff_states_results.md)均未过验证。另登记[逐券融资融券上下尾](research_20261203_stock_lending_risk_protocol.md)。[正式基准四周账本](research_20261203_p6_reference_extension_replay_a002.md)已桥接模型与订单，延伸回放重用同一签档。

2026-12-03 [九账户收益来源](research_20261203_portfolio_exposures_results.md)显示五组合融合的295周行业内个股项少49.53 bp/周，市场敞口项少23.35 bp/周。[Shibor期限结构](research_20261203_funding_curve_results.md)四组未过验证。新批次检验[实际持仓追踪原生篮子](research_20261203_tracking_baskets_protocol.md)和[固定P6选股的市场/行业内收益状态](research_20261203_p6_payoff_states_protocol.md)。

2026-12-03 登记[原三编码器四周输入](research_20261203_legacy_extension_protocol.md)与[正式基准四周回放](research_20261203_p6_reference_extension_protocol.md)，须先逐股桥接三个已有周，并重建此前297周。另登记[银行间期限结构择时](research_20261203_funding_curve_protocol.md)，预训练流动性期限分项的收益差，按实际强纯多、纯空订单执行。

2026-12-03 [五个账户融合](research_20261203_winner_portfolios_results.md)验证51.21%年化、历史12.64%；[直接回撤损失](research_20261203_window_drawdowns_results.md)降低风险而未增加周均收益。[纯多费用储备](research_20261203_long_specialist_reserve_results.md)双档全期四项略优，但截至2025未过。[强腿盯市](research_20261203_marked_sleeves_results.md)、[股票模型拆腿](research_20261203_residual_specialists_results.md)和[实施分红](research_20261203_yield_specialists_results.md)均已复账。[新增四周数据](research_20261203_weekly_extension_results.md)已逐包核验。另登记[同源条件收益差与逐股敏感性](research_20261203_native_payoff_margin_protocol.md)。

2026-12-03 登记[强单边实时持仓估值择时](research_20261203_marked_sleeves_protocol.md)，把最近已结算周与当周仍在持有、但已可用收盘估值的收益分开学习。

2026-12-03 [原生成员名单的方向排序](research_20261203_native_axis_ordering_results.md)验证AUC为0.480，单改阈值缺少依据。已登记[强纯多固定费用储备](research_20261203_long_specialist_reserve_protocol.md)、[旧获胜组合的股票模型拆到纯腿](research_20261203_residual_specialists_protocol.md)及[实施分红的独立信息](research_20261203_yield_specialists_protocol.md)。

2026-12-03 [配对拆腿](research_20261203_matched_single_sides_results.md)的可学习增量集中在原生空名单，[在强单边上重估](research_20261203_specialist_refits_results.md)没有保住双阶段四指标。原生方向头从旧到实际名单的[逐腿归因](research_20261203_native_roster_shift_results.md)及[完整账户](research_20261203_self_priced_accounts_results.md)已核验。[上证期权活动](research_20261203_option_demand_results.md)与[极端机会分头拟合](research_20261203_tail_opportunity_results.md)均未晋级。

2026-12-03 已登记[五个曾通过验证的实际组合跨策略融合](research_20261203_winner_portfolios_protocol.md)和[按连续26周回撤训练仓位](research_20261203_window_drawdowns_protocol.md)。

2026-12-03 [实际择时机会](research_20261203_direction_opportunity_results.md)在295周和153周的集中度明显不同；[逐股配对](research_20261203_matched_opportunities_results.md)比同名单半仓控制多7.19 bp/周，主费区间跨零。[模型家族认同度](research_20261203_family_conviction_results.md)及[纯多替换表决](research_20261203_incumbent_challenges_results.md)均未晋级。已登记[极端机会分布预测](research_20261203_tail_opportunity_protocol.md)与[逐股配对拆腿](research_20261203_matched_single_sides_protocol.md)。

2026-12-03 [11月四个新成熟周](research_20261203_weekly_extension_protocol.md)与[纯空评分](research_20261203_short_extension_scores_protocol.md)分别登记。核实M6两名成员的六份空腿权重和两个GRU上游曾被清理，新增评分依赖[原SHA重建](research_20261203_m6_member_recovery_protocol.md)及[双前序更正](research_20261203_short_extension_scores_recovery_a002.md)。另登记[正式P6实际两腿方向机会诊断](research_20261203_direction_opportunity_protocol.md)。

2026-12-03 新登记四项独立检验：[上证50ETF认购认沽活动](research_20261203_option_demand_protocol.md)、[原生三账户各自估价](research_20261203_self_priced_accounts_protocol.md)、[五种子逐笔表决纯多换股](research_20261203_incumbent_challenges_protocol.md)、[逐股配对多空机会与同周排序](research_20261203_matched_opportunities_protocol.md)。

2026-12-03 [未来多数交易日选边](research_20261203_session_majority_results.md)事后222.29 bp/周，提前计数8.28至9.88。[财报调权](research_20261203_announcement_drift_results.md)、[八类架构投票](research_20261203_architecture_ballots_results.md)与[保持市场beta](research_20261203_active_risk_projection_results.md)均未产生全面改进。另见[融资反应滚动估计](research_20261203_credit_recalibration_results.md)、[原生案例定价](research_20261203_native_case_returns_results.md)及新登记[两腿名单相对认同](research_20261203_family_conviction_protocol.md)。

2026-12-03 [原生历史案例定价](research_20261203_native_case_returns_protocol.md)用原473周真实收益差、两个互斥年份案例库判断同源股票仓位。

2026-12-03 [融资资金流](research_20261203_margin_flows_results.md)验证主费55.29%，295周降至12.75%，详见[五项锁后组合](research_20261203_independent_timing_review.md)。新登记[融资反应在线估值](research_20261203_credit_recalibration_protocol.md)、[财报披露后的股价反应](research_20261203_announcement_drift_protocol.md)、[八类名单投票与互补](research_20261203_architecture_ballots_protocol.md)。

2026-12-03 [独立多空阶段汇总](research_20261203_independent_timing_review.md)列出四个锁后完整组合及单边证据。[个股尾损约束](research_20261203_constituent_tail_results.md)未提高纯多或已改良纯空的验证收益。[上交所两融资金流](research_20261203_margin_flows_protocol.md)开始比较上行与下行金额。

2026-12-03 [境内期货期限结构](research_20261203_index_futures_curve_results.md)在压力费下验证年化19.82%，主费29.00%未过。[同源逐股和双腿预测](research_20261203_native_twins_results.md)完成12次拟合，全期两臂153周全选多。[固定名单内部尾损优化](research_20261203_constituent_tail_protocol.md)独立检验两条纯腿。

2026-12-03 [纯空额外两周](research_20261203_pure_short_extension_results.md)主费累计11.49%，原M6为12.91%。[纯空接入择时](research_20261203_improved_short_routing_results.md)、[名单换手预算](research_20261203_specialist_turnover_budget_results.md)、[一期与四期预测](research_20261203_native_holding_horizon_results.md)、[逐股非对称损失](research_20261203_native_expectiles_results.md)均完成。另登记[境内股指期货曲线](research_20261203_index_futures_curve_protocol.md)。

2026-12-03 [独立纯空风险预算](research_20261203_specialist_risk_budget_results.md)在153周和295周已读历史双费四指标均胜原M6持续满仓。历史主费7.82%年化、49.29%回撤，均值增量区间跨零。[单种子融合](research_20261203_side_specialist_blends_results.md) · [原生决策树](research_20261203_native_policy_trees_results.md) · [行业收益传递](research_20261203_sector_transmission_results.md) · [组合接入](research_20261203_improved_short_routing_protocol.md) · [一期与四期持有](research_20261203_native_holding_horizon_protocol.md)。

2026-12-03 [境外股票相对强弱](research_20261203_offshore_equity_results.md)、[当前名单相似历史](research_20261203_roster_analogs_results.md)与[跨周期融合](research_20261203_horizon_votes_results.md)已验收。融合验证主费42.44%/回撤11.89%，295周已读历史18.50%/23.42%。[可解释原生决策树](research_20261203_native_policy_trees_protocol.md)检验最差年份的机会损失。

2026-12-03 独立多空后续完成。[可微净值损失](research_20261203_net_wealth_books_results.md)、[原生名单估值](research_20261203_native_sleeves_results.md)、[独立财务选股](research_20261203_characteristic_books_results.md)、[成熟净值在线分仓](research_20261203_delayed_expert_allocation_results.md)、[日历投票](research_20261203_calendar_payoffs_results.md)、[择时与名单周账归因](research_20261203_side_book_attribution_results.md)。宽度和日历在295周已读历史的主费择时贡献为−64.82和−59.50 bp/周。

2026-12-03 独立专家后续：[国内宽度的验证与历史](research_20261203_breadth_payoffs_results.md)、[境外期权波动](research_20261203_overseas_risk_results.md)、[三种预测分仓](research_20261203_expert_consensus_results.md)、[独立公司特征选股](research_20261203_characteristic_books_protocol.md)。

2026-12-03 [独立专家分期结果](research_20261203_side_experts_results.md)与[每日涨跌家数及幅度训练](research_20261203_breadth_payoffs_protocol.md)。首批验证主费38.58%年化、18.24%回撤，分期未过。

2026-12-03 [独立多空专家与情景收益协议](research_20261203_side_experts_protocol.md)。完整配对排序选多，M6冻结模型选空，两种市场收益损失与原P6名单做交叉对照。

2026-12-03 单骨干直接预测真实收益。[首批三组验证](research_20261203_single_p6_returns_results.md)中行业分解主费14.12 bp/周，[条件市场分布的三组验证](research_20261203_single_p6_law_results.md)也未过门。后续[股票联合似然协议](research_20261203_single_p6_joint_protocol.md)用真实收益直接更新 P6 时间注意力块。所有候选各使用一个新 P6，基线仅提供验收指标。

2026-12-10 新P6输入主干配套重训精排与多空头[最终验收](research_20261210_p6_head_refit_results.md)完成：62项退出0，40个前缀、40个精排头、12个方向头及12,544周账核验。完整NN四组均未胜BASE；行业组仅换精排主费60.27%/23.61%，压力回撤34.87%未过。原协议和基线保持。[协议](research_20261203_p6_head_refit_protocol.md) · [运行快照](research_20261203_p6_head_refit_status.md)

2026-12-03 简化方向头达到用户零容差目标：[R32结果、权重与独立验收](research_20261203_rank_reduced_heads_results.md) · [预登记](research_20261203_rank_reduced_heads_protocol.md)。非线性宽度64→32，153周验证和295周历史的双费周账逐周持平；全删非线性未过，正式组合保留。

2026-12-03 数学建模简化组合方向层：[首批共享高斯模型协议](research_20261203_gaussian_direction_protocol.md) · [153周验证](research_20261203_gaussian_direction_results.md) · [成本决策检验](research_20261203_gaussian_cost_protocol.md)。单一条件收益头主费接近原版，压力费周均少2.62bp。第二批复用同一拟合，将预计换仓与借券成本纳入决策。

若成本决策未过双费三指标门，按[对数财富差协议](research_20261203_log_growth_protocol.md)检验直接估计两腿对数增长差的效果，并以40/20只多股的2×2对照区分目标与名单效应。

同一研究的压缩分支：[冻结教师的最小二乘投影](research_20261203_affine_projection_protocol.md)。若金融目标分支均未过门，以训练期正交投影删除无增强32维方向头的残差网络，独立报告对教师的近似误差与对正式组合的净收益。

更新：[费用、复利与投影的实测判决](research_20261203_direction_simplification_results.md)。费用和对数财富差未过验证，删前馈在历史只改两周方向却未过三指标门。后续[双篮子似然重训](research_20261203_basket_likelihood_protocol.md)从原始观测周训练，检验删除手工名单扰动和冻结步骤。

用户于12月3日明确两费档三指标须逐一持平或更好。[零容差协议及a002恢复](research_20261203_basket_likelihood_strict_protocol.md)替代本研究较早的暂定容差；旧尝试原件保留。

2026-12-02 P6 持仓缓冲与多空尾部分位风险网络：[协议](research_20261202_rank_risk_protocol.md) · [完成结果](research_20261202_rank_risk_results.md)。缓冲降换手和回撤，主费净年化未过门。

2026-12-02 多空决策头架构与损失：[协议](research_20261202_direction_head_protocol.md) · [完成结果](research_20261202_direction_head_results.md)。12头1200步，Derf 改判后退步，另两项没有改变验证方向。

2026-12-02 全截面相对收益专家：[协议](research_20261202_cross_rank_expert_protocol.md) · [完成结果](research_20261202_cross_rank_expert_results.md)。验证锁定原/融合名单各半，已读历史两档净年化均下降。

2026-12-02 延续上期持仓与逆向市场信号：[协议](research_20261202_exposure_vintage_protocol.md) · [完成结果](research_20261202_exposure_vintage_results.md)。自适应保留仓位在295周降低约31个百分点周换手，但主费净年化降到50.00%。

2026-12-02 同一篮子风格择时：[协议](research_20261202_style_rotation_protocol.md) · [结果](research_20261202_style_rotation_results.md)。风格重排在历史主费年化58.48%、回撤26.16%，没有过门。

2026-12-02 跨主干多头分仓与条件风险预算：[协议](research_20261202_family_risk_protocol.md) · [结果](research_20261202_family_risk_results.md)。全验证分仓改善，但2020主费退步。

2026-12-02 股票对共振与同侧持仓集中度：[协议](research_20261202_pair_diversity_protocol.md) · [结果](research_20261202_pair_diversity_results.md)。贪心去重历史双费年化略升，主费最大回撤持平。

2026-12-02 全市场日线宽度与多空状态：[协议](research_20261202_breadth_guard_protocol.md) · [结果](research_20261202_breadth_guard_results.md)。验证20次强冲突，直接反向收益升、回撤也升。

2026-12-02 五种子排名投票与仓位：[协议](research_20261202_rank_votes_protocol.md) · [结果](research_20261202_rank_votes_results.md)。验证锁定各占20%资金的BAG，历史主费降至52.49%。

2026-12-02 成交量推算的持有成本与股票彩票特征：[协议](research_20261202_cost_basis_protocol.md) · [结果](research_20261202_cost_basis_results.md)。历史双费年化上升，主费回撤升0.15个百分点。

2026-12-02 同篮子尾部风险预算：[协议](research_20261202_tail_budget_protocol.md) · [结果](research_20261202_tail_budget_results.md)。风险配平缩小了主费回撤差，25.01%仍未过门。

2026-12-02 从20日价格和成交路径学习的卷积排序：[协议](research_20261202_daily_conv_protocol.md) · [结果](research_20261202_daily_conv_results.md) · [首个成功候选两周补评登记](research_20261202_mature_extension_protocol.md)。卷积重排在历史主费年化56.49%。

2026-12-02 已成熟的两篮子收益与在线选择专家：[协议](research_20261202_expert_router_protocol.md) · [结果](research_20261202_expert_router_results.md)。五种动态规则均未过2020主费用门。

2026-12-02 弱市场中限制多头敞口或下行beta：[协议](research_20261202_trend_defense_protocol.md) · [结果](research_20261202_trend_defense_results.md)。24个验证弱市多头周，三政策均未改善父模型回撤。

2026-12-02 九个方向头的意见分歧与仓位：[协议](research_20261202_vote_confidence_protocol.md) · [结果](research_20261202_vote_confidence_results.md)。分歧缩仓验证减回撤，主费年化也降。

2026-12-02 B0与P6的个股名次一致性：[协议](research_20261202_stock_agreement_protocol.md) · [结果](research_20261202_stock_agreement_results.md)。验证选择重排，历史收益下降，回撤上升。

2026-12-02 市场调整后的回报路径与配对损失：[执行协议](research_20261202_residual_path_protocol.md) · [结果](research_20261202_residual_path_results.md)。融合后历史双费年化上升，主费回撤高0.059个百分点。

2026-12-02 完整换向与一周借券费用预留：[执行协议](research_20261202_cost_reserve_protocol.md) · [结果](research_20261202_cost_reserve_results.md)。统一留现改善全期，但截至2025主费年化落后0.026个百分点。

2026-12-02 按多空方向分别预留费用：[执行协议](research_20261202_side_reserve_protocol.md) · [首个通过的历史候选、四组合归因及两周补评](research_20261202_side_reserve_results.md)。295周主费净年化60.48%、周回撤24.88%，压力费33.91%/30.89%；两周均亏损、累计少亏约0.12个百分点，未来稳定性待验证。

2026-12-03 完整P6市场与行业输入对照完成：[协议](research_20261202_p6_input_protocol.md) · [结果与逐项归因](research_20261203_p6_input_results.md) · [执行验收](evidence/20261203_p6_inputs/execution.json)。20次八轮全部完成，四臂原择时组合双费年化均低于基线；行业强弱改善固定50/50辅助对照。

2026-12-02 真实市场和行业K线与全A广度：[执行协议](research_20261202_market_bar_protocol.md) · [输入对照与实测结果](research_20261202_market_bar_results.md)。国证A指30维AUC .595高于原六维.459；全部44维主费30.92%/15.77%，收益未过验证门。

2026-12-02 行业K线30维共享排序：[执行协议](research_20261202_industry_bar_probe_protocol.md) · [输入对照与实测结果](research_20261202_market_bar_results.md)。行业30维秩相关.035，直接5周动量.069，两维拟合.065。

2026-12-02 同一国证A指6维、压缩6维及30维：[执行协议](research_20261202_market_bar_width_protocol.md) · [输入对照与实测结果](research_20261202_market_bar_results.md)。同源选6维、PCA6和完整30维AUC分别.481、.490、.595，配对区间见报告。

共同尺度残差安全门（2026-12-01完成）：[协议](research_20261201_safe_residual_gate_protocol.md) · [结果](research_20261201_safe_residual_gate_results.md)。多空共享单一lambda、共同标准化group+stock，2019偏好0.25但2020偏好0；无非零lambda同时过两折门，锁回0。2021+ SAFE与BASE逐周收益/换手精确一致，证明“发布至少持平”来自显式零回退，不来自非零拟合的天然保证；停止扩展。

外部时序残差与主干输出数学适配（2026-12-01完成）：[协议](research_20261201_surrogate_residual_suite_protocol.md) · [完整结果](research_20261201_surrogate_residual_suite_results.md)。有效a002显式把连续收益差二值化为方向；方向残差验证虽改善BASE但未胜RAW_C，主干HIER在2020周均落后33.66bp，两门均FAIL。2021+整体RESID的正反转不用于放行；baseline不改，不扩全截面外部adapter/末层解冻。a001标签错误与哈希漂移失败证据保留。

多视图时序桥接（2026-12-01完成验收）：[判决与验收](research_20261201_multiview_bridge_review.md) · [完整对照](research_20261201_multiview_bridge_results.md) · [协议](research_20261201_multiview_bridge_protocol.md)。24头2400步、13570周账/138分期指标及4130参考周账独立复核通过。当前P6名单主费/压力年化：FREE_C 33.29/9.20%、FREE_K 30.85/6.40%，均低于baseline60.01/33.45%；直接桥接295周全空，残差持平源于方向零改动。历史已读，停止扩展，不改baseline。

旧BCE外部embedding差距诊断（2026-12-01只读完成）：[曲线、梯度、取层与冻结分析](research_20261201_pretrained_old_bce128_diagnosis.md)。Kronos两头best6早于冻结、训练拟合显著强于验证；六外部头所选点投影梯度与验证均冲突。实际D→128→32两层共同f10，Chronos取历史末patch而预测头用forecast-query，实例loc/scale未接头。不能分摊因果；建议先单独放开新adapter再比取法，未新增训练/测试预测或更改队列。

长任务与 GPU 队列（2026-12-01默认政策）：[耐久执行政策](durable_execution_policy.md) · [本轮中断诊断归档](research_20261201_queue_interruption_diagnosis.md)。后续训练、评分、数据构建及依赖流水线默认使用系统宿主托管的单一集中 worker、冻结 attempt、显式依赖、可判定过期的 lease 和完整恢复验收；当前已安全运行的链不为迁移而中断。

P6 单可学习 attention-sink 三seed对照（2026-12-03完成）：[最终结果](research_20261203_attention_sink_results.md) · [验证晋级门](research_20261202_attention_sink_protocol.md) · [论文证据](research_20261202_attention_sink_register_evidence.md)。验证主费LS50均值+1.38bp/周，epoch8 NLL和RankIC退步，未晋级。

P6 固定路由分组 FFN 单 seed（2026-12-02完成）：[完整结果](research_20261202_grouped_ffn_results.md) · [父批协议](research_20261201_grouped_ffn_single_seed_protocol.md) · [AP-gated协议](research_20261201_grouped_ffn_ap_protocol.md) · [队列恢复](research_20261202_grouped_ffn_queue_recovery.md)。最后block替换4/384神经元；行业组历史主费年化21.89%对父21.39%，但Sharpe略降、回撤升且逐周区间跨零；GMM历史收益退步，AP为17.92%且相对父−5.63bp/周的L8区间完全低于零。单seed不晋级，不改baseline、不扩多seed或按历史调聚类。

P6 梯度行业族与固定路由 FFN 容量对照（2026-12-02完成）：[完整结果](research_20261202_industry_cluster_moe_results.md) · [协议](research_20261202_industry_cluster_moe_protocol.md) · [运行状态](research_20261202_industry_cluster_moe_status.md)。29个训练期行业梯度签名经Ward锁为2族（21/8行业，silhouette .234，半期ARI .207）；最后block专属4/64/384神经元的历史主费年化为20.77/20.14/12.45%，父P6为21.39%。384整层FFN固定MoE工程可行但明显退步，K2聚合也未优于旧29行业FFN4；六job退出0，baseline不改、不扩完整block或多seed。

研究流水线终态后恢复会话（2026-12-01首次实回调失败）：[接法、实际失败与证据](research_20261201_research_chat_callback.md)。17:35按计划触发，但CLI被原会话active writer写锁拒绝，退出1；独立CLI探针成功未覆盖此情形，不能视为已接通原会话恢复。原31研究作业已成功，失败回调保留且未重发。

P6 软行业注意力池化（2026-12-04完成）：[完整结果](research_20261201_soft_industry_pool_results.md) · [冻结协议](research_20261201_soft_industry_pool_protocol.md) · [故障与恢复](research_20261203_soft_industry_recovery.md)。G0/G1软池化验证增量均为负且仅1/3 seed同向；有效权重比例接近1，基本退化等权。按停止线结束，不扩lambda、温度、软聚类或图网络，保留硬行业等权汇总。

旧473周BCE接外部可学习128维投影（2026-12-01完成）：[判决与验收](research_20261201_pretrained_old_bce128_review.md) · [完整机器表](research_20261201_pretrained_old_bce128_results.md) · [协议](research_20261201_pretrained_old_bce128_protocol.md)。24头2400步、10030周账及102指标通过，旧六头参数误差0。当前P6线性book固定5% Kronos净年化32.53/7.69%、Chronos20.15/−1.52%，登记baseline60.01/33.45%；两者回撤更大，旧book亦退步。原634冻结参考与708公共任务分列；历史已读与预训练重叠限制保留，按停止线不扩训、不改baseline。

P6 截面行业内/跨行业残差（2026-12-03完成）：[完整结果](research_20261201_dyt_cs_industry_results.md) · [冻结协议](research_20261201_dyt_cs_industry_protocol.md) · [一手文献核验](research_20261201_sector_neutrality_evidence.md)。G1验证为+3.122bp/周且2/3 seed为正，G05仅1/3；但industry-only Sharpe三seed均负。保留硬行业结构，G1仅作待独立确认候选，不以已读历史选择G05。

P6 DyT、稀疏截面与显式符号增量（2026-12-03完成）：[完整结果](research_20261201_dyt_cs_followup_results.md) · [冻结协议](research_20261201_dyt_cs_followup_protocol.md) · [运行恢复](research_20261203_dyt_cs_recovery_incident.md)。仅DYT_SELF通过验证门（+12.163bp/周，3/3 seed为正）；DyT×Entmax无稳定交互，显式符号×幅度停止。历史SELF平均Sharpe仍高于DYT_SELF，不改baseline。

P6 DyT与一层全截面首轮（2026-12-01完成）：[冻结协议](research_20261201_dyt_cs_protocol.md) · [结果](research_20261201_dyt_cs_results.md) · [验收与运行交接](research_20261201_dyt_cs_status.md)。三seed四新臂已完成并正式收尾；原BASE复用。结论与继续路线以结果页为准。

冻结外部表示预测周度全多空（2026-11-30完成）：[协议](research_20261130_pretrained_longshort_protocol.md) · [判决与验收](research_20261130_pretrained_longshort_review.md) · [全量结果](research_20261130_pretrained_longshort_results.md)。固定443/123/295，48头4800步、四套编码740块与11800周通过独立验收。固定5% Kronos年化22.60/1.23%、Chronos5.87/−12.70%，同头local38.29/13.25%，登记baseline60.01/33.45%；Chronos还低于随机/打乱。历史含预训练重叠、无独立确认，按停止线结束扩展，不改baseline。

P6 DyT 与周度全截面 Transformer（2026-11-30设计提案，未执行）：[逐层形状审计、模块 seam、1层/4头参数预算及 softmax/entmax/符号/阈值对照](research_20261130_dyt_cross_sectional_transformer_proposal.md) · [一手来源证据](research_20261130_cross_sectional_transformer_evidence.md)。11 个 LayerNorm(128) 可直接按官方形状换 DyT；8 个 Q/K RMSNorm(32) 形状兼容但后置。全截面首轮固定 1 层 d128/4头/FFN256，以普通 softmax、同容量 SELF 和固定 1.5-entmax 配对；未启动训练或改队列。

48维旧BCE迁移当前P6线性组合（2026-11-24完成）：[协议](research_20261124_p6_linear_bce48_transfer_protocol.md) · [全部指标/归因/验收](research_20261124_p6_linear_bce48_transfer_results.md)。同295周、固定新P6线性名单，48固定5%全多空10/30bp年化62.93/35.86%、回撤24.96/26.95%，登记32为60.01/33.45%、24.96/31.96%；宽档压力回撤略增。5900周独立复算通过，区间跨零、非独立测试，不替换baseline。

固定新P6标签的BCE状态通道消融（2026-11-24完成）：[协议](research_20261124_bce_state_channel_protocol.md) · [结论与独立验收](research_20261124_bce_state_channel_review.md) · [完整机器表](research_20261124_bce_state_channel_results.md)。18头1800步、4720周通过。固定5%补状态年化35.99/10.21%、MDD54.49/60.32%，收益点估计升但回撤升，删最强3周增量转负；旧z按新任务重训仅11.77/−9.45%，不替换旧冻结baseline。

固定473周只扩宽BCE（2026-11-24完成）：[协议](research_20261124_bce_width_only_protocol.md) · [32/48/64同口径结果](research_20261124_bce_width_only_results.md)。新增48六头、复用12头，24指标7080周；48历史点估计改善，64退步且验证选64，区间跨零，不替换baseline。

旧BCE迁移与新原生BCE差距诊断（2026-11-24）：[事实/控制实验/机制与边界](research_20261124_bce_native_transfer_diagnosis_results.md)。同新标签旧473准确率57.29%/AUC.551，新44350.51%/.490；仅只读诊断。BCE未直接读取新P6完整市场预测状态，因果消融尚未做；旧优势有检查点和历史选择敏感性。

旧三向量融合单BCE（2026-11-23完成）：[协议](research_20261123_bce_vector_fusion_protocol.md) · [同口径结果](research_20261123_bce_vector_fusion_results.md)。24头80指标，单头均未超原三头，拼接最接近；不替换当前组合baseline。[学习曲线也完成](research_20261124_bce_learning_curve_results.md)：108头验证选128周，但测试收益/概率评分退步，未建立scaling law。

新P6线性五编码器BCE（2026-11-24完成）：[协议](research_20261123_p6_linear_five_encoder_bce_protocol.md) · [三头修复、五头及baseline结论](research_20261124_p6_linear_five_encoder_bce_review.md)。同443/123/295、公共名单和两费档，新五头固定5%年化22.87%/−0.41%、MDD53.29%/59.22%；新三头20.83%/−1.99%，均低于旧冻结baseline。原三头批已恢复完成，全部指纹与周账独立复算通过。

**当前研究组合 baseline（2026-11-23用户确认）**：[新P6＋原线性精排＋旧冻结5%BCE](combination_baseline.md) · [72文件身份清单](evidence/20261123_combination_baseline/manifest.json)。五seed42–46实际排名集成、全多空切换；10/30bp全期净年化60.01/33.45%、MDD24.96/31.96%。后续组合研究默认对照此登记，具体历史批次依原协议比较。

旧BCE架构/损失口径澄清（2026-11-23）：[每项条件、准确率与单位](research_20261123_bce_comparison_conditions.md)。44.69bp/周对应同曲线24.92%年化；283周/276完整标签准确率与当前295周不能混表。

旧BCE各自best邻域（2026-11-23完成验收）：[协议](research_20261123_bce_best_neighborhood_protocol.md) · [全部邻域/选择与判决](research_20261123_bce_best_neighborhood_acceptance_results.md)。150头784指标231280周；两增强验证锁+4，测试未胜旧BCE。固定5%同步±1较稳但±12中位42.87/23.33%，seed44单动±1敏感，属于窄高收益区而非宽平台。

新P6线性443周配对BCE（完成）：[协议](research_20261123_p6_linear_native_bce443_protocol.md) · [完整逐年与配对结果](research_20261123_p6_linear_native_bce443_results.md)。固定5%全切换：新443周BCE年化20.83%/MDD53.21%/Sharpe0.714，匹配旧443周为51.39%/24.96%，原473冻结参考为60.01%/24.96%。新旧两家族0/5%全保留，旧473仅作完整训练参考。

新P6＋冻结线性＋旧BCE加空侧RankNet（2026-11-23完成）：[协议](research_20261123_p6_linear_short_ranknet_protocol.md) · [结论与验收](research_20261123_p6_linear_short_ranknet_review.md) · [全部结果](research_20261123_p6_linear_short_ranknet_results.md)。五个八轮主干、17,700周账完成。首周全期10/30bp年化61.91/35.09%，去2026为55.34/29.61%，略低于原版55.62/29.81%；全程新空腿收益下降，压力回撤增大，未得稳健叠加。

B0、P6 首周规则成熟新增周补评（2026-11-23完成）：[补评登记与等待边界更正](research_20261123_short_ranknet_mature_protocol.md) · [三组双费用及首周增量](research_20261123_short_ranknet_mature_results.md)。已补10月30日和11月6日共96条账本，后者触发多切空。B0首周较原版累计多0.74个百分点，P6少约1.04个百分点，两档回撤均略增；首周与全程新空腿路径相同。未来签档时间曾被误作全部结果前置条件，现纠正。

新P6线性原生BCE（2026-11-23训练输入不兼容，待选择）：[协议](research_20261123_p6_linear_native_bce_protocol.md) · [交接与后续结果](research_20261123_p6_linear_native_bce_results.md)。新名单/向量/对应标签沿旧40/10、三编码器0/5%、六头f10训练，前序已完成；首次导出发现旧473训练周中30周新P6无可用股票，六头未训练，需选择训练输入/日期桥接，尚无新绩效。

新P6＋线性接冻结BCE（2026-11-23完成）：[协议](research_20261123_p6_linear_frozen_bce_protocol.md) · [全期/逐年/压力对比](research_20261123_p6_linear_frozen_bce_results.md)。主费集成60.01%/MDD24.96%，压力33.45%/31.96%；收益增量区间跨零，未全面胜过B0旧线性费用风险。4720周复算与旧对照复现通过，不重训BCE。

BCE逐更新细扫（2026-11-23完成）：[协议](research_20261121_bce_local_updates_protocol.md) · [验证邻域/锁定测试验收](research_20261123_bce_local_updates_acceptance_results.md)。四组132—156更新、600头完成；原/删/加/删加两增强分别选132/153/141/135，均未超旧BCE年化；不能据此确认旧best邻域稳定。

ARIS 项目技能与只读试审计（2026-11-21）：[使用与兼容规则](aris_research_skills.md) · [审计协议](research_20261121_aris_readonly_audit_protocol.md) · [结果与增益](research_20261121_aris_readonly_audit_results.md)。安装三个仅显式调用的项目适配版，保留既有研究规则。冻结BCE七集成批8260周、28全期/168年度及28配对数值复算通过；新增来源追溯WARN：旧审计助手指纹不匹配、实际调用依赖覆盖不足，尚未确认收益错误。未改原批、未训练或扩实验；仅实验审计做了实批试用。

SCNet 远端训练（2026-12-11）：新服务器训练默认走[高性能计算 Slurm 作业提交](scnet_hpc_runbook.md)。华中一区 BW 已验收 PyTorch 2.5.1 / DTK 25.04.2。作业 1396969 用 P6 真实小样本完成前后向，连续两轮与跨进程续训状态逐项一致，手册有完整复跑命令。旧入口见 [Notebook 手册](scnet_notebook_runbook.md) · [腾讯云监控与回传](scnet_cloud_monitor.md)。

全历史股票多头与期权空侧替换（2026-11-21完成）：[协议](research_20261120_stock_option_short_v2_protocol.md) · [三组双费档完整结果](research_20261120_stock_option_short_v2_results.md)。训练截至2022，验证/测试各18个月，九主干八轮和5400条期权周账验收通过。测试基础费三seed均值年化S/SI/SIO纯多78.45/84.41/77.63%，认沽净盈利优选24.54/28.90/26.44%；两规则全部成员较自身纯多年化降低。HO共享头冷启动，无期权回退全多。

P6组合旧线性五seed（完成）：[协议](research_20261120_p6_muon_linear_seeds_protocol.md) · [逐年四指标与稳定性](research_20261120_p6_muon_linear_seeds_results.md)。新P6旧线性五seed集成年化20.88%/MDD20.30%/Sharpe1.350/周均换手165.07%，回撤低于自身1/5成员；相对直接集成年化差+2.34、MDD改善-6.21个百分点。

同一冻结BCE接七种五seed选股集成（2026-11-20完成）：[协议](research_20261120_ensemble_frozen_bce_protocol.md) · [全期/逐年四指标/费用对比](research_20261120_ensemble_frozen_bce_results.md)。295周共同信号不重训BCE，七个固定50/50端点逐周复现。10bp新P6最高年化55.74%/MDD25.90%，旧线性51.93%/26.71%；30bp旧线性33.15%/27.69%优于新P6成本风险折衷，不把新选股收益当BCE预测更准。

主干删30/加46周与更新匹配（2026-11-21完成验收）：[冻结协议](research_20261120_bce_week_components_protocol.md) · [原完整结果](research_20261120_bce_week_components_results.md) · [独立验收与归因](research_20261121_bce_week_components_acceptance_results.md)。9轨迹96头、152组44840周独立回放通过；仅删组138→144更新使固定3全切换年化25.98/7.91%恢复45.69/25.54%，但共同日期和best仍受交互/选轮影响，旧best固定5%未被全面超过。

P6组合完成及后两批队列复核（2026-11-20）：[同口径集成、逐年四指标及稳定性](research_20261120_p6_pseries_judge_queue_review.md)。P6＋Muon＋SquaredReLU集成18.54%/MDD14.08%/Sharpe1.270，对原P6 12.31%/26.47%改善，回撤低于自身4/5成员；压力年化−1.95%，未全面胜过旧线性或30＋128。P系列25/30前缀完成，第26个在训；128全比较五seed仍等待。三批状态以各自state/日志为准，未完成批次无完整新历史绩效。

P4、P6 空侧跨界 RankNet 与首周规则（2026-11-21 完成）：[协议](research_20261120_p4_p6_short_ranknet_protocol.md) · [队列时间线、三组双费档与删周结果](research_20261120_p4_p6_short_ranknet_results.md)。前两批完成后自动接续，八个新主干和 14,160 条周账验收通过。去掉 2026 后首周规则在 P4 落后原版，P6 两档周均净差 +2.81/+2.65 bp；再去掉 P6 最强三周后，两档累计净收益差转负。

128维全比较裁判五seed（完成）：[协议](research_20261120_anchor_judge_seeds_protocol.md) · [逐年四指标与稳定性](research_20261120_anchor_judge_seeds_results.md)。候选池全比较五seed集成年化18.41%/MDD15.31%/Sharpe1.353/周均换手122.05%，回撤低于自身4/5成员。三个同口径五seed对照、64800周账本及发现seed42复现通过，非全股票池全比较。

空侧 RankNet 多切空首周前瞻验证（B0 已签首周）：[前瞻协议](research_20261120_short_ranknet_prospective_protocol.md) · [冻结与签档](research_20261120_short_ranknet_prospective_status.md)。11 月 20 日方向由空转多，三组同一多腿，11 月 30 日 18:00 后待核对成熟收益。

P6 加入 B0 首周规则前瞻验证（2026-11-23核对）：[共同前瞻协议](research_20261121_p6_short_ranknet_prospective_protocol.md) · [签档与成熟状态](research_20261121_p6_short_ranknet_prospective_status.md)。各家族 seed43–46、同一冻结 BCE、三组两档。11 月 20 日预测已留档，11 月 27 日签档进程在等待。两个已成熟新增历史周的比较已另行完成，见本页补评入口。

128维精排完成及后续队列复核（2026-11-20）：[集成/逐年四指标/稳定性汇总](research_20261120_anchor_p6_pseries_queue_review.md)。128线性与30＋128集成年化17.96%/18.43%、MDD14.44%/14.41%，相对旧线性回撤低2.26/2.29个百分点但收益较低，仍高于B0直接MDD12.75%；组合集成回撤低于自身5/5成员。P6优化器目前完成4/9新八轮训练、seed44组合在跑，P系列线性继续等待，尚无后二批完整绩效。实时核对各批state/日志，不用旧等待快照判断当前进度。

空侧 RankNet 冻结 BCE 多切空首周（2026-11-20）：[协议](research_20261120_short_ranknet_transition_protocol.md) · [首周回放与删周](research_20261120_short_ranknet_transition_results.md)。固定原 BCE，首周用新空腿、续空回 B0。2021–2025 对 B0 为 +4.64/+4.46 bp/周，删自身最大五周后转负。

P6优化器与P系列线性精排顺序队列（2026-11-20）：[P6协议](research_20261120_p6_muon_seeds_protocol.md) · [P6交接/后续结果](research_20261120_p6_muon_seeds_results.md)；[P系列线性协议](research_20261120_pseries_linear_seeds_protocol.md) · [交接/后续结果](research_20261120_pseries_linear_seeds_results.md)。先等已登记锚点/2×2批，再九个八轮P6配对主干；后接原P4/P6/新P4配方各五seed的30个滚动前缀与30个旧线性头及排名集成。预算/切分/费用不变，已通过CPU兼容和回放自检，未开始新GPU训练；实时以各批state/日志为准。

P4五seed与128维精排队列复核（2026-11-20）：[同口径汇总与逐年四指标](research_20261120_p4_anchor_queue_review.md)。P4批已完整完成，Muon＋SquaredReLU对原P4收益/Sharpe/回撤均5/5改善；集成19.13%/MDD14.92%只低于自身3/5成员，B0直接集成MDD12.75%仍更低，30bp压力候选年化−1.36%。128维首轮导出因154/153周参考范围不一致失败，已修复并恢复等待当前GPU，尚无新精排绩效；实际状态核对原state及recovery_20261120日志。

空侧 RankNet 与冻结 BCE 归因（2026-11-20）：[协议](research_20261120_short_ranknet_bce_attribution_protocol.md) · [方向、成本与删周结果](research_20261120_short_ranknet_bce_attribution_results.md)。2021–2025 冻结 BCE 增量来自选空仓位及避开选多周的空腿拖累。整年去掉 2024 后仍为正，去掉贡献最大的五周后转负。

固定 B0 Top20 的三品种认沽空腿（2026-11-20 完成）：[冻结协议](research_20261120_option_put_rotation_protocol.md) · [两费档收益、回撤及原股票/BCE同周比较](research_20261120_option_put_rotation_results.md)。920 条周账验收通过。共同90周基础年化原满仓B0 35.57%、固定MO 32.11%、动态29.04%、旧BCE全切换57.63%；BCE与期权沿用各自股票名单。动态规则未显示跨期回撤改善。

股票、指数价量与期权曲面三臂从头训练（2026-11-20 完成）：[冻结协议](research_20261119_stock_option_joint_protocol.md) · [结果与验收](research_20261119_stock_option_joint_results.md)。共同 96/51/42 周，3 臂 × 3 seed × 8 轮。固定第 8 轮，SIO 相对 SI 在 2025 验证差值区间跨零，2026 复检均值两档降低。

境内期权建模与股票保护会话归档（2026-11-19）：[统一入口](research_20261119_option_session_archive_results.md)。集中记录数据覆盖、IO 首轮、曲面 GRU、CUDA 逐合约注意力及 IO/HO/MO 单训与联训结果。

IO、HO、MO 联合训练与保护（2026-11-19）：[协议](research_20261119_io_ho_mo_hedge_protocol.md) · [覆盖与结果](research_20261119_io_ho_mo_hedge_results.md)。以同一 B0 L20 为底仓，固定 MO 的 2026 累计最好，固定 IO 最差周风险较低；三品种 Ridge 联训无稳定增量。

[可点击的实验改动树](experiment_tree.html)可按改动展开，也可从 B0、P4、P6 和旧 BCE 沿对照、复用和组合关系查看各批。[供 AI 读取的关系数据](experiment_tree.json) · [新增实验与更新说明](experiment_tree.md)。

主干训练周×标签口径2×2（2026-11-20完整验收）：[协议](research_20261119_bce_backbone_factor_protocol.md) · [全部指标/准确率与原因分解](research_20261120_bce_backbone_factor_acceptance_results.md) · [原始结果](research_20261119_bce_backbone_factor_results.md)。12主干/48头、88指标/25960周验收；全旧三best与原旧权重逐张量误差0、旧BCE逐周复现。e3无增强全切换A/B/C/D年化44.22/36.44/43.37/30.96%（10bp）；共同验证best为50.01/44.43/44.10/32.72%。日期直接因素较大，标签与选轮联动及负交互亦有影响；净差主要在择时毛收益，78/80均值区间跨0。全旧best固定5%仍为51.41/31.97%，均属已读历史复检。

截至 2026-11-19 的跨批对照见[实验对照报告](research_20261119_experiment_comparison_results.md)。首表给出按原口径匹配的效应大小。附表索引各批状态、原值、逐年分腿、费用、同 seed 差值、锁及缺失证据。活动队列状态为报告截点快照。

B0后层128维线性精排与原特征组合（2026-11-19 16:08排队）：[冻结协议](research_20261119_anchor_linear_seeds_protocol.md) · [输入盘点/运行交接/后续结果](research_20261119_anchor_linear_seeds_results.md)。两组线性各五seed及排名集成，对照旧线性/直接；旧MLP及候选裁判按原seed42迁移，full/Swiss6/淘汰共头。已经用128维的全池/滚动锚点裁判不重复改造。后台等待P4五seed完整批次，实际进度见 outputs/anchor_linear_seeds_v1/state.json 和日志，尚无新收益结论。

空侧跨界 RankNet 主干（2026-11-19 完成）：[配对协议](research_20261119_short_ranknet_protocol.md) · [互补、回撤与去掉 2026](research_20261119_short_ranknet_results.md)。seed43–46 固定 B0 多腿，与 B0 和旧混搭配对，14,160 条周账本通过复核。10 bp 50/50 前缀较 B0 +0.22 bp/周，同冻结 BCE 较 B0 和旧混搭分别 +4.71 和 +3.94 bp/周，区间均跨零。

B0各seed原生best固定旧40/10任务（2026-11-19完成）：[协议](research_20261119_bce_b0_best_protocol.md) · [完整结果与方向/费用归因](research_20261119_bce_b0_best_results.md) · [最终证据](evidence/20261119_bce_b0_best/final_v2/README.md)。best1/6/3对原e3/e3/e3，固定473/123/295、旧20/10与0/5%；30头实训、64指标/18880周，旧/e3共4720周复现。best全切换36.36/19.03%、36.89/21.11%高于e3但低于旧BCE；毛收益下降，净改善来自交易/券费节省。旧特征源0换向，验证选f30与free并列，未消除差距。

跨界 RankNet 多空腿替换（2026-11-19）：[配对协议](research_20261119_ranknet_legs_protocol.md) · [双亏、互补、冻结 BCE 与去掉 2026](research_20261119_ranknet_legs_results.md)。seed43–46 原权重与原锁定分数，18,880 条回放完成。主费 50/50 周收益增量来自换空，多腿单换走弱。去掉 2026 后换空净收益点估计仍正，冻结 BCE 最大回撤高于 B0。

P4与Muon＋Squared ReLU五seed配对及排名集成（2026-11-19 15:30已启动）：[冻结协议](research_20261119_p4_muon_seeds_protocol.md) · [运行交接/后续结果](research_20261119_p4_muon_seeds_results.md)。两臂seed42–46，补八个八轮训练，RankNet完整完成后已开始P4 seed43；153验证/297历史、两费档和原P4原单位三轮融合不变。原候选seed42权重被其它会话清理，保留的评分/锁/清理SHA链单列审计例外。进度核对 outputs/p4_muon_seeds_v1/state.json、supervisor日志及report/complete.json，不把启动当成低回撤已复现。

本地存储清理（2026-11-19完成）见[盘点与执行结果](storage_audit_20261119.md)，包括实盘、baseline、各方向保留权重和实际释放空间。

第二轮只留结果和权重去重（2026-11-20完成）见[实际释放及剩余占用](storage_cleanup_20261120_weights.md)。

固定旧任务的投影冻结10/30/不冻结（2026-11-19完成）：[协议](research_20261119_bce_freeze_steps_protocol.md) · [完整结果](research_20261119_bce_freeze_steps_results.md) · [证据](evidence/20261119_bce_freeze_steps/README.md)。54头新训、5400步记录，72指标/21240周；前10/30步前缀恒等和原f10 7080周复现。六组验证BCE均选不冻结，但测试收益未稳定改善；B0 f30有局部收益改善，P6 free后期头91/88步有验证拟合收益，未消除新旧差距。

固定旧40/10仅换向量来源（2026-11-19完成）：[协议](research_20261119_bce_old_roster_vectors_protocol.md) · [完整结果](research_20261119_bce_old_roster_vectors_results.md) · [证据](evidence/20261119_bce_old_roster_vectors/README.md)。旧/B0/P6各三编码器，公共旧名单/标签/708变体，18头全部重训，原473/123/295及统一旧20/10。全多空无增强年化旧50.01%/30.91%、B0 34.11%/14.03%、P6 19.54%/6.67%；换回旧任务均恢复部分收益，仍低于旧向量。24指标/7080周与旧2360周复现验收通过。

跨界 RankNet 四个补充种子（2026-11-19）：[配对复核协议](research_20261119_ranknet_seeds_protocol.md) · [互补、回撤和 2024 年集中度](research_20261119_ranknet_seeds_results.md)。8 份验证锁和 11,888 条周账本验收通过。50/50 空腿共同弱周改善，双亏均值持平。冻结 BCE 收益优势与 seed42 的 2024 增益均未稳定复现。

B0直接/线性集成排名混合（2026-11-19完成）：[冻结规则](research_20261119_rank_blend_protocol.md) · [逐年与两端对比](research_20261119_rank_blend_results.md)。仅验证Sharpe选出线性75%，历史18.71%/MDD17.38%/Sharpe1.341；回撤高于直接12.75%及线性16.70%，未达到折衷目标。50%历史19.42%/16.17%较好但未据此改选。13500账本及选权/完整排名独立验收通过，无新增训练。

IO 逐合约报价 CUDA 注意力（2026-11-19）：[协议](research_20261119_io_quote_attention_protocol.md) · [结果](research_20261119_io_quote_attention_results.md)。RTX 4060 两主权重加十六滚动拟合。固定合约 IV 误差优于 GRU 但高于持平，开放选择未稳定改善方向、买跨式和保护。

旧线性精排五seed与排名集成（2026-11-19完成）：[协议](research_20261119_linear_seed_ensemble_protocol.md) · [逐年四指标/稳定性](research_20261119_linear_seed_ensemble_results.md)。旧方法与seed42精确复现，十头原预算完成。线性相对各自直接年化/Sharpe为4/5较高，年化均值18.20%对15.63%、std1.33对2.60个百分点；线性排名集成18.79%/MDD16.70%/Sharpe1.317，相对直接集成17.02%/12.75%/1.313提高收益但扩大回撤，非降回撤升级。

三主干融合公共40/10名单BCE（2026-11-19完成）：[协议](research_20261119_bce_fused_three_protocol.md) · [完整结果](research_20261119_bce_fused_three_results.md) · [证据](evidence/20261119_bce_fused_three/README.md)。12头实训，原473/123/295、原锁定及融合20/10两类执行，136指标/40120周完成。原锁定交易名单的32个年化配对中，本次融合信号高于只换向量10个，高于旧BCE0个。

B0/P6三个真实编码器的40/10信号（2026-11-19完成）：[固定名单/标签协议](research_20261119_bce_three_encoder_protocol.md) · [完整结果](research_20261119_bce_three_encoder_results.md) · [证据](evidence/20261119_bce_three_encoder/README.md)。六独立主干身份审计、12头实训、88指标完成；B0无增强全切换自身20/10为23.72%/9.34%，固定5%22.80%/8.75%，P6两组4.11%/−11.68%；各关系年化均未超同增强旧三编码器。补齐编码器数量没有补齐旧新差距，不能把旧集成收益推广到新家族。

IO 原生期权曲面与选合约（2026-11-19）：[协议](research_20261119_io_native_protocol.md) · [结果](research_20261119_io_native_results.md)。20 个期限和价值度节点、两套原生权重、固定/扩训练限制/开放回放完成。IV 误差高于持平基线，开放合约未稳定改善方向、买波动和股票保护。

双端选股与多空互补主干（2026-11-19）：[头尾 RankIC 复算与提案](research_20261119_backbone_complementarity_proposal.md) · [端到端四组协议](research_20261119_backbone_complementarity_protocol.md) · [互补、逐年净收益与回撤](research_20261119_backbone_complementarity_results.md)。四组完成。新主干已改变硬名单，JOINT 的互补增量未通过验证，RANK 同冻结 BCE 的历史收益有改善线索。

旧40/10独立重训与接线审计（2026-11-19）：[协议及单编码器增量](research_20261119_bce_old_retrain_audit_protocol.md) · [结果](research_20261119_bce_old_retrain_audit_results.md) · [证据](evidence/20261119_bce_old_retrain_audit/README.md)。16头新训；原数据与当前Q1两臂0换向复现旧信号；3912篮子价格标签、12新路线输入/首步/选中验证核对通过。单旧编码器后B0固定5%差距显著缩小，不能将三编码器优势全部归为新架构差。

境内期权模型与股票保护（2026-11-19）：[整体研究方案](research_20261119_option_model_proposal.md) · [一手证据](research_20261119_option_model_evidence.md) · [IO 协议](research_20261119_io_weekly_protocol.md) · [IO 首批结果](research_20261119_io_weekly_results.md)。重建沪深300股指期权合约及曲面，完成固定策略、三组小头及股票保护回放。P6 方向复检领先，纯期权买跨式验证为正但复检为负，B0 动态保护尾部最小，增量仍需样本外确认。

五seed等权排名集成（2026-11-19完成）：[协议](research_20261119_rank_ensemble_protocol.md) · [逐年四指标及单seed对照](research_20261119_rank_ensemble_results.md)。六路径全部完成并通过独立验收。B0直接集成年化17.02%/回撤12.75%，回撤低于5/5单seed；B0全比较回撤20.40%亦低于5/5。替换pair全比较/Swiss集成回撤35.37%/30.83%，反高于各自全部单seed，未达到降回撤目标。

B0/P6自选40/10信号迁移（2026-11-19）：[协议及缺失处理授权](research_20261119_bce_native40_transfer_protocol.md) · [四组全指标与解释](research_20261119_bce_native40_transfer_results.md) · [轻量证据](evidence/20261119_bce_native40_transfer/README.md)。18头已完成，固定473/123/295，旧门槛和记平统一三来源及0/5%，四组未超过同增强旧信号；原旧5%另列参考，未混作新基准。

20/10归一化等价初始化（2026-11-19）：[协议](research_20261119_bce_equiv_init_protocol.md) · [结果](research_20261119_bce_equiv_init_results.md) · [轻量证据](evidence/20261119_bce_equiv_init/README.md)。12头新训，固定473/123/295及成对抽样，等价初始化修复自身统计退步，但20/10信号仍落后原40/10；旧40/10实际执行295周复核通过。

20/10退化输入/标签拆解（2026-11-18）：[协议](research_20261118_bce_input_label_protocol.md) · [结果](research_20261118_bce_input_label_results.md) · [轻量证据](evidence/20261118_bce_input_label/README.md)。固定473/123/295及旧40/10归一化，42头含基准复现；只换输入、只换标签均退化，自身归一化进一步降低收益，固定原步数后仍存在，原生抽样略有修复。

旧BCE信号篮子40/10、40/20、20/10（2026-11-18）：[协议](research_20261118_bce_basket_sizes_protocol.md) · [结果](research_20261118_bce_basket_sizes_results.md)。新增30头，固定旧20/10下单295周；原473周与共同426周分别配对，新增信号未改善原40/10。

多空篮子双向尾部互补与下一周择时（2026-11-19）：[执行协议](research_20261118_complementary_books_protocol.md) · [冻结结果](research_20261118_complementary_books_results.md) · [互补、判向、逐年收益与回撤复核](research_20261119_complementary_books_review.md)。B0/P6 各五组完成，三种互补精排均未改变实际名单。

行业至旧冻结BCE会话归档（2026-11-18）：[统一结论、计算流程、实验链和交接](research_20261118_bce_session_archive_results.md) · [轻量证据及manifest](evidence/20261118_bce_session/README.md)。当前组合以295周更正表为准，原始权重和数据仍仅本机。

旧冻结BCE高收益审计及日历更正（2026-11-18）：[协议](research_20261118_bce_final_audit_protocol.md) · [结果与最终组合](research_20261118_bce_final_audit_results.md)。发现旧测试日期依赖未来标签可用性，同首末补12周为295周；替代旧283周的完整历史收益解读。

P6原生Q1特征源单因素（2026-11-18）：[协议](research_20261118_p6_q1_features_protocol.md) · [结果](research_20261118_p6_q1_features_results.md)。原473周及全部监督保留，Q1特征改变测试logit但换向0周；另有六单头同名单回放。

境内期权日线（2026-11-18）见[归档与查询](option_archive.md)。与股票日线共用归档读取接口，覆盖范围和缺口以期权 release 的 manifest 为准。

P6冻结预处理单因素（2026-11-18）：[协议](research_20261118_p6_preprocessing_protocol.md) · [结果](research_20261118_p6_preprocessing_results.md)。原473周及旧原始面板固定，P6冻结统计与旧计算统计相同，实训及回放无变化。

固定旧BCE输入仅替换P6编码器（2026-11-18）：[协议](research_20261118_p6_original_controls_protocol.md) · [结果](research_20261118_p6_original_controls_results.md)。旧473周与标签完全沿用，六组配对，P6扰动方向不变。

完整2018滚动锚点精排五种子（2026-11-19完成）：[配对协议](research_20261118_rolling_anchor_seeds_protocol.md) · [逐年四指标与稳定性](research_20261118_rolling_anchor_seeds_results.md)。B0/替换softIC各seed42–46全部完成并通过独立验收。替换pair瑞士相对B0瑞士CAGR为5/5较高，但回撤5/5更大；新增四seed年化17.18%对14.86%，Sharpe仅2/4较高。五seed不等于五份独立市场证据。

P6 专训 BCE 统一输入（2026-11-18）：[协议](research_20261118_p6_matched_bce_protocol.md) · [结果](research_20261118_p6_matched_bce_results.md)。两臂共同 343 训练周，锁后比较两套名单，复现旧 47.34%。

完整2018主干接滚动样本外锚点精排（2026-11-18）：[协议](research_20261118_rolling_anchor_rerank_protocol.md) · [逐年四指标与验收](research_20261118_rolling_anchor_rerank_results.md)。B0/加法pair/替换softIC三父完成直接、全比较、Swiss6；替换pair瑞士年化26.02%但回撤28.20%，对B0同赛制增量区间跨零。128历史锚点处理跨折基底，仍存在相似结构漂移。

旧三种子冻结 BCE 同主干控制（2026-11-18）：[协议](research_20261118_bce_old_selector_protocol.md) · [结果](research_20261118_bce_old_selector_results.md)。同旧选股器及相同更新步数时，固定 5% 仍只多换两周。

pair主干接样本外向量精排（2026-11-18）：[协议](research_20261118_pair_backbone_rerank_protocol.md) · [逐年结果](research_20261118_pair_backbone_rerank_results.md)。两个2010截止pair前缀、同坐标样本外裁判、全比较/六轮瑞士及同编码器直接排序均已完成；新pair精排均低于原B0精排。

P6专训多空BCE（2026-11-18）：[协议](research_20261118_p6_own_bce_protocol.md) · [结果](research_20261118_p6_own_bce_results.md)。335训练周，榜单统一Top20/Bottom10，与原47.34%配置对照。

P6冻结BCE集成迁移（2026-11-18）：[协议](research_20261118_bce_fixed5_ensemble_p6_protocol.md) · [结果](research_20261118_bce_fixed5_ensemble_p6_results.md)。共同283周的B0/P6逐年对照。

固定名单5%五种子集成（2026-11-18）：[协议](research_20261118_bce_fixed5_ensemble_protocol.md) · [结果](research_20261118_bce_fixed5_ensemble_results.md)。验证并列锁均值，测试投票与均值方向和收益相同。

固定名单5%抽样种子（2026-11-18）：[协议](research_20261118_bce_fixed5_seeds_protocol.md) · [结果](research_20261118_bce_fixed5_seeds_results.md)。四个新随机种子仅一组复现原优势，另三组低于无增强。

冻结BCE小权重全部历史回放（2026-11-18）：[协议](research_20261118_bce_low_grid_full_protocol.md) · [结果](research_20261118_bce_low_grid_full_results.md)。11组仅三种方向，固定5%相对基准换两周。

旧冻结BCE 1%–5%固定与动态重抽（2026-11-18）：[协议](research_20261118_bce_resample_low_grid_protocol.md) · [结果](research_20261118_bce_resample_low_grid_results.md)。验证并列锁1%，固定与无增强测试一致。

旧冻结BCE每步重抽强度（2026-11-18）：[协议](research_20261118_bce_resample_strength_protocol.md) · [结果](research_20261118_bce_resample_strength_results.md)。5%验证胜出，与无增强并列，测试优于30%动态。

夜间训练汇总（2026-11-18）：[逐年对照与恢复报告](research_20261118_overnight_comparison_results.md) · [论文证据](research_20261118_optimizer_activation_evidence.md) · [优化器与激活协议](research_20261118_optimizer_activation_protocol.md) · [原队列失败记录](research_20261118_optimizer_activation_results.md)。P4/P6 加全池 pair 已完成。B0/P4 优化器与激活十臂均训练八轮，原登记失败后的评分状态见 outputs/optimizer_activation_v1/recovery_v1/state.json。

原冻结BCE每步重抽（2026-11-18）：[协议](research_20261118_bce_resample_steps_protocol.md) · [结果](research_20261118_bce_resample_steps_results.md)。回到473周，动态重抽不及固定抽样和无增强，统一B0 Top40/Bottom10共同283周。

旧新BCE控制变量审计（2026-11-18）：[协议](research_20261118_bce_factor_audit_protocol.md) · [结果](research_20261118_bce_factor_audit_results.md)。固定B0 Top40/Bottom10共同283周，核对周覆盖、向量、标签、名单及验证流程。

完整主干随机配对（2026-11-18）：[B0协议](research_20261118_backbone_pair_protocol.md) · [B0逐年结果](research_20261118_backbone_pair_results.md) · [P6协议](research_20261118_p6_global_pair_protocol.md) · [P4协议](research_20261118_p4_global_pair_protocol.md)。B0两臂已完成且历史低于B0；金融父模型对照依次串行，实际进度核对outputs各批次队列、日志与产物。

同裁判赛制与全股票向量排序（2026-11-18）：[赛制协议](research_20261118_pair_tournament_protocol.md) · [赛制逐年结果](research_20261118_pair_tournament_results.md) · [全池向量协议](research_20261118_vector_pair_full_protocol.md) · [全池逐年结果](research_20261118_vector_pair_full_results.md)。两阶段完成；三赛制未优于旧线性，全池向量年化提高但尾部更弱、均值增量区间跨零。

标准B0训练期池内增强（2026-11-18）：[协议](research_20261118_standard_bce_pool_protocol.md) · [结果](research_20261118_standard_bce_pool_results.md)。236有效训练周，153验证/297测试，all增强宽档20.82%/6.95%。

Top100／Bottom50 随机增强（2026-11-18）：[协议](research_20261118_longshort_oof_bce_pool100_protocol.md) · [结果](research_20261118_longshort_oof_bce_pool100_results.md)。验证选半数周增强，测试低于Top50／Bottom20。

TopK／BottomL 池内随机增强（2026-11-18）：[协议](research_20261118_longshort_oof_bce_pool_aug_protocol.md) · [结果](research_20261118_longshort_oof_bce_pool_aug_results.md)。固定374周，半数训练周 Top50/Bottom20 随机增强在测试宽档年化 22.76%/5.39%。

冻结 baseline 的 Top/Bottom 精排（2026-11-18）：[提案](research_20261118_tail_rerank_proposal.md) · [证据](research_20261118_tail_rerank_evidence.md) · [协议](research_20261118_tail_rerank_protocol.md) · [逐年结果](research_20261118_tail_rerank_results.md)。两折OOF、408训练周完成；MLP历史退化，线性有改善但净差区间跨零。

多空配比头滚动训练扩样（2026-11-18）：[协议](research_20261118_longshort_oof_bce_extended_protocol.md) · [结果](research_20261118_longshort_oof_bce_extended_results.md)。五折新主干、374 个共同训练周、283 周历史测试。

多空配比头滚动样本外训练与扰动（2026-11-17）：[协议](research_20261117_longshort_oof_bce_protocol.md) · [结果](research_20261117_longshort_oof_bce_results.md)。共同 45 训练周，宽档与全切换在 283 周历史配对。

等权多空选股只数核对（2026-11-17）：[协议](research_20261117_equal_weight_model_books_protocol.md) · [结果](research_20261117_equal_weight_model_books_results.md)。旧三种子、新版 B0、P6 的同日 Top40/Bottom10 对照和部署历史口径。

旧冻结 BCE 迁移新版 B0/P6（2026-11-17）：[协议](research_20261117_b0_p6_frozen_bce_transfer_protocol.md) · [结果](research_20261117_b0_p6_frozen_bce_transfer_results.md)。共同 283 周，固定各自 Top20/Bottom10 比较三档配比。

本会话归档（2026-11-17）：[KiT 项目、配对种子、风险回放及 M6/AdaLN 结论与接手](research_20261117_kit_m6_session_archive_results.md)。

周频行业预测与持仓倾斜（2026-11-16）：[研究提案](research_20261116_industry_forecast_proposal.md)、[一手文献证据](research_20261116_industry_forecast_evidence.md)。固定 B0 Top20，分离线性均值、双轴注意力和联合风险的增量；仅设计，未执行。

B0 行业调权批次（2026-11-16）：[预注册](research_20261116_industry_allocation_protocol.md)。固定名单，比较现成 P6 聚合、真实收益回归和涨跌分类；执行状态见 `outputs/industry_allocation_v1/queue/state`。

行业双轴注意力（2026-11-17）：[首轮协议](research_20261117_industry_attention_protocol.md) · [首轮结果](research_20261117_industry_attention_results.md)。共用固定协方差，比较行业 Ridge 和双轴注意力的均值预测及同一 B0 名单回放。

行业 Attn64（2026-11-17）：[协议](research_20261117_industry_attention_width64_protocol.md) · [结果](research_20261117_industry_attention_width64_results.md)。实训宽度 64 后比较 softmax、固定风险计费及忽略费用。

行业宽度、损失与配权补全（2026-11-17）：[协议](research_20261117_industry_matched_completion_protocol.md) · [结果](research_20261117_industry_matched_completion_results.md)。已补训 Attn64 动态风险与 MLP64 匹配损失，两个 MLP 宽度做完两种损失的三种配权。

行业联合损失、动态风险与计费配权（2026-11-17）：[协议](research_20261117_industry_full_protocol.md) · [验收](research_20261117_industry_full_results.md)。对比同结构 MLP 损失、固定与时变协方差及费用进入优化目标的增量。

行业 MLP16/64 计费配权（2026-11-17）：[协议](research_20261117_industry_mlp_fee_protocol.md) · [验收](research_20261117_industry_mlp_fee_results.md)。两种隐藏宽度共享固定风险求解器，比较优化费、旧 softmax、Attn 和 B0。

行业 MLP（2026-11-17）：[协议](research_20261117_industry_mlp_protocol.md) · [结果](research_20261117_industry_mlp_results.md) · [宽度 16/64 对照](research_20261117_industry_mlp_width_results.md)。冻结 B0 编码器，按行业平均入选股向量，同输入对比 Ridge 与 MLP。

MLP64 二值标签与温度（2026-11-17）：[协议](research_20261117_mlp64_binary_protocol.md) · [结果](research_20261117_mlp64_binary_results.md)。绝对涨跌、相对强弱和连续收益各比较 T=.02/.05。

多空比例与行业叠加（2026-11-17）：[协议](research_20261117_longshort_prediction_protocol.md) · [结果](research_20261117_longshort_prediction_results.md)。34臂组合回放完成，逐腿净贡献待补。

多空独立双头（2026-11-17）：[协议](research_20261117_longshort_two_heads_protocol.md) · [结果](research_20261117_longshort_two_heads_results.md)。分别预测两腿收益或方向，并对照直接预测差值。

多空比例固定档对照（2026-11-17）：[协议](research_20261117_longshort_ratio_rules_protocol.md) · [结果](research_20261117_longshort_ratio_rules_results.md)。对比固定 45/55、50/50、55/45，限幅 softmax、三档切换和市场方向新标签。

多空比例显式计费（2026-11-17）：[协议](research_20261117_longshort_cost_protocol.md) · [结果](research_20261117_longshort_cost_results.md)。两条双头信号同组比较计费、不计费、三档、softmax 与固定比例。

多空比例 MLP16/32（2026-11-17）：[协议](research_20261117_longshort_width32_protocol.md) · [结果](research_20261117_longshort_width32_results.md)。连续双头共享样本和计费规则，比较隐藏宽度。

旧多空配比冻结 BCE 损失（2026-11-17）：[协议](research_20261117_old_longshort_bce_loss_protocol.md) · [结果](research_20261117_old_longshort_bce_loss_results.md)。复现旧冻结 BCE 后实训幅度加权和方向加幅度。

旧冻结 BCE 配权规则（2026-11-17）：[协议](research_20261117_old_longshort_bce_rules_protocol.md) · [结果](research_20261117_old_longshort_bce_rules_results.md)。同一个旧信号比较跳档、softmax、显式计费及同优化忽略费用。

旧冻结 BCE 温度选择（2026-11-17）：[协议](research_20261117_old_longshort_softmax_temperature_protocol.md) · [结果](research_20261117_old_longshort_softmax_temperature_results.md)。验证选中最低测试温度 .005，历史收益接近宽档跳仓。

旧冻结 BCE 低温加密搜索（2026-11-17）：[协议](research_20261117_old_longshort_softmax_lower_protocol.md) · [结果](research_20261117_old_longshort_softmax_lower_results.md)。验证目标在近零温饱和，历史与原宽档近似持平。

旧冻结 BCE 全范围 softmax（2026-11-17）：[协议](research_20261117_old_longshort_softmax_full_protocol.md) · [结果](research_20261117_old_longshort_softmax_full_results.md)。验证回撤约束选 T≈.0419，历史尾部较好、周均较低。

旧冻结 BCE 固定温度仓位上下限（2026-11-17）：[协议](research_20261117_old_longshort_softmax_bounds_protocol.md) · [结果](research_20261117_old_longshort_softmax_bounds_results.md)。T=.005，锁定 0%–97% 多头，历史回撤低于全切换。

旧冻结 BCE 固定温度三档回撤约束（2026-11-17）：[协议](research_20261117_old_longshort_softmax_tight_bounds_protocol.md) · [结果](research_20261117_old_longshort_softmax_tight_bounds_results.md)。锁定 0%–95%、0%–93%、0%–88%。

旧冻结 BCE 分腿下行风险（2026-11-17）：[协议](research_20261117_old_longshort_leg_risk_protocol.md) · [结果](research_20261117_old_longshort_leg_risk_results.md)。验证选 135 bp 预计正损失预算，历史没有降低最大回撤。

旧冻结 BCE 高低档扫描（2026-11-17）：[协议](research_20261117_old_longshort_band_grid_protocol.md) · [结果](research_20261117_old_longshort_band_grid_results.md)。按验证净周均锁定单腿端点，历史净均值更高但尾部更弱。

旧冻结 BCE 双费率尾部约束（2026-11-17）：[协议](research_20261117_old_longshort_band_tail_protocol.md) · [结果](research_20261117_old_longshort_band_tail_results.md)。验证选中 31/69，已读历史的尾部落后原 40/70。

旧冻结 BCE 全多全空计费（2026-11-17）：[协议](research_20261117_old_longshort_full_cost_protocol.md) · [结果](research_20261117_old_longshort_full_cost_results.md)。端点计费、连续配权及弱信号回退。

候选池行业筛选与投影冻结（2026-11-17）：[协议](research_20261117_industry_freeze10_protocol.md) · [结果](research_20261117_industry_freeze10_results.md)。Top100/Bottom50 内实训行业 BCE，比较 30 种行业数及股数匹配对照。

纯多头 Top10 行业事后排名（2026-11-17）：[协议](research_20261117_industry_long_oracle_protocol.md) · [结果](research_20261117_industry_long_oracle_results.md)。B0 Top100 内行业按实际未来收益排序，随后以 B0 分数选至多 40 股。

全截面行业涨跌分类（2026-11-17）：[协议](research_20261117_industry_full_sign_protocol.md) · [结果](research_20261117_industry_full_sign_results.md)。全截面汇总行业股票，比较方向全对的事后筛选和真实训练的 BCE。

全截面行业 BCE 幅度损失（2026-11-17）：[协议](research_20261117_industry_sign_loss_protocol.md) · [结果](research_20261117_industry_sign_loss_results.md)。实训幅度加权 BCE 和方向加幅度似然，对照原冻结 BCE。

行业排名两端多空（2026-11-17）：[协议](research_20261117_industry_tails_protocol.md) · [结果](research_20261117_industry_tails_results.md)。15 种信号，比较前三/后三、前五/后五及行业内限只数或全取。

行业完美排序反事实（2026-11-17）：[协议](research_20261117_industry_oracle_protocol.md) · [结果](research_20261117_industry_oracle_results.md)。用未来实际行业收益排前五/后五，固定 B0 个股选择和执行规则。

M6 八周市场表示与 AdaLN（2026-11-16）：[登记协议](research_20261116_m6_history_protocol.md)、[验收与逐年对比](research_20261117_m6_acceptance_results.md)。先比较 P6、八周摘要和八周 GRU，再固定同一 GRU 比较末端接入与 AdaLN。状态见 outputs/m6_history_v1/queue/state，每阶段完成后单独归档。

KiT 等预算风险回放（2026-11-16）：[登记协议](research_20261116_kit_risk_replay_protocol.md)、[零训练回放结果](research_20261116_kit_risk_replay_results.md)。固定 B0 Top20，比较等权、EWMA、历史路径权重。

KiT 配对种子复核（2026-11-16）：[登记协议](research_20261116_kit_seed_protocol.md)、[配对种子结果](research_20261116_kit_seed_results.md)。复用 seed42，补四臂 seed43/44。状态见 `outputs/kit_transfer_seed_v1/queue/state`。

P6TAIL 零训练归因（2026-11-16）：[排序头反事实、持仓、行业与市场状态](research_20261116_p6_tail_attribution_results.md)。原验证锁和历史口径不变；同模型回退均值排序未修复历史表现，后续方案仅为建议。

KiT 周频迁移（2026-11-16）：[外部模型审计](research_20261116_kit_results.md)、[本地实验登记](research_20261116_kit_transfer_protocol.md)、[零训练风险结果](research_20261116_kit_risk_results.md)、[实现与入队](research_20261116_kit_transfer_implementation_results.md)。[日线对照结果](research_20261116_kit_transfer_results.md)。执行证据由 `outputs/kit_transfer_v1/queue/state`、日志及产物交叉核对。

P6尾部分类与残差排序头（2026-11-16）：[执行协议](research_20261116_p6_tail_protocol.md)、[实现与入队](research_20261116_p6_tail_implementation_results.md)、[最终结果与分析](research_20261116_p6_tail_results.md)。本批训练及评价完成，实时状态仍以进程、日志、队列及产物核对。

模型研究会话归档（2026-11-15）：[P6/B0损失互借与完整研究链结论](research_20261115_loss_transfer_session_results.md)。覆盖六方向研究至P6GAP、FOXCONST、P4GROUP、BDIFF2最终结果；区分分解恒等式、均值校准和排序目标。新双头损失方案仅为提案，未实现、未入队。

跨会话接手点（2026-11-15）：[项目会话结论与证据导航](research_20261115_session_archive_results.md)，覆盖当前可识别的项目会话、历史对照、数据修补和未决限制。实际状态仍需重新核查。

数据研究最新结果（2026-11-15）：[缺口补证、修补快照及最终比较](research_20261114_gap_followup_results.md)；其修补结果替代[2026-11-14二源缺口进度快照](research_20261114_gap_resolution_results.md)中未解释的67条和189条计数，旧12轮结果仍按原边界有效。[D3/D4协议](research_20261113_data_trials_protocol.md)和[修补快照协议](research_20261114_repaired_bridge_protocol.md)分别适用于各自批次；全局严格数据门槛仍未通过。

继续本轮未完工作：先读 [管道补齐结果与剩余队列](research_20261113_pipeline_completion_results.md)，再按需读 [执行协议](research_20261113_pipeline_completion_protocol.md)、[P64三种子复核](research_20261113_p64_recheck_results.md)、[归档补录与后台恢复](research_20261113_archive_completion_results.md)。选模历史与更严谨验证方法见 [方法审计](research_20261113_model_selection_audit.md)。下面standard_v1仍是已完成八模型结果，不代表总数据管道已验收。

| 任务 | 先读文档 | 接着看实现或证据 |
| --- | --- | --- |
| 当前数据研究、三年验证协议 | [标准执行与恢复](research_20261113_standard_execution.md)、[切分纠正来源](research_20261113_split_correction.md) | [本轮评估结论](research_20261113_checkpoint_review.md)、[本地批次状态](../outputs/dataset_v2/standard_v1/status.json) |
| 总体基线与历史实验 | [模型/策略基线](baseline_monopen.md)、[实验台账](experiment_ledger.md) | 台账按假设和日期查；旧判决只适用于当时设置 |
| 数据归档、清洗与因果性 | [数据执行方案](research_20261113_dataset_execution_runbook.md)、[实现](research_20261113_dataset_implementation.md)、[审计](research_20261113_dataset_code_audit.md) | `scripts/build_dataset_snapshot.py`、`src/quant_mvp/hierarchy_data.py`、`tests/test_dataset_contract.py` |
| 数据来源与论文启发 | [来源](research_20261113_dataset_sources.md)、[方法](research_20261113_dataset_methods.md)、[原管道](akshare_pipeline.md) | 区分论文主张、候选假设和本项目实证 |
| CS、CB、ADN及SELF机制 | [条件交互登记](research_20261113_conditioning_trials.md)、[adaLN比较](research_20261113_adaln_comparison.md)、[模型说明](hierarchy_implementation.md) | `src/quant_mvp/hierarchy.py`；配置决定实际开启分支 |
| 训练、断点恢复、队列 | [标准执行与恢复](research_20261113_standard_execution.md) | `scripts/run_weekly_architecture.py` → `src/quant_mvp/hierarchy_engine.py` → `training_state.py`；队列 `scripts/weekly_followup_queue.py` |
| 验证选轮与收益回放 | [标准执行](research_20261113_standard_execution.md)、[本轮结论](research_20261113_checkpoint_review.md) | `scripts/score_dataset_standard.py` → `scripts/evaluate_dataset_three_year.py`；对应 `tests/test_standard_scoring.py`、`test_dataset_three_year.py` |
| 实盘与部署 | [部署说明](live_deployment.md)、[策略基线](baseline_monopen.md) | `scripts/live_pipeline.py`、`src/quant_mvp/live_score.py`；先核实线上现状 |
| 金融建模驱动的预测改进（当前研究路线） | [实现与合成验收](research_20261113_finance_implementation_results.md)、[数学设计与四agent报告](research_20261113_finance_model_results.md) | [研究协议](research_20261113_finance_model_protocol.md)、[原研究证据](research_20261113_finance_evidence.md)；已接入训练/评分与概率评价，[真实尾标签审计与执行](research_20261113_finance_real_preflight.md)、[真实结果](research_20261113_finance_real_results.md)；旧模型保留 |
| A股数学建模、损失与解释性研究（历史审计） | [六方向综合建议](research_20261113_math_synthesis_results.md)、[共同事实与源码指纹](research_20261113_math_facts.md) | [已替代优先级的旧协议](research_20261113_math_protocol.md)；六份独立报告见综合页，旧协议未执行，当前方向见上行 |
| 新实验或交接归档 | [记录与归档规则](research_recording.md) | 协议→机器产物→分析→台账→本页指针 |
| 行业投影与差分注意力追加研究 | [实现与入队](research_20261115_model_extensions_implementation_results.md)、[证据](research_20261115_model_extensions_evidence.md)、[行业投影与差分注意力协议](research_20261115_model_extensions_protocol.md)、[行业投影与差分注意力结果](research_20261115_model_extensions_results.md) | `outputs/model_extensions_v1`，后排于降噪排序批次 |
| 降噪组内排序与 FOX 常数衰减 | [协议与校准审计](research_20261114_p6gap_foxconst_protocol.md)、[最终结果](research_20261114_p6gap_foxconst_results.md) | `outputs/p6gap_foxconst_v1`，2026-11-15结果归档完成；实时状态以队列和日志为准 |
| P6缓冲归因与FOX遗忘门零训练诊断 | [诊断结果与下一步方案](research_20261114_p6_fox_diagnostics_results.md)、[协议及抽样范围](research_20261114_p6_fox_diagnostics_protocol.md) | `outputs/p6_fox_diagnostics_v1`；P6全153/297周；FOX35周机制抽样，非全周干预回测；未改模型、未训练 |
| 组内排序、FoX与Top20/30回放 | [组内排序与FoX协议](research_20261114_group_fox_protocol.md)、[组内排序与FoX结果](research_20261114_group_fox_results.md)、[缓冲回放结果](research_20261114_buffer_2030_results.md)、[实现进度](research_20261114_group_fox_progress.md) | `outputs/group_fox_v1`；队列及结果以state、日志、产物为准 |
| 金融模型零训练归因、排序与换手改造、纯架构论文 | [持仓/成本/行业/状态归因](research_20261114_finance_attribution_results.md)、[纯网络架构论文](research_20261114_architecture_papers_results.md) | `outputs/finance_attribution_v1`；分析完成，改造仅提案，未改模型代码、未开训 |
| 金融概率模型的均值训练改进（P4/P5追加） | [均值优先目标协议](research_20261114_finance_faithful_protocol.md)、[真实结果](research_20261114_finance_faithful_results.md)、[实现与入队检查](research_20261114_finance_faithful_implementation_results.md) | `outputs/finance_faithful_v1`；追加在父P0–P3完成后，保留原NLL对照；已登记不代表已开训 |

## 文档状态与冲突

- 当前数据研究协议入口是 standard_execution；dataset_execution_runbook、parallel_exploration 等含先前两年F0方案，阅读时同时查看切分纠正。历史文件名里的F0不证明新评分仍使用旧切分。
- 协议说明“应该做什么”；运行时配置、数据哈希和锁说明“实际做了什么”；进程与输出说明“完成到哪里”。三者不一致就是需要报告的偏差。
- README里的旧服务器、训练状态和缓存周数是历史记录，不能当实时状态。具体任务日期和最新用户要求优先核实。
- `data/`、`outputs/` 被Git忽略，下面的本地证据链接在新克隆可能缺失。此时读版本化结论，明确证据不可用；按记录寻找备份或复现，不能声称已经核验。
- 公开仓库保留 ROOT 离线策略包的校验清单和打包脚本。文档中的 ZIP 下载链接仅在本地已有对应权重包时可用。含会话标识的回调记录和本机计划任务导出也只保留在本地。

## 本轮历史快照（不是实时状态）

2026-11-13：8个已有seed42、8轮模型完成三年验证和297周历史测试；17个新训练暂缓。评估工作进程退出。旧权重缺完整训练状态，后续代码已支持状态恢复。后来的会话须重新检查状态，完整证据路径和边界见 [验收摘要](research_20261113_checkpoint_review.md)。

2026-11-13晚：旧B0/CS/P64/CS×P64三种子全部复用评估完成，GPU释放；归档补回5,872条旧码行情，103个权益候选核实并发布。沪深3,486只二源采集及自动后处理仍在后台，严格gate保持false。后续先核实时进程和finish_status，再读[最新补齐记录](research_20261113_pipeline_completion_results.md)，不要把本文快照当实时完成状态。

- [2026-11-14 缺口补证、修补快照与训练进度](research_20261114_gap_followup_results.md)
