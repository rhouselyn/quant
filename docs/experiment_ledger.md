# 实验台账与经验教训（截至 2026-11-03）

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

2026-12-14　[组合仓位勘误](research_20261214_matched_portfolio_corrected_results.md)。原封存文件保留，XTREND 按最小可行保护，25% 是上限。连续账户发布前按 Windows 完整相对路径复核目标文件哈希。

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

2026-12-14　[risk-rebuild-v1 首次执行修复](research_20261214_risk_rebuild_recovery.md)。删年表字段分开，恢复按原协议。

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

2026-12-12　[混合基准旧 BCE 逐周贡献](research_20261212_hybrid_bce_audit_results.md)。主费历史年内择向贡献 49.33 bp/周，腿差最大的 30 周占 75.7%。[改进合集](improvement_candidates.md)已接入跨会话维护。 仅原账归因，未升级策略。

2026-12-12　[组合基准与实验同窗对照](baseline_review_20261212.html) · [复核结论与证据](research_20261212_baseline_review_results.md)。B0 原名单尾损调权相对混合对照，295 周双费净周均 +2.83 / +3.17 bp。补记 B0 纯多及组合六周延伸和两项 P6 纯空判决，更新 12 月 4 日登记状态。

2026-12-12　[T2 自训 BCE 单头全多空](research_20261212_p6_t2_self_bce_results.md)。固定 T2 第 42 号种子双腿，旧三头换自训单头后，主费年化 62.03% 降至 29.04%，压力费 34.75% 降至 4.77%。同 443 周旧单头也领先。保留旧 BCE，单种子选股优势未在五种子双腿复现。未做多编码器集成。[沿用的训练协议](research_20261123_p6_linear_native_bce443_protocol.md)

2026-12-12　[P6 骨干、真实收益建模与多空组合会话归档](research_20261212_p6_session_archive_results.md)。原名单尾损及尾损加缓冲均严格改善对 P6 双腿原组合的 12 项，历史主费优势分别在删前五、前两个贡献做多周后消失。同期 SERIAL_ID 换多腿另列。 [联合似然验证结论](research_20261203_single_p6_joint_results.md) · [DyT 与 G1 四周验收补记](research_20261204_dyt_cs_independent_extension_results.md)

2026-12-12　[AllocFlow 与总仓位控制研究汇总](research_20261212_allocflow_gross_summary.md)。汇集九份结果、三类对照和删周复核。保留单周当前与多周当前两个研究候选，原满仓组合仍为基准。

2026-12-12　[P6 五题最终判决](research_20261212_p6_session_results.md)。当前 B0 多＋P6 线性空的六种替换均未通过两段双费全部指标。T2 换空历史主费／压力费年化为 64.68%／44.28%，主费夏普略降。SERIAL_ID 独立纯空五种子历史双费年化均提高，换旧版 P6/P6 多腿通过全部 12 项。F432 多空各半五种子主费平均年化仅提高 0.09 个百分点。[协议](research_20261212_p6_transfer_protocol.md) · [正式组合 48 项配对结果](research_20261212_p6_transfer_results.md)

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

2026-12-11　[P6 五题验证与故障恢复](research_20261211_p6_bw_results.md)完成九组同 BW 配对。锁窗主费 S10 中，Q40 相对 Q32MATH 为 +4.44 bp/周，硬尾部相对原基线为 −4.26 bp/周，两项区间均跨零。本机首步恒等串行 FFN 相对稠密控制三种子均为正，平均 +10.46 bp/周。

2026-12-11　P6 缺失的四个 seed42 机制对照进入 [BW 补跑协议](research_20261211_p6_bw_protocol.md)，含五个同硬件匹配控制。另在本机登记 [SERIAL_ID seed43/44](research_20261211_p6_serial_id_replication_protocol.md)。原已暴露验证结果与本次探索分开记录。

2026-12-10　P6 五题验证已登记至中央队列。A 复用，B/C/D 分离监督、读出及交互；原 M1/M2/M3 和双多头匹配风险对照均纳入。候选晋级依赖冻结的 153 周验证门。[执行协议](research_20261210_p6_dec_queue_protocol.md) · [入队核验](research_20261210_p6_dec_queue_registration.md)

2026-12-11 完成[同一模仿检查点的奖励与蒸馏对照](research_20261211_allocflow_factor_results.md)。固定 Sharpe 减六周的压力费净收益，平均蒸馏开关后纯多 −0.42、纯空 +1.37 bp/周；蒸馏主效应 +0.01/−0.05 bp/周。六项 Holm 主检验均未达标，两侧均未超过强基准。

2026-12-11 [AllocFlow 教师、微调与生成噪声追加验证](research_20261211_allocflow_mechanism_results.md)完成 12 本新回放。压力费下直接教师已落后强基准，多/空分别少 6.53/17.69 bp 每周。空侧双路径比原单路径多 0.56 bp 每周，仍低于高斯。

2026-12-11 [AllocFlow三轮完整结果与教训](research_20261211_allocflow_transfer_results.md)：共30个唯一小头、120本独立账本验收，三轮均未过门。FLOW主费L 17.08%→16.48%，S 16.33%→17.14%→17.16%，强基准20.19%/27.92%。同源信息使拟合容易，放宽S域后140活跃周集成仍未越旧盒；flow未胜高斯，候选均未入历史。本批完成，无在跑任务；后续重点是强配置教师的因果OOF及真实名单/状态支持。

2026-12-10 [G05 与 DyT+SELF 接入正式组合](research_20261210_fixed_short_specialists_results.md)完成八臂双段正式回放与逐笔验收。G05 只换空头通过验证，历史压力费回撤 37.23% 对 31.96%，扩大主要来自空篮子毛收益。DyT+SELF 只换空头的历史双费收益下降。[协议](research_20261210_fixed_short_specialists_protocol.md)

2026-12-10 [P6 逐股 SELF 分支内的 DyT 消融](research_20261210_p6_self_norm_results.md)完成。用原 DYT_SELF seed42 配对，锁定 LS50 主费和压力费分别少 3.06、3.24 bp/周，回撤增加 2.24 和 4.24 个百分点。固定第八轮空腿有改善，原选轮规则下的六项门均未通过。[协议](research_20261210_p6_self_norm_protocol.md)

2026-12-04 [P6大亏分解](research_20261204_pure_p6_market_residual.md)确认历史压力周兼有广谱市场上涨和名单相对上涨。已登记[纯空双风险头](research_20261204_pure_p6_factor_risk_protocol.md)，与等平均仓位对照。

2026-12-04 [P6同名单排序上界](research_20261204_pure_p6_rank_capacity.md)完成。原P6毛亏超过5%的28周，事后最优调权仍全部亏损，均值由−8.91%缩到−4.88%。

2026-12-04 [仅替换B0多腿的独立组合复账](research_20261204_b0_long_transfer_results.md)历史双费四项改善。净年化65.31%/44.99%对照63.00%/42.71%，回撤25.88%/26.89%。已登记[六周同规则复验](research_20261204_b0_long_transfer_extension_protocol.md)，等待原B0新增订单。

2026-12-04 已登记[原P6纯空的普涨条件专家](research_20261204_pure_p6_regime_experts_protocol.md)。固定原580股、原P6候选名单及100%资金，在同CNN下比较一套输出与按市场普涨概率融合的两情景输出。

2026-12-04 [原P6固定满仓尾部约束](research_20261204_pure_p6_upside_budget_results.md)主费年化10.86%、回撤63.71%，原6.17%、60.31%，未晋级。[名单内注意力](research_20261204_pure_short_context_training_results.md)收益落后卷积对照。[固定旧方向的完整组合归因](research_20261204_hybrid_weight_bridge_results.md)锁定方案历史57.77%/40.60%，低于63.00%/42.71%。[B0新增六周](research_20261204_b0_weight_extension_a002.md)以原五成员恢复评分接续。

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

本文是项目 2026-09-20 至 2026-09-27 全部训练臂、零训练诊断与执行层规则的完整账目：每个想法的结果、判决与死因，以及从试错中提炼的方法论。所有金额单位为 **bps/周**，除注明外均为 Top-20 等权、10bps 成本、测试期 75 周。分析工具与逐周数字的出处都标了脚本名，可复现。

配套阅读：架构与实现见 [实现与实验记录](hierarchy_implementation.md)。

2026-12-10｜p6-head-refit-v1｜complete：62项退出0；40个八轮OOF前缀、40个精排头、12个方向头全部验收，12,544周账通过。行业NO主费60.27%/23.61%局部改善，但压力回撤34.87%高于BASE31.96%；四族NN历史两费年化均低于各自NO，验证无eligible，原BASE保持。替代此前partial进度判断，旧快照保留。[完整结果](research_20261210_p6_head_refit_results.md)


2026-12-07｜b0-dyt-cs-adapter-v1｜complete / rejected：B0 的 12 个活跃 `LayerNorm(128)`→DyT，以及 entmax 截面残差 `G1−G0` 均完成 seed42–44。seed42 两对均为正并触发扩展，但 `DYT_SELF−SELF` 三 seed 平均 `−0.0589 bp/周`、2/3 为正、Sharpe 差 `−0.01659`；`G1−G0` 平均 `−2.8607 bp/周`、1/3 为正、Sharpe 差 `−0.01803`。两者均未通过确认门，B0 baseline 不变，不读 2021+。a004 的 15 个耐久节点及最终产物全部验收完成。[协议](research_20261204_b0_dyt_cs_adapter_protocol.md)｜[结果](research_20261207_b0_dyt_cs_adapter_results.md)

2026-12-10｜b0-dyt-cs-adapter-test-v1｜complete / descriptive：固定父批十二套验证 lock，在 2021–2026 的 297 周历史中完成四臂三 seed、ensemble、四本组合和五个压力情景。DyT 相对 SELF 的 S10/LS50 为 `+8.3216/+4.0709 bp/周`、均 3/3 seed 正向；G1 相对 G0 的 L20 为 `+11.1459 bp/周`、3/3 正向，但 S10 为 `−5.4087 bp/周`。压力情景方向一致：DyT 改善空腿/多空，G1 改善多腿但伤空腿。15 个耐久节点全部验收；历史已暴露，只支持新的分腿预注册，不改写父批验证判决。[协议](research_20261207_b0_dyt_cs_adapter_test_protocol.md)｜[结果](research_20261210_b0_dyt_cs_adapter_test_results.md)

2026-12-04｜p6-head-refit-v1｜partial：10:30核验27/62项退出0、无失败，18/40个前缀、16/40精排头、3/12方向头完成。当前等待集中调度，最终扣费收益/回撤尚未生成。更正12月3日23:03的耗时估计，实际双侧精排每seed约4分钟，剩余本批执行约9–11小时，排队另计。[状态及更正](research_20261203_p6_head_refit_status.md)

2026-12-04 [按最大概率执行三状态头](research_20261204_payoff_argmax_results.md)完成：空仓19次、双赚等权5次；双亏判断0/19命中，真实9个双亏全漏掉。153周主费年化仅空仓26.07%、再等权25.09%，均低于混合BASE41.02%，回撤也上升；双费均未晋级，候选不进历史。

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

2026-12-03 单个 P6 估计下一期简单收益。绝对、市场及行业分解主费周均分别为−10.17、12.43、14.12 bp。后续核条件分布的对数财富为−6.42 bp/周，两批均未过153周验证门，295周历史封存。随后登记单骨干对角与共同冲击似然微调。[收益分解](research_20261203_single_p6_returns_results.md) · [条件市场分布](research_20261203_single_p6_law_results.md) · [联合似然](research_20261203_single_p6_joint_protocol.md)

2026-12-03 23:03配套精排与方向头仍未完成，4/40前缀和2/40精排头完成，BCE 0/12；四组缓存已完成，无失败。按实测修订剩余串行执行约40小时量级，排队另计。[实时状态与证据](research_20261203_p6_head_refit_status.md)

2026-12-03 检验固定旧精排和多空头是否限制新输入主干。四组各比旧/旧、新/旧、新/新，主基线与费用、153/295周协议保持。62项耐久作业已登记，双设备预检通过，尚无新头绩效。[协议](research_20261203_p6_head_refit_protocol.md) · [执行交接](research_20261203_p6_head_refit_status.md)

2026-12-03 单个可学习attention token三seed直接P6对照，LS50验证主费净周均+1.38bp但NLL/RankIC双双退步；16,200周账核验完成，停止扩展。[判决](research_20261203_attention_sink_results.md)

2026-12-03 R32用QR与最小二乘压缩方向头，三个头的系数少12.36%，验证153周与已读历史295周在两费档七项账本字段逐周精确相同。R0删去全部非线性在历史改4周方向，未过门。[验收与权重](research_20261203_rank_reduced_heads_results.md)

2026-12-03 费用决策与复利目标在验证未过门；方向网络标量投影在验证精确复现方向，但历史主费年化56.40%、周均96.18bp、回撤24.96%，未达门。集中worker16项退出0，已独立核实5,770条周账。[综合判决](research_20261203_direction_simplification_results.md) · [双篮子无增强重训](research_20261203_basket_likelihood_protocol.md)

2026-12-03 不同简化途径的条件试验。将已有无增强三头各腿的输出或内部残差投影到仿射函数，分别测量模型压缩与组合结果。前序达到目标时跳过。[投影协议](research_20261203_affine_projection_protocol.md)

2026-12-03 以利润差及对数财富差对照拟合，比较旧40股与20股多侧标签。条件任务已登记，依赖费用决策终态；若前序满足总目标，仅写跳过收据。[增长目标协议](research_20261203_log_growth_protocol.md)

2026-12-03 从概率假设推导多空方向。分类判别头验证退步，条件收益头在153周主费接近对照、压力费少2.62bp/周。两臂未进入已读历史。后续检验稳健成本决策对同一条件均值的增量。[协议](research_20261203_gaussian_direction_protocol.md) · [首批判决](research_20261203_gaussian_direction_results.md) · [第二批](research_20261203_gaussian_cost_protocol.md)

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

2026-12-01 共同尺度残差安全门完成：[协议](research_20261201_safe_residual_gate_protocol.md) · [结果](research_20261201_safe_residual_gate_results.md)。固定P6-Muon BASE与原P6结构代理，仅比较共享lambda×共同z(group+stock)，2019/2020两个滚动折同时过Sharpe+0.05、周均+1bp才放行。2019最佳lambda .25（Sharpe2.652对1.275），2020最佳0，所有正lambda在2020均退步；无候选过门，锁0。2021+ SAFE与BASE LS50/10bp同为18.45%年化、14.08% MDD、Sharpe1.261，三本双费逐周净收益/换手误差≤1e-12。a003两worker作业done、16测试通过；baseline不改，不按已读历史调lambda或扩adapter。

2026-12-01 外部时序残差与主干输出数学适配完成：[协议](research_20261201_surrogate_residual_suite_protocol.md) · [结果](research_20261201_surrogate_residual_suite_results.md)。方向层用Kronos/Chronos代理对旧BCE做训练期正交残差，主干层用原P6代理对P6-Muon按market/group/stock分解；RAW/RESID/HIER/SHUFFLE和双费用均回放。有效a002四个worker作业完成、14测试通过、direct账本误差≤1e-12。RESID_C验证BCE .68125虽优于BASE .68609但未胜RAW_C .68070；HIER在2020 LS50/10bp周均较BASE低33.66bp、Sharpe .034对1.392。2021+整体RESID年化23.41%/Sharpe1.561的反转不覆盖验证失败。两门均FAIL，不改baseline、不放行外部adapter或末层解冻。a001连续标签错误及输入哈希漂移失败单列，不作结论。

2026-12-01 用户确认后续长任务默认采用不中断优先的耐久执行方式：[常驻政策](durable_execution_policy.md) · [本轮诊断归档](research_20261201_queue_interruption_diagnosis.md)。本轮连续红灯主要是普通 supervisor 链、裸文件锁、失败依赖错误释放和两项 preflight 假设共同造成，并非已开始的三批训练反复崩溃。当前运行链不迁移；结束后新增训练/评分/数据构建使用系统托管的单一集中 worker、冻结 attempt、显式依赖、lease 与完整恢复门。

2026-12-01 P6固定路由分组FFN单seed已登记并入集中队列：[协议](research_20261201_grouped_ffn_single_seed_protocol.md)。父臂固定为P6_MUON_SQRELU seed42，仅第4个block把4/384个FFN隐藏神经元真正拆成共享380＋固定组分支，不是LoRA叠加；step0全模型输出、共享梯度、分组梯度守恒、严格回读和Muon路由门通过。行业臂29组；训练期31维零点梯度签名的diag-GMM原始BIC选K15但含单股退化组，预注册最小组20后BIC选K3（195/45/303），37只缺签名股票为OTHER，和行业ARI仅0.0063。两条seed42八轮作业等待现有DyT/行业/soft-pool链完成；尚无验证或历史收益结论，不扩多seed、精排或层数搜索。

2026-12-01 P6分组FFN新增单条AP-gated补充臂：[协议](research_20261201_grouped_ffn_ap_protocol.md) · [运行](research_20261201_grouped_ffn_ap_status.md)。固定父批同一31维梯度签名，只换PCA2/AffinityPropagation；Q3% preference、damping.90在86轮收敛为11簇而非用户报告10簇，故不调参凑数。保留7个规模≥10主体，8只小簇股票均未通过目标簇Q95距离门，与37只缺签名股票组成fallback，最终8路81/48/142/23/89/137/15/45；半期共同股票门控ARI=-0.00726。完整P6 step0桥接与7,196参数增量检查通过；单seed八轮排在GMM终态后，尚无收益结论。

2026-12-02 P6分组FFN队列恢复a002：[恢复记录](research_20261202_grouped_ffn_queue_recovery.md)。原a001三条训练从未启动，仅被无关DyT/industry/soft-industry资源排序marker阻塞；上游在12/12训练后因说明文档哈希变化停止。重新核验分组冻结输入和空输出后，新attempt移除该非数据依赖，旧消费者以`BLOCKED/superseded_by`保留。13:33行业臂已由集中worker进入CUDA训练；GMM、AP和报告仍按原先顺序，不据恢复成功预判收益。

2026-12-02 P6分组FFN单seed完成并停止：[完整结果](research_20261202_grouped_ffn_results.md)。LS50主费验证/历史年化：父15.13/21.39%，行业17.30/21.89%，GMM16.86/20.52%，AP13.72/17.92%。行业历史只+0.49pp，Sharpe略降、MDD高0.81pp，逐周+0.89bp的L8区间跨零且去2024后转负；GMM收益退步但MDD改善；AP历史−5.63bp/周、L8区间`[-13.89,-0.73]`，明确否决。自动paired表仅含各自LS50对LONG_CASH，已从36,000周账独立补算候选对父。五个a002作业退出0；不改baseline、不扩多seed或回看历史调参数。

2026-12-02 P6梯度行业族与固定路由FFN容量对照a002已登记：[协议](research_20261202_industry_cluster_moe_protocol.md) · [运行状态](research_20261202_industry_cluster_moe_status.md)。只用2010–2017训练期31维股票梯度签名聚合成29个行业中心，Ward在每族至少3行业约束下按silhouette锁K2（21/8行业、420/160股，silhouette .2343）；两半训练期ARI .2065，故不附会稳定经济语义。同一固定路由比较最后block的4/64/384专属神经元；384是完整FFN专家但注意力及其它block共享，新增参数1,028/16,448/98,688。六个耐久job已发布，正式preflight/训练0/3，训练排在attention-sink a003终态后；已读历史探索，不改baseline。

2026-12-02 P6梯度行业族与固定路由FFN容量对照完成：[结果](research_20261202_industry_cluster_moe_results.md) · [状态与验收](research_20261202_industry_cluster_moe_status.md)。六个a002作业均done/exit0，4/64/384三臂各seed42八轮；完整384专家CUDA接线和1.74GiB显存均可行。LS50主费验证/历史年化为父15.13/21.39%、FFN4 16.77/20.77%、FFN64 14.86/20.14%、FFN384 13.12/12.45%；完整专家历史MDD19.91%，30bp为−5.01%/41.41%。同宽4的K2行业族也比旧29行业历史年化低1.12pp。聚类分半ARI仅.207，容量越大点估计越差；不改baseline、不扩完整Transformer block、多层MoE或多seed。

2026-12-04 软/可学习行业方式完成：[结果](research_20261201_soft_industry_pool_results.md) · [协议](research_20261201_soft_industry_pool_protocol.md) · [一手证据](research_20261201_soft_learnable_industry_evidence.md)。SOFTPOOL G0/G1验证增量为−1.453/−1.377bp周且均仅1/3 seed为正；有效比例约.983–.999，未塌缩但基本等权。按停止线结束，不补lambda=.5或扩软聚类/图网络，保留硬行业等权汇总。

2026-12-03 截面行业内/跨行业残差完成：[结果](research_20261201_dyt_cs_industry_results.md) · [协议](research_20261201_dyt_cs_industry_protocol.md) · [证据](research_20261201_sector_neutrality_evidence.md)。G1验证+3.122bp周、2/3 seed为正，G05仅1/3；G1锁定轮次的industry-only Sharpe三seed均负而within-only均正。保留硬行业结构，G1只作待独立确认候选，不按已读历史选择G05。

2026-12-03 DyT×稀疏截面×符号增量完成：[结果](research_20261201_dyt_cs_followup_results.md) · [协议](research_20261201_dyt_cs_followup_protocol.md)。DYT_SELF验证相对SELF +12.163bp周且3/3 seed为正；DYT_ENTMAX相对ENTMAX仅1/3同向、相对DYT_SELF为负；两种显式符号×幅度均触发停止线。只保留DYT_SELF待独立确认，不扩top-p/MultiMax/深度，不改baseline。

2026-12-01 DyT与全截面首轮运行中：[协议](research_20261201_dyt_cs_protocol.md) · [验收/运行](research_20261201_dyt_cs_status.md)。固定seed42–44、12个八轮新训，DYT_LN/SELF/普通softmax/entmax15，当前P6对照复用。seed42四臂完成、seed43训练中；首seed验证仅作续训依据，不是效果结论。

2026-11-30 冻结外部表示的全多空BCE完成：[协议](research_20261130_pretrained_longshort_protocol.md) · [判决](research_20261130_pretrained_longshort_review.md)。固定当前P6线性名单及443/123/295、统一158维分布读出，48头4800步、四套47194股票周编码/740块及11800周、120指标独立验收通过。固定5% Kronos主/压力年化22.60/1.23%、MDD26.93/41.49%；Chronos5.87/−12.70%、52.22/62.75%；同头local38.29/13.25%，登记旧冻结60.01/33.45%。Kronos对random区间跨零且删5周增量转负，Chronos低于random/shuffle；28/48头选第1步。预训练时间重叠与历史已读限制明确，按停止线不扩模型/group/微调，不改baseline；进程已退出且锁释放，轻量证据已归档。

2026-11-24 48维旧BCE迁移当前新P6线性组合完成：[完整结果](research_20261124_p6_linear_bce48_transfer_results.md)。不训练、不改股票和执行；同295周五信号×两规则×两费用20指标5900周独立复算通过，登记590周复现。48固定5%全多空年化62.93/35.86%、MDD24.96/26.95%，登记32固定5%60.01/33.45%、24.96/31.96%；同口径32固定5%59.94/33.33%，与登记版差2023-02-24一周判向，已单列桥接。去2026为61.61/34.94%对55.62/29.81%，宽档压力回撤略增。准确率未提高，配对区间跨零，48非原验证优选；仅研究候选，不改baseline。轻量锁/周账/源码/审计已入docs/evidence，完整模型行情仅本机。

2026-11-24 新P6五真实编码器BCE及三头恢复完成：[验收结论](research_20261124_p6_linear_five_encoder_bce_review.md)。同443训练/123验证/295历史，原五seed线性交易固定，复用三头补45/46各0/5%共4头。固定5%五头10/30bp年化22.87/−0.41%、MDD53.29/59.22%，三头20.83/−1.99%、53.21/59.70%；同443旧三头51.40/25.40%，原baseline60.01/33.45%。五头只44周全多，2025净−41.48%，增成员未解决偏空。三/五均值、继承对照及复利费用回撤独立复算通过，原baseline沿原登记。

2026-11-23 新P6线性五编码器BCE执行：[协议](research_20261123_p6_linear_five_encoder_bce_protocol.md) · [三头恢复及状态](research_20261123_p6_linear_five_encoder_bce_status.md)。旧443缓存标签float32舍入检查中断，现保留二值精确一致、沿用原缓存并记录修订哈希后恢复。五头试验同443训练/123验证/295历史、原选股线性与成本，补45/46真实编码器各0/5%头，平均raw logit，对照原三头和旧冻结baseline。尚无新绩效。

2026-11-23 用户确认当前研究组合baseline为新P6＋原线性精排＋旧冻结5%BCE：[固定规则与对照入口](combination_baseline.md) · [72文件身份清单](evidence/20261123_combination_baseline/manifest.json)。五seed42–46实际排名集成、旧三编码器fixed_5全切换，双费档全期年化60.01/33.45%、MDD24.96/31.96%。后续组合研究默认以此作共同日期对照，冻结各成员/线性头/旧BCE与费用；历史协议另按自身口径解释。本次登记用途为研究对照，尚需未来稳定性验证。

2026-11-23 22:22 新P6冻结线性加空侧RankNet完成：[结论](research_20261123_p6_linear_short_ranknet_review.md)。五新主干八轮/十验证锁/17,700周账验收。集成首周全期年化61.91/35.09%，去2026为55.34/29.61%，对原版55.62/29.81%略降；全程新空51.21/26.26%走弱。首周去2026周差−0.42/−0.37bp，删最强五周−5.62/−5.58bp，2/5seed改善。冻结线性接法未稳定提高，线性重拟合未测试。两处报告器修复保留哈希链，原版完整端点及费用/复利回撤独立复算通过。

2026-11-23 新P6线性空侧RankNet恢复：[前序失败与恢复](research_20261123_p6_linear_short_ranknet_status.md)。BCE细扫18:33完成，原生BCE因30训练周无可用股票而在首批诊断max处失败，本批随后停止。该前序属于资源排队依赖，本批仍使用旧BCE，现保留原manifest/源码/日志后更正队列为前序结束可取锁，恢复PID9496。原生BCE缺口待另行解决，未修改其数据或原协议。

2026-11-23 新P6＋冻结线性＋旧BCE加空侧RankNet入队：[协议](research_20261123_p6_linear_short_ranknet_protocol.md) · [状态](research_20261123_p6_linear_short_ranknet_status.md)。五个八轮主干固定原种子、Muon/SquaredReLU配方，只有空侧辅助项改变；原线性头和原多腿固定、旧fixed_5 BCE。三组双费、单seed与实际排名集成、逐年及去2026/最强周。合成新配方前后向通过，监督46228等原队列，无正式新绩效。

2026-11-23 B0/P6 首周成熟新增周补评与等待边界纠正：[登记](research_20261123_short_ranknet_mature_protocol.md) · [结果](research_20261123_short_ranknet_mature_results.md)。此前漏做成熟新增周评价，仅等11月27日签档。现补10月30日、11月6日四seed三组双费96账本，后者多切空。B0较原版累计+0.7405/+0.7391pp、MDD+0.0906/+0.2083pp；P6为−1.0387/−1.0367pp、MDD+0.1032/+0.2209pp。对全程新空腿差0；两周早于登记且仅一次触发，不能当长期稳定性证据。

2026-11-21 ARIS项目适配与只读试审计完成：[使用](aris_research_skills.md) · [协议](research_20261121_aris_readonly_audit_protocol.md) · [结果](research_20261121_aris_readonly_audit_results.md)。三个技能仅显式调用，根AGENTS/原批协议与产物未改。七集成冻结BCE的28输入/4输出、8260周、28全期/168年度和28配对数值通过；新增来源追溯WARN：旧审计统计助手SHA与现存及早期记录不一致，主manifest缺实际调用助手覆盖。旧版本原因unknown，不等于收益计算失效。新上下文同家族审查provisional，未训练/修复/扩队列；另两技能仅完成安装结构核验。

2026-11-21 全历史股票多头与期权空侧替换完成：[协议](research_20261120_stock_option_short_v2_protocol.md) · [三组双费档结果](research_20261120_stock_option_short_v2_results.md)。九个八轮主干、5400条期权周账及108指标验收。训练截止2022，验证/测试各18个月。测试基础费三seed均值S/SI/SIO纯多年化78.45/84.41/77.63%，认沽净盈利优选24.54/28.90/26.44%，Bottom1为26.92/31.17/28.85%。两规则在全部成员均降低测试年化，验证降回撤明显但测试改善较小。HO无成熟训练监督用共享头冷启动。

2026-11-20 主干删30/加46与更新匹配入队：[协议](research_20261120_bce_week_components_protocol.md) · [交接](research_20261120_bce_week_components_results.md)。旧标签/输入/覆盖/初始化与非预算参数固定；BASE763、DROP733、ADD809、BOTH779，常规8遍历384/368/408/392更新，匹配均384；e3自然轮144/138/153/147对匹配阶段144，统一各八端点验证best。三seed共9条新梯度轨迹，24预算政策、48表示、96头，152指标44840周；不伪称24次独立训练。CPU真实训练器共同步数模型/EMA/优化器及torch RNG完全复现。新增46周主收益与InfoNCE样本0，但有182–514只输入，暴露/优化器状态仍更新；不预判损失支持的收益效应。队列排在已有四批后，当前无正式绩效。

2026-11-21 P4、P6 空侧跨界 RankNet 完成：[协议](research_20261120_p4_p6_short_ranknet_protocol.md) · [自动接续与结果](research_20261120_p4_p6_short_ranknet_results.md)。原监督接续 P6 Muon 和 P 系列线性，八个八轮主干、16 份验证锁和 14,160 条冻结 BCE 周账验收通过。去掉 2026 后首周规则 P4 两档对原版 −1.29/−1.37 bp/周，回撤增加；P6 为 +2.81/+2.65 bp/周，回撤少 0.03/2.67 个百分点，收益区间跨零。P6 去掉自身最强三周累计净收益差转负，去掉五周回撤高于原版，但首周对全程新空腿仍有收益与回撤点估计优势。

2026-11-20 主干2×2完整验收：[全表/准确率/因素及费用归因](research_20261120_bce_backbone_factor_acceptance_results.md)。04:50完成12主干96轮和48头4800步，88指标25960周；本次独立复核59输入/21冻结源码、原27证据、48选步/归一化/冻结及均值logit、66分类诊断/80因素点估计与参考7080周。全旧best3/2/6对历史三权重逐张量误差0，下游旧2360周完全复现。固定e3无增强全切换A/B/C/D年化10/30bp为44.22/23.85、36.44/16.49、43.37/23.10、30.96/10.14%；best为50.01/30.91、44.43/23.51、44.10/22.99、32.72/12.80%。e3换周/换标签/交互为−10.72/−11.84、−1.16/−1.19、−6.07/−8.96bp/周；best标签联动选轮放大影响。best两因素都换减全旧净差−23.09/−28.19，其中毛差−18.24（平均暴露−3.00、择时协方差−15.23），另费用；不能只凭准确率解释。78/80均值区间跨0，非唯一经济因果。旧best固定5%全切换51.41/31.97%、宽档30.48/13.40%仍领先本批收益。原冻结结果及恢复证据不覆盖，新独立验收单列；未新增训练/选模/部署。

2026-11-20 冻结 BCE 多切空首周前瞻注册：[协议](research_20261120_short_ranknet_prospective_protocol.md) · [冻结状态](research_20261120_short_ranknet_prospective_status.md)。09:14 绑定原三头 BCE、八套锁定分数来源和两档成本，三臂为 B0、全程新空腿和首周。旧 BCE、B0 和新空腿样例前向通过。首个登记决策为 11 月 20 日，当前 0 个成熟前瞻周。

2026-11-21 P6 加入前瞻登记：[协议](research_20261121_p6_short_ranknet_prospective_protocol.md) · [签档与成熟状态](research_20261121_p6_short_ranknet_prospective_status.md)。固定同一 B0 冻结 BCE、P6 原多腿、四个配对 seed 和三组两档。15:11:22 冻结 P6 八套已训检查点，11 月 20 日决策两家族均已在入场前签档，BCE 空转多，P6 单列为先行。共同正式样本从 11 月 27 日收盘起，当前零成熟周。

2026-11-21 19:44 启动 B0/P6 共同正式首周执行进程。源行情到达后分别签档，12 月 7 日退出行情成熟后以原冻结规则结算 48 条周账，汇总首周规则相对原版及全程新空腿的净收益与回撤差。等待和产物路径见[签档与成熟状态](research_20261121_p6_short_ranknet_prospective_status.md)。

2026-11-20 冻结 BCE 多切空首周使用新空腿：[协议](research_20261120_short_ranknet_transition_protocol.md) · [结果](research_20261120_short_ranknet_transition_results.md)。四个 seed 双费档，9,440 周行与 7,080 条原对照逐字段复现。在 2021–2025 的 25 个多切空周使用新空腿，相对 B0 +4.64/+4.46 bp/周，回撤差约 0/+0.19pp。删上轮最大五周仍 +1.50/+1.32，删自身最大五周为 −1.15/−1.34。相对全程新空腿总体收益接近，成对区间跨零。

2026-11-20 空侧 RankNet 冻结 BCE 归因：[协议](research_20261120_short_ranknet_bce_attribution_protocol.md) · [结果](research_20261120_short_ranknet_bce_attribution_results.md)。255 周中 193 周选多、62 周选空。10 bp 相对 B0 的 50/50 净差 +0.22 bp/周，BCE +4.71，其中 +4.85 毛差、−0.15 换仓费，几乎全部增量由多切空周贡献。去掉整个 2024 仍 +4.45，去掉全期最强三/五周为 −0.12/−2.77。旧混搭及压力档同样对头部周敏感，所有移动块区间跨零。

2026-11-20 主干2×2部分完成、磁盘失败后恢复：[当前验收与交接](research_20261119_bce_backbone_factor_results.md)。原6956于11-19 23:39因C盘不足2GiB停止，OO/NO各完成42、43，ON/NN各完成42，共6/12个主干；48头与测试未启动，无收益/准确率结论。六份8轮完整状态/优化器/EMA、冻结源码、固定数据/日期/初始化和best核验通过；空间恢复至约16.8GiB后按原协议启动3516，保留原日志、新日志单列，等待当前股票/期权GPU锁。剩余48轮实测约3.85 GPU小时，四组和下游口径不变，不将缺seed的结果当完整比较。原“已入队”条目仅历史登记，不代表全批已完成。

2026-11-20 固定 B0 Top20 三品种认沽空腿完成：[协议](research_20261120_option_put_rotation_protocol.md) · [两费档结果和原股票/BCE对照](research_20261120_option_put_rotation_results.md)。920 条周账、736 条对照复现。基础档 2025 动态65.82%/−10.44%；2026 动态−5.10%/−24.78%，低于固定MO。补充按实际开平对齐共同90周，满仓B0/现金/固定MO/动态/旧BCE全切换年化35.57/33.70/32.11/29.04/57.63%，BCE使用自身旧三编码器名单。期权压力只加期权费用，股票腿保持10bp。

2026-11-19 空侧跨界 RankNet：[协议](research_20261119_short_ranknet_protocol.md) · [结果](research_20261119_short_ranknet_results.md)。四个新主干各八轮、各 seed 固定 B0 多腿。14,160 条周账本和 9,440 条对照精确复现通过。10 bp 50/50 全期空腿共同弱周 445.50/481.47/506.44 bp（B0/旧混搭/新训），新训回撤 20.42%，高于两个对照。去掉 2026 后，50/50 新训较 B0/旧混搭 +0.22/−1.06 bp/周，冻结 BCE +4.71/+3.94。冻结 BCE 前缀 CAGR 43.24%/43.64%/46.40%，MDD 25.32%/26.12%/25.32%。配对区间均跨零，四个 seed 共用同一市场日历。

2026-11-20 股票、指数价量与期权曲面三臂完成：[协议](research_20261119_stock_option_joint_protocol.md) · [结果与验收](research_20261119_stock_option_joint_results.md)。共同 96/51/42 周，9 次 8 轮固定第 8 轮 Top20。SIO 对 SI 三 seed 等权在 2025 验证为 +14.60/+12.44 bp/周，区间跨零；2026 复检为 −24.69/−29.79 bp/周。

2026-11-19 境内期权模型与对冲会话归档：[统一入口](research_20261119_option_session_archive_results.md)。四批结果及 75 个机器产物复核，三品种 GPU 逐合约联合训练待验证。

2026-11-19 IO、HO、MO 合并及股票保护：[协议](research_20261119_io_ho_mo_hedge_protocol.md) · [结果](research_20261119_io_ho_mo_hedge_results.md)。r2 三条股指期权链有 870,884 行，ETF 九种无已发布合约日线。100/51/41 股票对照，1,030 条腿对账。2026 固定 MO 累计 −2.82%，固定 IO ES95 5.94%，HO 单训择时 ES95 5.84%；Ridge 联训 2026 对 IO/MO 未改动作，HO 比单训周均 −2.36 bp，区间跨零。

2026-11-19 主干训练周×标签口径2×2入队：[冻结协议](research_20261119_bce_backbone_factor_protocol.md) · [交接及后续结果](research_20261119_bce_backbone_factor_results.md)。同seed四臂从相同随机初始化、固定旧X/M/覆盖/预处理和所有训练参数，只变763/779注册日期及旧/计划开盘标签契约；12主干96轮、48头4800步。779周旧标签有46个无主监督周，保留日期不造标签，辅助按既有输入规则。主分析e3，次分析共同验证best，固定旧40/10任务、473/123/295及旧20/10。CPU前后向/完整forward和独占排队自检通过；已排在P4/Muon、空侧RankNet及锚点精排后，不是训练已完成。实际以state/日志/complete为准。

2026-11-19 [跨批实验对照报告](research_20261119_experiment_comparison_results.md)汇总原协议下的条件效应、两费档和种子复现，并记录运行、部分完成、失败恢复和暂缓的证据落点。共同旧任务上的 BCE 仍有表征差距，RankNet 换腿的收益增量主要来自空侧，直接排名集成的历史回撤低于其各单种子。各条结论的原值、限制和配对口径见报告。

2026-11-19 B0原生best固定旧任务：[协议](research_20261119_bce_b0_best_protocol.md) · [结果](research_20261119_bce_b0_best_results.md)。固定旧40/10名单/标签、473训练/123验证/295测试、0/5%和旧20/10执行，第3/3/3轮改各自原验证best1/6/3；30头3000步、64指标18880周、旧/e3共4720周及e3六头参数精确复现，36完整forward核验。f10全切换年化0%增强36.36/19.03%、5%36.89/21.11%，高于e3 34.11/14.03%、34.45/14.42%，仍低于旧50.01/30.91%、51.41/31.97%。净周均增加2.86/8.00、3.09/10.70bp，但毛均值下降2.12/4.20bp，收益来自交易/券费节省；平衡准确率未提高，不作更准择时证明。只换42降低收益、只换43有条件改善，logit阈值使整体效应非线性；best冻结选f30与free并列，锁后38.12/20.29%、35.63/19.73%，没有全面优于f10。旧源训练窗口全同，验证/测试3300/4500窗口改变但0方向改变。未重训主干或触碰其它GPU队列，不将所有差距归为单个已识别原因；报告v2轻量证据保留v1，数据/权重仅本机。

2026-11-19 跨界 RankNet 单腿替换：[协议](research_20261119_ranknet_legs_protocol.md) · [结果](research_20261119_ranknet_legs_results.md)。seed43–46 严格固定未换 B0 腿，18,880 账本行和 9,440 父批端点精确复现。10 bp 固定 50/50 只换空/只换多配对 +4.27/−0.24 bp/周，剔除 2026 后 +1.27/−0.94。冻结 BCE 相应 +2.25/−1.56，前缀 +0.78/−2.52，全部配对区间跨零。只换空缓解对侧尾周但主费双亏从 30.25 增至 31.75。BCE 前缀只换空的 CAGR 43.64% 对 B0 43.24%、MDD 26.12% 对 25.32%。

2026-11-19 跨界 RankNet seed43–46：[协议](research_20261119_ranknet_seeds_protocol.md) · [结果](research_20261119_ranknet_seeds_results.md)。四个 B0 原权重通过审计复用、四个 RANK 从初始化各训八轮，153 周复锁及 295 周配对历史、两档费用，11,888 条周账本复算通过。10 bp 50/50 平均双亏均为 30.25，B0 多腿弱周空腿收益 +36.25 bp/周，CAGR 14.99%→17.25%、MDD 18.71%→14.28%，总体周差区间跨零。冻结 BCE 仅 2/4 年化提高，均值 46.23%→46.45%、MDD 25.32%→26.84%，压力费收益下降。seed42 的 2024 占约 93% 对数增量，新增四对 2024 对数贡献平均 −1.95pp，共同剔除 2024 最强五周后全期差 −3.73 bp/周。跨 seed 证据支持空腿互补改善线索，双向及冻结 BCE 升级均未验证。

2026-11-19 直接/旧线性五seed集成秩混合：[冻结协议](research_20261119_rank_blend_protocol.md) · [全权重逐年结果](research_20261119_rank_blend_results.md)。三内点25/50/75仅按153周验证LS50/10bp净Sharpe选75%，固定两腿/年份/费用，先锁后历史。选中历史18.71%/MDD17.38%/Sharpe1.341，相对直接17.02%/12.75%保留收益但放大回撤，MDD亦高于纯线性16.70%；目标未达到。50%历史19.42%/16.17%/1.399更好，仅作探索不改选。共13500周、60全期/270年度、约200万秩记录和两端账本独立验收；无新增训练/部署/扩网格。

2026-11-19 第10/30步冻结与不冻结投影：[协议](research_20261119_bce_freeze_steps_protocol.md) · [结果](research_20261119_bce_freeze_steps_results.md)。固定旧40/10/标签/三组向量及473/123/295、0/5%，只改proj第11/31步关闭或全100步训练；54头5400记录，72指标/21240周、132主配对+24验证所选配对。18组前10步全同、f30/free前30步全同，free投影后30步确有更新；原f10 18头及7080周复现。六组验证均锁free，BCE旧.68595→.68460、B0 .69016→.68886、P6 .69347→.69026（无增强）；锁后全多空0/5%年化旧43.16/24.53%、44.40/25.64%，B0 32.48/13.83%、33.33/14.57%，P6 23.10/7.93%、20.28/5.27%。B0 f30历史37.54/17.53%、38.13/17.93%较f10改善，但非验证选择；P6 f30完全不变，free的seed44选91/88步。支持原冻结限制概率适配的局部解释，不支持取消冻结稳定改善净收益或消除旧新差距；所选净均差区间全跨零。旧任务/费用/执行未改，未扩预算或部署。

2026-11-19 固定旧40/10名单标签，只换旧/B0/P6三编码器向量：[协议](research_20261119_bce_old_roster_vectors_protocol.md) · [结果](research_20261119_bce_old_roster_vectors_results.md)。18头本轮各100步，9真实编码器，原473/123/295、1599公共篮子含708变体、同旧20/10执行；各来源标签和权重一致、同算法各自拟合473周统计。旧6头参数逐位复现，旧2360周复现；24指标/7080周及28配对验收。全切换无增强旧50.01/30.91%、B0 34.11/14.03%、P6 19.54/6.67%；5%旧51.41/31.97%、B0 34.45/14.42%、P6不变。B0此前自身名单标签为24.87/9.55%、P6为9.08/−3.19%，故任务与表征适配均有影响，不将CAGR线性分摊为因果份额。验证集成BCE旧.68595、B0 .69016、P6 .69347；新组早选，P6全在冻结前。大多数块区间跨零，未做独立新测试；未重训股票主干/新增GPU导出/部署。

2026-11-19 IO 逐合约报价 CUDA 注意力：[协议](research_20261119_io_quote_attention_protocol.md) · [结果](research_20261119_io_quote_attention_results.md)。RTX 4060 上完成两权重和十六滚动拟合，旧 GRU 及 IO-only 双费账本逐周复现。固定 IV MAE 验证/复检 1.54/1.50 个百分点，GRU 1.73/1.70，持平 1.20/1.14。开放相对同权重限制的 2026 基础费方向近 0% 对 +0.07%，跨式 −0.73% 对 −0.19%，股票保护 −9.53% 对 −9.38%。未发现开放选择的稳定增量。

2026-11-19 三主干分数融合公共40/10名单BCE：[协议](research_20261119_bce_fused_three_protocol.md) · [结果](research_20261119_bce_fused_three_results.md)。六真实编码器，固定原评分窗口、473/123/295及0/5%增强，新训12头各100步，比较旧/只换向量/融合名单信号；原20/10与融合20/10同时配对。136指标/40120周、18独立完整forward、16520冻结对照周复现与168配对验收通过。原锁定交易名单的32个年化配对中，本次融合信号高于只换向量10个，高于旧BCE0个。这里是历史点估计计数，风险指标和配对区间仍须逐项看，不能据此宣布统计上的全面优越性。已读历史，记平/原473选周/券源限制保留。

2026-11-19 旧线性精排五seed及排名集成：[协议](research_20261119_linear_seed_ensemble_protocol.md) · [逐年/稳定性](research_20261119_linear_seed_ensemble_results.md)。对应OOF分数先转float64再标准化，旧33维有界残差/100-50候选/12轮保持；十头完成，32400周账本独立验收，seed42原头/统计/选轮及账本精确复现。10bp LS50线性相对直接年化与Sharpe为4/5较高，均值18.20%对15.63%、年化std1.33对2.60pp，新增四seed3/4提高但平均MDD略差0.19pp。线性排名集成18.79%/MDD16.70%/Sharpe1.317，对直接集成17.02%/12.75%/1.313是收益与回撤取舍，不能认定全面升级；未部署或扩参。

2026-11-19 B0/P6三个真实编码器的40/10信号：[协议](research_20261119_bce_three_encoder_protocol.md) · [完整结果](research_20261119_bce_three_encoder_results.md)。用户确认固定父批名单/标签，仅将三个头的向量从全seed42换为真实42/43/44，六独立主干已有8轮训练经身份/数据审计复用，新增12头各100步。473/123/295、708固定变体及20/10实际名单不变；seed42四头参数逐位复现，12完整forward及88指标/25960周验收通过，16520冻结对照周复现。全切换B0三无增强指导自身23.72/9.34%、旧20为24.87/9.55%；5%自身22.80/8.75%、旧25.65/10.44%。P6两增强判向完全相同，自身4.11/−11.68%、旧9.08/−3.19%。32个三对旧三的年化比较均未胜旧；B0对单编码器仅无增强自身略升，P6退化。补充前条旧重训审计：旧编码器多样性贡献不能外推为新家族补齐数量即获益，剩余差距仍含监督任务与表示/误差结构。B0选5/4/6、P6选37/6/3；无按测试改规则或删成员，已读历史与缺收益记平限制保留。

2026-11-19 IO 原生曲面及选择：[协议](research_20261119_io_native_protocol.md) · [结果](research_20261119_io_native_results.md)。同父批 153/152/43 周和 152/41 股票保护周，2 套 GRU 权重。原生固定 IV MAE 为 1.73/1.70 波动率百分点，持平 1.20/1.14。2026 开放合约较同权重限制累计方向 +0.67% 对 +0.77%，买跨式 −1.22% 对 −1.76%，股票保护 −9.56% 对 −9.83% 且压力档改善消失。10 个新增规格、5,314 次代理往返及 8,984 条逐腿现金流。暂未验证开放选择的稳健增量。

2026-11-19 五seed排名等权集成：[协议](research_20261119_rank_ensemble_protocol.md) · [逐年结果](research_20261119_rank_ensemble_results.md)。固定42–46原OOF模型/锁，同池整数Borda，先集成长20再各seed重算共同空池，未新增训练。六系统16200账本独立验收通过。10bp LS50 B0直接17.02%/MDD12.75%/Sharpe1.313，MDD低于5/5成员及均值17.85%；B0全比较18.44%/20.40%亦小幅降MDD；B0 Swiss未降低平均MDD。替换pair全比较14.84%/35.37%、Swiss17.40%/30.83%，MDD比各自5/5成员均更大。排名集成选股非线性，未实现普遍降回撤；未部署/扩参。

2026-11-19 IO 合约链、隐波与股票保护：[协议](research_20261119_io_weekly_protocol.md) · [结果](research_20261119_io_weekly_results.md)。411,914 行、81 期交割对账，30/60 日 IV 覆盖 1,345/1,655 日。纯期权、加 B0、加 P6 三头共用 153/152/43 周，股票保护同底仓 152/41 周；4,296 条逐腿现金流核验通过。P6 方向复检 +1.52%，25 笔全部看跌价差，较纯期权差区间跨零；纯期权跨式择时验证 +0.88%，复检 −0.75%；B0 复检保护后 ES95 5.89% 对固定 5.94%，累计 −7.93% 对 −9.65%，实际保费更高。日线成交代理，尚无稳健上线证据。

2026-11-19 旧40/10按当前流程独立重训：[协议](research_20261119_bce_old_retrain_audit_protocol.md) · [结果](research_20261119_bce_old_retrain_audit_results.md)。12主头加单编码器4新头/2复用，共16头实训；独立原价标签3912篮子、146913所需窗口重编码、12完整forward与12新路线批次/首步/已选验证核对通过。cached/current两臂与父批295周0换向、14160周净收益复现，旧20/10无增强50.01/30.91%、统一5%51.41/31.97%不变；本次未发现已查训练接线错误。新增仅统一旧向量到seed42、保持旧融合名单和标签：全切换5%旧20为43.91/24.64%，B0为29.02/13.07%，P6为39.57/16.63%。B0专训同账本27.80/12.96%，接近单旧向量，对比三旧向量42.33/25.14%差额包含集成多样性；P6专训12.64/−5.68%仍低。单旧对三旧只控制向量来源、允许同验证算法选步；原473选周、记平、旧新标签任务与已读测试限制仍在，不能宣称根因已唯一识别。

2026-11-19 五seed滚动样本外锚点精排：[协议](research_20261118_rolling_anchor_seeds_protocol.md) · [逐年与稳定性](research_20261118_rolling_anchor_seeds_results.md)。B0/替换softIC各42–46，新增22主干/16裁判完成，108000周账本独立验收通过。替换pair瑞士相对同赛制B0低费CAGR为5/5较高，新增四seed均值17.18%对14.86%；Sharpe只2/4较高且回撤4/4更大，2025五seed均亏。高费全五seed均值9.22%对3.46%，低换手优势更清楚；市场块区间仍跨零。支持收益方向复现，不支持全面风险调整优越性；未部署，未扩队列。

2026-11-19 B0/P6自选40/10信号迁移：[协议](research_20261119_bce_native40_transfer_protocol.md) · [结果](research_20261119_bce_native40_transfer_results.md)。18头实训，原473/123/295全部保留；用户授权旧覆盖门槛、缺收益记平，三来源708固定变体统一重训旧5%，原634变体结果另留参考。全切换0/5%：B0信号→B0为20.71/6.64%、27.80/12.96%，→旧20为25.80/10.10%、34.19/17.52%；P6→P6为21.33/2.16%、12.64/−5.68%，→旧20为21.26/5.98%、16.23/0.61%。统一旧信号对应旧20为50.01/30.91%、51.41/31.97%，B0为40.65/23.85%、42.33/25.14%，P6为50.69/26.49%、53.01/28.37%。四组两增强/规则/费用的32个年化点均未胜旧信号，损失主要在毛收益与判向同期协变，非费用或平均多头比例。B0选5/1/18，P6无增强37/7/26、5%37/8/26，旧100/14/67及100/14/81。56主指标、16520周、12原5%参考、60配对、六CPU完整前向、2360原账本复现通过；31份轻量证据。数据/券源、记平及已读历史限制保留。

2026-11-19 20/10等价初始化：[协议](research_20261119_bce_equiv_init_protocol.md) · [结果](research_20261119_bce_equiv_init_results.md)。固定原473/123/295、旧三主干和父批D/E成对5%抽样，新训12头。初始logit误差≤4.77e−7；原统计与自身等价初始化均选100/16/100。全切换原统计0/5%为18.13%/−0.31%、19.80%/1.13%，自身等价初始化为19.04%/0.69%、24.69%/5.79%，高于普通自身统计7.57%/−9.36%、9.90%/−7.31%；修复归一化退步，仍不及原40/10信号指导旧20/10的50.01%/30.91%、52.14%/32.73%。旧40/10信号指导实际旧40/10全切换48.14%/30.25%、50.11%/31.91%，本批逐周复核一致。首次训练后账本核对查询报错，保留12头验证锁、校验权重后仅修复回放；9440行旧账本、48行指标及14160行周账本验收通过，19份轻量证据。Adam及L2坐标不变性未成立，不把等价初始化称为全程等价。

2026-11-18 20/10退化因子拆解：[协议](research_20261118_bce_input_label_protocol.md) · [结果](research_20261118_bce_input_label_results.md) · [19份轻量证据](evidence/20261118_bce_input_label/README.md)。实际42头含重复验证，固定原473/123/295及旧20/10执行。旧归一化无增强全切换10bp：基准50.01%，只换输入25.70%，只换标签34.43%，两者换18.13%；自身归一化再降至7.57%。固定5%原生抽样桥接复现12.39%/−5.13%，原40/10为52.14%/32.73%。固定原训练步数后仍退化，退步主要在毛收益。输入/监督/权重/统计指纹、2360行原账本、联合收益恒等式核验通过；标签12/7个训练/验证周翻转，仍可显著改变选择。该分解补充父批，不将父批同时换输入/标签/统计的差距解释为单一标签效应；测试已读。

2026-11-18 旧BCE信号篮子对照：[协议](research_20261118_bce_basket_sizes_protocol.md) · [结果](research_20261118_bce_basket_sizes_results.md)。40/20新增10空头导致原473候选里只有426周完整，三原生信号用共同426/120重新训练；另保留473周20/10和仅扩40/20输入控制。固定5%下，426周40/10、40/20、20/10全切换净年化33.29/14.59%、7.93/−10.78%、7.57/−9.42%；473周20/10为12.39/−5.13%，低于原40/10的52.14/32.73%。295周下单均旧20/10，切片/梯度和基准复现通过。

2026-11-18 本次行业至旧冻结BCE会话归档：[统一记录](research_20261118_bce_session_archive_results.md) · [证据目录](evidence/20261118_bce_session/README.md)。保存控制变量纠正、40/10信号指导20/10下单、固定/动态扰动、P6表示/预处理/Q1对照、295周日历更正及费用分档结论。76份轻量证据逐字节核验，39项最终审计源引用核验；原始权重与数据仍仅本机。其它比例及融合未完整重验295周，5%稳定性不足。

2026-11-18 旧BCE高收益审计及日历更正：[结果](research_20261118_bce_final_audit_results.md)。独立账本与38520条日开盘收益核对通过，发现未来标签可用性参与排日期。补同首末12周为295周：旧5%信号指导P6 20/10全切换53.23%/28.62%，指导旧20/10为52.14%/32.73%。完整日历以本批为准；5%只翻两周、配对区间跨零。

2026-11-18 P6原生Q1输入单因素：[协议](research_20261118_p6_q1_features_protocol.md) · [结果](research_20261118_p6_q1_features_results.md)。同473/123/283及P6编码器，Q1训练窗口向量相同、六头参数相同、测试0换向，净年化不变。旧42/43/44单头10bp全切换39.07/28.22/19.42%，P6头16.71/29.69/23.41%；旧集成47.34%高于P6集成23.78%，含表示和集成差异。

2026-11-18 P6冻结预处理单因素：[协议](research_20261118_p6_preprocessing_protocol.md) · [结果](research_20261118_p6_preprocessing_results.md)。实际六头重训，旧473周固定；冻结feature_mean/std与旧统计完全一致，输入矩阵差0，283周logit和净收益相同，全切换23.78%/4.68%。

2026-11-18 固定原BCE变量的P6编码器替换：[协议](research_20261118_p6_original_controls_protocol.md) · [结果](research_20261118_p6_original_controls_results.md)。同473旧周、名单、标签、输入窗口及验证，统一P6编码器全切换净年化23.78%/4.68%，固定5%不变；统一旧seed42为36.39%/14.73%，旧三主干47.34%/24.51%复现。区分编码器数量与表示迁移的局部对照。

2026-11-18 P6 同向量、同榜单、同标签 BCE：[协议](research_20261118_p6_matched_bce_protocol.md) · [结果](research_20261118_p6_matched_bce_results.md)。原验证选步为 7/9/6，P6 原名单全切换 10 bp 从无增强 5.43% 降至固定 5% 的 3.06%，旧信号为 47.34%。限制到冻结后两臂锁 31/11/26 步，扰动只换一周，旧信号仍领先。

2026-11-18 完整2018主干接滚动锚点精排：[协议](research_20261118_rolling_anchor_rerank_protocol.md) · [结果](research_20261118_rolling_anchor_rerank_results.md)。三父2010/2014两折408成熟OOF周，固定128历史锚点余弦坐标，最终完整2018第8轮推理。50/50组合替换softIC+Swiss6年化26.02%/MDD28.20%/Sharpe1.275，高于B0同赛制20.38%但增量区间跨零；原B0直接17.81%/14.42%/1.405。加法pair低于B0精排；未确认风险调整改善，未部署。全年度、双费用、同e8诊断与独立账本验收已归档，仅本机。

2026-11-18 旧三种子冻结 BCE 同主干控制：[协议](research_20261118_bce_old_selector_protocol.md) · [结果](research_20261118_bce_old_selector_results.md)。旧 40/10 全切换的两个成本档年化分别提高约 1.95 和 1.65 个百分点，最大回撤持平。锁相同步数与五种子集成均换向同两周，配对区间跨零。P6 的 47.34% 为旧无增强信号驱动 P6 20/10 配比。

2026-11-17 旧冻结 BCE 迁移 B0/P6：[协议](research_20261117_b0_p6_frozen_bce_transfer_protocol.md) · [结果](research_20261117_b0_p6_frozen_bce_transfer_results.md)。共计 283 周内旧宽档和全切换的净均值均高于各自 50/50，全切换回撤增大。

2026-11-17 固定等权选股只数：[协议](research_20261117_equal_weight_model_books_protocol.md) · [结果](research_20261117_equal_weight_model_books_results.md)。新版 B0/P6 原书为 20/10，补跑同日 40/10，记录部署回放另有费用与选轮口径。

2026-11-17 旧冻结 BCE 固定温度三档回撤：[协议](research_20261117_old_longshort_softmax_tight_bounds_protocol.md) · [结果](research_20261117_old_longshort_softmax_tight_bounds_results.md)。缩小多头上界后，已读历史回撤与单周尾部改善，净周均下降。

2026-11-17 旧冻结 BCE 固定温度扫上下限：[协议](research_20261117_old_longshort_softmax_bounds_protocol.md) · [结果](research_20261117_old_longshort_softmax_bounds_results.md)。T=.005 锁定 0%–97%，比全切换少约 8 bp/周，回撤低约 1.25 个百分点。

2026-11-17 旧冻结 BCE 分腿风险：[协议](research_20261117_old_longshort_leg_risk_protocol.md) · [结果](research_20261117_old_longshort_leg_risk_results.md)。各腿实训，保持原选向，历史净周均少约 3 bp，最大回撤持平。

2026-11-17 旧冻结 BCE 全范围 softmax：[协议](research_20261117_old_longshort_softmax_full_protocol.md) · [结果](research_20261117_old_longshort_softmax_full_results.md)。锁定 T≈.0419，历史最差周均好约 69 bp，净周均低约 22 bp，压力档回撤没有下降。

2026-11-17 旧冻结 BCE 全多全空计费：[协议](research_20261117_old_longshort_full_cost_protocol.md) · [结果](research_20261117_old_longshort_full_cost_results.md)。端点计费改善同求解器的忽略费用对照，历史周均略低于原零阈值全切换，未降低两档回撤。

2026-11-17 旧冻结 BCE 双费率尾约束：[协议](research_20261117_old_longshort_band_tail_protocol.md) · [结果](research_20261117_old_longshort_band_tail_results.md)。验证锁定 31%/69% 多头，历史净均值略升但最差周均落后。

2026-11-17 旧冻结 BCE 仓位档扫描：[协议](research_20261117_old_longshort_band_grid_protocol.md) · [结果](research_20261117_old_longshort_band_grid_results.md)。验证最优为 0%/100% 多头，历史均值增约 36 bp，尾部损失多约 310 bp。

2026-11-17 旧冻结 BCE 低温加密：[协议](research_20261117_old_longshort_softmax_lower_protocol.md) · [结果](research_20261117_old_longshort_softmax_lower_results.md)。近零温在验证和宽档等效，锁定代表值在历史周均与宽档差不到 0.1 bp。

2026-11-17 旧冻结 BCE softmax 降温：[协议](research_20261117_old_longshort_softmax_temperature_protocol.md) · [结果](research_20261117_old_longshort_softmax_temperature_results.md)。验证选 .005，历史均值略低于原宽档，最差 10% 周略好，配对区间跨零。

2026-11-17 旧冻结 BCE 配权：[协议](research_20261117_old_longshort_bce_rules_protocol.md) · [结果](research_20261117_old_longshort_bce_rules_results.md)。原宽档周均四档最高；计费改善同优化忽略费用，但周均低于原跳档。

2026-11-17 旧多空配比 BCE：[协议](research_20261117_old_longshort_bce_loss_protocol.md) · [结果](research_20261117_old_longshort_bce_loss_results.md)。保持原 Top40/Bottom10，两个新损失在 10/30 bp、窄/宽档都落后原冻结 BCE。

2026-11-17 全截面行业 BCE 幅度损失：[协议](research_20261117_industry_sign_loss_protocol.md) · [结果](research_20261117_industry_sign_loss_results.md)。加权及方向加幅度两臂均未优于 B0，原 BCE 仍是该模型系列的历史对照。

2026-11-17 全截面行业涨跌：[协议](research_20261117_industry_full_sign_protocol.md) · [结果](research_20261117_industry_full_sign_results.md)。事后方向全对较 B0 +169 至 +231 bp/周，真实训练的两个分类器在四档点估计均低于 B0。

2026-11-17 纯多头 Top10 行业事后排名：[协议](research_20261117_industry_long_oracle_protocol.md) · [结果](research_20261117_industry_long_oracle_results.md)。事后排名相对 B0 Top40 约 +173 至 +210 bp/周，冻结 BCE 同规则的实测净周均低于 B0。

2026-11-17 Top100/Bottom50 行业筛选：[协议](research_20261117_industry_freeze10_protocol.md) · [结果](research_20261117_industry_freeze10_results.md)。第十步冻结的 30 种行业组合四档周均均落后不筛行业 B0，多头排序是主要拖累。

2026-11-17 多空 MLP16/32：[协议](research_20261117_longshort_width32_protocol.md) · [结果](research_20261117_longshort_width32_results.md)。MLP32 的验证周均和纯空头尾部均低于 MLP16，继续以 16 为动态配置。

2026-11-17 多空比例显式计费：[协议](research_20261117_longshort_cost_protocol.md) · [结果](research_20261117_longshort_cost_results.md)。连续 MLP16 计费版的验证周均点估计最高，超过固定 55/45 的配对区间跨零。计费版两条信号均降低换手，已读历史周均未超过各自的忽略费用优化。

---

## 1. 当前部署配置

配置文件 `configs/hierarchical_580_h5_15ep_gatefrozen0_lambda1.yaml`（唯一权威基底；`hierarchical_580_h5_15ep_lambda1.yaml` **不能**复现本臂——它缺 `freeze_relation_gates` 且门初始化为 0.1。派生新臂配置时以 `outputs/<arm>/config.yaml` 为准）。

| 项 | 值 |
| --- | --- |
| 数据 | `data/sw_580_observed_features/weekly.parquet`，520 周观测（2016-09-30 ~ 2026-09-11），580 股 = 申万一级 29 行业 × 20 随机股 |
| 特征 | 24 个纯 OHLCV 派生量（ret1..60、mom5/20/60、量能、振幅、amount_z），**全部未做横截面标准化** |
| 时序编码器 | torch_mamba2，d_model 96、4 层、输入 40 周、embedding 128 维 |
| 关系层 | L-G-L-G-L 分层注意力（占参数 59.7%），**门冻结为 0 = 恒等映射**；1 个市场 token，6 项市场特征因此**完全失效**（无 regime 条件化） |
| 损失 | `1.0×extreme_score`（头部/尾部各 20% 等权）`+ 0.5×rank_ic`（T=0.05）`+ 0.1×masked InfoNCE`（h=5，EMA 0.99，仅作用于关系层之前的时序表示）`+ 1.0×industry_exposure`（分数的 η² 行业方差占比惩罚，零假设 0.0484） |
| 选模 | 验证集 Top-20 纯多头净 Sharpe，argmax（s42 选第 8 轮）；只存 best.pt / newest.pt |
| 回测 | close-to-close 代理（非次日开盘执行），无终止清算，缺失收益记平并计数 |

**账面数字（三 seed 汇总）**：测试期净超额 +28.3bps/周，t=2.08，Sharpe 1.73（逐 seed 25.90 / 22.66 / 36.42）。**但必须连同 §4 的流动性匹配读数一起交付**：换成流动性匹配基准后三 seed 为 11.4 / 0.9 / 15.8，全部 t<1。当前没有任何"已证明的多头 edge"，只有"相对全体等权基准为正、相对流动性匹配基准未证实"。

---

## 2. 全部训练臂台账（16 臂）

判决依据预注册判据 + 验证选模、测试读数 + 周度 paired 检验。matched = §4 的流动性匹配重排（`scripts/matched_benchmark_reranking.py`，其全体基准列与各臂 `metrics.json` 的 engine_excess 在 15/16 臂上误差 <0.4bps，可信）。

| 臂 | 相对基线的唯一改动 | band=0 测试净 | matched | 判决 | 死因/要点 |
| --- | --- | --- | --- | --- | --- |
| baseline 15ep | （参照）门 init 0.1 可训练 | +12.2 (t=0.54) | +6.1 | 参照 | 换手 1.56，成本吃掉 60% 毛超额；超额 ~70% 行业集中，cap-2 后归零 |
| gatelr20 | 门参数独立 AdamW 组 lr×20 | — | −2.9 | 杀 | 门逐通道分化（范围 [−0.80,+0.81]）但 IC 零变化（p=0.75）；证伪"调门初始化"这条路 |
| gatefrozen0 | 门冻结为 0（恒等） | +5.0 | +7.5 | 保留为基底 | 关系层 59.7% 参数对排名零贡献（epoch 配对 p=0.18）；换手 1.45；行业集中度崩到 HHI 0.101 |
| indneg | InfoNCE 负样本改为行业内 | — | +9.1 | 杀 | temporal_loss 5.98→2.79（≈ln19，学到的是行业恒等式），IC/组合均无变化 |
| indhead（方案 A） | 行业超额辅助头 + rank_ic | Sharpe 0.251 | +5.3 | 杀 | 探针成功、特征失败：η² 0.488→0.778，最差周 20/20 同行业，测试 Sharpe 1.079→0.251；行业时变收益不可预测（§5） |
| λ=0.3 frozen | 惩罚降为 0.3 | +0.8 | −4.9 | 杀 | 验证 28.4 很好、测试 0.8——验证增益不迁移；剂量响应非单调的第一个证据 |
| λ=1 trainable | λ=1 + 门可训练(init 0.1) | +1.1 | −6.8 | 杀 | η²=0.0045（0.09× 零假设，低于随机）——证明只有跨股票路径能过度抵消行业均值，是 L-G-L-G-L 唯一一次"正面"证据，但组合无价值（验证 −5.5） |
| **λ=1 frozen s42** | 冻结门 + η² 惩罚 1.0 | **+25.90** (t=1.59) | +11.4 | **当前部署** | 三判据全过；cap-2 后仍 +24bps；η² 压到 1.26× 零假设；换手 0.738（成本 7.4bps）；全交叉 RankIC 显著下降（0.0599→0.0405）——买的不是排名是书 |
| λ=1 frozen s43 | 同上，seed 43 | +22.66 (t=1.46) | +0.9 | 复现成员 | 换手 0.54 |
| λ=1 frozen s44 | 同上，seed 44 | +36.42 (t=2.04) | +15.8 | 复现成员 | 最好的一个 seed；s42 不是侥幸 |
| stick0p3 | ‖Δw‖₁ 软粘滞惩罚 γ=0.3（softmax 测度） | −9.83 | −20.1 | 杀 | **退化极小值**：时间不变分数最小化该惩罚；IC 减半（0.041→0.019），分数 sd 0.154→0.032 |
| stick1 | 同上 γ=1.0 | −6.63 | −20.1 | 杀 | 同上；rank 自相关 0.918 |
| stick1_cap | 惩罚测度改为 capped-simplex 投影 | +2.20 | +21.6 | 杀（控制臂） | 修好了"计费对象"（流量-换手相关 0.55→0.88）但修不了退化极小值；有趣的是它成了 matched 榜首（§4） |
| stick3_cap_zone | 铰链 relu(‖Δw‖₁−2δ)，δ=0.25 | −14.90 | −39.7 | 杀 | 设计正确（消除退化极小值）并产出了**全项目最高 RankIC**（测试 0.0778 vs λ=1 的 0.0554），但技能移到截面中段（排名 100-200 桶最强、前 5 名≈0）——高 IC 与可交易头部是两个问题 |
| head20 | `extreme_count: 20`（训练头=交易头） | +13.30 | +3.6 | 杀 | 剂量响应非单调（116→+7.7、20→+14.3、50→−17.8），预注册的"抽签签名" |
| head50 | `extreme_count: 50` | −1.10 | −16.9 | 杀 | 同上 |

随机对照与短腿数字见 §5/§6。

---

## 3. 执行层规则台账（零训练，回放已有预测）

| 规则 | 初次结果 | 复现结果 | 判决 |
| --- | --- | --- | --- |
| 滞回 no-trade band（band=0.25×周分数 sd，验证选、测试读） | s42 测试 25.90→35.50，paired +9.6，**t=2.17**——全项目第一个 money 指标 \|t\|>2 | 三 seed：+9.6 / −1.0 / −5.6，mean +1.0，**t=0.22，1/3 胜** | **杀**。band 是 seed-42 这本书的属性，不是规则 |
| band 跨 7 个头回放 | mean +5.6bps，t=2.15，6/7 胜 | 与上矛盾——事后解释：那 7 个是 7 种不同损失、6 个毛超额≈0，无 edge 的书 band 纯省佣金；band 增益与换手 r=+0.63 | 方法论教训：**执行规则只能在跨 seed 上验证**（§7-B4） |
| σ 缩放 band 宽度（Davis–Norman 指数） | 对全局 band +0.96bps，t=0.37 | — | 杀。"粘滞水平"有用，"形状"没有 |
| 排名缓冲（跌出 top-24 才卖） | 最优 34.07 vs band 35.50，−6.6 (t=−0.94) | — | 杀 |
| 反向波动率加权 | 每个 band 上都更差（25.9→21.7） | — | 杀。σ 属于"交易/不交易"决策，不属于权重——N=20 等权难以击败 |
| 损失侧换手控制（上面 4 个 stick 臂） | 见 §2 | — | 杀。把成本放进预测目标的损失 = 把良定的控制问题变成退化优化；成本的正确定位是价值函数/标签，或决策层 |
| 宽度扫描 N∈{10..150}（`scripts/longonly_width_breadth.py`） | s42 原始 t 在 N=150 升到 2.18（换手 0.72→0.55 贡献大半） | matched 只剩 8.8 (t=1.63)，且 N=150 时头部占 universe 26%、匹配基准自污染；stick1_cap 的 matched 优势全在 N≤20；λ=0 各宽度≈0 | 杀。"排名整体有效、头部无效"不成立 |
| Breadth timing（用模型自身 top20−bottom20 分数差缩放多头仓位） | s42 −13.5 (t=−1.66)、s43 −9.7 (−1.27)、λ=0 ≈0、stick1_cap +2.0 (t=0.12) | — | 杀，方向都错了 |
| Top-N 细扫 N=1..20（基线+λ=1，`scripts/longonly_topn_sweep.py`，2026-10-13） | 测试集基线呈驼峰：N=3–15 平台 47–55bps（绝对净收益），峰值 N=13（54.5，Sharpe 1.02），N=20 只有 32.9；paired N=13 vs 20 测试 +21.7（t=2.59, p=0.010）**但验证集反向**（−10.3, t=−1.45），且 N 选自测试集（20 个候选、Bonferroni 后不显著） | 杀（作为规则）。描述性发现：基线 matched 随头部收窄上升（N=3/8/13 ≈ +24~28 vs N=20 +6.0），λ=1 相反（matched 随 N 走平，2.7@5 → 11.3@20）——头部形状是逐臂的 draw，不跨臂成立；N=1 两臂都差（基线回撤 −35%、λ=1 累计 −25.5%） |
| 三 seed z 分数融合 + N=1..20（`scripts/longonly_topn_ensemble.py`，2026-10-13） | 融合头（s42/s43/s44 各自 best.pt，每周横截面 z 平均；s44 原始分数 sd 窄 25%，必须先标准化）测试 N=20 原始 39.2bps（超额 18.9）**低于全部单 seed**（s42 46.4 / s43 43.1 / s44 56.9；vs s44 −17.8，t=−1.94, p=0.053）；但 **matched 基准 +18.9（t=1.19）、N=18 +21.8（t=1.30）为全项目最好读数**，而薄名占比不降（92.6% vs 82–93%）——改善来自分位内选股，不是更少的流动性暴露。验证集选 N=18，paired vs N=20 +2.3/+1.4（t≤0.75）不可区分；N=2 的 68bps 是抽签（验证集 N=2 只有 32.1，N=1–4 两 split 符号乱） | 未决，取决于口径：要原始账本 P&L 就别融合（s44 单头最好 56.9，但其 matched 只有 15.8）；要 matched 稳健性就融合——融合是用流动性 β 的账面 P&L 换 matched 基准下全项目最稳的书。融合还把换手降到 0.637（单 seed 0.52–0.72） |

---

## 4. 流动性归因：③ 的正式重排（2026-09-27，改变全局读数）

动机：多头书 82.5–93.1% 的名字落在当周成交额最薄一半（universe 基准 50%），且该宇宙存在单调持久的流动性因子——按成交额五分位的等权前瞻周收益 +41/+26/+14/−7/−29bps，10/11 个年度为正。

方法（`scripts/matched_benchmark_reranking.py`）：每周用多头自身的 10 个成交额分位权重分布，加权全体在该周的分位平均前瞻收益，只用决策日信息。测试期 75 周，净多头成本后：

| 臂 | 原始（vs 全体） | matched | t | thin_half |
| --- | --- | --- | --- | --- |
| stick1_cap | +2.3 | **+21.6** | 0.55 | 10.1% |
| λ=1 s44 | +36.7 | +15.8 | 0.92 | 89.6% |
| λ=1 s42 | +26.1 | +11.4 | 0.67 | 82.5% |
| indneg | +6.3 | +9.1 | 0.40 | 39.4% |
| λ=0 frozen | +5.8 | +7.5 | 0.43 | 59.5% |
| baseline | +12.6 | +6.1 | 0.27 | 53.9% |
| indhead | −6.2 | +5.3 | 0.19 | 29.6% |
| head20 | +13.4 | +3.6 | 0.23 | 74.1% |
| λ=1 s43 | +22.9 | +0.9 | 0.07 | 93.1% |
| gatelr20 | −5.5 | −2.9 | — | 29.1% |
| λ=0.3 frozen | +1.2 | −4.9 | — | 71.1% |
| λ=1 trainable | +1.5 | −6.8 | — | 71.5% |
| head50 | −1.0 | −16.9 | — | 85.9% |
| stick0p3 | −9.6 | −20.1 | — | 75.6% |
| stick1 | −6.5 | −20.1 | — | 79.2% |
| stick3_cap_zone | −14.7 | −39.7 | **−3.44** | 92.2% |

四个读数：

1. **全场最大的 matched |t| 属于最差的一臂。** 最好臂 t=0.92。matched 基准下没有任何一臂有多头 edge。
2. **λ=1 的三 seed"复现"塌了**：原始 22.9/26.1/36.7 → matched 0.9/11.4/15.8。原复现结论一半是基准 artifact。s42 从 16 臂中第 2 掉到第 3。
3. **paired 墙在 matched 基准上同样存在**：以榜首 stick1_cap 为基准，其余 15 臂全部 t≤1.72。
4. **②（行业+流动性双轴惩罚）前提被削弱**：corr(thin_half, matched) 全体 −0.49，但完全由因成本而死的 stickiness/head50 臂贡献；剔除后 **+0.15**。薄名暴露是下限条件，不是收益来源。

基准自污染（头部名字留在分位均值里）在 N=20 时 ≤2.3bps（已单独量化），N=150 时不可忽略。

---

## 5. 零训练诊断中活下来的"稳健事实"

这些是反复复现、跨臂一致的测量，是本项目真正的知识资产：

- **唯一在每条臂上都显著的事实：短腿。** bottom-20 相对自身匹配基准落后 58–136bps，t=2.0–4.5，几乎每条臂都如此。多空价差（135.7bps，t=4.45）不受流动性匹配影响——两条腿携带同样倾斜、相互抵消。**但 A 股融券恰恰做不了这些薄名**：mandate 约束选择掉了信号中有信息的那一半。
- **D 可预测、f 不可预测、无旋转流**（`scripts/market_flow_diagnostics.py`）：资金份额 ρ 的漂移核为零（Δρ→超额 |t|<0.8）；扩散强度高度可预测（vol20→|Δρ| IC 0.46/0.45/0.49）而方向为零；白化滞后互协方差检验 p=0.12 → 细致平衡成立、旋度消失。**一次性证伪整个"流体轮动/图流/Markov 帧"家族**，也解释了六次行业信息注入为何全部失败。
- **行业时变收益在周频不可预测**：29 行业等权超额的 Spearman 自相关在 lag 1/2/4/8/13/26/52 周全部 |t|≤1.2；但静态利差大（最好−最差 ≈14.4pp/年）——任何行业头只能拟合常数部分（回测里= 用后视行业成员买永久倾斜）。
- **P&L 由行业倾斜供资，不是由更好的排名供资**：partial demean 扫描中基线净 Sharpe 0.492→0.074（c=0.2）而全截面 IC 几乎不动；冻结门臂几乎免疫。IC 与 P&L 解耦的直接演示。
- **η² 是唯一能区分臂的量**（周测量、两 split 一致、跨臂差异巨大）：可训练+λ1 0.09× 零假设 < λ1 冻结 1.26× < λ0.3 1.86× < 冻结 2.83× < indneg 8.6× < gatelr20 10.3× < 基线 10.5× < indhead 15.9×。且与 thin_half 完全逆序——η² 惩罚**迁移**了系统性暴露（行业↔流动性），没有消除它。
- **成本预算**：基线毛超额的 ~60% 被成本吃掉（换手 1.65）；λ=1 降到 21%（换手 0.738）。任何新机制先问它动的是毛、成本、尾部还是统计功效四个通道里的哪一个。
- **可探测性地板**：测试净超额 SE ≈16.6bps/周 → 单臂要 ~33bps/周才到 t≈2；两臂 paired 无法区分任何一对（|t|≤1.6，最好 +24.9 t=1.59 p=0.116）；**多样本汇总只救单样本检验，不救两臂比较**（三 seed 汇总 t=2.08 vs 对 λ=0 paired 仅 t=1.24——对侧只有 1 个头）。
- **数据现实**：仓库只有 OHLCV+amount；行业分类是当前快照回溯（成员有前视、收益没有）；580 = 每行业 20 只随机股（"白酒没有 600519"）；24 个特征全部未横截面标准化——这是唯一没试过的输入侧杠杆。

---

## 6. 提升了什么、没有提升什么（一句话版）

**有提升（相对基线，且当时通过了预注册判据）：**
1. λ=1 η² 输出侧惩罚（唯一一次三判据全过 + 三 seed 复现 + 换手减半 + cap-2 后存活）——但 matched 基准下未证实，读数已被 §4 置换。
2. 冻结门（作为 λ=1 的基底）：换手 1.45→0.74、IC 跨轮稳定、书形最好——它本身不加分，但它是唯一让惩罚生效的载体。
3. 工具与流程资产：matched 重排、η² 面板、band_sweep、flow diagnostics、一组分析方法论（§7）。

**无差异：** 门 lr×20（IC p=0.75）、门硬零（p=0.18）、行业内负样本、10ep vs 15ep（p=0.298）、σ 缩放 band（t=0.37）、宽度扫描（matched 无解）。

**有害：** indhead（测试 Sharpe 1.08→0.25）、stick0p3/stick1（退化极小值，IC 减半）、stick3_cap_zone（最高 IC、最差书）、head50、反向波动率加权、breadth timing（−13.5bps）、损失侧换手控制全家族、λ=0.3（验证不迁移）、band（跨 seed 死）、可训练门+λ=1。

**被置换（曾以为提升，后被更严格基准推翻）：** band（t=2.17 → t=0.22）、λ=1 的 pooled t=2.08（→ matched 全部 t<1）、"行业中性化不能自我偿付"的旧结论（输入侧消融 vs 输出侧惩罚的区分）→ 又被 matched 基准部分推翻（惩罚买到的是流动性倾斜）。

---

## 7. 方法论教训（每条都有对应的翻车现场）

**A. 测量类**
1. **先报 paired 周度 t 和 p，再谈任何排序。** 16 臂里没有一对在原始或 matched 基准上以 |t|>1.75 分开。
2. **bps/周 or it didn't happen.** IC、η²、Sharpe 都只是仪器；stick3_cap_zone 用全项目最高 IC 造出最差的书，是最贵的反面教材。反向也成立：§15 用**显著更低**的测试 IC（−0.0055，t=−3.07）换出统计上不可分的书（|t|≤1.2）——仪器变差 ≠ 交付变差，反之亦然。IC 差异只在"能否选轮"这种元层面才有意义。
3. **基准定义就是结论。** 原始/全体/匹配三种基准给出三套排序；交付时必须注明"净的是哪个基准"。
4. **两种会计陷阱（都真实踩过）：** (a) log-vs-simple Jensen 偏差 ≈ ½(var_universe − var_head)，1–13bps/周、逐臂不同——引擎用 `np.expm1`，分析脚本必须一致；(b) 成本抵消陷阱——把同一个 `(1−turnover·c)` 因子乘进多空差值会把多头的成本整个消掉（曾造成 13bps 的假缺口）。
5. **选模 argmax 有严重的赢家诅咒**：验证 Top20 Sharpe 与验证 RankIC 跨轮 Spearman 仅 0.29；扔掉最好 3 周能把选中轮次从 +0.49 翻到 −0.42。补救：全轮均值统计、单臂无负轮、多 seed 曲线对齐。

**B. 实验设计类**
1. **预注册 keep/kill 判据，跑之前写下来。** λ=1、stickiness、head20、band 每次的判决都因此无法被粉饰。
2. **剂量响应非单调 = 抽签签名。** λ 0.3→1.0（0.8→25.6bps）和 head 116/20/50（+7.7/+14.3/−17.8）都是；单点存活+非单调曲线正是噪声的样子。
3. **执行层规则只能跨 seed 验证，跨臂不算。** band 在 7 臂上 6/7 胜（t=2.15）→ 三 seed 上 1/3 胜（t=0.22）。跨臂是七种不同损失，规则在坏书上"生效"只是省佣金。
4. **复制救单样本检验，不救两臂比较**；两臂分开的唯一途径是两侧都复制。
5. **先查预算再怪机制。** SE 16.6bps/周之下，任何 <33bps 的"改进"都无法在本样本分辨——说出来再跑。
6. **对自己的提案也找反证。** ② 的前提是被自己 ③ 的数据削掉的（corr 拆解）；hinge 臂的设计"正确"反而推翻了自己对 stickiness 的诊断。

**C. 结构判断类**
1. **输入侧消融移除容量；输出侧惩罚强制重新分配容量。** 前者毁书（冻结门除外——它毁的是行业倾斜），后者曾赢；但输出侧惩罚的"赢"在 matched 基准下缩水——它把暴露从行业搬到流动性。
2. **把成本放进预测损失会造出退化极小值**（时间不变分数）；正确位置是决策层（band，但它跨 seed 死了）或价值函数/标签。良定的铰链版本修好极小值，却把技能推到账户永远不去的截面中段。
3. **先做零训练诊断再花 GPU。** flow diagnostics（~2 分钟 CPU）杀掉了一整个机制家族；matched 重排（30 秒）置换了全部 16 臂的排序。
4. **机制家族的"存在性证据"要和"货币证据"分开记。** 可训练门+λ=1 的 η² 低于随机零假设（关系层有能力做冻结塔结构上做不到的事）是真实的正面证据，价值为零也是真实的。

**D. 工程陷阱（重跑前必查）**
- `torch.bincount(weights=)` 无 autograd → η² 用 one-hot matmul；零假设公式 `(G−(N−G)/(N−1))/N`。
- water-filling 二分必须两端 clamp，只 clamp 上端会收敛到错误阈值。
- `vol20` 前 19 周 NaN → NaN 宽度 → `gap<=nan` 恒 False → swap 循环死循环；`np.isfinite` 守卫。
- 单 8GB GPU 严格串行（并发无吞吐收益、有 mid-run OOM 风险）；~100–110s/epoch，~27 分钟/臂；长训练前关睡眠（一次过夜挂起把某轮 seconds 吹到 56278s）。
- 派生配置一律从 `outputs/<arm>/config.yaml` 抄，不从旧 yaml 推。
- pandas 陷阱：`groupby.apply(include_groups=)`、列名 `all` 与 `DataFrame.all` 冲突。
- `hierarchy_engine.py:205` 未传 `top_weight/bottom_weight` → `score_bottom_weight` 是死键（④ 的两行启用点）。

---

## 8. 未决问题与积压（按决策价值排序）

1. **λ=0-frozen 的 seed 43/44**（~2×27 分钟 GPU）——唯一能关闭 λ 问题的实验，且现在必须在 matched 基准上读：若 λ=0 三 seed 的 matched spread 与 λ=1 同量级（0.9–15.8 那种），则 λ 这个开关本身是空的。
2. **④ 单边目标**：多头书在空头腿有 58–136bps 的已测赤字却拿不到；把训练目标改成只奖励头部（`bottom_weight` 接线，两行改动）或 `−⟨Π_top20(s), r⟩`。目前无任何证据它有 matched 增益——先预注册。
3. **24 特征的横截面标准化**（重建一次数据）：输入侧的孪生惩罚，与 λ 同向而非对抗。
4. **行业状态交互预检查**（分钟级 pandas）：行业 LOO 统计 × 个股特征，对行业内去均值下周 IC 打分——唯一可能复活行业状态特征的路。
5. ~~② 双轴惩罚~~ ——前提被 §4.4 削弱，降级；除非 λ 复制实验给出新证据。
6. **战略层问题**：唯一稳健的信号在空头腿而 mandate 拿不到。要么改 mandate（可做空/对冲工具），要么承认这是一台 relative-to-universe 的倾斜机器并按此管理预期。

---

## 9. 一段话总结

这个项目用 16 条训练臂、7 条执行规则和 3 轮零训练诊断换来的核心知识是：**多头 Top-20 的账面超额主要是两个系统性倾斜（行业 + 流动性）与低换手的乘积，排名技能本身从未在 matched 基准下被证明存在**；唯一跨臂显著的事实（短腿赤字，t=2.0–4.5）恰好是 mandate 无法交易的；η² 惩罚是唯一通过预注册判据的训练侧机制，它的作用方式是暴露迁移而非暴露消除。所有"某臂更好"的排序都是基准依赖的；所有执行层规则都必须跨 seed 复检；所有低于 ~33bps/周的主张在本样本内不可分辨。

---

## 10. 执行层补遗（2026-10-23）：凯利混合 Top-K 宽度（`scripts/kelly_topk_blend.py`）

**问题**：给每个 k∈1..20 一个"仓位" π_k（凯利式），k 内等权，再混合成最终持股权重 ω(rank j)=Σ_{k≥j} π_k/k——能否打败固定 N？

**数学身份（先于实验）**：该方案族 **恰等价于单调不增的排名衰减加权**（π_k = k·(ω_k−ω_{k+1})，双向重构已数值验证）。凯利不产生新组合形态，只是选衰减形状的一种准则。数学上正确的版本是**联合凯利 QP** max μ′π−(γ/2)π′Σπ（单纯形约束），其中嵌套等权书的协方差有解析形式 Cov(r_j,r_k)=a+b/max(j,k)（a=共同因子、b=特质，由 Var(r_k)~a+b/k 回归拟合，ρ 上限 0.95）；逐 k 独立凯利比 μ_k/Var_k 会重复计入 ~95% 重叠的共同因子，是错的。

**设置**：部署 3-seed 融合臂（val 2023-09→2025-03 共 76 周、test 2025-03→2026-09 共 76 周），引擎记账（漂移权重、10bps 单边、收盘代理），所有候选（固定 N、均匀 π、幂核 j^−α、naive/静态/滚动凯利 γ∈{1,2,4,8}）走同一记账路径；选择在共同验证窗口（24 周，滚动族烧 52 周后的交集）上做。

**测试读数（vs 固定 N=20：Sharpe 0.88，超额 18.7bps/周）**：
- 固定 N=18：0.90（+1.4bps，t=0.43）——全窗口验证胜者，与 N=20 不可分。
- 滚动凯利 H=52 γ=4/γ=8：Sharpe 0.93/0.96，+20.4/+11.4bps/周，**t=0.51/0.46 不显著**，effN 2.7/5.3，maxdd −25%（略优于 N=20 的 −28%）。
- 静态凯利（验证窗拟合）：全败。γ=1（全凯利）effN=1.3、test Sharpe 0.56——教科书式过度下注：76 周 μ̂ 把验证窗的 top-1 运气当 α；γ=8 缩到 effN 14 仍 ≤N=20。
- 共同窗口（24 周）选择的胜者是 fixed N=1（该窗口恰好偏爱极端集中）→ test Sharpe 0.56、maxdd −36%：**76 周以内的验证选择本身就是噪声**，与 §7"低于 ~33bps/周不可分辨"一致。
- **族上限解剖**：任何 π 混合逐周 ≤ max_k r_k。事后逐周最优角落 = 262bps/周毛收益 vs top-20 毛收益 45bps——名义空间巨大，但 argmax k 的分布中位数 4、P10–P90 = 1~19，与 dynamic_topk_sizing 的发现一致（k_opt 与周初特征零相关）：上限由 20 个高相关抽取的极值运气构成，不可预测，故不可收割。

**判决：杀。** 该族内任何可估计成员都无法以 |t|>0.55 打败固定 N≈18–20；凯利机制在 76 周样本量下只贡献估计噪声。排名衰减形状本身无害（幂核 α=0.5~1 与 N=20 差异 −1~0bps），但无证据有增益。注意所有对比是同族同记账的相对读数；绝对超额仍受 §4 流动性匹配告诫约束——集中小 k 会改变流动性/行业暴露结构，若复活此方向必须过 matched 基准。

---

## 11. 凯利补遗（2026-10-23，同日第二轮）：μ_θ 逐股定权、网页 π 混合与"公平均匀 π"的唯一性（`scripts/kelly_score_sizing.py`、`scripts/kelly_webpage_pi.py`）

**μ_θ 逐股定权（Top-10/Top-20 池，分数→收益滚动校准 + 单因子协方差 + 逐股凯利 QP，允许持币/上限/强制满仓）**：全部 15 个变体测试期跑输直接等权 Top-20（−1.9 ~ −24bps/周，t 全 <1.2）。分数差距驱动的动态集中确实存在但很弱（effN 与 top 池分数离散度的 Spearman 仅 +0.03~+0.16）。γ=8 变体有明显防御性（maxdd −14.9% vs −28.2%，22-24% 周持币）——和组合层现金拨盘同性质：风控收益，非 alpha。**判决：杀。**

**网页复刻（`dashboard/app.py:293 _kelly_control`，f=0.5·μ/σ²，26 周滚动，clamp [0,1]，仓位=投入比例）**：测试期有效——Top-20 direct Sharpe 0.89 → 凯利控仓 1.19，年化 19.2%→19.9%，maxdd −28.2%→−15.1%（均仓 0.75，32% 周减仓）；验证期反向（0.69→0.65，Top-10 0.55→0.35）。这是"弱 26 周后减仓"的择时减仓收益，样本内一正一负，非稳定 edge。**判决：作为风控拨盘保留展示，不作 alpha 主张。** 同一 f_k 归一化成 π_k 混进 k=1..20 混合构造：测试 −5.2bps/周 t=−0.44，无增益——网页方法的价值全在现金拨盘，不在 k 之间分配。

**"均匀 π 但股票等权"的唯一性（数值验证通过）**：(a) 真·等权 top-k 书下，唯一给出全等 ω 的 π 是 e_20（退化为直接 EW Top-20）；均匀 π 必然调和衰减 ω(j)=(H₂₀−H_{j−1})/20 = 18.0%/3.8%/0.25%（rank 1/10/20）。(b) 改书内权重 v≥0（书预算=1、秩尾和=1）时，约束从 j=20 向下逐个锁死，唯一解是单股书 v_k=e_k——此时 π 就是逐股权重本身，top-k 脚手架失去意义。**结论：想要"中性先验=等权、有信念时偏离"，直接参数化逐股权重向量；任何经由 top-k 混合的路径要么天然衰减要么平凡退化。**

**增量槽位剥离（同日第三轮，`scripts/incremental_slot_sizing.py`）**：伸缩恒等式 x_k = k·r_k − (k−1)·r_{k−1} 精确成立（数值误差 7.6e-17；天真的 r₂−r₁=(x₂−x₁)/2 被首股污染，实测 −6.7% vs 真值 −3.9%）。剥离不产生新信息，但给出**名次槽位级** μ/σ 统计，其定权**不必随名次单调**（实测平均每周 8-10 处名次权重反转）——第一个跳出排名衰减族的方案。然而 52 周槽位 μ/sd 快照无任何结构（0.23/0.17/0.05/0.08/0.23/0.14/−0.09/0.33/0.27/0.16，槽间换股导致纯噪声）；逆波动率版与 EW20 打平（−0.6~−0.1bps，t≈0），槽位凯利跑输（−6.8bps t=−1.0）。**判决：杀。** 四轮凯利/宽度实验收敛到同一结论：EW Top-20 在本样本内无法被显著打败；唯一有效旋钮是组合层现金拨盘（§11 网页复刻，且仅测试期）。

**现金拨盘的周一锚点复核（同日第四轮，`scripts/kelly_webpage_pi_mon.py`）**：把 f=0.5μ/σ² 拨盘搬到周一锚点重训臂（mon_base/mon_path，同配方同 split，seed 42）：**8/8 个读数全部为负**——mon_base 测试 Top-20 −11.5bps（t=−0.67），mon_path 测试 Top-20 −20.1bps（t=−1.82，接近显著为负），验证集同样全负（−13~−35bps）。周五融合臂测试期"Sharpe 0.89→1.19、回撤减半"的效果在周一数据上不复现 → **确认那是单期运气，拨盘作为读数展示保留、不作部署**。另注：mon_path 测试期直接 Top-20 表现很强（Sharpe 1.67、年化 50.9%、maxdd −19.4%），与锚点分解记忆一致（Mon 锚点保留大部分超额），但单 seed、未过 matched 基准，不作部署主张。

---

## 12. 极端尾部四合一目标（2026-10-27）：组合臂失败，退化主要来自空头毛收益

**实验问题**：为改善可交易极端尾部，在 canonical monopen 上同时加入四项改动：原始收益排名（去掉 ±0.25 clamp 对极端收益的并列）、训练监督使用 `valid_y & tradable`、粗尾部与核心/候选环分层加权、核心对候选环的 cutoff pairwise 排序损失。核心/候选环对应多头 Top-20/Top-150、空头 Bottom-10/Bottom-100；pairwise 只改变训练损失，**不是交易缓冲规则**。

**对照口径**：新臂与 canonical 使用同数据、模型、fold、seed 42 和 8 epochs；均固定集成 epoch `[2,3,4,6,7]`，先对每个 epoch、每周全横截面分数做 z-score，再等权平均，之后才过滤 `tradable`。组合统一为 Dashboard 默认缓冲多空：多头 Top-20/Top-150 缓冲、空头 Bottom-10/Bottom-100 缓冲，多空各 50%，10bps 换手成本。两份分数的 epoch/date/symbol 与 tradable 完全一致，回测统一使用 canonical 的 realized return（源标签最大浮点差 `6.30e-7`），因此差异只来自模型分数。

共同有效区间为 **2021-01-08—2026-10-09，共 283 周**；2026 年为截至 10 月 9 日的 YTD。canonical 重算周收益与历史 `base_fixed_23467` 的最大绝对误差仅 `4.99e-9`，先复现旧账本再比较新臂。

**总体结果**：

| 指标 | Canonical | 四合一新臂 | 新臂－基准 |
|---|---:|---:|---:|
| 年化毛收益 | 38.47% | 26.13% | −12.33pp |
| 年化净收益 | 34.55% | 22.00% | −12.55pp |
| 净 Sharpe | 2.826 | 1.970 | −0.856 |
| 净最大回撤 | −9.35% | −8.63% | 改善 0.72pp |
| 累计净收益 | 402.80% | 195.10% | −207.70pp |
| 多头平均周换手 | 34.73% | 42.67% | +7.94pp |
| 空头平均周换手 | 75.63% | 85.46% | +9.83pp |
| 平均周成本拖累 | 5.55bps | 6.43bps | +0.88bps |

**退化定位在空头，而不是多头或成本**：

| 单边年化指标 | Canonical | 四合一新臂 | 新臂－基准 |
|---|---:|---:|---:|
| 多头毛收益 | 29.39% | 28.73% | −0.66pp |
| 多头净收益 | 27.07% | 25.90% | −1.17pp |
| 空头毛收益 | 38.02% | 16.17% | −21.85pp |
| 空头净收益 | 32.70% | 11.12% | −21.58pp |

普通逐周配对检验：组合净收益差 **−18.988bps/周，t=−2.513，p=0.01252**；组合毛收益差 −18.111bps/周，t=−2.397，p=0.01720；多头净收益差 −1.378bps/周，p=0.7996，基本不可区分；空头净收益差 **−36.598bps/周，t=−2.612，p=0.00949**。新臂仅 122/283 周跑赢，周胜率 43.11%。按平均周收益差分解，约 95% 的组合差距在毛收益端已经存在，额外换手与成本不是主因。

**逐年净收益**：

| 年份 | Canonical | 四合一新臂 | 新臂－基准 |
|---|---:|---:|---:|
| 2021 | 23.96% | 11.23% | −12.73pp |
| 2022 | 37.56% | 33.69% | −3.87pp |
| 2023 | 19.44% | 5.89% | −13.56pp |
| 2024 | 43.17% | 35.47% | −7.69pp |
| 2025 | 37.79% | 34.99% | −2.80pp |
| 2026 YTD | 25.14% | 2.48% | −22.66pp |

六个年份全部跑输；最大回撤小幅改善不足以补偿收益与 Sharpe 的大幅下降。**判决：当前四合一组合臂失败，不扩展为年度 walk-forward 六折，也不根据测试集重挑 epoch。此次只能否决捆绑组合，不能据此单独否决 raw ranking、tradable mask、尾部分层或 cutoff pairwise。**

**经验教训**：
1. **训练 cutoff 不等于交易缓冲。** 本臂虽有 cutoff pairwise，实际多空换手反而上升；是否降低换手必须看最终连续持仓账本。
2. **先拆毛收益，再谈成本。** 本例主要问题是空头选股毛收益恶化，不是多付约 0.88bps/周成本。
3. **多空必须分别体检。** 多头几乎不变会掩盖空头的大幅退化；只看 Top-20 纯多头验证指标，无法代表实际 50/50 缓冲多空。
4. **捆绑改动无法归因。** 后续若复活该方向，应从 canonical 出发一次只改一个组件，并预注册 keep/kill；不能直接四选一猜原因。
5. **尾部标签更“精细”不自动带来可交易收益。** 极端收益区分、可交易监督与边界排序是否有效，必须分别通过验证集和跨 seed/fold 复制证明。

**结果文件**：[汇总指标](../outputs/stratified_cutoff_vs_canonical_fixed_23467_metrics.csv)、[逐周配对](../outputs/stratified_cutoff_vs_canonical_fixed_23467_weekly.csv)、[逐年结果](../outputs/stratified_cutoff_vs_canonical_fixed_23467_yearly.csv)、[完整 JSON 与口径](../outputs/stratified_cutoff_vs_canonical_fixed_23467_results.json)。

---

## 13. 平衡家族收束（2026-10-31）：五层"让股票更独立/均衡"全部实测，无一存活

**问题**：用户问"能否把股票变尽量独立——每种特征的股票平衡一点，直接训全量可能对某类特征过度训练"。为此在四个可干预层各做了一个实验（两个训练臂 + 两个零训练回放），连同此前的扩池实验，五个层全部有了裁决。所有训练侧对比从同池未加权对照/冻结参考逐周配对读出；两个回放脚本与 `long_only_backtest` 记账完全对齐（对账误差 ~1e-16，raw 臂精确复现冻结参考 24.35%/0.928/+30.5bps）。

### 13.1 损失质量层：cell 平衡权重（训练臂，KILL）

1,893 全量池 attn128 15ep 基线（s42/s43/s44 对照已存在），唯一改动 `cell_balanced_weight`：cell=申万行业×20 周流动性三分位×20 周波动三分位（261 cell），权重=周内有效股 count^(-0.5) 按周均值 1 归一，floor 0.2×/cap 3×；score 与 RankIC 同乘，InfoNCE 不加权（`hierarchy_data.arrays()` 返回 cell ids + `hierarchy_engine.cell_sample_weights`，配置 `hierarchical_1893_cellbal_a05_2021split.yaml`）。

| seed | arm | 基线 | 配对差 | t |
|---|---|---|---|---|
| 42 | +9.3 | +31.4 | **−22.1 bps/周** | −2.18 |
| 43 | +12.0 | +35.9 | **−23.9** | −2.06 |
| 平均 | | | −23.0 | −3.36（跨 seed 相关，仅参考） |

2/2 seed 同负；s42 逐年全负（−10/−32/−22/−24）。**平衡目标本身也没实现**：η² 比方向不一致（3.06 vs 2.13；1.83 vs 2.23）、账本行业 HHI 不变（0.107 vs 0.100）。分腿分解（compare_1893_arms 口径）：损失全部集中在多头腿（20 纯多 −22.1/−23.9 t≈−2.1；20/150 缓冲纯多 −13.7/−13.9；10/100 纯空 ≈0 n.s.；50/50 多空 n.s.）。同族先兆 ibw（1/行业人数，s42 单变量）：−11.6 (t=−1.14) n.s.。KEEP 需要 ≥2/3 seed 为正，两 seed 后已数学不可能 → s44 停跑删除，**判决：KILL**。机制：截面等权损失隐含按信息量（有效样本）加权，人为均衡 cell 把梯度质量向噪声最大的稀疏票转移（每周中位数 49 个单名 cell 拿 2–3× 权重）。

### 13.2 账本约束层：Top-20 选票约束回放（零训练，KILL 全体）

`scripts/book_constraint_replay.py`，冻结 ens3 分数上贪婪选票加约束。预注册 KEEP=配对 ≥+5bps/周且 t≥1.0 且 maxDD 恶化 ≤2pp。

| 变体 | 580 canonical（283 周） | 1,893 attn128 三 seed 池平均（185 周） |
|---|---|---|
| 行业 cap 2 | +1.7 (t=0.62)；sharpe 0.928→**0.969**、maxDD/HHI 略好 | **−5.1 (t=−1.91)**（s43 单独 −13.6, t=−2.58） |
| 行业 cap 3 | +0.3 (t=0.26) | −2.4 (t=−1.66) |
| 流动性三分位 cap 8 | −7.2 (t=−0.90) | **−19.7 (t=−2.30)** |
| 组合 cap | −8.4 (t=−1.02) | **−28.0 (t=−3.15)** |
| 流动性下限 pct≥0.2 | **−20.4 (t=−2.38)** | −13.0 (t=−1.18) |

无一过 KEEP。**流动性约束两池一致为负**——raw 头部 86–96% 在池内中位流动性以下，挡掉就是把 alpha 挡掉，是 §4 的约束方向再验证。行业 cap 2 在 580 上是唯一"免费"的平衡（风险整形：sharpe/回撤/集中度全面略好、超额成本不显著），但到 1,893 上为负，不迁移。

### 13.3 分数中性化层：风格/行业成分残差回放（零训练，全负 → style-η² 训练臂免跑）

`scripts/score_neutralize_replay.py`，逐周把 ens3 分数的成分投影掉再选书，作为输出侧 style-η² 惩罚的免费尸检。

| 变体 | 580 | 1,893 池平均 |
|---|---|---|
| 行业内去均值 | −4.6 (t=−1.02) | −21.1 (t=−3.34) |
| 行业内 z 分数 | −6.3 (t=−0.94) | −14.4 (t=−1.90) |
| 只去规模因子 | −4.8 (t=−1.46) | −7.6 (t=−1.92) |
| 去 7 风格因子 | −6.4 (t=−1.35) | −16.0 (t=−2.32) |
| 行业内去风格 | **−28.2 (t=−3.20)** | −21.0 (t=−2.40) |

两池全负。**分数中的风格/行业成分不是要去除的偏差，就是 alpha 本身**；训练版至多重学出被惩罚掉的成分，先验上不会更好 → style-η² 训练臂就此关闭，未花 GPU。

### 13.4 标签构成层：行业内尾部标签（训练臂，精确零）

canonical 580 monopen 单变量 `tail_within_industry`：extreme tail 标签从全截面前后 20% 改为每行业各自前后 20%（29×4 只/侧，总数不变、构成平衡；标签构造重构为 `hierarchy_engine.extreme_tail_labels` 带单测，配置 `hierarchical_580_monopen_indtail.yaml`）。

vs 冻结参考 283 周逐周配对 **−1.3 bps/周（t=−0.39，win 48%）**；逐年 +7.3/−16.7/−14.8/+2.3/+3.5/+10.4 无方向。RankIC 反而略升（0.0621 vs 0.0572）但账本不动——第三次"IC 是仪器不是钱"。**账本构成逐项相同**（HHI 0.097 vs 0.096、行业数 13.2 同、薄尾占比 45% 同），maxDD 更差（−32.2% vs −28.7%）。**判决：INCONCLUSIVE 关闭**——即使全局尾部真被高波动票垄断，模型最后找到的还是同一批倾斜票；无需 s43/s44。

### 13.5 合并裁决与教训

| 层 | 实验 | 裁决 |
|---|---|---|
| 股票池构成 | 580→725（−0.5/−0.7, t≈−0.1）→1,887（+0.7/−2.6, t≤0.25） | 零 |
| 损失质量 | ibw（−11.6 n.s.）、cell 平衡（−23, 2 seed t≈−2.1） | 零到负，越激进越负 |
| 标签构成 | 行业内尾部标签 | 精确零 |
| 分数中性化 | 行业/规模/风格残差 | 全负 |
| 账本约束 | 行业 cap、流动性 cap/下限 | 流动性类显著负；行业 cap 仅 580 免费不迁移 |

**统一结论：多头 Top-20 账本超额 = 行业+薄尾流动性倾斜 × 低换手，倾斜本身就是 alpha；"让每种特征的股票平衡"与"保持超额"在当前 mandate 下不可兼得。** 想要平衡只能作为风控决策（580 上行业 cap 2 是唯一免费的选项），不是收益优化。此问题关闭，不要再投入。

方法论教训（补 §7）：(a) **任何"平衡/中性化"主张先跑零训练回放**——本节两个回放（各几分钟 CPU）分别杀掉了一个训练臂和一个根本没开工的训练臂；(b) 输出侧惩罚/输入侧权重/标签构成三条路全部试完后，暴露由模型结构与 mandate 决定，不由损失质量与标签构成决定；(c) 零效应也要记账——"标签构成不影响最终倾斜"本身是可复用的知识。

运维教训（补 §7-D）：这台机器资源常年贴顶——一次 C 盘写满把 `epoch_scores.parquet` 写坏（pyarrow 无 footer 不可救；`save_epoch_checkpoints=false` 下 per-epoch 测试分数不可再生，只能整 seed 重训），一次 commit 耗尽（69MB 分配失败）。`scripts/queue_cell_balance.py` 已升级为健壮队列：内存闸门（GlobalMemoryStatusEx 查 free commit）+ `continue_training.py` 断点续训 + snapshot 完整性校验（坏则删该 seed 重训）+ 自动重试。**跑长训练一律走它；手工续训用 `python scripts/continue_training.py --run <name> --epochs <budget>`。**

**结果文件**：[cell 平衡配对](../outputs/compare_cell_balance.csv)、[账本约束回放](../outputs/book_constraint_replay/)、[分数中性化回放](../outputs/score_neutralize_replay/)、indtail run `outputs/real_hierarchical_580_monopen_indtail{,_ens3}`。

---

## 14. 编码器方向的论文迁移（2026-11-02）：B1 特征轴 / B2 非因果，双双 KILL

**问题**：五篇时序基座/SSM 论文（Sundial 2502.00816、Timer-S1 2603.04791、TSMamba 2411.02941、iTransformer 2310.06625、Moirai-MoE ICML 2025）里，哪些机制能在 1.47M 参数、580 股、686 训练周、单锚点读出的 canonical 上产生可测增益？

先做的两个**零训练预检查**（各几分钟 CPU，先于 GPU）：

1. **插补掩码（Sundial padding mask）**：validation predictions + cache 的 `observed`。已评分窗口 87.8% 至少 1 周插补，中位数 1 周；几乎全是全市场同一休市周，不是个股停牌。按窗口内插补周数分桶的 RankIC：0 周 0.0679（仅 19 个日期）、1–2 周 0.0542、3–8 周 0.0606；Top-20 中插补>0 占 88.6%，全体基准 87.8%。→ 掩码通道主要编码日历 dummy，**A1 不开臂**。
2. **多尺度窗口（Timer-S1 重采样 / iTransformer arbitrary lookback）**：验证 RankIC 0.055–0.077 vs 测试 0.060–0.081，无泛化缺口；3–8 周插补桶（唯一短历史代理）IC 0.0606 高于 1–2 周桶；且 `ret60/mom60/vol60` 已在行内，截短输入窗口不缩短信息视野。→ **A2 降级为实盘鲁棒性检查，不作为 alpha 臂**。

### 14.1 B1 特征轴倒置编码器（iTransformer）：单 seed 完败

`FeatureTokenEncoder`（`configs/hierarchical_580_monopen_b1_featureattn_s42.yaml`）：30 个特征各用一条 `Linear(40→d)` 压成 token + CLS + 锚点直连，2 层 4 头全注意力，`temporal_encoder: feature_attn`；其余与 canonical 完全一致，seed 42。

| 指标 | baseline_s42 | B1 | 配对差 (t) |
|---|---:|---:|---:|
| 测试 RankIC | 0.0780 | **0.0465** | **−0.0315 (−4.95)** |
| 纯多净超额 bps/周 | +31.1 | **−0.7** | **−30.4 (−3.40)** |
| 十分位多空 bps/周 | +88.7 | **40.2** | **−48.5 (−4.93)** |
| 换手 | 0.874 | **1.706** | — |

训练 8 epoch：`rankic_loss` 0.936→0.936（完全不动），`score_loss` 0.688→0.689；`temporal_loss` 反而 4.21→1.87（teacher 的 5 周 future 窗口被自适应池化到 40 后更易猜）。**判决 KILL**：`Linear(40→d)` 丢失路径非线性；排序损失不动是编码器侧失败，不是抽签。未跑 3 seed。

### 14.2 B2 窗口内非因果注意力（TSMamba 的可迁移部分）：单 seed 正、三 seed 反转

只改 `_GatedSelfAttentionBlock` 的 `is_causal`（`temporal_causal: false`）。不加后向编码器：单锚点读出下，因果后向编码器对齐到锚点的位置只能看到 `x_t`，≈`MLP(x_t)`，不是 TSMamba 的双向上下文。窗口内所有 bar 在锚点已知，非因果不引入未来函数。

| seed | baseline RankIC | B2 RankIC | 配对差 (t) | 纯多净超额差 (t) | 多空差 (t) |
|---|---:|---:|---:|---:|---:|
| 42 | 0.0780 | 0.0791 | **+0.0007 (+3.29)** | +0.6 (0.35) | +1.6 (1.04) |
| 43 | 0.0783 | 0.0687 | **−0.0099 (−2.84)** | −4.8 (−0.81) | −8.6 (−1.47) |
| 44 | 0.0789 | 0.0750 | **−0.0039 (−2.23)** | +0.4 (0.12) | −3.8 (−0.99) |

三 seed 融合（`merge_seed_runs.py`，283 周）：

| 臂 | RankIC | 纯多年化 | Sharpe | maxDD | 净超额 bps/周 (t) | 多空 bps/周 | 换手 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_3seed | **0.0817** | 21.87% | 0.878 | −31.2% | 26.2 (2.86) | 86.2 | 0.688 |
| B2_3seed | **0.0777** | 23.21% | 0.928 | −31.8% | 28.6 (3.19) | 85.7 | 0.823 |
| 配对差 | **−0.0044 (−2.88)** | — | — | — | +2.0 (0.58) | −0.9 (−0.26) | — |

**seed 离散度**：RankIC baseline std 0.0004 vs B2 0.0052（13×）；多空 std 6.0 vs 10.6。B2 在**三个 seed 的验证 Sharpe 全部改善**（1.117/0.995/1.065 vs 1.006/0.923/0.976），但测试 RankIC 更低、账本不可分辨——又一次"验证好、测试差"（§2 λ=0.3 同型）。**判决 KILL**：s42 的 +0.0007 是抽签，三 seed 反向显著。

### 14.3 教训与运维（补 §7 / §7-D）

- **论文级架构改动在 1.5M 参数、40 周窗口、单锚点读出下大多是二阶效应。** 先算"第 1 层对锚点是否 no-op"：B2 第 1 层对最后位置与因果版完全相同，第 2 层起才生效；这也是它效应小、seed 方差大的原因。
- **单 seed 的正号必须过 3 seed。** baseline 的 seed RankIC 极稳（std 0.0004），B2 的 0.0052 离散度本身就是负面证据；部署是三 seed 融合，不能拿单 seed 抽签当增益。
- **验证 Sharpe 改善 ≠ 测试 RankIC/PnL 改善。** B2 三 seed 的 val Sharpe 全升，测试 RankIC 反降；`temporal_loss` 下降也可能只是 teacher 目标变简单（B1 的 5→40 重采样）。
- **运维**：这块 8GB RTX 4060 Laptop 同时跑两个训练进程会在 backward 触发 `CUDA illegal memory access`（B1 epoch 4、B2 s44 epoch 7）；串行重跑均正常。seed 队列串行，评估/融合可并行。

**实现与结果文件**：`src/quant_mvp/model.py` 的 `causal` 开关、`src/quant_mvp/hierarchy.py` 的 `FeatureTokenEncoder`；配置 `configs/hierarchical_580_monopen_b1_featureattn_s42.yaml`、`configs/hierarchical_580_monopen_b2_noncausal_s42.yaml`；run `outputs/b1_featureattn_s42{,_ens3}`、`outputs/b2_noncausal_s4{2,3,4}{,_ens3}`、`outputs/b2_noncausal_3seed`；对比脚本 `tmp_b12_compare.py`、`tmp_b2_3seed_compare.py`。

---

## 15. 第三种选模指标（2026-11-02）：用缓冲账本的验证 Sharpe 选轮，账本零增益、测试 IC 显著更低 → KILL

**问题**：canonical 的选轮指标是验证集 Top-20 重平衡纯多头净 Sharpe。既然部署/评估常用缓冲书（纯多 20/150、多空 20/150+10/100），**改成在验证集上直接优化那个书的 Sharpe**，会不会选出更适配的书？（§7-A2 的"仪器 vs 交付"问题在选模层的版本；此前已证伪 `val_rank_ic` 选轮。）

**方法（零 GPU 反事实，精确等价）**：训练时的选轮只读验证集分数，ens3 只读每轮测试分数，因此重选窗口不需要重训。canonical 三 seed（`real_hierarchical_580_monopen_attnenc_d128h4{,_s43,_s44}`）的 `val_scores.parquet` + `epoch_scores.parquet` 在盘上；对每条规则取 `argmax(val Sharpe)`，按 best±1 重建 ens3，再在测试段跑三种书。基线重建自检：合并书 RankIC 0.0817、纯多超额 +26.15bps/周，与冻结参考（0.0817 / 26.2bps）逐位一致；epoch 级 val Sharpe 重算与 `training_metrics.csv` 逐位一致。

三条验证指标：`rebal`（基线，Top-20 重平衡）、`long_buf`（Top-20 持有、排名缓冲 20/150）、`ls_buf`（(long_buf + 空头 10/100)/2，50/50 资本）。

**选中的窗口**（best±1；`long_buf` 的验证峰在三 seed 全部落在 epoch 1–2，`ls_buf` 则分散）：

| seed | rebal（基线） | long_buf | ls_buf |
|---|---|---|---|
| s42 | [1,2,3]（best 2） | [1,2,3]（best 2） | [4,5,6]（best 5） |
| s43 | [3,4,5]（best 4） | [1,2,3]（best 2） | [1,2,3]（best 2） |
| s44 | [2,3,4]（best 3） | [1,2]（best 1） | [6,7,8]（best 7） |

验证端选中轮的 Sharpe 看起来好得多：rebal 1.006/0.923/0.976、long_buf 1.244/1.211/1.107、ls_buf 2.447/3.244/2.419。

**测试合并书（3 seed z 融合，283 周，10bps）**：

| 选模规则 | 重平衡 年化/Sharpe/超额bps | 纯多缓冲 年化/Sharpe/bps | 空头 bps | 多空 年化/Sharpe/maxDD/bps |
|---|---|---|---|---|
| rebal（基线） | 21.9% / 0.878 / +26.15 | 21.1% / 0.874 / 43.3 | 92.4 | 41.0% / 2.787 / −12.0% / 67.9 |
| long_buf | 22.1% / 0.892 / +26.47 | 22.8% / 0.930 / 45.8 | 76.0 | 36.1% / 2.502 / −15.3% / 60.9 |
| ls_buf | 20.9% / 0.855 / +24.43 | 24.8% / 0.985 / 49.1 | 84.4 | 40.2% / 2.757 / −12.7% / 66.7 |

配对周度（vs 基线选轮，同一本书对同一本书）：

| 新规则 | 重平衡 | 纯多缓冲 | 多空缓冲 |
|---|---|---|---|
| long_buf | +0.32 (0.07) | +2.50 (0.52) | −6.95 (−1.03) |
| ls_buf | −1.72 (−0.45) | **+5.78 (1.20)** | −1.13 (−0.16) |

全部远在 33bps 门槛内。`ls_buf` 对纯多缓冲账本的点估计最像增益，但单 seed 方向是 +5.5 / −14.0 / +3.6，且 2026 段反转（−23.3bps vs 基线 +11.7）。

**统计量：IC 侧一致为负，且显著**

| 选模规则 | 测试 RankIC | ICIR | IC t | IC>0 周 | 行业 η²（零假设 0.0484） |
|---|---|---|---|---|---|
| rebal（基线） | **0.0817** | 0.705 | 11.85 | 76.7% | 0.0943 |
| long_buf | 0.0762 | 0.702 | 11.81 | 75.3% | **0.1044** |
| ls_buf | 0.0773 | **0.729** | 12.26 | 75.3% | 0.0949 |

配对逐周 IC 差：`long_buf` −0.0055（**t=−3.07**，胜率 37%）、`ls_buf` −0.0044（**t=−2.52**，42%）。逐 seed 的 IC 差全部 ≤0（s42 因窗口相同为 0，s43 −0.0093/−0.0093，s44 −0.0085/−0.0068）；逐年在 2021–2026 **六年全部低于基线**（如 2023：0.0909 vs 0.0782/0.0851）。ICIR 反而略升——均值 IC 掉了、周度离散也掉了，是"更平"不是"更准"。

换手/倾斜副作用：`long_buf` 选轮的重平衡换手 0.688→0.879、缓冲多头 0.197→0.276、η² 0.0943→0.1044（窗口被拉早、行业倾斜更重）；`ls_buf` 选轮的缓冲多头换手反而降到 0.162。

**判决 KILL。** 三条理由：(1) 账本差异全部不可分辨，且单 seed 方向不一致；(2) 测试 IC 一致且显著为负（这是本实验唯一接近显著的结果，方向与新规则相反）；(3) 缓冲书的验证峰值系统性偏早（epoch 1–2），把窗口向欠拟合端拉，机制上不像"更适配"而像"对噪声形状更敏感"。

**教训（补 §7-A2 / §7-A5）**：
- **选模指标可以有"验证端更好、测试端更差"的稳定结构，而不是纯抽签。** 多空缓冲的验证 Sharpe 2.4–3.2 vs 重平衡的 0.9–1.0，差距大到不可能是噪声，但测试端既没换来账本、还丢了 IC；与 §14.2 的 B2 同型。
- **第三次确认"选轮指标不是杠杆"。** `val_rank_ic`（2026-10-24）、无验证窗口（同日）、缓冲账本 Sharpe（本次）三次都指向"验证在选轮层面有价值，但具体用哪个指标基本无差"；能改善的是验证集的**设计**（长度/滚动/多 seed），不是指标函数。
- **零 GPU 反事实的正确用法**：先用 epoch 级重算对齐训练日志（本位逐位一致），再换指标；不需要重训，因为选轮与 ens3 都只读离盘分数。

**实现与结果文件**：`tmp_val_select_books.py`；`outputs/val_select_books.csv`（逐 seed 选轮/账本/IC）、`val_select_books_by_year.csv`、`val_select_signal.csv`、`val_select_ic_by_year.csv`、`val_select_paired.csv`、`val_select_ic_paired.csv`。基线 `outputs/merge_monopen_attnenc_d128h4_3seed`。默认选模指标不变。

---

## 16. 新鲜度队列 v3：训练截止 2021（2026-11-02）——t2021 三 seed，共同测试窗 94 周，多头端打平（INCONCLUSIVE）

**设计**：`configs/hierarchical_580_monopen_attnenc_d128h4_t2021.yaml`，相对 canonical（731/888）**只改切分**：`train_end: 940`（2022 首周）、`valid_end: 1096`（2025 首周）。训练 2004→2021 年末，验证 2022-01-07..2024-12-27（156 周），测试 2025-01-03..2026-10-16（94 周）。3 seeds（42/43/44），argmax±1 选轮，10bps，周一开盘。脚本 `scripts/queue_t2021.py`（幂等，单 seed 可用 `--seed`）；报告 `tmp_compare_t2021.py`。共同测试窗 = t2021 自己的测试段（canonical 的 3seed 融合书裁到同一批周），因此两边都是样本外。

**预注册判据（跑前写在配置头，事后未改）**：P1 = 三 seed 融合书在共同窗的纯多重平衡 Top-20 净超额周度 paired t。KEEP 需 t≥+2.0 且三 seed 至少 2/3 同号；KILL 为 t≤−2.0 或点估计为负；其余 INCONCLUSIVE。

**选中的窗口**（验证 Sharpe 曲线在 2022–2024 明显低于 canonical 的 2018–2020：峰值 0.53–0.77 vs 0.9–1.0）：

| seed | 窗口 | best | val 逐轮 Sharpe |
|---|---|---|---|
| s42 | [5,6,7] | 6 | 0.40 0.48 0.56 0.52 0.62 **0.77** 0.72 0.43 |
| s43 | [6,7,8] | 8 | 0.36 0.36 0.31 0.24 0.53 0.44 0.33 **0.53** |
| s44 | [2,3,4] | 3 | 0.49 0.33 **0.60** 0.52 0.47 0.56 0.43 0.51 |

**共同窗账本（2025-01-03 起，90–94 周）**：

| 臂 | RankIC | 重平衡净年化 | 重平衡 Sharpe | 重平衡超额 bps/周 | 纯多缓冲 年化/bps | 空头 bps | 多空 年化/Sharpe/maxDD/bps |
|---|---|---|---|---|---|---|---|
| baseline_3seed | **0.0907** | 33.73% | 1.377 | +34.6 | 33.07% / 59.8 | 69.5 | 38.57% / 2.49 / −9.05% / 64.7 |
| t2021_3seed | 0.0861 | 33.88% | 1.402 | +36.4 | 32.36% / 58.6 | **109.1** | **53.14% / 3.44 / −7.59% / 83.8** |

配对周度（t2021 − baseline，90 周；两臂同架构、分数高度相关，SE 比通用地板紧得多）：

| 账本 | 差 bps/周 | t | 胜率 | SE | 95% CI |
|---|---:|---:|---:|---:|---|
| 重平衡超额（P1） | +0.51 | **+0.06** | 46% | 8.0 | [−15.1, +16.2] |
| 纯多缓冲 | −0.76 | −0.08 | 48% | 9.2 | [−18.8, +17.3] |
| 空头 | +41.2 | +1.35 | 53% | 30.6 | [−18.7, +101.1] |
| 多空缓冲 | +20.2 | +1.30 | 60% | 15.5 | [−10.2, +50.6] |
| dRankIC | −0.0050 | −0.80 | 44% | 0.0062 | [−0.0172, +0.0073] |

逐 seed（各 t2021 seed ens3 vs 该 seed 的 canonical ens3，94 周）：s42 重平衡 −16.7（t=−1.30）/ 缓冲 −14.9（−1.17）/ 多空 +3.1（0.19）；s43 +2.7（0.33）/ +8.2（0.74）/ +24.7（1.33）；s44 −4.1（−0.60）/ +1.5（0.19）/ −16.6（−1.30）。**方向 1/3 同号（重平衡）、2/3（缓冲）、1/3（多空）——无一致性。**

**逐年**：2025 t2021 全面略优（重平衡 41.8 vs 40.4bps，多空 103.0 vs 70.9）；2026 分化（重平衡 29.2 vs 26.6，但缓冲多头 **−1.4 vs +11.5**，多空 58.3 vs 56.1）。多空 +20bps 的点估计几乎全部由 2025 单年贡献。

**换手（稳定副产物）**：重平衡 0.529 vs 0.672（−21%）、缓冲多头 0.127 vs 0.195（−35%）、空头 0.463 vs 0.761（−39%）。更晚的训练终点下排名更平滑，成本层有实益，但 P1 判据不因此升级。

**判决：P1 INCONCLUSIVE。** 主账本配对 t=+0.06，三 seed 方向 1/3，按预注册不构成 KEEP；点估计为正故不判 KILL。多空/短腿的表面增益（+20/+41bps/周）t≈1.3、单年驱动、seed 不一致，按噪音处理。

**教训（补 §7-A5 / §7-B3，接 §15 与 [[recency-train-end-queue]]）**：
- **新鲜度梯度在 2013→2021 的全跨度仍然不存在（多头端）。** v2（2013–2018）已收束为"全部打平"；本臂再加 4 年训练数据、换到 2025–2026 新测试窗，P1 依旧 +0.5bps（t=0.06）。同架构下训练数据量的边际 alpha 在此窗口饱和。
- **短腿对"哪段数据在训练窗内"远比多头端敏感，但方向不稳定。** v2 里旧训练终点（t2013）的纯空书显著更差（+32.6 vs canonical +92.4），这里更新的终点短期更好（+109 vs 69.5），且都由单一年份驱动。短腿增益不可作为新鲜度的证据。
- **短窗 + 高相关配对：判据要用本实验的 SE（8bps），不是通用 33bps 地板。** 两臂同架构，配对差的标准差远小于跨配方臂间差；这既给了更强的等价结论（可以排除 >16bps/周），也提醒：t=1.3 的点估计仍不是结论。
- **一臂多 seed 的 workflow 已固化为脚本**（`queue_t2021.py`：训练→ens3→merge，幂等；~15 分钟/臂、约 45 分钟全量）。

**文件**：`configs/hierarchical_580_monopen_attnenc_d128h4_t2021.yaml`、`scripts/queue_t2021.py`、`tmp_compare_t2021.py`；run `outputs/real_hierarchical_580_monopen_attnenc_d128h4_t2021{,_s43,_s44}{,_ens3}`、`outputs/merge_monopen_d128h4_t2021_3seed`；读数 `outputs/t2021_{common_books,paired,per_seed}.csv`。

---

## 17. 把 2021–现在全部当验证集来选轮（2026-11-02）：窗口更稳，账本/IC 仍无增益

**问题**：实盘前的"全期验证"设计——训练截止 2020 年末，2021-01-08..2026-10-16（302 周）全部作验证，不保留测试段——在选轮层面值不值？它和 canonical（2018–2020 验证）、t2021（2022–2024 验证）在全期上如何对比？

**设计（单变量，零 GPU，不重训）**：选轮只读离盘分数，ens3 只在选定窗口上重建，所以只要换验证窗口就不需要重训。用 canonical 三 seed 的 `epoch_scores.parquet`（2021–2026 的逐轮分数）当"验证集"，每轮算 Top-20 重平衡净 Sharpe 取 argmax±1，重建 ens3 并三 seed 融合。**权重、训练数据与 canonical 完全相同**；唯一变化是选轮用的窗口。这避免了"训练截止也后移"的第二变量（那条路需要重训，本次已停、未采用）。

**选轮结果**（302 周曲线比 157 周更稳，但只改变了两 个 seed 的窗口）：

| seed | 2018–2020 选轮 | 2021–2026 选轮 | 曲线 std（157w→302w） |
|---|---|---|---|
| s42 | best 2，[1,2,3] | best 4，[3,4,5] | 0.074→0.061 |
| s43 | best 4，[3,4,5] | best 4，[3,4,5]（不变） | 0.089→0.073 |
| s44 | best 3，[2,3,4] | best 1，[1,2] | 0.089→0.069 |

**全期 2021–2026（283 个可评分周；wcf 的窗口本身就是在这段上选的，含选择优势）**：

| 臂 | RankIC | 重平衡 净年化/Sharpe | 重平衡超额 bps(t) | 纯多缓冲 bps | 空头 bps | 多空 Sharpe / bps |
|---|---|---|---|---|---|---|
| baseline（test） | 0.0817 | 21.9% / 0.878 | 26.15 (2.86) | 43.3 | 92.4 | 2.79 / 67.9 |
| wcf_val2021（selection） | 0.0800 | 21.2% / 0.858 | 25.18 (2.79) | 43.8 | 87.3 | 2.68 / 65.5 |

配对：重平衡 **−0.97bps (t=−0.39)**、缓冲多头 +0.47 (0.14)、空头 −5.15 (−0.46)、多空 −2.34 (−0.40)、**dRankIC −0.0019 (t=−1.73)**。逐 seed：s42 −8.2 (t=−1.59)、s43 0（窗口相同）、s44 +6.1 (1.14)。逐年基本逐格低一点（2021 +14.7 vs 10.3、2022 +50.4 vs 44.1 两处略高，其余年份略低）。

**各臂自己的验证窗（均为选轮用，含选择偏差）**：

| 臂 | 验证窗 | 周数 | RankIC | 重平衡超额 bps | 缓冲多头 bps | 空头 bps | 多空 Sharpe / bps |
|---|---|---|---|---|---|---|---|
| baseline | 2018–2020 | 145 | 0.075 | 18.3 | 42.1 | 39.0 | 1.67 / 40.6 |
| t2021 | 2022–2024 | 141 | 0.083 | 31.0 | 36.7 | 113.3 | 2.96 / 75.0 |
| wcf_val2021 | 2021–2026 | 283 | 0.080 | 25.2 | 43.8 | 87.3 | 2.68 / 65.5 |

**三臂在 2025–2026（都是权重外样本；t2021 的测试窗）**：重平衡超额 wcf 30.1 / baseline 34.6 / t2021 36.4 bps；多空 Sharpe 2.30 / 2.49 / 3.44；配对 vs baseline：wcf −4.5 (t=−1.01)、t2021 +0.5 (0.06)。

**判决：不做这个改动。** 即便让选轮窗口与评估窗口完全重合（给了选择环节最大优势），账本仍略差、RankIC 略低；说明在 8 轮训练 + best±1 融合下，**选轮窗口的设计不是增益来源**。302 周验证唯一可测的收益是把逐轮 Sharpe 的离散度压掉约 17–22%，让 argmax 更稳，但这没有传导到账本。

**教训（补 §7-A2 / §15 / §16）**：
- **"验证集更大更近"改变的是选择的稳定性，不是技能的迁移。** 与 §15（换指标）、§16（换训练终点）一起，构成四次反事实：选轮这一层已经被测穿。
- **实盘前的全期验证是合规做法，但不是收益来源。** 它的价值是"不浪费最近数据"和"选轮更稳"；无偏证据只能来自上线后的前向数据。
- **区分两种"全期验证"**：只换选轮窗口（本次，零 GPU、权重不变）vs 训练截止也后移（需要重训，且混入新鲜度变量）。做单变量实验应取前者。
- **页面读数注意**：对比页按各书自己的锚点画净值/逐年；`merge_monopen_attnenc_d128h4_val_3seed` 的 2021 年格是 2021-01-01 单周（−368.5bps），不是全年；它与 2021+ 的 baseline 无共同周，配对表显示 0 周。

**文件**：`tmp_allval2021_cf.py`；书 `outputs/wcf_d128h4_s{42,43,44}_val2021/`、`outputs/merge_wcf_d128h4_val2021_3seed/`、`outputs/merge_monopen_attnenc_d128h4_val_3seed/`、`outputs/merge_monopen_d128h4_t2021_full_3seed/`；读数 `outputs/allval2021cf_{windows,full,by_year,own_val}.csv`。配置 `configs/hierarchical_580_monopen_attnenc_d128h4_allval2021.yaml` 与 `scripts/queue_allval2021.py` 保留为"训练截止后移"的可选实验（本次未采用）。

### 17.1 追加：livev 全窗三窗口规则（2026-11-02）

livev 5-seed 的 4/5 在 146 周验证上 argmax 落在 **E1**。为了回答"是不是太草率"，把完整验证窗（2024-01-05..2026-10-16，146 个标签周 / 140 个可算周）按同一融合口径落成三本书，只改窗口：

| 书 | 窗口 | 周数 | 净 Sharpe | 净年化 | 超额 bps/周 | RankIC | 换手 |
|---|---|---|---:|---:|---:|---:|---:|
| `merge_livev_sel_full_5seed` | 逐 seed argmax±1（E1/E1/E2/E1/E5） | 140 | 0.610 | 15.4% | +20.3 | 0.0741 | 0.726 |
| `merge_livev_e1_to_123_full_5seed` | **仅 E1 改 [1,2,3]，其余不变（s46 仍 [4,5,6]）** | 140 | **0.629** | **16.0%** | **+21.1** | **0.0775** | **0.655** |
| `merge_livev_f123_full_5seed` | 共享 [1,2,3] | 140 | 0.598 | 14.8% | +19.1 | 0.0763 | 0.631 |
| `merge_livev_f234_full_5seed` | 共享 [2,3,4] | 140 | 0.471 | 10.3% | +11.2 | 0.0817 | 0.519 |

关键读数：

- **E1 不是逐 seed 抽签**：融合层单 epoch 的验证 Sharpe E1 0.763 最高（E2 0.599、E3 0.496、E6 0.336），但 IC 恰好相反（E1 0.0629 最低、E6 0.0885 最高）——IC↔账本解耦的第 N 次复现。用 IC 选轮会选到后期，但书更差。
- **"E1→[1,2,3]、其余不变"是唯一有正当理由的护栏**：对 sel 的配对差 +0.79bps/周（t=0.25，账面无差），但 **IC +0.0034（t=+3.24）显著、换手 0.726→0.655（−10%）**。全强制 [1,2,3] 反而账面 −1.3bps（因为把 s46 从 [4,5,6] 拖回来）。f234 账面 −9.1bps，只 IC 最高。
- **对 canonical（2021+ 真实测试窗）在 139 个共同周上的配对**：sel −6.5bps (t=−1.09)、e1→123 −5.8 (−0.94)、f123 −7.8 (−1.22)、f234 −15.4 (−1.93)；dRankIC −0.0099 (**−2.81**)、−0.0065 (**−2.05**)、−0.0074 (**−2.04**)、−0.0020 (−0.58)。注意这四本是 livev 的**选轮窗**（偏乐观），baseline 同期是干净测试——即便有偏向，livev 仍不赢，IC 显著更低。
- **判决（2026-11-02 落地）**：**实盘默认改为 `argmax±1` + E1 护栏（argmax=E1 → [1,2,3]）**，其余 seed 窗口不变（s46 仍 [4,5,6]）。代码：`quant_mvp.live_score.epoch_window` 与 `scripts/reselect_epochs.window_for` 都已内置该护栏；`outputs/<livev run>/live_selection.json` 的 window/rule 已更新（4 个 E1 seed → [1,2,3]，s44 不变，s46 不变）。实盘书已重算（2026-10-30）：20 多 / 10 空名单不变，仅排名微调、action 全为 HOLD（state 已持有同锚点仓位）。**研究用 ens3（`ensemble_best_window.py`）不改**，保持 best±1，以免历史臂不可比。采纳理由仅限"IC 真实改善 + 换手降 10% + 账本中性"，不是 alpha 升级；f234 不采纳。

**文件**：`tmp_build_livev_books_full.py`；书 `outputs/merge_livev_{sel,f123,f234}_full_5seed/`；读数 `outputs/livev_full_window_books.csv`。

---

## 18. akshare 数据源迁移 + 财务特征消融（2026-11-03）：fin2（32 特征）胜出成为新 canonical，BP 被杀

**问题**：yahoo 前复权数据只有 2004 起、且每除权重写历史；akshare 免费且 hfq 因子锚定上市日只增不改。
两个决策链：①数据源是否切 akshare（复权口径如何统一）；②财务特征加哪几个。

### 18.1 数据迁移：hfq 全量重建，不拼接

- 接缝审计否决了"yahoo 前复权历史 + sina hfq 增量"方案：早年送配两源因子体系大量不一致，
  240 个接缝 161 个跳变 → **全量 akshare hfq 重建**（2000-01-04 起，580 只，2.75M 行/侧）。
- 新缓存 `data/sw_580_observed_features_2000_fri_path30`（1399 周，2000-01-07..2026-10-23），
  与旧 2004 缓存对照 ret1 corr 0.9944 / target corr 0.9981，口径健康。
- 财务 PIT：东财 yjbb+zcfz 的 `ann_date` 是数据刷新时间戳（中位偏移 ~390 天）**不可用**，
  改法定披露窗口（Q1+30d / 半年报+62d / Q3+31d / 年报+120d）。
  财务分母必须用**未复权**价（缓存里的 hfq 价不能当市值代理）；节假日缩短周用"周内最后一个真实交易日"映射。
- 下载陷阱：东财 API 路径被代理挡只能用新浪日线；`stock_zh_a_daily` 的 py_mini_racer（V8）
  **多线程并发初始化会 C 级 abort（无法捕获）→ AK_LOCK 全局锁串行化**。
  增量管道 `scripts/update_akshare_data.py` 合成测试通过（+26096 行逐值一致）。

### 18.2 增量 IC 探针（选择特征，先于 GPU）

Frisch-Waugh 残差化于 30 特征基底（可加申万一级哑变量行业中性化）+ Newey-West t + 2020 split-half：
- `fin_npgr`（净利润同比）：+0.020 (t=6.3)，H2(2020后) t 1.82→中性化后 1.87——**H2 衰减是因子本身失效，
  不是行业暴露假象**（2021 后成长风格退潮，与台账外认知一致）。
- `fin_ocfy`（经营现金流/未复权价）：中性化 H2 t=2.25（全场唯一>2），与 npgr/bp 秩相关仅 0.09/0.17，但 H1 弱（0.57）。
- `fin_bp`：中性化 H1/H2 = 1.88/1.74 线性最稳，但被 ocfy 吸收（互控后剩 t=0.90/H2 0.55）。
- EP/BP 的 raw IC 显著但增量被价量基底吸收 ≈0；资金流 22 周样本 |t|<2 不入模；质量类（ROE/GPM）中性化后 H2 归零。
- **方法论**：用户拍板"不按旧标准直接判断"→ 消融直接裁决。线性增量 IC 只做排序不做生死，
  最终判决交给模型级消融（非线性下弱线性边际可经交互补偿，事实证明 npgr>ocfy>bp 的优先级成立、bp 确实该砍）。

### 18.3 三臂消融（abl2000，seed 42，切分与旧基线日历对齐）

三臂 `abl2000_base(30)/fin2(32)/fin3(33)`，唯一差异=特征集；公共测试窗 2021-01-08..2026-10-09 共 283 周：

| 臂 | 特征 | RankIC | 净年化 | Sharpe | maxDD | 换手 | 超额 bps/周 (t) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **fin2** | 32（+npgr +ocfy） | **0.0811** | **25.6%** | **0.972** | **−28.5%** | 1.065 | **+32.3 (3.32)** |
| base | 30（对照） | 0.0795 | 22.7% | 0.891 | −31.7% | 1.046 | +27.7 (2.97) |
| fin3 | 33（+bp） | 0.0799 | 21.0% | 0.843 | −30.6% | 0.926 | +24.9 (2.66) |
| 旧参考（2004-yahoo 3seed 融合） | 30 | 0.0817 | 21.9% | 0.878 | −31.2% | 0.688 | +26.2 (2.86) |

判决：**fin2 全面最优 → 新 canonical；base 复现旧基线水平（0.891 vs 0.878）→ 数据口径健康，
增益来自特征而非数据搬运；fin3 比 fin2 差 7.4bps/周 (t=−1.67) → BP 杀，不再重开。**

**3seed z 融合无增益**：`merge_abl2000_fin2_3seed` Sharpe 0.850 < s42 单臂 0.972
（0.0809 / 21.5% / −29.9% / 0.970 / +26.0 (2.80)）——延续 §3"三 seed z 融合是口径选择不是免费增益"的结论；
s42 单臂书仍是最佳。**不采纳融合，冻结参考 = `abl2000_fin2_ens3`（ens3 best±1 = [1,2]）。**

**recency 5seed（上线候选）**：`abl2000_fin2_r2023`，训练→2023-10-27、验证 2023-11-03..2026-08-28（142 周）。
融合书 +28.2bps (t=1.88) / 净年化 22.3% / Sharpe 0.772，vs 旧参考同窗 +26.0 / 21.3% / 0.758 全指标更优
（幅度小，符合"只要更优"的预注册要求；注意 epoch 选择与验证窗同窗，轻度内生性，页面已标注）。

**canonical 指针切换**：`configs/hierarchical_580_monopen_baseline.yaml` 现为 fin2/ak2000
（与 `configs/abl2000_fin2.yaml` 逐值一致）；旧 2004-yahoo 配方归档
`hierarchical_580_monopen_baseline_ak2004_20261103.yaml`；`run_monopen_baseline.py`
REFERENCE_RUN → `abl2000_fin2_ens3`。注意 canonical 单臂换手 1.065 高于旧参考 0.688
（训练窗含 2000s 高换手时段），成本层读数需持续跟踪。

### 18.4 教训（补 §7）

- **复权口径是数据集的原子决定**：前复权每除权重写历史、hfq 锚定上市日只增不改；
  两源拼接的接缝审计（161/240 跳变）是废案的正确证据形式——先量化再否决。
- **公告时间戳 ≠ 披露时间**：第三方 ann_date 字段必须用法定披露窗口规则替换，否则 PIT 泄漏 ~390 天。
- **V8 引擎库（py_mini_racer）的并发崩溃是 C 级的**，try/except 救不了，只能进程级全局锁。
- **特征选择的正确分工**：线性增量 IC 负责"谁值得试"，模型级单变量消融负责"谁留下"；
  两者结论可以不同（bp 线性最稳、模型级最差），以模型级为准。
- **多 seed z 融合第二次被证实无免费增益**（§3 之后本次 0.850 vs 0.972），且 best 单 seed
  的优势幅度大到融合无法追平——部署口径"单臂 ens3"维持。

---

## 20. 结构补丁收束（2026-11-04）：M1 市场 FiLM / F1 行业相对特征 / M1+F1 / M2 跨股票注意力

**问题**：当前 baseline 的 LGLGL 关系层门冻结为 0（恒等），模型功能上是
per-stock 40 周 attn 编码器 + 线性 score head；6 项市场特征和行业结构都没有进入
打分路径。用三个单变量臂回答：①市场状态 FiLM 是否有用；②行业相对输入是否有用；
③跨股票 attention 是否有用。

**协议**：全部从 `configs/hierarchical_580_monopen_baseline.yaml` 派生，只改一处；
8 epochs、三 seed 42/43/44、ens3 best±1、跨 seed z 融合；283 周公共测试窗
2021-01-08..2026-10-09、Monday-open、Top-20、单边 10bps；配对 vs
`merge_abl2000_base_3seed`（RankIC 0.0835 / 净年化 27.31% / Sharpe 1.011 /
maxDD −29.0% / 换手 1.038 / 超额 +35.2bps·周⁻¹, t=3.62）。

### 20.1 M1 市场 FiLM（KILL）

- 配置：`configs/hierarchical_580_monopen_m1_marketfilm.yaml`；
  run `outputs/m1_marketfilm{,_s43,_s44}{,_ens3}`，融合 `merge_m1_marketfilm_3seed`。
- 改动：`HierarchicalRanker.relate()` 进入冻结 LGLGL 前，对 temporal embedding 做
  `h ← h*(1+tanh(W_s m_t)) + tanh(W_b m_t)`；`W_s/W_b` 6→16→256，末层零初始化；
  只作用于打分路径，InfoNCE 的 temporal 不变；LGLGL 仍冻结。
- 结果：RankIC 0.0824 / 净年化 21.41% / Sharpe 0.838 / maxDD −31.2% / 换手 1.01 /
  超额 +26.0bps·周⁻¹；vs baseline 配对 **−9.2bps (t=−2.03)**，胜率 46%（283 周）。
- 判决 **KILL**：RankIC 只低 0.0011，但账本一致更差；市场状态没有提供可用的逐股
  条件信息。幅度仍在 33bps 噪声带内，但方向一致为负，不满足预注册的"必须为正"。

### 20.2 F1 行业相对特征（KILL）

- 配置：`configs/hierarchical_580_monopen_f1_industryrel.yaml`；
  run `outputs/f1_industryrel{,_s43,_s44}{,_ens3}`，融合 `merge_f1_industryrel_3seed`。
- 改动：30 基础特征 + 6 个行业内相对特征（`ret5/ret20/ret60/vol20/range20/amount_z20`
  减去行业内 observed 均值，再逐周横截面标准化）；`n_features: 30→36`。
- 结果：RankIC 0.0784 / 净年化 14.45% / Sharpe 0.665 / maxDD −32.3% / 换手 1.11 /
  超额 +13.2bps·周⁻¹；配对 **−22.0bps (t=−2.28)**，胜率 45%。
- 判决 **KILL**：三个 seed 全部更差；行业相对输入没有补到信息，反而抬高换手、
  做坏书。与 fin2/Alpha360 的结论一致：特征不是越多越好，线性 incIC 只负责
  "谁值得试"，模型级账本负责"谁留下"。

### 20.3 M1+F1 合并臂（KILL）

- 配置：`configs/hierarchical_580_monopen_m1f1_combined.yaml`；
  run `outputs/m1f1_combined{,_s43,_s44}{,_ens3}`，融合 `merge_m1f1_combined_3seed`。
- 结果：RankIC 0.0775 / 净年化 13.56% / Sharpe 0.622 / maxDD −28.6% / 换手 1.19 /
  超额 +12.1bps·周⁻¹；配对 **−23.1bps (t=−2.36)**，胜率 43%。
- 判决 **KILL**：被 F1 拖累，没有合并增益。

### 20.4 M2 跨股票 attention（M2a INCONCLUSIVE，不是 KILL）

- 配置：`configs/hierarchical_580_monopen_m2_crossstock.yaml`；
  run `outputs/m2_crossstock{,_s43,_s44}{,_ens3}`，融合 `merge_m2_crossstock_3seed`。
- 改动：新增 `CrossStockBlock`（4 头、d=128、FFN 2×、dropout 0.1），在 `relate()` 里
  对 `[B,N,128]` 做逐日 cross-stock self-attention；残差门 `cs_gate_attn/cs_gate_ffn`
  零初始化（M2a）；LGLGL 仍冻结；只作用于打分路径；`cross_stock_date_chunk: 4`
  控制 580² 分数的显存。
- 结果：RankIC 0.0817 / 净年化 24.60% / Sharpe 0.932 / maxDD −28.8% / 换手 1.05 /
  超额 +31.1bps·周⁻¹ (t=3.12)；vs baseline 配对 **−4.1bps (t=−0.99)**，胜率 48%。
- **机制诊断**：三个 seed 的 best epoch 为 1/1/3，`tanh(cs_gate)` 均值 ≤0.004、
  最大 ~0.03——block 实际仍是恒等 bypass；零初始化 + 验证 Top-20 Sharpe 选轮让
  "保持 baseline" 成为局部最优，优化器没有打开跨股票路径。
- 判决：**M2a INCONCLUSIVE**。它说明"在零初始化下，跨股票 attention 没有被选中"，
  但不能说明"跨股票 attention 本身无效"。公平测试见 §20.5。

### 20.5 M2b 打开门（KILL / 收束）

- 配置：`configs/hierarchical_580_monopen_m2b_crossstock_open.yaml`，唯一改动
  `cross_stock_gate_init: 0.1`；run `outputs/m2b_crossstock_open{,_s43,_s44}{,_ens3}`，
  融合 `merge_m2b_crossstock_open_3seed`。
- 结果：RankIC 0.0813 / 净年化 24.26% / Sharpe 0.926 / maxDD −28.4% / 换手 1.04 /
  超额 +30.5bps·周⁻¹ (t=3.09)；vs baseline 配对 **−4.7bps (t=−1.10)**，胜率 49%。
- 门诊断：三个 seed 的 best epoch 为 1/2/3，`tanh(cs_gate)` 为 0.103/0.110/0.113——
  block 确实以约 10% 残差参与打分，不是在恒等 bypass；仍没有账本增益。
- 判决：**M2 线 KILL / 收束**。M2a 说明零初始化下优化器不选跨股票路径；M2b 说明
  强制 10% 残差也没有增益。两条一起把"单层 cross-stock attention"关掉；除非先换
  tokenizer 并加独立控制臂，不再重开。与 §14 的教训一致：在 1.5M 参数、40 周窗口、
  单锚点读出下，论文级架构改动大多是二阶效应。

### 20.6 本轮结论

- **M1、F1、M1+F1、M2a、M2b 全部不采纳。** 当前 canonical（30 特征、attn d128、
  冻结 LGLGL、8 epochs、3seed×ens3）仍是最好的一本：283 周 RankIC 0.0835 /
  净年化 27.31% / Sharpe 1.011 / 超额 +35.2bps (t=3.62)。
- **M1/F1/combined 的失败方向明确**：市场状态 FiLM 有微弱负向；行业相对特征显著
  做坏书（−22bps, t=−2.28）；二者合并更差。
- **M2 的失败是"没有增量"而不是"把书做坏"**：M2a/M2b 配对 −4~−5bps、t≈−1，
  统计上不可分辨；但既然 3seed 融合后 Sharpe 0.93 vs 1.01、且两个门控设定都没有
  正向，按预注册"必须为正"不采纳。
- 下一步不应继续在模型结构上叠补丁；优先级回到执行层（Monday-open/成本/容量）、
  标签与样本（滚动/新鲜度/尾部定义）和验证 harness（DSR/PBO/block bootstrap）。
- **部署层口径**：服务器候选 `abl2000_base_r2023`（5seed、训练→2023-10、验证
  2023-11..2026-08）不是本轮 canonical 切分；本轮没有在 recency split 上重训
  M1/F1/M2。严格说，本轮结论是"不要在 canonical 上替换"，不是"新臂在 recency 窗
  也被证伪"。但 F1 的 −22bps、M1 的 −9bps、M2 的 −4~5bps 同向，按期望值不值得
  再花 3 seed 去 recency 复测；服务器维持不动。

---

## 21. 组合层诊断与新书规则（2026-11-05）：模型不动，书重造

全部零训练（正式回测引擎、Monday-open、Top-20、10bps；验证窗 2018–2020 148 周、
测试窗 2021–2026 283 周；冻结参考 `merge_abl2000_base_3seed`）。背景读数：
canonical 多头书 raw 超额 +35.2bps/周，流动性 matched 后仅 ~9bps (t=1.1)——
**账面大头是流动性溢价，不是选股**。

### 21.1 关键事实

- **分桶内 IC 单调递增**：按当周成交额五分位（1=最薄），桶内 RankIC
  0.028/0.038/0.047/0.070/0.097（测试窗）。最薄桶也有信号，但最弱；
  最强桶内 alpha 在最流动两档。
- **融券可得性是硬约束**：交易所两融名单（SZSE 融券标的 + SSE 明细，季度对齐）
  显示活跃股空头候选仅 **34–46% 可融券**（2018Q1–2026Q4 全季名单已缓存
  `data/margin_eligibility/`）。把空头池限制在可融券名单内，子池 RankIC
  0.083→0.052，缓冲无论 K 多大 Sharpe 只有 0.3–0.5（`outputs/short_buffer_grid.json`）
  ——**模型最想空的票恰好借不到**。
- **期货对冲**：IM/IC 与多头书 Monday-open 对齐后 corr 0.77/0.88；trailing 26 周
  beta 对冲后多头书 Sharpe 1.01→**1.56 (IM) / 1.34 (IC)**，MDD −29%→−21%/−24%。

### 21.2 新书规则与判决

| 规则 | 验证 ann/Sharpe | 测试 ann/Sharpe | 判决 |
| --- | --- | --- | --- |
| 多头全局 Top20（现行） | 22.0%/0.855 | 27.3%/1.011 | 参照 |
| **多头哑铃 15薄+5活** | 23.7%/0.929 | **34.5%/1.258** | **保留候选**：两窗均赢，头部分位 0.23→0.12 |
| 多头只买活跃两档 | 15.5%/0.673 | 1.0%/0.17 | 杀（纯多没有意义，活跃股要配对用） |
| 空头全局 bottom（现行） | 38.7%/1.138 | 37.5%/1.107 | 参照（2/3 候选不可融券） |
| 空头活跃股硬选 10（不管融券） | 54.4%/1.37 | 49.4%/1.33 | 天花板，不可执行 |
| 空头只在可融券池内选 | 12.7%/0.53 | 6.8%/0.37 | 杀 |
| **空头顺延补位（整体 bottom-30 出场圈 + 可融券进场）** | **32.1%/1.05** | **28.4%/0.93** | **保留候选**：K 由验证窗选定，K=50 为对照（0.74/0.91） |
| 多头全局 + 顺延空头组合 | — | **33.9%/2.38 / MDD −14.7%** | **最强可实现组合** |
| 多头 + IM 期货对冲 | — | 30.9%/1.56 / MDD −21.2% | 无门槛替代 |
| 多头 + IC 期货对冲 | — | 27.8%/1.34 / MDD −23.8% | 同上 |

**顺延补位规则定义**：每周在活跃两档（成交额 60–100 分位）按得分升序排列，
跳过不可融券的票、顺延补足 10 只空单；持有期间只要票仍在**整体活跃池
bottom-30** 且保持可融券就继续持有，任一条件破坏才换仓。bottom-30 圈画在
整体活跃池上（不是可融券子池），进场资格才是可融券——这是它与"可融券池内
选 K"（失败版）的关键区别。

**逐年空头（顺延 K=30，测试窗）**：2021 +3.8 / 2022 +83.6 / 2023 +44.7 /
2024 +70.4 / **2025 −31.9** / 2026 +47.3（%年化）。除 2025 逆风年外全正。

**多空组合逐年 Sharpe**：2021 2.09 / 2022 3.52 / 2023 3.26 / 2024 5.86 /
2025 1.84 / 2026 2.63（理想空头版；顺延版组合 2.38）。

### 21.3 实操注意

- 可融 ≠ 券商有券：45% 是名单上限，实际以券商当日券源为准；融券卖出价限制
  （不低于最新成交价）未建模。
- 借券费未计：年化 8% 大约吃掉组合 0.3–0.4 Sharpe（2.38→约 2.0）。
- 顺延有残余风格偏移：跳过的正是模型最想空的票，逐年波动大。
- K=100 测试窗 2.88 高于 K=30 的 2.38，但验证窗 K 排序（30>50>100）与测试窗
  （100>30≈50）不一致——按纪律取 K=30，K=100 的高读数含选参运气。

### 21.4 落地路线

1. **立即可上（无券源要求）**：多头书 + 空 IM 期货（Sharpe 1.56）。保证金
   ~15%，移仓每季度一次，手续费万 0.23/边。
2. **并行推进**：与券商谈券源，拿到"当日实际可借"名单后把顺延版的覆盖率
   从名单 45% 更新为实际值，重跑网格。
3. **多头侧**：哑铃 15+5 在两个窗口都赢现行，替换前需按纪律在 recency
   split 复测一次。
4. **模型层不动**：服务器配方维持 §20 结论；本轮全部增益来自组合/执行层。

### 21.5 多头配额扫描与更正（2026-11-05，零训练）

13 种固定配额（q1..q5 计数和=20）× 验证/测试窗，正式引擎（`scripts/long_alloc_sweep.py`，
`outputs/long_alloc_sweep.json`）。**更正**：§21.2 的"哑铃 15+5 测试 34.5%/1.258"
来自 `bucket_books_official` 的"q1∪q5 池内取 Top-20"实现——实测其有效构成为
**q1 20.0 只 / q5 0.0 只（验证）**，即 all_thin 的伪装，不是哑铃。精确固定计数的
哑铃读数以本节为准：

| 配额（q1→q5） | 验证 Sharpe | 验证 matched (t) | 测试 Sharpe | 测试 matched (t) | 头部分位 |
| --- | ---: | ---: | ---: | ---: | ---: |
| global Top20（参照） | 0.855 | 11.4 (1.12) | 1.011 | 8.8 (1.06) | 0.230 |
| **bell16_4** | **0.965** | 19.1 (**2.03**) | 1.040 | 12.0 (1.69) | 0.248 |
| bell18_2 | 0.920 | 13.6 (1.45) | 1.155 | 11.6 (1.62) | 0.168 |
| thin20 | 0.917 | 9.8 (1.13) | **1.297** | 11.8 (1.74) | 0.088 |
| bell15_5 | 0.883 | 17.5 (1.83) | 0.989 | 13.5 (1.84) | 0.288 |
| **bell12_8** | 0.866 | **22.1 (2.45)** | 0.805 | 14.6 (1.90) | 0.415 |
| all_liquid | 0.413 | 26.1 (2.22) | −0.015 | 27.3 (2.51) | 0.898 |

**判决**：(a) 固定配额里没有raw Sharpe 稳赢 global 的；thin20 测试窗领先是流动性
beta（验证窗仅第 3，容量最差）。(b) 按验证窗选 **bell16_4**（16薄+4活）：验证
Sharpe 最高、matched 唯一 t>2，测试窗与 global 打平（1.04 vs 1.01）、matched 更高
(12.0 vs 8.8)、容量相当。(c) 追 matched/容量上限选 bell12_8，代价 ~0.2 Sharpe。
(d) 与顺延空头组合时 **global 多头最优**（组合 Sharpe 2.30 vs bell16_4 2.23）——
空头腿已持有流动端敞口，多头再配活跃票是重复暴露。顺延空头成本口径由"每周固定
10bps"更正为按换手计费（`scripts/skipfill_short.py`），组合 2.38→**2.30**。
(e) 网页：`compare_app` 新增 /api/harness（DSR/PSR/DSR20、PBO、周块 bootstrap CI、
8% 波动目标 timed-vs-static、头部流动性分位），预设按钮"2026-11 结构臂+分桶书"。

### 21.6 空头池对照：顺延是否还需要活跃池（2026-11-05，零训练）

同一顺延补位规则（入场跳过不可融券、出场圈 bottom-30、换手计费 10bps），只换
候选池；入场票平均成交额分位实测 all580 0.72 / q4q5 0.80：

| 空头池 | 验证 ann/Sharpe/MDD | 测试 ann/Sharpe/MDD | 测试组合* |
| --- | --- | --- | --- |
| 全市场 580 + 顺延 | 12.3% / 0.53 / −42.6% | 24.3% / 0.86 / −43.3% | **2.34** / 31.5% / **−12.9%** |
| 活跃 q4+q5 + 顺延 | **29.6% / 0.98 / −31.1%** | 25.6% / 0.86 / −52.9% | 2.30 / 32.4% / −14.8% |

*组合 = canonical 多头 + 该空头，五五开。

**判决**：(a) 顺延（剔不可融券）是可执行性的必要条件，与池无关。(b) 活跃池的
优势只在验证窗（0.98 vs 0.53）；测试窗两者 Sharpe 打平（0.86），all580 组合
Sharpe 反而略高且回撤更浅。机制：all580 顺延的入场票平均分位 0.72，约一半落在
冷门桶——它隐含一个小票空头 beta，测试窗（2022/2024 小票弱年）吃到钱、验证窗
（2018–2020）吃不到；组合层面这个小票空头与多头的冷门暴露天然对冲，故 MDD 更浅。
(c) 两个版本都可执行，区别是"要不要主动保留小票 beta"：绝对收益/回撤平衡选
all580 顺延（组合 2.34、MDD −12.9%）；纯 alpha 空头（不依赖小票风格延续）选
活跃池顺延（2.30）。(d) 借券费与券商实际券源覆盖未计，两者同样受约束。

### 21.7 多头缓冲 K 扫描（2026-11-05，零训练）

`hold_target_backtest(target_n=20, top_k=K)`，K∈{20(=周度再平衡参照),30,50,70,
100,150,200,300}；验证窗=3seed 验证集成、测试窗=canonical 3seed
（`scripts/long_buffer_sweep.py`、`outputs/long_buffer_sweep.json`）：

| K | 验证 Sharpe/换手 | 测试 Sharpe/换手 | 测试 ann | 组合(空K30)Sharpe 验/测 |
| --- | --- | --- | ---: | --- |
| 20（再平衡） | 0.855 / 1.08 | **1.011** / 1.04 | **27.3%** | 2.74 / **2.30** |
| 30 | 0.933 / 0.83 | 0.937 / 0.79 | 24.6% | 2.91 / 2.20 |
| **50** | **1.089** / 0.59 | 0.932 / 0.56 | 24.6% | **3.14** / 2.18 |
| 100 | 0.993 / 0.40 | 0.978 / 0.38 | 25.8% | 2.97 / **2.24** |
| **150（现行默认）** | 0.986 / 0.35 | 0.911 / 0.32 | 23.7% | 2.97 / 2.18 |
| 300 | 1.093 / 0.32 | 0.902 / 0.28 | 23.1% | 3.12 / 2.16 |

**判决**：(a) 验证窗缓冲明显"更好"（K=50/300 达 1.09）但**测试窗全部低于再平衡**
（0.90–0.98 vs 1.011）——与 §15 同型：**缓冲书的验证 Sharpe 系统性偏高（低换手
低噪声），增益不迁移**，验证窗选 K=50 在测试窗不确认。(b) 现行 K=150 被 K=100
双窗支配（验证打平 0.986/0.993，测试 0.911 vs 0.978，换手相近）。(c) 测试窗各 K
差异全在噪声带内（5.4 年 Sharpe SE≈0.5）；缓冲的真实价值是**实盘操作面**（换手
1.04→0.38，薄票冲击成本被固定 10bps 低估的部分）。(d) **建议**：部署若保留缓冲，
150→**100**（双窗不劣于 150、测试窗最优缓冲档）；研究口径的官方数字继续用周度
再平衡（27.3%/1.011）。逐年（测试）：K=100 vs 150 无一致性优势，rebalance 在
2022/2025 两个大年更强。

### 21.8 基线策略切换（2026-11-05）：canonical 多头 + 顺延空头 = baseline stack

用户拍板，本轮全部结论固化为新的**基线策略**（`outputs/baseline_stack/`，
`scripts/build_baseline_stack.py` 可重建）：

1. **必选规则：剔除不可融券**。季度两融名单（`data/margin_eligibility/`，
   `scripts/fetch_margin_lists.py` 维护，2018Q1 起全量在档）；入场顺延补位、
   持有中失去融券资格即平仓。任何空头变体没有这一条不进入比较。
2. **空头 = 活跃池顺延**：候选池 q4+q5（成交额最活跃 40%），顺延补足 10 只，
   出场圈 = 整体活跃池 bottom-30（§21.6 验证窗裁决：0.98/组合 2.73 vs 全市场
   顺延 0.53/2.06）；K=50/100 为稳健性对照（§21.6 网格）。
3. **多头不变**：canonical global Top-20（研究口径周度再平衡 27.3%/1.011）；
   部署缓冲 150→**100**（§21.7）。
4. **组合读数（冻结）**：验证窗 Sharpe 2.74 / 年化 31.6% / MDD −10.4%；
   测试窗 **2.30 / 32.4% / −14.8%**；两腿相关 −0.68/−0.77。
5. **已知缺口（交付时必须声明）**：借券费未计（~8%/年 ≈ 组合 −0.3~0.4 Sharpe）；
   券商实际券源覆盖待确认（名单覆盖 ≠ 当日有券）；空头腿 2025 型反转年亏损
   （−33%）由多头对冲。
6. **研究口径不受影响**：模型层 baseline 仍是 canonical 单腿（RankIC 0.0835 /
   1.011）；一切新臂对照仍以它为参照。baseline stack 是**组合/执行层**的基线，
   compare_app 的 harness（DSR/PBO/bootstrap）同样适用于其两条腿。

**与 §21.2 的更正关系**：旧全局空头（组合纸面 2.56）不在冷门股（分位 0.635），
"两条腿都在冷门股打架"的早期叙事作废；旧堆栈输在可执行性（2/3 空单无券），
不是输在对冲结构。

### 21.9 名单单边 bug 修复、live 接入 §21.8 与手数推送（2026-11-05，零训练）

**数据 bug**：`fetch_margin_lists.py` 旧版每季度"先 SZSE 成功即 return"，导致
`data/margin_eligibility/` 全部 36 个季度 JSON 只有深市代码（2018Q1–2026Q4
沪市代码数为 0）——§21.8 顺延回测的资格过滤实际只作用于深市，所有沪市空头
候选被系统性当作"不可融券"跳过。

**修复**：SZSE 权威标志 ∪ SSE 信用明细在场代理（融资标的口径，会高估融券
资格，meta 标注 `sse_note`）；当季改用最近 10 天取数（季度末日未到）。
2026-11-05 全量重拉，2026Q4 rz=3522（沪 1662 + 深 1860）。

**敏感性**（合并名单重跑 skipfill K=30，`tmp_skipfill_merged_elig.py`）：

| 窗口 | 深市单边（§21.8 冻结值） | 合并双市 |
| --- | --- | --- |
| 验证窗空头 | 32.1% / 1.05 | 23.3% / 0.79 |
| 测试窗空头 | 28.4% / 0.93 | **40.0% / 1.19** |
| 验证窗组合 | 2.74 / 31.6% / −10.4% | 2.09 / 27.7% / −8.8% |
| 测试窗组合 | 2.30 / 32.4% / −14.8% | **2.57 / 38.6% / −14.0%** |

两窗方向相反、差距均在噪声带（测试窗 Sharpe SE≈0.5）——**判决：数据修正，
不构成 alpha 变化**。§21.8 冻结读数保留（深市单边口径）；部署与研究自此用
合并名单（可执行真相），对照历史结论时注意口径。

**live 接入**（`scripts/live_pipeline.py`）：空头腿从"bottom-100 分数池 +
tradable 门控"换成 §21.8 顺延规则（池=成交额 q4+q5、入场=当季两融名单过滤、
出场圈=整体活跃池 bottom-30、顺延补足 10）；多头部署缓冲 150→**100**（§21.7）。
旧规则实测 2026-10-30 书 10 只空单 5 只非融券标的——live 从未执行过 §21.8。

**手数 sizing**（`src/quant_mvp/sizing.py`，管线第 7 步）：两腿美元中性
（预算各 = 账户 × long_frac，默认 0.5 对应五五开组合），cash = 多头成本 +
margin_rate × 空头市值 ≤ 账户（融券卖出所得冻结不计），greedy 最近取整
（688=200 股/手）；价格用 raw store 锚日收盘。账户参数在
`outputs/live_sizing.json`（默认 50w / 保证金比例 0.8），对话接口
`scripts/set_sizing.py`（openclaw skill `quant-book`）可改金额/比例/重发。
QQ 模板（`qq_send_book.py`）带每票手数 + 资金摘要。

**部署**：服务器 152.136.96.212 已更新（代码 + 名单 + weekly_qq.sh + skill）
并用锚点 10-30 `--no-download` 实测全通（空头 10 只全在名单、sizing/模板/
show 正常）；首个真实 cron = 2026-11-08 周日 08:00（锚点 11-06）。离线重算
工具 `scripts/size_live_book.py` 保留（--live-prices 可用实时价）。

**已知缺口**：SSE 资格是代理口径；券商当日实际券源与融券费率仍只能问券商；
借券费（~8%/年）未计入回测读数。

---

## 22. 三年验证年度滚动 walk-forward vs 2018 截止固定（2026-11-05 夜间）：UNRESOLVED——重训节奏无认证 alpha

用户指定（睡觉前布置，通宵串行跑）：baseline 模型+策略，从 2018 数据截止起步，每年重训
（3 年验证 + 1 年实盘），逐年跑，对比"只在 18 年截止后固定"的模型。这是
[[walk-forward-design]] 台账里标注"决定性实验，未跑"的**元回测**，验证窗按 recency 队列
的三年验证口径、固定臂钉在 2018 截止。

**协议**：d128h4 canonical 配方（30 特征/monopen/8ep/argmax±1），3 seeds 融合书，
Top-20 EW、10bps、单腿研究口径（§21.8 baseline stack 的空头腿不参与模型层对比）。
实盘年 Y ← 臂 t(Y-4)：2019←t2015 / 2020←t2016 / 2021←t2017=canonical / 2022←t2018 /
2023←t2019（新）/ 2024←t2020（新）/ 2025←t2021 / 2026←t2022（新，部分年 01-09 起），
新臂 3 seed 由 `tmp_wf3y_queue.py` 串行训练（9 次训练 3h23m 全绿）。
拼接书每年重开仓（付一轮全额换手 = 真实重训成本）；固定臂 = t2015 融合书连续跑
2019-01-04..2026-10-23。拼接器 `tmp_build_wf3y_books.py`，产物 `outputs/wf3y_2018/`。

**切分索引口径（新钉死，精确复现全部 7 个既有 t 臂）**：train_end/valid_end = 首个
日期≥目标年 1 月 1 日的缓存条；若该条恰为"1 月 1 日锚点条"（周五锚落在元旦假日、
交易日全属上一年，如 2016-01-01/2021-01-01）则 +1（归上年）。由此 t2019=835/992、
t2020=888/1044、t2022=992/1149（2026-01-02 条交易日 3/4 属 2025，计入 t2022 验证）。

**预注册判据**（跑前冻结于脚本 docstring 与 summary.json）：主判据 = 2020+ 子窗
（2019 段与固定臂构造性相同）周度净收益配对差 NW5 t：≥+2 认证重训 / ≤−2 kill /
中间 UNRESOLVED。

**结果**（净，Top-20 EW，10bps）：

| 年 | WF 净年化 | WF Sharpe | 固定 净年化 | 固定 Sharpe | diff bps/周 (NW5 t) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2019 | 74.3 | 2.650 | 74.3 | 2.650 | 0（构造相同） |
| 2020 | 33.3 | 1.381 | 30.7 | 1.301 | +3.9 (+0.57) |
| 2021 | 36.2 | 1.842 | 37.0 | 1.803 | −12.6 (−1.60) |
| 2022 | 28.7 | 1.213 | 22.5 | 0.976 | +9.2 (+0.72) |
| 2023 | 27.1 | 1.613 | **4.3** | **0.357** | **+38.3 (+3.06)** |
| 2024 | −5.2 | 0.087 | −0.1 | 0.216 | −11.5 (−0.64) |
| 2025 | 69.4 | 2.861 | 62.9 | 2.658 | +7.6 (+0.64) |
| 2026(部分) | −9.8 | −0.260 | +3.2 | 0.247 | −12.7 (−0.80) |
| 全窗 378w | 30.0 | 1.188 | 28.1 | 1.117 | +2.8 (+0.60) |
| 2020+ 332w | 24.8 | 1.012 | 22.7 | 0.935 | **+3.2 (+0.60)** |
| ex-2026 | — | — | — | — | +4.6 (+0.93) |

**Per-seed 稳健性（2020+）**：s42 −2.0 / s43 −3.9 / s44 −0.8 bps/周——单 seed 口径全部
为负，融合口径 +3.2，**符号随聚合方式翻转**。逐年分解：效应集中在三个跨 seed 稳健年
——2023 三 seed 全正（+18~+22，融合放大到 +38）、2024 全负（−21~−28）、2026 全负
（−3~−34），其余年份互相抵消。

**RankIC**：WF 0.079 vs 固定 0.078（2020+）——2018 模型的截面排序能力没有随 8 年
陈旧而衰减；新鲜度斜率 ≈ −0.5 bps/周/年（≈0）。

**判决**：
(a) 预注册门未开：年度重训（3 年验证）对 2018 截止固定 **无认证价值**
（2020+ +3.2 bps/周，NW5 t=0.60）；ex-2026 也只有 t=0.93。
(b) 单 seed 全负 vs 融合全正 → 该量级（<4bps）不可分辨、不可部署。
(c) 唯一结构性发现：**2023 是固定臂真正塌方的年份**（年化 4.3%/Sharpe 0.36 vs WF
27.1%/1.61，三 seed 一致）——新鲜度只在那种年份值钱；2024/2026 反向（新模型在
2024 熊市与 2026 畸形 regime 更脆，与 §15/§16 的 2026 失误案例一致）。
(d) 与 §16（recency v3 t2021 打平）收敛：同配方下新鲜度梯度不存在；52 周验证版
walk-forward 的旧读数（+8.4，单 seed 选轮反事实口径）与本实验不可比且未复现，
"每年重训追新鲜"作为 alpha 主张不成立。实盘 vintage 每年重训的理由只能是操作面
（宇宙漂移/容量/名单），不是 alpha。
(e) 新资产：`real_hierarchical_580_monopen_attnenc_d128h4_{t2019,t2020,t2022}{,_s43,_s44}_ens3`
+ `merge_monopen_d128h4_{t2019,t2020,t2022}_3seed`；拼接对比产物
`outputs/wf3y_2018/`（summary.json 含预注册协议全文）。

### 21.10 融券保证金比例与等权腿预算的更正（2026-11-05，零训练）

§21.9 的手数模型用了 `margin_rate=0.8` 的统一假设，实测是错的：

- akshare 有逐股保证金比例（`stock_margin_ratio_pa`，**平安证券口径**，
  2055 行、仅深市）：**融券比例 1.0（1087 只）/1.5（965 只）/1.8（3 只）**，
  没有低于 1.0 的；融资比例 0.8（1344 只）/1.3（708 只）。
- 与监管口径一致：融资保证金比例下限 **80%**（2023-08 下调），融券保证金
  比例下限 **100%**（2024-07 上调）。**80% 是做多杠杆，不是融券。**
- 因此"保证金<100% ⇒ 融券用更少的钱拿到等量券、多头能买更多"在当前制度下
  **不成立**：等权两腿 X 满足 `X + mean(融券比例)·X = 账户`，m≥1 时 X ≤ 账户/2。
  只有 m<1 才会有 X>C/2（毛敞口>C）的杠杆效果，融券已无此空间。

**模型更正**（`src/quant_mvp/sizing.py`）：
1. 逐股融券比例（`data/margin_ratio/ratio_<date>.csv`，`scripts/fetch_margin_ratios.py`
   快照），沪市/缺失回落 1.0；可 `--margin-rate` 强制统一值（若券商为 1.5）。
2. 腿名义自动 = `账户×(1-预留)/(1+均值融券比例)`，预留默认 3%（周一开盘
   价格漂移）；不再手动指定 0.5。
3. 空头腿按 `融券比例_i × 名义_i` 计占款（加权贪心），报告逐票比例与实付保证金。

**读数变化**（锚点 10-30 书，账户 50w）：旧模型（m=0.8、腿 25w）占用 448k、
余 52k；新模型（个股表均值 1.00、腿 242.5k）多头 240.5k + 保证金 243.4k =
483.9k、余 16.1k、维持担保 206%。若券商按 1.5 计：腿降到 193.8k、保证金
286.2k——**同一笔钱能拿的空头名义少 23%**，这是可执行性缺口的新量化。

**判读**：等权目标不变（两腿名义相等），变的是"要多大的账户才能装下"。
融资（0.8）若用于放大多头属另一回事（引入融资负债与利息、多空不再对称），
本基线不使用。

### 22.1 分腿逐年对比（纯多/缓冲/空头/多空，用户追问，2026-11-05 追加）

主报告只读了纯多周度再平衡一条腿。本节把 §16/§21 同口径的其余腿补齐
（`tmp_wf3y_legs.py`，产物 `outputs/wf3y_2018/legs_*.csv`，3-seed 融合书为主表、
单 seed 作稳健性列）。腿定义：rebal=Top-20 周度再平衡；long_buf=Top-20 持有、
跌出 Top-K 才卖（K=150 台账默认 / K=100 部署默认）；short_raw=Bottom-10/K=100
（研究口径，假定全部可融券，**不可部署**）；short_sf=q4+q5 活跃池、两融名单过滤、
K=30 顺延补足（§21.8 可部署空头）；ls_buf150=(long150+short_raw)/2；
ls_deploy=(long100+short_sf)/2。

**2020+ 合并读数（332 周，net，10bps）**：

| 腿 | WF Sharpe | 固定 Sharpe | diff bps/周 | NW5 t |
| --- | ---: | ---: | ---: | ---: |
| rebal（预注册主腿） | 1.01 | 0.94 | +3.2 | 0.60 |
| rebal 超额 | 1.35 | 1.18 | +3.4 | 0.64 |
| long_buf150 | 0.92 | 1.12 | −9.8 | −1.63 |
| long_buf100 | 0.97 | 1.10 | −7.0 | −1.25 |
| short_raw（不可部署） | 1.06 | 1.23 | −12.2 | −0.74 |
| **short_sf（可部署）** | 1.45 | 1.15 | **+24.4** | **2.04** |
| ls_buf150 | 2.29 | 2.68 | −11.0 | −1.19 |
| ls_deploy（可部署组合） | 2.81 | 2.61 | +8.7 | 1.34 |

**单 seed 复核（2020+，bps/周）**：

| 腿 | s42 | s43 | s44 |
| --- | ---: | ---: | ---: |
| rebal | −2.0 | −3.9 | −0.8 |
| long_buf150 | +2.0 | −8.0 | +2.1 |
| long_buf100 | +1.6 | −9.5 | +1.9 |
| short_raw | −28.6 | +19.5 | −3.1 |
| **short_sf** | **+2.5** | **+30.7** | **+44.5** |
| ls_buf150 | −13.3 | +5.7 | −0.5 |
| ls_deploy | +2.1 | +10.6 | +23.2 |

**判决**：
(a) 预注册主腿（rebal）仍 UNRESOLVED；所有多头腿（缓冲 150/100）在融合口径为
负（−7~−10，t −1.2~−1.6）、单 seed 又正负混杂（s43 独负）——**方向不可分辨**。
(b) 唯一接近门的读数在**可部署空头** short_sf：融合 +24.4 (t=2.04)、单 seed
s43/s44 显著正、s42 打平。逐年看收益集中在 2023（+94.5）/2024（+25.2）/
2025（+34.0）/2026（+77.1），2021/2022 为负 —— 与"固定臂在 2023 塌方、
新 vintage 的空头端在 2024-26 更准"一致，但三个 seed 符号不完全一致
（s42≈0），**且不是预注册终点、含 2026 部分年**，只能列为待确认线索，不能当结论。
(c) 可部署组合 ls_deploy 融合 +8.7 (t=1.34)、三 seed 全正但 s42≈0 —— 同上。
(d) 外部一致性：固定臂 ls_deploy 2020+ Sharpe 2.61，与 §21.8 baseline stack
测试窗 2.30 同量级（窗口/基线 vintage 不同），说明这两条腿的组装口径没有跑偏。
(e) 研究口径 short_raw 的逐年波动极大（2024 固定臂 +175bps/周 vs WF +90bps/周），
印证 §16"纯空书对训练期/seed 敏感、按噪音处理"；部署端只能读 short_sf。

### 21.11 保证金比例能否自动化（2026-11-05，零训练）

- **交易所层面拿不到比例**：SZSE 标的表只有 融资/融券标的 与 当日可融券 标志，
  SSE 明细只有余额/买卖量；均无保证金比例。
- **akshare 只有一个券商口径**：`stock_margin_ratio_pa`（平安证券），2055 行、
  **仅深市**，5 档组合：融资0.8/融券1.0（1086）、0.8/1.5（258）、1.3/1.5（707）、
  1.3/1.0（1）、1.0/1.8（3）。说明**同一券商内部逐券分档**，不是全券商一个值；
  不同券商在监管下限之上各自定价。
- **自动化路径**（`scripts/import_broker_ratios.py`）：把券商 App/网页导出的
  保证金比例表（CSV/XLSX）导入 `data/margin_ratio/broker.csv`，优先级高于
  akshare 代理与监管下限；列名自动识别（证券代码/融券保证金比例），数值
  `1.5 / 150 / 150%` 统一归一。缺沪市的表会提示"沪市仍按下限 100%"。
- **读数影响**（50w、锚点10-30 空头10只）：代理表（深6×1.0、沪4=下限）腿
  242.5k/保证金243.4k；若券商把沪市4只记为1.5（样本测试均值1.15）则腿降到
  223.1k、保证金261.3k。**只有"平均比例"进腿预算，逐券比例进逐票占款**，所以
  用户只需提供账户金额，其余全自动。

### 22.2 "更好模式"：双年重训 + 分数层融合近2（2026-11-05，零训练验证）

§22/§22.1 的结论是"每年重训没有 alpha，只有防塌方保险"。用户追问"总不能一直同一套权重，
也得吸收新数据"。用磁盘上 8 个 vintage（截止 2015..2022，各 3 seed 融合书）做零训练对比
（`tmp_wf3y_blend.py` / `tmp_wf3y_biannual.py`，产物 `outputs/wf3y_2018/blend_*`、
`biannual_*`）。规则：同一交易日均取"当时可得的最近 K 个 vintage"，各自横截面 z 后等权平均；
vintage 只在其自身测试起点之后进入（因果，无泄漏）。腿同 §22.1（多空 = 多头缓冲100 +
可融券顺延空头10只，净 10bps）。

**2020-2026 合计（3-seed 融合书）**：

| 模式 | 多空年化 | 纯多缓冲100年化 | vs 固定(2015) 多空 bps/周 | t |
| --- | ---: | ---: | ---: | ---: |
| 固定 2015 不动 | 36.3% | 27.4% | — | — |
| 每年最新单模型 | 43.2% | 23.7% | +9.8 | 1.62 |
| 每年重训·融合近2 | 46.7% | 24.7% | +14.5 | 2.36 |
| **双年重训·融合近2** | **48.3%** | 24.7% | **+16.6** | **2.66** |

**逐 seed（多空，相对固定，bps/周）**：

| 模式 | 2020-26 三 seed | 2023-26 三 seed |
| --- | --- | --- |
| 每年最新 | +1.4 / +12.7 / +23.6 | +15.3 / +28.0 / +32.1 |
| 每年·融合近2 | +10.6 / +6.0 / +15.4 | +25.3 / +17.6 / +27.1 |
| **双年·融合近2** | **+12.2 / +9.7 / +16.2** | +24.7 / +19.5 / +25.5 |

**分段**：2020-22 三模式都落后固定（双年 −5.9、每年近2 −8.6、每年最新 −15.3 bps/周）；
2023-26 全部大幅领先（+29.9 ~ +34.4）。增益几乎全在**空头腿**（short_sf 2020-26：
双年 +37.2 / 每年近2 +33.2 / 每年最新 +25.6），多头缓冲腿三模式均在 −4 ~ −6（噪声）。

**判决**：
(a) **"吸收新数据"的正确姿势是分数层融合，不是每年换一套权重再赌它**。双年节奏
（每 2 年训一版、始终融合最近 2 版）收益最高、逐 seed 最稳（9.7~16.2，窄于每年模型的
1.4~23.6）、训练量减半——没有理由再每年重训。
(b) 融合的价值仍是"保险"：2020-22 落后、2023-26 领先，与 §22 "重训只在老模型塌方时
值钱"一致；双年节奏因为更接近固定臂，早期落后更少。
(c) 增益集中在空头腿；多头腿维持单版即可（三种模式差异在噪声内）。
(d) 研究口径警告不变：空头腿未扣借券费（~8%/年），实际券源未验证；扣费后组合约少
4pp/年，排序不变。

**实盘落地（同日）**：`src/quant_mvp/live_score.py` 新增 `score_fused_multi()`
（每个 vintage 内部先按 ens3 融合、再跨 vintage 等权 z 平均），
`scripts/live_pipeline.py` 新增 `--prev-runs`（默认不启用，保持现网行为），
`scripts/reselect_epochs.py` 新增 `--base`。上一版模型按 2 年步长取 2021 截止
（`configs/..._livev2021.yaml`，train_end 940 / valid_end 1096，5 seeds，切分同 t2021），
训练完成后实盘命令变为 `live_pipeline.py --prev-runs <livev2021 五个 run>`。
未在服务器启用，等训练完做本地干跑验证后再决定。

**上线前验证（同日）**：livev2021 五 seed 训完（5 × ~14.5min，`tmp_livev2021_queue.log`），
`tmp_live_blend_check.py` 干跑（只打分，不写状态）：

- 两版同 bar 排序相关 **0.821**；多头 Top-20 重合 15/20，空头 Bottom-10 只重合 **4/10**
  —— 差异集中在空头端，正是回测里增益所在的一腿。
- 融合分与两版各自相关 0.945 / 0.951，尺度正常（n=580, sd≈0.97）。
- 端到端 `live_pipeline.py --prev-runs ...`（临时 state/out 目录）跑通：20 多 + 10 空、
  手数、两融过滤、顺延补位全部正常；与单版本书相比多头换 2/20、空头换 2/10（换手可控）。
- 现网行为不变：不传 `--prev-runs` 时仍走 `score_fused` 原路径。

**上线待办**：把 5 个 livev2021 run 目录（共 352MB，含 8 个 epoch checkpoint）传到
152.136.96.212，cron 的 `live_pipeline.py` 追加 `--prev-runs <5 个路径>`；建议上线后
前 4-8 周同时记录单版本与融合版的书做平行观察，再决定是否只保留融合版。

**多空重叠护栏（2026-11-05，用户追问）**：两条腿共用同一个（融合后）分数向量，多头只在
全市场 Top-`pool_k`(=100) 内持有、空头只取活跃池(q4+q5, 232 只)最差 `short_exit_k`(=30)
名——排名带天然不相交，当日实测多头分数 2.45~5.06 / 空头 −2.50~−1.31（间隔 3.76），
零交集。`live_pipeline.decide_short` 仍加硬护栏：空头候选剔除"当前多头持仓 + 本周多头
BUY/HOLD"，防止将来改参数（如 pool_k 调大）后出现同日多空同票；今日名单未变。
**相邻情形**：同一周"多头掉出 Top-100 → 进入空头前 10 候选"在 2021-2026 的 296 周里
出现 54 次（约每 5-6 周一次），上周排名中位数 13、本周 570-580。抽查 300500.SZ
（2021-06-25）与 300374.SZ（2022-11-25）：不是停牌，是**成交额一周暴增 20 倍/15 倍**
（1.2 亿→24 亿），模型把天量拉升判为要跌 → 分数从第 7 掉到第 579。属真实信号翻转而非
数据缺陷，但这类票执行风险高（借券难、可能买不进卖不出），建议后续加"从多头卖出者
空头冷却一周"规则后再评估。

**分腿口径的更正（2026-11-05 晚）**：用户指出"多头单版本、空头融合"是两套分数，排名带
不相交的前提不再成立。实测即使分腿（多头=当年最新版、空头=融合近2），2023-2026 共
198 周重叠仍为 **0 只-周**（两版排序相关 ~0.82，前 100 名与活跃池最差 30 名相距 ~350 名），
但这是概率极低而非结构保证。处理：
1. **推荐（默认）两腿共用同一套融合分数**——回测 §22.2 的 48.3% 就是这个口径；多头腿
   融合 24.7% 也不低于最新单版 23.7%，拆腿没有收益，还引入重叠风险。
2. 若坚持分腿，护栏已双向：多头持仓不进空头候选（`decide_short(exclude=long_side)`）、
   空头持仓不进多头候选（`decide(exclude=hold['short'])`）；撞上时多头优先、空头顺延。
3. 今日名单两种口径一致（本来零重叠）。

### 22.3 多头增强扫描与多×空全组合矩阵（2026-11-05，零训练）

用户要求"组合一下，看多头怎么更好"。7 种多头模式（固定2015/每年最新/融合近2/融合近3/
双年近2/双年近3/锚定+最新——最后一个是 2015 版与最新版各半）× 6 种空头模式全组合
（`tmp_wf3y_combo_matrix.py`，产物 `outputs/wf3y_2018/combo_matrix.csv`、
`long_enhancements.csv`、`combo_per_seed.csv`），净 10bps，2020-2026。

**矩阵 TOP（融合书，年化/Sharpe/MDD）**：
固定多+双年空 **49.8%/3.0/−9.3%** ＞ 固定多+融合近2 48.3 ＞ 双年多+双年空 48.3 ＞
融合多+双年空 48.2 ＞ 锚定多+双年空 47.8 ＞ … ＞ 融合多+融合空 46.7（现行 live 默认）＞
固定多+固定空 36.3。空头选双年近2 时，多头怎么选只在 46.7~49.8 之间动。

**多头增强三连败**（2020-26）：
- 锚定+最新 23.9% ＜ 固定 27.4%（两头不讨好，丢弃）；
- 配额 16薄+4活（快速实现）年化 5.7~8.5%、MDD −35~−42%，大幅落后——与 §21.5(d)
  "组合堆栈里 global 多头最优"一致，配额不迁移；
- 缓冲 K 扫描：K=100 就是最优（固定 27.4/K100 vs 24.7/K30、22.7/K50、27.3/K150），
  现行部署参数已在最优上。

**逐 seed 仲裁（3 seed × 4 组合，年化）**：
固定多+双年空 38.9/46.7/42.2 vs 融合多+双年空 39.6/44.8/41.2 —— 差 +0.7/−1.9/−1.0，
**符号翻转 = 多头选固定还是融合是噪声**。而双年空对融合空的增益 3/3 seed 为正
（固定多: +0.4/+3.5/+2.2；融合多: +1.1/+1.6/+1.2）。

**判决**：
(a) 多头这条腿**没有找到更好的模式**：锚定融合、配额、缓冲 K、每年最新、融合近3 全部
不胜任；固定 2015 的表面优势（27.4% vs 24.7%）集中在 2021 一年、且逐 seed 翻转，
是运气不是结构。
(b) 多头唯一"免费"的选择就是跟空头共用同一套**双年近2**分数（两腿同源 → 结构上不可能
重叠），48.3%/−12.3%。把多头单拆成 2015 冻结版只多 ~1.5pp 点估计、逐 seed 不稳、
还带回两套分数的重叠风险和"8 年不更新"的操作问题——不值。
(c) 最终推荐与现行 live 默认一致：**两腿同源、双年节奏、融合最近 2 版**。
多头若要真提升，方向不在"怎么组合旧分数"，在信号本身（特征/标签层），那是另一轮实验。

### 22.4 选轮窗拓宽（3 年 → 全窗）：机制确认 + 2026 无泄漏 A/B（2026-11-05）

用户提议："前一轮要融合的版本，可以在新增的验证数据上重新回测选 best，逐年重复"。
**机制确认**：这就是实盘已有的 `reselect_epochs.py` 设计——训练只依赖 train_end，
best±1 选轮可以在"训练结束后全部已标注周"上随时重算（checkpoints 在，纯前向推理）。
已对 livev2021 五 seed 执行（`live_selection.json`，验证窗 2022-01..2026-10 ≈ 4.8 年）。

**选轮窗敏感性**（`tmp_reselect2021_windows.py`，per-epoch 验证分数存
`val_scores_full.parquet` 可复用）：5 seed 中 3 个 argmax 不随窗移动（s43/s45/s46 均
E8）；s44 从 [2,3,4]（3 年窗）→ [1,2,3]（≥4 年窗）；s42 [5,6,7] → [6,7,8]（仅全窗）。

**2026 年段无泄漏 A/B**（评估 2026-01-16..10-16 共 37 周；3 年窗标签 2024 止、
4 年窗标签 2025-12 止均在决策点前可见；全窗含 2026 标签=泄漏，只看方向）：

| 腿 | 3年窗 年化 | 4年窗 年化 | 4年−3年 bps/周 (NW5 t) | 全窗−3年 (含泄漏) |
| --- | ---: | ---: | ---: | ---: |
| 周度再平衡 | −10.8% | −7.3% | +7.3 (**+2.11**, 胜率46%) | +7.9 (+1.16) |
| 缓冲100 | −15.4% | −12.2% | +7.0 (+1.14) | +5.1 |
| 顺延空头 | +146.5% | +141.8% | −4.3 (−0.50) | +18.3 |
| 多空组合 | +50.5% | +51.6% | +1.3 (+0.22) | +11.7 |

**判决**：
(a) 拓宽选轮窗**无害、方向略正**（多头腿 +7bps/周 t=2.11 但胜率<50%，靠少数大周，
脆弱；组合 +1.3 t=0.22 不显著）；37 周样本太小，只能当线索。
(b) 结构性限制：回测书无法无泄漏地测"5 年选轮"（选择窗会盖住打分期），此问题只在
实盘（无测试集）存在，而实盘**已经**用全窗重选——所以不存在"要不要启用"的决策，
只有"对新上线的版本记得跑 reselect"的流程项。
(c) 与 [[walk-forward-design]] 旧证据一致（长窗选择收敛、短窗是随机游走），维持实盘
全窗重选；不把它当作收益来源。
(d) 实盘书变化：全窗重选后多头 19/20 不变（换入 300467.SZ）、空头 10/10 不变——
温和。上线命令不变（`--prev-runs` 会自动读 live_selection.json）。

---

## 23. 策略层基线切换（2026-11-05）：双年双版融合 + 缓冲多头 + 顺延空头

用户拍板，把 §22 的全部结论固化成**策略层基线**（规则写在
[baseline_monopen.md](baseline_monopen.md) 的"组合策略基线"一节，本节只记切换理由与
部署缺口）。模型层基线（单模型配方与对照纪律）不变，两套基线分开引用。

**规则**：分数 = 最新版 + 上一版等权融合（各 5 seed × best±1，先各自横截面 z 再平均）；
版本双年节奏；多头 Top-20 缓冲 K=100；空头 = 活跃池 q4+q5 最差 10 只 + 两融名单过滤 +
顺延补位 + 出场圈 bottom-30；两腿各 50% 名义、共用同一份融合分数。

**读数**（§22.2，2020-26）：多空 48.3% / Sharpe 3.0 / MDD −12.3%；固定 2015 版 36.3%；
每年重训单模型 43.2%；逐 seed 39.6/46.0/40.6。增益在空头腿；多头七模式打平（§22.3）。

> **⚠ 2026-11-08 勘误（§26.11 空头记账修复的连带影响）**：上面这一行是
> `skipfill_short.py` 修复**之前**的读数，绝对收益虚高，**作废**。用修后函数重跑
> `tmp_wf3y_biannual.py`（旧产物备份在 `outputs/overnight_20261108/biannual_*_before_fix.csv`）：
> 双年·融合近 2 多空年化 **48.3% → 33.2%**，固定 2015 版 36.3%→23.2%、
> 每年最新 43.2%→28.5%、每年·融合近 2 46.7%→32.1%；相对固定的周配对
> +16.6 → **+15.3 bps/周（t 2.72，旧 3.02）**，逐 seed +12.2/+7.8/+16.0 全正。
> **排序、显著性与「增益全在空头腿、多头打平」的结论都不变**，只是绝对数字缩水。
> 本节 Sharpe 3.0 / MDD −12.3% 属同一批修前产物，未单独重算，不要引用。
> 当前真实部署两版（r2021+r2023）修后读数见
> `outputs/overnight_20261108/z18_deploy_yearbook.csv`：234 周多空 35.5%/2.42/−10.6%。

**与 §21.8 的关系**：§21.8 冻结的是**执行层**（多头缓冲 100、空头顺延、sizing、两融名单），
本节在其上增加**版本层**（双年 + 融合近2）。执行层规则不变。

**部署缺口（截至本节）**：服务器 `weekly_qq.sh` 部署的是单版本
`abl2000_base_r2023`（5 seed，ak2000 缓存，train_end 1243 / valid_end 1391），
**缺"上一版"**。本地在训 `configs/abl2000_base_r2021.yaml`（train_end 1139 = 训练止于
2021-10，valid_end 1391 = 验证 2021-11..2026-08，2 年步长、5 年验证窗）× 5 seed
（`tmp_base_r2021_queue.py`）。训完需对每个 run 跑
`reselect_epochs.py --base <run> --valid-end 1391`，再按
`docs/live_deployment.md` §6 上线。

**为什么是 r2021 而不是更新的 r2025**：§22 证明同配方新鲜度梯度不存在（2013→2021 全打平），
但选轮窗长度有影响（长窗收敛、52 周是随机游走，§15/§22.4）。r2021 给上一版一个 5 年
验证窗、与新版本正好 2 年步长，与已验证的 livev2021+livev2023 结构完全同构；
r2025 的验证窗只有 1 年、选轮不稳。若将来要更新最新版，按双年节奏训练 r2025 并把
r2023 降为上一版。

**文档改动**：README 重写为 agent 工作手册（目录地图 / 命令 / 写经验的四种情形 / 服务器入口）；
实盘操作性细节移到 `docs/live_deployment.md`。

**§23 部署进展（2026-11-05 深夜）**：
- r2021 五 seed 训完；用户指示"E8 是 best 的续到 12"——s43/s44（argmax=E8）经
  `continue_training.py` 续到 12 轮：s43 峰值仍 E8（E9-E12 全低）、**s44 峰值移到 E9
  （1.045>E8 1.032）**，延长有效。随后为 vintage 内配置一致（融合打分的同谱系校验要求
  各 seed 除 seed 外配置全同），s42/s45/s46 也续到 12。
- **新坑①**：`continue_training.py` 更新 training_metrics.csv 但**不回写 run 的
  config.yaml epochs**（快照仍 8），下游 reselect 按配置读 n_epochs → live_selection
  漏掉 E9-E12。已修：continue_training 现在显式回写 epochs；本次手工修正两份 config。
- **新坑②**：服务器 `weekly_qq.sh` 一直是 **CRLF 行尾**（Windows 生成后 scp），bash 在
  Linux 下 `bash -n` 直接报错——而 2026-11-08 才是第一次真实 cron，提前一天暴露。已转
  LF 重传，服务器全量扫描无其他 CRLF 脚本。教训：**Windows 侧写 bash 脚本必须显式
  newline='\n'，scp 后必须 bash -n**。
- r2021 选轮（全窗 2021-11..2026-08，12 轮）：s42 E7 [6,7,8] / s43 E8 [7,8,9] /
  s44 E9 [8,9,10] / s45 E4 [3,4,5] / s46 E2 [1,2,3]。
- 打包（仅权重+config+selection+指标，369MB）→ scp → 服务器 md5 一致 → 解压；
  服务器侧 sed 修 universe_path/market_path → data/live_580_fri_ak2000/。
- weekly_qq.sh 已加 `--prev-runs`（5 个 r2021）；live_pipeline.py + live_score.py
  （score_fused_multi）已同步服务器，python 语法校验通过。
- 状态：**融合书服务器端到端干跑尚未通过**（第一轮被同谱系校验拦下=epochs 不一致，
  续齐 12 轮后待重跑）；通过前周日 cron 行为不变（脚本已带 --prev-runs，若打分会失败——
  干跑必须先绿）。
- QQ 续训提醒已排：2028-11-04（周六）08:00 一次性自动化，经 openclaw 推送。

**§23 部署完成（2026-11-06 凌晨）**：
- r2021 五 seed 统一 12 epoch（s42/s45/s46 也续训，**s42 峰值 E7→E10**、s44 E8→E9，
  续训收益三次兑现）；最终选轮 [9,10,11]/[7,8,9]/[8,9,10]/[3,4,5]/[1,2,3]。
- **服务器融合端到端干跑通过**（--now 2026-11-05，20多+10空+sizing 正常，产物 /tmp 仅测试）。
  weekly_qq.sh 带 --prev-runs，2026-11-08 周日 08:00 = 第一次真实融合书。
- **新坑③**：服务器 raw_ak2000 是后复权价（000001 收盘 1792 级别），书里的 price 是真实价
  ——日报初版把两者相除算出 +1160% 的荒谬收益。修正：入场价/现价都从同一 hfq 库取
  （比值即真实收益），显示层只报百分比。
- **日报管线**：`scripts/daily_report.py`（cron 12:00/19:00）——每次先
  `update_akshare_data.py --now <目标日> --skip-fin` 增量刷新股票日线（此前只有周更，
  日报没数据可算），再算建仓以来组合/分腿收益、三大指数（上证/沪深300/中证1000，本地
  缓存 data/indices/）相对超额、估算权益；晚间槽有新鲜度门（个股日线没出当日就发一行
  跳过说明）；state 仍是 2026-10-30 测试书时 suppress 发送（防测试数字污染），首个真实
  日报 = 2026-11-09 周一中午。
- **QQ 只读订阅通道**：`scripts/qq_broadcast.py`（list/add/remove/send），名单
  outputs/qq_subscribers.json；日报与周度书（qq_send_book 加了换手摘要）都会推 owner +
  全部订阅者；订阅者只有输出没有输入（仓库侧从不读他们的消息）。
- **续训提醒**：zcode 自动化已删，改服务器 cron `0 8 4 11 *` +
  `scripts/retrain_reminder.sh`（marker outputs/.last_vintage_train=2026-11-05，
  距上次 <690 天静默退出，即 2028-11-04 周六 08:00 首次触发）。

## 24. 过夜搜索：跨配方分数融合 + mamba2 架构臂（2026-11-06）：无臂过预注册主门，canonical 不动

预注册文件 `docs/overnight_20261106_prereg.md`（**所有读数之前冻结**：臂定义、主门 =
纯多 Top-20 逐周超额 paired NW5 t≥2、次判据、禁调权/禁重滚、测量仪器 = compare_app
配对与 harness）。动机：§22.2 的融合只在"同配方不同 vintage"上验证过；跨配方
（特征集/训练起点/价格源/架构）等权 z 融合在 ak2000 上从未试过，而 fin_npgr/fin_ocfy
的条件增量 IC（t=6.82/2.25）提示 fin2 模型携带 base 没有的信息。

**臂与读数（公共窗 2021-01-08..2026-10-09，283 周，净 10bps，`merge_seed_runs.py` 冻结惯例）**：

| 臂 | 成分 | RankIC | 净年化 | Sharpe | MDD | 超额 bps/周 | vs canonical 配对 | 判决 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| canonical | base30 3seed | 0.0835 | 27.31% | 1.011 | −28.97% | 35.2 (3.62) | — | 基线 |
| F1 | +fin2(32f) | 0.0842 | 23.55% | 0.907 | −28.52% | 29.3 | −5.9 (t=−1.66) | KILL |
| F2 | +ak2004(2004 起训) | **0.0864** | 27.56% | 1.015 | −27.66% | 35.6 | +0.4 (t=0.11) | 平（RIC t=3.52 不变现） |
| F3 | +fin2+ak2004 | 0.0861 | 23.71% | 0.909 | −32.18% | 29.7 | −5.5 (t=−1.38) | KILL |
| F5 | +yahoo 源 attnenc | 0.0851 | 25.93% | 0.998 | −30.06% | 32.6 | −2.6 (t=−0.48) | 平偏负 |
| F4 | +mamba2_ens3 | 0.0814 | 24.12% | 0.925 | −31.27% | 30.1 | vs s42 +2.4 (t=0.58) | KILL |
| F6 | +ak2004+mamba2 | 0.0846 | 26.28% | 0.985 | −28.07% | 33.6 | vs s42 +5.9 (t=1.25) | 未过门 |
| T1 | mamba2 单臂（仅改 temporal_encoder，seed42） | 0.0752 | 21.92% | 0.857 | −30.64% | 26.7 (2.67) | vs s42 −1.0 (t=−0.18) | 架构无差异 |

**判决**：
(a) **无一过主门**。F2 是唯一"书不降"的融合，且 RankIC 显著抬升（+0.003，t=3.52）——
跨训练窗融合产生的是真实的排名信息增量，但 Top-20 账面完全吃不到：**边际信息在截面
中部，书只吃尾部**。这是 §7-A.2"IC 与 P&L 解耦"迄今最干净的一次演示。
(b) **弱父本拖累规律**：F1/F3/F4/F5/F6 全部命中——任何书强度低于 base 的父本拿到
≥1/3 权重，融合书即低于 base（−2.6~−5.9bps/周）。等权融合不是免费增益；只有两个
父本账面强度相当时才不伤（与 §18.3"3seed z 融合是口径选择"同族）。
(c) **架构轴在 ak2000 上正式关闭**：mamba2 vs attn（同 seed 同配方同数据）书差
−1.0bps（t=−0.18）、RankIC −0.0043（t=−1.58）。旧数据上 attn≥mamba 以"无差异"
在新数据复现；编码器家族不是瓶颈（再证 §14）。
(d) **F2 记"稳定性候选"（不采纳）**：满足预注册条款（Sharpe 1.015≥基线−0.02、
MDD 改善 1.3pp、DSR20=1.0、bootstrap Sharpe CI 下界 1.06 vs 0.90、head_apct 持平
0.230 vs 0.231）；但逐年超额差正负混杂（2025 −9.1bps/周），且两书 CSCV 选择
6325:6545 近对半（两书统计不可分辨；2 书场景下 PBO 0.96 数值本身无解释力）。
书已入库 `outputs/mf2_base_ak04`，作为零训练备胎资产保留。
(e) **跳过并记录理由**（预注册内）：2 周期标签臂（缓冲 K 已收割慢信号换手红利，且
需动 open_open 账务口径）、新特征 incIC 探针（§18.2→§19 已两次证明探针过≠书好）、
分桶配额书（§21.5 完整判决）、融合加权（等权冻结，调权=测试窗调参）。

**方法侧**：训练臂走 `run_monopen_arm.py`（派生配置 from `configs/abl2000_base.yaml`，
one-change 已 diff 核对）；全部配对读数用 compare_app 冻结实现；GPU 严格串行（1 臂
~55min，8 epochs × ~390s，4060 笔记本）。

**§23 节拍修订（2026-11-06 上午，用户指示）**：
- akshare 日线每天只出一次（收盘清算后约 17:00-19:00），中午 12:00 槽注定只能拿昨日
  数据 → **取消中午日报，每天只发 19:00 一次**（新鲜度门保留：当日 bar 未出则发一行
  跳过说明）。
- **周度推理与下周书推送从周日 08:00 改到周六 08:00**（周五日线周五晚间已出，周六早
  必然齐；假日周五会在覆盖门告警，与原周日节拍同一弱点）。cron 现：`0 8 * * 6` 周书、
  `0 19 * * *` 日报、`0 8 4 11 *` 续训提醒。
- 【波动最大】改为【多头排序】+【空头排序】：各腿全部持仓按对腿贡献从大到小全列
  （空头显示的是贡献 = -个股涨幅，消息里注明"正=空头赚钱"），不再是 4 只摘要。

**§23 首个融合书投运（2026-11-06 上午，用户指令）**：用当前 baseline（r2023+r2021 双版
等权融合）以 10-30 锚点正式重建周度书并写入生产（outputs/live_base30 + live_state_base30，
替换旧的单版本测试书；书内 vintages=[(0.5,5),(0.5,5)]，capital 50万，leg_notional 242,500/腿）。
日报拦截已撤——10-30 书成为正式跟踪对象，当天手动发送 11-05 日报成功（owner，"all OK"）；
19:00 起自动发送。明日（周六 08:00）cron 出 11-06 锚点的新书（本周数据→下周执行）。
**融合权重口径确认**：版本间 0.5/0.5；版内 5 seed 等权；seed 内 best±1 三轮等权；
组合两腿各 ~48.5% 名义（扣 3% 现金预留与保证金），多头每只 5%、空头每只 10%。

**§23 日报版式定稿（2026-11-06，用户反馈）**：①三大指数**逐行对比**（上证/沪深300/中证1000
各自的超额），不再只挑最强的一个比；标题区即"组合本周 vs 三指数超额 + 最强指数"；
②加了【本周】累计（周五收盘为基准，持仓与指数同口径）；③股票代码全部换成**中文名**；
④排版改为"重点先行"：标题区=本周结果 → 账户 → 两腿 → 大盘（建仓以来/当日）→ 多空全排序
（紧凑空格分隔、一位小数、名字截 5 字）；不再罗列代码与冗余括注。当日 11-05 报告已手动
推送成功。
- 已知小瑕疵：`--slot manual` 在盘中跑会显示"当日数据未出"（19:00 槽正常）；指数缓存
  首跑需 akshare 取数，失败则该指数整行省略而非报错。

## 25. 市场择时叠加层：预测下周 580 大盘调多空权重（2026-11-06，零训练）

**问题**：在 §21.8/§23 的 50/50 多空基线上，按下周 580 等权大盘预测在
w_L=1/2+δ、w_S=1/2−δ 之间倾斜，δ 限制在合理带宽。先推导再回测。

**推导**：c=(L+S)/2，d=L−S=βm+u；β=2.34(val)/2.28(test)，R²=0.89/0.83，
σ_u=18.8%/23.2%。均值-方差最优 δ*=βμ/[γ(β²σ_m²+σ_u²)]，γ=μ_c/σ_c²。
代入 val：γ=26.7，κ=δ*/μ=14.4（每单位周收益）；50% 风险预算给
δ_max=0.09–0.11 → 取 δ_max=0.10（多头 40–60%，空头 60–40%，净 beta ±0.23）。
成本 2×10bps×|Δδ|；break-even 周 IC=2.4%(val)/1.1%(test)。

**预测**：用模型已有但门冻结的 6 个市场特征（ret1/4/12, vol20, breadth,
activity），rolling 260w ridge，13 周重估，严格 lag-2（label 需下周一开盘）。
OOS IC：val −0.061（hit 43.2%），test −0.029（hit 46.3%）；R² 均负。
156/260/520w、α=1..1000、expanding 全部 val 负、test ≈0。

**账本**（δ_max=0.10，κ=10，20bps 换手成本）：
val：31.6%→29.5% ann，Sharpe 2.74→2.48，diff −3.08bps/wk（t=−1.34）；
test：32.4%→32.3%，Sharpe 2.30→2.20，diff −0.02bps/wk（t=−0.01）。
逐年 diff：2018 −3.4%、2019 −1.2%、2020 −2.0%、2021 +0.3%、2022 +0.9%、
2023 +0.9%、2024 −3.6%、2025 +0.7%、2026 −0.2%；4/9 年正，累计 9.08x→8.58x。
2024 是最大失误：信号全年偏多（δ=+0.027），大盘 −5.7%，timing −4.3bps/wk。

**§23 部署基线复算（blend2 = 双年融合近2 + 缓冲多100 + 顺延空10，2020–2026，
333 周）**：β=2.21，R²=0.815，σ_u=23.4%/yr；同一信号/κ=10/δ_max=0.10：
46.8%→46.0% ann，Sharpe 2.96→2.81，MDD −14.6%→−15.6%，diff −0.95bps/wk
（t=−0.54）；逐年 diff：2020 −2.2%、2021 −0.2%、2022 +0.8%、2023 +1.8%、
2024 −5.4%、2025 +2.4%、2026 −2.3%（4/7 正，2024 一年吃掉全部）；累计
11.69x→11.28x。MV κ=17.5（比 stack 更高），δ_max_risk50=0.123。

**不 z-score、直接平均原始分数（2026-11-06 追加）**：`predictions.parquet` 是
ensemble 的截面 z 输出（均值 0），但逐 epoch 原始分数确有非零水平（0.018–0.027，
随 epoch/seed 变）。用 2018 截止的同一模型：val 2018–2021 原始均值（3 seed × 8 epoch
平均，52 周时序 z）与下周大盘相关 +0.17~+0.22；test 2021–2026 为 −0.11~−0.15。
动量规则 val +5.7bps/wk、test −6.5bps/wk；反向规则 val −8.2、test +4.3
（t=1.23，2024 一年 +16.3%）。机制：原始均值与**本周**大盘负相关（val −0.10 /
test −0.18），它是对当前市场的滞后反应，不是前瞻预测；下周符号取决于市场自相关
（val AR1 −0.06 → 反转，test +0.03 → 延续）。原始分数水平还与截面 score std
高相关（0.68–0.75），本质是分散度/尺度代理。判决不变：KILL。

**多空分数绝对值对比（2026-11-06 追加）**：`asym = mean(top20) + mean(bottom20)`
（bottom 为负，故 >0 表示多头尾部更极端）。asym 与下周大盘无关（val −0.05 /
test +0.04），但与下周组合收益负相关：Q5 vs 其余 val 0.22 vs 0.62%/wk
（t=−1.65）、test −0.28 vs 0.77%/wk（t=−3.76）；用 val Q80 阈值（0.835）
固定外推 test：off 0.14 vs on 0.75%/wk（t=−2.62），blend2 off 0.62 vs on
0.89（−0.27）；逐年 test 5/6 为负（2021 −0.64、2023 −0.47、2024 −1.17、
2025 −0.52、2026 −0.42，2022 +0.01）。但把它当 risk-off（高 asym 周仓位
减半）不改善 Sharpe：val 2.74→2.57、test 2.30→2.40、blend2 3.12→2.96，
成本 1.6–1.7%/yr；它是回撤/风险刻度，不是 alpha。中心化偏移对 rank-based
top-K/bottom-K 无影响（常数平移不改变排序），所以“调中心化”没有杠杆；
唯一可用的形式是总仓位 throttle。

**看起来有效的陷阱**：40 周趋势规则 test +4.4bps/wk（t=1.03），但 val −7.8bps/wk
（2018–2020 全负），且 test 正收益集中在 2024–2025，2021–2023 全负 → 符号跨窗翻转。

**上限**：完美预测（同样 ±0.10 带宽）val/test 69–72% ann、Sharpe 4.0–4.8，
说明瓶颈完全在预测，不在带宽或成本。

**判决：KILL。** 基线维持 50/50；不接择时层。若未来要做，只能当 risk overlay
（极端状态降净敞口）并先纸面跟踪；需要估值/资金流/宏观等新数据源，现有 6 个价量
特征不够。脚本 `scripts/market_timing_overlay.py`，产物 `outputs/market_timing_overlay/`。

**§23 日报改图版（2026-11-06）**：用户要求"发一张图，像精良展示网页"。实现：
`scripts/render_dashboard.py` 生成 760px 宽（2x DPI=1520px）深色卡片 HTML → playwright/
chromium 全页截图 → QQ 发图。版式：标题 → 三 KPI（今日/本周/建仓以来，百分比+金额）→
三指数卡（指数与超额各一行，日/周/建仓三列）→ 净值走势（组合 vs 三指数，建仓日归一）→
两腿 chip → 两腿走势（多/空/组合）→ 多头 20 只横向条形（贡献降序）→ 空头 10 只条形 →
页脚（权益/本金/现金/口径声明）。
- 服务器环境：装了 playwright + chromium headless shell + mesa-libgbm + alsa-lib 等依赖 +
  noto CJK 字体（45 个中文字体，中文正常渲染）。
- **新坑⑥**：openclaw `--media` 走的是"bot 实例"路径，报 `Bot "default" not running`；
  文本却能发。改走 QQ 官方 API 直连（`scripts/qq_media.py`：getAppAccessToken →
  `/v2/users/{openid}/files` → `/messages` msg_type=7）。**再一个坑**：富媒体上传必须
  `file_type=1 + file_data(base64)`，用 multipart `file_image` 会报 40093006。
  `qq_broadcast.send_media` 已改为"直连优先、openclaw 兜底"。
- 版式迭代修了三处：两张曲线图重复（建仓日=本周起点）→ 第二张改为两腿走势；
  Y 轴刻度过疏（原 span/4 只出两个刻度）→ span/6 + 1/2/2.5/5 取整；空头负值标签与
  名字重叠 → 负值标签统一画在零线右侧。

**§23 虚拟盘（paper track）界定与回放（2026-11-06）**：用户问"选轮窗之后这段能不能当虚拟盘"。
**可以，且边界干净**：两个版本权重分别只训到 2021-10 / 2023-10；选轮窗止于 2026-08-28。
因此 **2026-09-04 起的周全部是"训练外 + 选轮外"**，可作伪样本外回放。
- **警告（二选一）**：若把选轮窗推到 2026-09-25（N-5），这段前 3 周就被选轮用过，虚拟盘失真。
  **要虚拟盘就不要扩选轮窗**；要更长选轮窗就放弃这 3 周的虚拟盘身份。
- 回放实现 `scripts/build_paper_track.py`：按 live 口径（每个 run best±1 z 平均 → 版内 5 seed
  等权 → 版间 0.5/0.5）重算分数，跑 baseline 书（多头缓冲100 + 顺延空头10），净 10bps。
- 读数（2026-09-04..10-09 出场，6 周，**注意只有 6 周**，epoch_scores 只覆盖到 10-16）：
  多空组合 +3.78%（年化 38.0%、Sharpe 2.29、MDD −2.65%）；多头缓冲 −4.81%；顺延空头 +12.11%。
  逐周：+1.76 / −0.98 / +1.85 / +2.55 / −2.65 / +1.30（%）。
- 性质声明：**这是事后回放，不是实盘日志**——没有事前冻结的书，样本仅 6 周，
  不能当作"已验证的实盘业绩"。真实跟踪从 2026-11-02 起（首个真实持仓周）。

**§23 虚拟盘并入正式跟踪（2026-11-06，用户指示）**：把 2026-09-04 起的 6 周虚拟盘当作
正常建仓处理——日报"建仓以来"= 虚拟盘复利 × 实盘段，entry 改为 09-04（今日第 62 天）。
读数：建仓以来 **+3.45%**（权益 508,375），同期 上证 −6.1% / 沪深300 −9.6% /
中证1000 −11.4%，超额 +5.8/+9.2/+11.1；多头腿 +1.03%、空头腿 +4.87%。
- 修了三个 bug：①payload 的 since 仍取实盘段（−0.32%）与金额（+8,375）矛盾；
  ②虚拟盘首周收益被"归一化到首点"吃掉（少算 +1.76%）；③指数基准仍用 10-30 而非 09-04。
- 周报文案改纯名单：`日期 / 多 N / 1. 名称 代码 X手 / 空 N / ...`，去掉资金、换手、
  借券费提示与模型声明（用户要求"不需要额外说明"）。

**§23 日报三处修正（2026-11-06 下午）**：
1. **本周日级可视化**：折线图在"本周"起点加蓝色底纹 + 虚线分界 + 每点标记 + 角标"本周（日级）"。
   原因：本周只有 3 个日级点，在 2 个月横轴上肉眼不可辨。
2. **个股条形图改为当日涨跌**（原来用"自上次再平衡以来"却标"建仓以来"，与 KPI 的 09-04
   基准不一致）：标题改「多头个股 · 今日」/「空头个股 · 今日」，按今日涨跌排序；payload 另存
   `long_bars_since` 备用。
3. 用户问"原来显示的资金/换手/借券费/模型声明是什么"——按旧模板重渲染存档
   （`tmp_old_format.py`）：【资金】账户/多头/融券市值/保证金(按个股表均值1.00)/余现金/
   维持担保 208%；【提示】借券费≈￥370/周、手数按周五收盘价、改金额口令；【换手】各类
   动作计数+名单；模型声明一行。现版本按用户要求全部删除（如需恢复"维持担保"可用）。

**§23 周报格式定稿（2026-11-06）**：保留【资金】行；换手改为"逐票手数变化"——
`14手 (+14)` 表示新建仓（无上周持仓时）、`(-5)` 减仓/`(+3)` 加仓、`(+0)` 不变；
另有"已卖出 N / 已平空 N"段列出本周清掉的票 `(-N手)`。`qq_send_book.py --prev-book`
接收上周书，`weekly_qq.sh` 自动取倒数第二份 live_book 作对比基准（首次运行无对比→全部 +N）。
**再踩 CRLF 坑**：Windows 侧 `Path.write_text` 写出 CRLF，服务器 `bash -n` 直接报
`syntax error near unexpected token }`；必须 `open(..., newline='\n')` 写、并 scp 后
`bash -n` 验证。此坑已第二次发生（首次在 weekly_qq.sh 主脚本）。

**§23 虚拟盘→实盘的书级链式承接（2026-11-06，用户指出）**：之前虚拟盘只留了收益曲线，
没有每周的书，导致 10-30 的书没有"上周持仓"可比、换手显示全为新建。补齐：
1. `scripts/build_paper_books.py`：用 `paper_track/paper_predictions.parquet` 的分数，
   按 live 同一套规则（`live_pipeline.decide` / `decide_short`，多头缓冲20/100、空头顺延
   10/30）逐周重放 09-04..10-16，持仓链式承接，并用 `quant_mvp.sizing.apply_sizing`
   （与实盘同一路径）算手数 → `outputs/paper_books/live_book_<date>.json` +
   `state_last_paper.json`。
2. 以 `state_last_paper.json` 作为状态种子重建 10-30 的书 → 得到真实买卖与手数变化：
   多头 20 只（如 汉宇集团 14手(-1)、西部牧业 13手(+13)）、已卖出 13 只、空头 10 只。
3. 把 10-16 的书复制进 `outputs/live_base30/`，使 `weekly_qq.sh` 的"倒数第二份书"逻辑
   在 11-06 那一周能自动找到上周（之后每周自动承接，无需人工介入）。
4. 0 手（资金不足，如高价股买不到 1 手）不再列进名单，改为一行"（N 只资金不足未计入）"。
5. **教训**：状态（state）是一条链——虚拟盘、实盘、日报盈亏必须用同一份 state 与同一套
   sizing 口径，否则"持仓重合度"和手数变化会看似异常（本次虚拟盘与旧状态仅重合 8/20）。

**§23 资金不足的处置：顺延补位（2026-11-06 定稿）**：高价股（如贵州茅台，1 手≈15 万 >
单票预算 1.2 万）在 50 万账户里买不到 1 手。**策略：跳过并顺延下一个候选**，而不是把
剩余资金均摊到已有名（后者会让单票权重变 12%/13%，短腿集中度上升）。实现：
`live_pipeline` 在 sizing 后检测 lots==0，从持仓剔除、加入本周 exclude、重新 decide/
decide_short 并重新 sizing，最多迭代 8 次直到无 0 手。实测：茅台被顺延为万里扬 37 手，
空头仍 10 只、无 0 手。周报文案"已卖出/已平空"→"卖出/平空"（这是建议不是成交记录）。
- 顺带修：重构时误删 `out_dir` 定义导致写文件 NameError，已补回。

**§23 账户净值化 + 茅台来源澄清（2026-11-06）**：
1. **茅台不是凭空出现**：它在 **2026-10-16 那一周**的分数从 −0.01（全市场第 241）塌到
   −1.43（第 547），当场进入空头（活跃池最差圈）。10-30 只是"继续持有"（空头缓冲=跌出
   活跃池 bottom-30 才平）。之前消息里没有它，是因为旧书链断了、10-16 的书不存在；补链后
   自然继承。**多空都有缓冲**（多头持到跌出 Top-100、空头持到跌出 bottom-30），所以上周
   选中的票本周延续，不是每周重选。
2. **账户随净值变化**（此前一直按 50 万固定）：state 增加 `equity` 字段；每次运行用
   `mark_to_market` 前后的腿价值比得到期间增长，按 50/50 加权复合到 equity；
   首次无 equity 时用 名义本金 × 虚拟盘累计（500,000 × 1.0378 = **518,923**）。
   `apply_sizing(..., capital=equity)` 覆盖固定本金，保证金/维持担保随之重算
   （本次：多头 244,265、融券市值 245,568、维持担保 206%）。日报优先读 state.equity。
3. 顺带修：`apply_sizing` 的 `capital` 关键字参数此前没真正加到签名上（第一次改动只插了
   函数体），导致 `TypeError` 被静默吞掉、书里没有 sizing 段。

**§23 买不起的票在"选股时"就跳过 + 全链重算（2026-11-06，用户指出）**：此前的顺延发生在
sizing 之后（选完→装不下→换下一个），逻辑等价，但**历史 7 周的书是按旧逻辑生成的**，
留下 0 手名（茅台）与脏状态。修正：
1. `build_paper_books.py` 改为**选股-定权-算手数一体化迭代**：decide → apply_sizing（按当周
   equity）→ 出现 0 手则剔除并 back-fill → 重算，直到干净；每周净值按 0.5×多腿 + 0.5×空腿
   复合（500,000 → 10-16 **521,546**）。
2. 重算后 10-16 当场把茅台跳过（1 手 15 万 > 单票预算），空头名单从源头不再出现它；
   10-30 书从干净状态重建（equity 520,801；多头 245,818 / 融券 245,568 / 维持担保 207%）。
3. `outputs/paper_track/paper_curve.csv` 用新链周收益重写（6 周，末周无标签不计）。
4. 面板口径：`state.equity` 仅在**周度换仓**刷新；日内显示用持仓 mark-to-market
   （建仓以来 +5.17%）。两者在换仓瞬间一致、周中差当周涨跌，不是 bug。
   本金固定 500,000（live_sizing.json），权益 = 本金 × (1+建仓以来收益) = 525,873。

**§23 端到端可复现重放（2026-11-06，用户要求"同一套逻辑从建仓跑到今天，逐周正确"）**：
新增 `scripts/replay_chain.py`——把 9 月以来的每周融合分数（`paper_predictions.parquet`
+ 每周 `live_base30/scores_<date>.parquet`）按**同一份实现**（decide → apply_sizing(当周
equity) → 0 手剔除 back-fill → 迭代）重放，逐周输出书、周收益、净值。
- 线上管线现在每周末额外保存 `scores_<anchor>.parquet`（580 行），保证事后可重放。
- **验证通过**：`replay_chain.py --verify` 用重放结果与线上 `live_book_2026-10-30.json`
  逐项比对 `(side, symbol, lots)` → **完全一致**，说明"虚拟盘 + 实盘"是同一条逻辑链。
- 重放净值：500,000 →(09-04..10-09) 521,546；周收益逐周落 `outputs/replay/replay_curve.csv`；
  末尾 10-16 / 10-30 两周因无前向标签不计收益（净值不变）。
- 10-16 的旧书副本（before fix）已用重放版替换，周报的换手基准因此也是干净的。
- 面板两腿走势改用与主图相同的粒度（上周以前周级、本周日级 + 蓝色本周带）。

**§23 修正"平空 14"（2026-11-06）**：`qq_send_book` 的换手对比把 prev book 的**多空两侧
混在一张表**里，导致"卖出/平空"的清单包含了另一侧的名；空头最多 10 只却显示平空 14。
改为按 side 分别建 prev_lots / 名称表。修正后：卖出 7、平空 7（均 ≤ 各自腿的持仓数）。

**§23 资金口径（2026-11-06 定稿）**：
- **权益/今日/本周/建仓收益**：每日用最新收盘 mark-to-market，实时变。
- **余现金**：换仓时确定，周内不变（本来就该如此）。
- **保证金 / 维持担保**：改为此前只有换仓快照 → 现在**每日按当前市值重算**
  （保证金 = 融券市值 × 逐股比例均值；维持担保 = (余现金+多头市值+融券市值)/融券市值）。
- **坑**：市值一度用后复权价（hfq）算，虚高 3~4 倍（多头 84.6 万 vs 实际 26.3 万）；
  正确做法 = 书里的真实价 × 区间 hfq 比值。修后多头 262,723 / 融券 262,318 /
  维持担保 206.7%，与换仓快照 207% 一致。

**§23 只发不收的"出口账号"（2026-11-06，用户澄清）**：用户要的不是 bot↔bot 互发（QQ 禁止），
而是**把别的机器人凭据接进来当只发不收的出口**。实现 `scripts/qq_channels.py`：
`outputs/qq_channels.json`（chmod 600）登记多套 AppID/Secret；发送时按订阅者所属
`account` 调对应凭据的官方 API（getAppAccessToken → /v2/users|groups/{id}/files|messages）。
**只发不收的保证**：我们从不订阅该机器人的事件流（不接入 openclaw channel），因此物理上
收不到任何消息。`qq_media.send_image(..., account=)`、`qq_broadcast add --account` 已支持
按订阅者路由；主账号仍从 openclaw.json 自动读取。
**仍缺**：①朋友机器人的 clientSecret（需入册）；②**该机器人名下**的 openid——QQ 的 openid
按机器人隔离，必须是给他的机器人发过消息的用户/群，我们这边的 openid 不能复用。

**§23 openclaw 多账号不可行（2026-11-06 实测）**：用户提议"把朋友的机器人正常挂进 agent，
收到消息过滤掉、只用于发送"。实测 openclaw 2026.10.9 的 qqbot 插件**不支持 accounts 多账号**：
在 `channels.qqbot.accounts` 下加账号后配置校验直接报
`channels.qqbot.accounts must not be valid` + 各账号缺 `allowFrom`，gateway 启动失败、
消息发送报 `OpenClaw config is invalid`。已回滚到备份（`openclaw.json.bak-before-friend`），
老仙女恢复（send: sent）。
**结论**：多机器人只能走我们自己的出口凭据（`scripts/qq_channels.py`，不经 openclaw，
不订阅事件 → 物理只发不收）。朋友的机器人凭据已登记且 token 验证通过
（appId 1906312545），**只缺该机器人名下的 openid**（QQ 的 openid 按机器人隔离）。

**§23 订阅推送内容错乱的根因（2026-11-06）**：订阅者收到的是**旧数据**的日报。追查：
①`data/sw_file_20/raw_ak2000` 被一条 `update_akshare_data.py --now 2026-10-30` 的调用
**截断回 10-30**（该脚本按 --now 导出，传入过去日期会裁掉之后的 bar）；
②随后生成的 `dashboard_2026-10-30.png`（12:38）被发给了订阅者，画面是旧口径（未并入虚拟盘）。
修复：重新 `--now 2026-11-06` 刷新到 11-05；`daily_report` 增加"只保留当日 dashboard 图"的
清理；订阅者与主人现在收**同一张图 + 同一句文字**（send_media 一次生成、多目标分发）。
**纪律**：`update_akshare_data.py --now` 不得传过去日期（会截断存储）；日报补发不要指定历史锚点。

**§23 订阅者消息自动屏蔽（2026-11-06）**：插件 `access-control.ts` 的准入逻辑——`dmPolicy`
四档（disabled/open/allowlist/pairing），`allowlist` 时按 **senderId(openid)** 匹配，
未命中直接 `ctx.stop('access:policy_not_allowlisted')`，消息不进 agent。配置改为：
`dmPolicy=allowlist`、`allowFrom=[主人 openid]`、`groupPolicy=disabled`（群消息全丢）。
效果：订阅者发什么都不响应、不消耗模型、不留会话；我们仍可主动推送给他们（发送侧不受影响）。
备份 `openclaw.json.bak-allowlist`。**维护**：换号/加主人需同步改 allowFrom。

**§23 订阅全自动（2026-11-06）**：`scripts/auto_subscribe.py`（cron `*/5 * * * *`）——
每 5 分钟扫 gateway 日志里的 `[access] blocked ... from <openid>` 与 known-users，
把未订阅的新 openid 自动加入名单、给他推**最新一份日报图 + 当日文字**作为测试、
并给主人发一条"新订阅者已加入"通知。状态存 `outputs/auto_subscribe_state.json`
（handled 去重：手动删掉的订阅者不会被重新加回）。已实测：移除一人后运行，
自动重新捕获并送达（`test=True`）。
**边界**：QQ 只在对方**首次发消息**时才下发 openid，所以"后台拉人"后仍需对方发一句话
才会被捕获；这是平台限制，不是我们的流程缺陷。

**§23 订阅捕获改为事件驱动（2026-11-06）**：不再依赖 5 分钟轮询。
`scripts/watch_blocked.py` 以 systemd user service
（`openclaw-subscribe-watch.service`，Restart=always）跟随
`journalctl -u openclaw-gateway -f`，正则匹配 `blocked (c2c|group) from <openid>`，
**秒级**调用 `auto_subscribe.subscribe_target()`：入册 → 推最新日报图+文字 → 通知主人。
同一 openid 5 分钟内去重；journal 断流自动重连。5 分钟 cron（`auto_subscribe.py`）
保留作为兜底（服务挂掉时仍能捕获）。两条路径共用同一份名单与 `handled` 去重表。

---

## 26. 过夜实验（2026-11-07 夜 → 11-08 上午）：训练层饱和、组合层去噪有效、baseline 不动

完整报告 `docs/overnight_20261108_report.md`；预注册 `docs/overnight_20261108_prereg.md`；
执行日志 `docs/overnight_20261108_log.md`。协议：val 2018-01..2020-10（148 周），
test 2021-01..2026-10（283 周），参考 = `merge_abl2000_base_3seed`（1.011 / 27.31% /
−29.0% / 35.2bps / NW5 t 3.72）。选臂规则写死于 test 之前。

**26.1 训练层：9 个单点干预全部 null。** T1 extreme_frac .10 / T2 .05 /
T3 rankic_temperature .20 / T4 逐周逆正态秩特征 / T5 score_loss=0 /
T6 industry_exposure=0 / T7 dropout .30 / T8 beta 中性标签（+ seed43/44 复现）。
同口径（1 seed 臂 vs 1 seed 基线 ens3 0.891）：最好 T2 +3.48bps（t=0.51）、
T5 +2.64（t=0.72），**全部 |t|<1**。核心方法论发现：**单 seed val Sharpe 的
种子 sd = 0.055**（T8 三 seed 0.991/0.893/0.987），而 8 臂 val 排名对 test
**Spearman −0.119** —— 单 seed 单 val 窗的选臂分辨率不够，等于掷硬币。
T6 是干净的"IC≠收益"证据：去行业中性把 IC 抬到全场最高 0.0844，Sharpe 砸到 0.661。
**26.2 Vintage 检验（新增，最重要的一条正向证据）**：训练砍到 2000-2013、
val 2014-2015，则 2016-2020 为从未调参的干净样本外 → 超额 21.8bps NW5 t=1.98
（242 周）；当前 test 2021-2026 为 24.5bps t=2.49。**两个不重叠时代同量级同方向**，
策略不是 2021-2026 的挖掘产物。
**26.3 组合层新发现：部署分数的因果时间平滑（零重训）。** 分数秩自相关
lag1≈0.48 → 每周约一半排序是新噪声。`ŝ_t = mean(z_{t-3..t})`：test Sharpe
1.011→**1.087**、年化 27.3%→**30.5%**、MDD −29.0%→−28.5%、**换手 1.038→0.503**、
超额 35.2→34.8。机制检验（可证伪）：增量随假设成本**单调**上升
（10bps −2.4 → 15 +0.4 → 20 +3.1 → 30bps **+8.6**，且 k=1 vs k=4 Sharpe
0.620 vs 0.901），等于"少 0.535 单位换手 × 成本" → **它是成本效应不是 alpha**。
主门（超额 NW5 t）未过（−0.40），按纪律只记为**部署叠加层线索**，不进 canonical。
**26.4 beta 中性化**：未对冲 beta 1.13 / 与市场相关 0.911。h=0.75（val 选出并冻结）
→ test 21.8%/1.459/−15.1%；h=1.0 事后最优 19.2%/1.554/−10.9%；h=1.0×2.36 杠杆
43.6%/1.445/−24.6%（三项全胜，但 20bps 时增量掉到 t=0.84，30bps −0.98bps → 不可推荐）。
动态 26 周 beta 对冲**比静态差**（−2.70bps，t=−0.73）→ 择时对冲是给噪声付手续费。
**26.5 归因**：每周 OLS（成交额十分位 + 申万一级 + vol20 五分位）后
原始 45.6bps → 仅流动性 22.8bps(t=2.75) → **全控制残差 17.6bps(t=2.74)**，
安慰剂 −0.4bps。**50% 的原始超额是流动性暴露**：容量/拥挤风险是账面的一倍；
2025 年 54.7bps 里残差只剩 7.7bps。流动性匹配基准（22.8bps）应进 dashboard。
**26.6 否证**：季节性叠加（val 拟合 5 参数谐波）test −3.65bps t=−0.66，
月度模式 val vs test Spearman 0.43、符号一致 7/12 → **"时间节点规律"不成立**；
秩聚合、跨 seed 分歧收缩均无增量（跨窗口矛盾）。
**26.7 审计**：① 生存者偏差确存（universe = 2026 快照 580 只全员存活，
2015 前仅 521 只有行情），方向为高估收益低估左尾，本数据不可修；
② 涨停开盘不可成交 Top-20 平均 0.44 只/周，剔除后 27.31%→26.97%、1.011→1.000
（可忽略），且这些票平均 −130bps → "买不进"在保护回测；
③ 未发现未来函数（周聚合、d_on/d_front、标签、回测逐条核查）；
④ T8 打印 `EVAL-LABEL INTEGRITY max|diff|=0.000e+00` 证明训练标签改了、评估标签没改；
⑤ s43 与 s42 训练时间重叠 39 分钟（同 GPU 并发），8 epoch×300s 完整、loss 单调，
数值有效，但队列等待条件需更严。
**26.8 判决**：canonical 不动（无臂过主门）。部署层建议按序：分数 4 周平滑
（换手 −52%、真实成本下 Sharpe +0.08~0.28）→ h=0.75 静态对冲（更稳不更赚）
→ 不要杠杆/不要季节性/不要动态对冲。下一步：3 seed × 5 折时序 CV 提升筛选分辨率、
把流动性匹配基准接入 dashboard、补退市数据源。

---

## 26.9 勘误（2026-11-08 10:56）：§26.3 平滑结论作废，长假周污染

用户追问「排名怎么算的 / 两周平滑加缓冲 / 你用的是最新 baseline 吗」时，
在复现 §26.3 的过程中发现一个**账本构造错误**，必须记在案。

**根因**：`merge_abl2000_base_3seed/predictions.parquet` 有 302 个周行，
canonical `long_only_curve.csv` 只有 **283 周**。差的 19 行里，有 **6 行是
A 股长假周**（2022-02-04 / 2022-10-07 / 2023-01-27 / 2023-10-06 /
2024-02-16 / 2026-02-20）：模型**整周没有输出分数**（`score` 全 NaN），
但 `realized_return` 记着整个跨假期跳空（全市场均值 +2.60/+2.87/+1.50/
−0.84/**+8.36**/+2.06%）。`prepare_groups` 因 `g.empty` 正确丢弃它们。

`tmp_ov_z9_score_smooth.py` 用 `wide.rolling(k, min_periods=1).mean()`，
k≥2 时把过期分数回填进这 6 周 → 账本变成 **289 周**，凭空用节前信号
吃到了假期跳空。6 周合计 **+25.4%**（k=4）。真实部署里模型那周没出分，
不会交易 —— 这是把不该交易的周算进账本，不是未来函数但同样不诚实。

**干净口径**（`tmp_ov_z13_clean.py`，统一 283 周、rolling 只跨有效交易周）：

| test 10bps | 年化 | Sharpe | MDD | 换手 |
| --- | ---: | ---: | ---: | ---: |
| k=1 canonical | **27.31%** | **1.011** | −28.97% | 1.038 |
| k=2 | 23.37% | 0.905 | −31.59% | 0.732 |
| k=3 | 24.13% | 0.923 | −35.69% | 0.573 |
| k=4 | 25.80% | 0.976 | −34.40% | 0.492 |

→ **§26.3 的「30.5% / 1.087 / MDD 改善」全部撤回**；10bps 下平滑是负增益。
**成本单调性机制结论保留**：k4−k1 随成本 −2.5(t=−0.44) → +3.0(t=+0.52)
→ +8.5bps(t=+1.50)，20/30bps 下 Sharpe 0.816/0.620 → 0.882/0.788。
即「**省成本、不创造 alpha**」仍成立，只是不该被包装成「更赚更稳」。
主门本来就没过，canonical 不动的判决不变。

**同期补做的三项（均在干净口径）**：
1. **聚合方式**：平滑用的是「每周横截面 z-score → k 周算术平均 → 重新排名」，
   **不是排名平均**。k=4 对比：z-score 25.80%/0.976、排名平均 25.10%/0.954、
   原始分数平均 25.61%/0.970；k=1 时三者完全相同（单调变换不改变排名）。
2. **k × 缓冲 K 网格**（9 个 K，全用 `hold_target_backtest` 同口径）：
   k=1 时收益随 K 单调变差（K20 27.7%/1.023 → K200 23.6%/0.907）；
   k=4 时 K≤30 尚可、K≥40 崩塌（K150 14.8%/0.660）。
   test 上 **k=2/K=50 = 28.7%/1.064** 是 36 格最高，但 val 独立复检里
   k=2/K=50 只有 28.4%/1.039（该行中下），val 最优是 k=4/K=30 38.8%/1.327，
   → **尖峰是多重检验噪声，不复现，判 kill**。这与 §26.1「val 选臂无预测力」一致。
3. **`1+r` 漂移必要性**：`long_only_backtest` 每期强制等权，持仓层面**确实没有
   漂移**（用户记忆正确）；但第 73 行 `(1+r)` 赋给 `previous`，用于核算下期
   调回等权的换手。删掉它：换手 1.038→1.018，收益虚高
   10bps +0.13pp / 20bps +0.25pp / 30bps +0.36pp。**不能删**。
   `hold_target_backtest` 里 `(1+r)` 是真的决定下期持仓，更不能删。

**Baseline 核查（用户要求审查）**：`configs/abl2000_base.yaml` 与 canonical
`configs/hierarchical_580_monopen_baseline.yaml` 的 diff **只有注释和
`universe_name` 标签**，所有超参数逐项一致；canonical 头部注释明确写
`Frozen reference ledger = merge_abl2000_base_3seed`（= 本报告参考，
0.2731 / 1.011 / −0.2897 / 35.2bps / 283 周）。**用的是最新 canonical。**
注意工作区 MEMORY.md 里「Frozen reference = abl2000_fin2_ens3 / 32 features」
是 2026-11-03 的旧状态，2026-11-04 第四次切换已退休 fin2。

**方法论教训（比结论更重要）**：把不同 k 的曲线 `periods` 打印出来是
最低成本的完整性检查。k=1 是 283、k≥2 是 289，这个 6 周之差当时就出现在
`z9_score_smoothing.json` 的 `n` 字段里，我却只看了 ann/sharpe 没看 n。
**任何后处理实验，第一件事是断言所有臂的日期集合完全相同。**

### 26.10 空头记账定稿（11:15，修正 §23 及本轮口头结论的定性）

`scripts/skipfill_short.py` 忠实克隆 + 开关分解（`tmp_ov_z14_short_audit.py`，
数据源 `merge_abl2000_base_3seed`，3seed z-fusion）：**真 bug 只有一处** ——
第 52/67 行把对数收益当简单收益，单独修正令 K=30 纯空 37.51%→12.19%。
第 75 行 `(1−r)` 写法错误但净效果等价于每周等权再平衡（实测 sumw=1.0000、
maxw 0.106、无一周 >0.20），**必须与显式等权再平衡配对修改**；换手口径
名单→L1 只影响 0.3pp，**不是主因**。正确口径（expm1 + `1+r` 漂移 + L1 成本
+ 每周等权）：K=10 14.92%/0.597、K=30 13.71%/0.558、MDD −52.7%；
20bps 5.97%/0.342、30bps −1.26%/0.125。→ **§23「多空 Sharpe 2.30~2.67」
来自旧脚本，为高估，应按此口径重读**；纯空不能独立成腿。
短腿 296 周 vs 多头 283 周，合并多空须对齐日期。文件未修（用户未授权）。

---

## 26.11 空头记账修复落地（2026-11-08 11:38，用户授权后执行）

§26.10 定稿后用户批准「修掉两个空头函数并重跑受影响的多空表」。
**动手前先做修法设计实验**（`tmp_ov_z15_fix_design.py`），结果推翻了
「两个函数都改符号」的原计划，因此最终只改了一个函数的数值。

### 26.11.1 为什么 `hold_short_target_backtest` 不改数值

它是**缓冲口径**（docstring 明说 no re-equal-weighting），且第 209 行**已经
用了 `np.expm1`**，所以没有 log/simple 那个真 bug。其第 229 行 `1-r` 是与
`cash` 一起维持 `sum(holdings)+cash==1` 的**抽象记账**，隐含每周把空头名义
敞口 re-lever 回满仓。固定部署参数（target_n=10 / top_k=100 / 3seed /
283 周）四版本对照：

| 10bps | 纯空年化 | Sharpe | 换手 | 多空 Sharpe |
| --- | ---: | ---: | ---: | ---: |
| A 仓库原样 `1-r` | 37.50% | 1.107 | 0.829 | 2.463 |
| B 只翻符号 `1+r`、**不补敞口** | 11.35% | 0.795 | 0.257 | 1.396 |
| C 翻符号 + 显式 re-lever + 全 L1 成本 | 37.70% | 1.101 | 0.821 | 2.429 |
| D `1-r` + 显式 re-lever + 全 L1 成本 | 37.54% | 1.098 | 0.844 | 2.424 |

20/30bps 同样：A vs C 纯空差 <0.3pp、多空 Sharpe 差 <0.04。
→ **`1-r` 在此函数里不是高估来源；只翻符号反而让账本自动去杠杆到 8%
（实测 Σholdings 末周 0.0796），是错的。** 保持数值不变以维护 dashboard、
`longshort_yearbook.py`、`compare_1893_arms.py` 等 6 处调用方的历史可比性，
仅把误导性 docstring 改清楚（说明是抽象记账 + 隐含 re-lever）。

⚠️ 设计脚本初版出现过 `prev = drift; holdings = drift` **同一 dict 别名**，
下一周 `holdings.pop()` 把 `prev` 一起改了，导致 L1 换手只算到权重微调
（0.095）、纯空虚高到 43%。已改为 `dict(drift)` 双拷贝并重跑。
**凡用 L1 换手，prev 与 holdings 必须是两个对象。**

### 26.11.2 真正修的是 `scripts/skipfill_short.py`（三处，含回归验证）

`skipfill_short_curve()`：
1. `np.expm1(realized_return)` —— 唯一真 bug，单独修令 K=30 纯空
   37.51%→12.19%；
2. 漂移改 `w*(1+r)/(1+gross)`，并**显式** `hold={s:1/target_n}` 每周 re-lever；
3. 换手改完整 L1 距离 `Σ|tgt − prev_drift|`，把 re-lever 成本记进去。

回归验证：新函数 K=10 **14.92%/0.597**、K=30 **13.71%/0.558**，
与 §26.10 独立实现 E+ **逐位一致**；周数 296 不变。
`long_only.py` 仅改 docstring，`long_only_backtest` 回归
**27.31% / 1.0114 / 1.0385 / 283 周，完全不变**（多头顶层结论安全）。

### 26.11.3 重跑官方多空基线表，历史结论作废

`python scripts/build_baseline_stack.py`（旧产物已备份到
`outputs/overnight_20261108/*_before_fix.*`）：

| 窗口 | 腿 | 旧 → 新 年化 | 旧 → 新 Sharpe | 旧 → 新 MDD |
| --- | --- | --- | --- | --- |
| val 148w | 纯空 | 31.33% → **4.62%** | 1.012 → **0.306** | −30.9% → −44.7% |
| val 148w | 50/50 | 31.61% → **17.74%** | **2.735 → 1.372** | −10.4% → −10.1% |
| test 283w | 纯空 | 27.39% → **14.78%** | 0.892 → **0.581** | −52.9% → −52.5% |
| test 283w | 50/50 | 32.43% → **25.57%** | **2.299 → 1.766** | −14.8% → −19.7% |

test 逐年组合 旧→新：2021 +29.3→+20.0、2022 +50.0→+45.1、
2023 +22.0→+12.9、2024 +47.2→+44.4、2025 +12.9→+14.3、
2026 +17.3→+6.5。

**作废/需重读**：§21.8「顺延空头 32.1%/1.05、多头全局+顺延空 33.9%/2.38」、
§21.6/§21.7 的顺延口径、§23「组合 Sharpe 2.30」、§25 择时叠加层的
基线 `blend2`（其短腿来自 skipfill）、以及 `long_alloc_sweep.py` /
`long_buffer_sweep.py` 中含顺延腿的网格结果。
**不受影响**：`hold_short_target_backtest` 系列（dashboard/app.py、
compare_app.py、longshort_yearbook.py、bucket_books_official.py、
compare_1893_arms.py、compare_full_arms.py、hedge_backtest.py 等），
它们用的是另一套全 universe 空头口径且已用 expm1。
`build_paper_track.py` 的 `outputs/paper_track/` 是**已发布虚拟盘历史流水**，
有意不重跑以免篡改历史，仅标注其 `short_sf` 列为旧口径。

**修正后的真实判断**：纯空单独仍撑不住（test 14.78%/0.581、
MDD −52.5%，val 仅 4.62%）；50/50 多空 test 25.57%/1.766/MDD −19.7%，
相比纯多 27.31%/1.011/MDD −29.0% 是**更稳不更赚**（Sharpe +0.76、
年化 −1.7pp），腿相关 −0.628。**canonical 纯多 baseline 不动。**
产物：`z15_fix_design.json`、`z16_short_fix_impact.json` / `.csv`、
`baseline_stack.json`（已更新）、`baseline_stack_before_fix.json`。

### 26.11.4 全部修前遗留产物重生成完毕（2026-11-09 00:34，用户指示"在测试等脚本中改掉"）

§26.11.3 之外仍带修前空头数字的产物，全部用修后的 `skipfill_short_curve`
重跑并直接覆盖（旧文件备份在 `outputs/overnight_20261108/shortfix_regen_backup/`，
分 `wf3y_2018/` 与 `top/` 两个子目录）：

- `tmp_wf3y_legs.py` → `legs_overall/per_seed/per_year.csv` + `legs_summary.json`
- `tmp_wf3y_blend.py` → `blend_overall/per_year/meta` + `blend2_curve.csv`
- `tmp_wf3y_blend_seeds.py` → `blend_per_seed.csv`
- `tmp_wf3y_modes.py` → `modes_per_seed/per_year.csv`
- `tmp_wf3y_combo_matrix.py` → `combo_matrix.csv` + `long_enhancements.csv`
- `tmp_wf3y_combo_seed.py` → `combo_per_seed.csv`
- `scripts/build_paper_track.py` → `outputs/paper_track/*`（**推翻 26.11.3
  "有意不重跑" 的约定**：用户明确要求改掉，虚拟盘流水 `short_sf` 列已按修后
  口径重建；窗口仅 6 周 2026-09-04..10-09，ls_deploy 总收益 +2.16%）
- `scripts/long_buffer_sweep.py` → `outputs/long_buffer_sweep.json`
- `scripts/long_alloc_sweep.py` → `outputs/long_alloc_sweep.json`
- `skipfill_k_sweep.json`（孤儿产物，无生成脚本）→ 新建
  `tmp_z21_k_sweep_regen.py` 按 `build_baseline_stack.py` 同配方重建；
  test K=30 combo Sharpe 2.382→**1.766**，与 baseline_stack 交叉验证一致。

**方向核对**（全部缩水、无排序反转）：
- blend_overall：融合近2 ls_deploy 年化 32.1%（t 2.17）；
- buffer sweep test K=100 combo：2.240/31.6% → **1.722/24.8%**；
- alloc sweep test bell16_4 combo：2.233/31.7% → **1.730/24.9%**；
- §23 部署决策（双年·融合近2 优于固定）在 26.11.3 已确认不变。

**确认不受影响（未重跑，仍为有效读数）**：`hold_short_target_backtest`
系列全部产物（short_buffer_grid.json、k_sweep_books.csv、
three_seed_buffer_valtest.csv 等）、`tmp_build_wf3y_books.py` 的纯多
compare/per_seed/per_year/summary/walkforward_curve、
`yearly_returns_plain.csv` / `yearly_vs_csi1000.csv`（纯多口径）、
`tmp_reselect2021_windows.py` 产物。至此仓库内已无引用修前空头口径的活跃产物。

## 26.12 执行批次 2026-11-10：research_20261109_plan 落地（九方向全部收束，baseline 未动）

预注册 00:47 冻结（`docs/research_exec_20261110_prereg.md`，2 处 pre-run 修订已记录），
产物 `outputs/research_20261110/` + `outputs/x110_*`，报告
`docs/research_exec_20261110_report.md`。对照复用 canonical s42；三训练臂串行 VAL-ONLY。

**训练臂（s42，固定 [2,3,4] 统一窗配对）**：
- `x110_m1_noinfo`（temporal_weight 0）：fixed Sharpe 0.8575，配对 **−4.5bps (t=−0.59)**，
  877s vs 837s **无加速**，梯度夹角 cos ≈ −0.016（近正交弱正则）→ **InfoNCE 保留，删除方向关闭**。
- `x110_m2_l0`（0 层）：0.5872，**−20.8bps (t=−2.30)**，IC .0632，155s → **深度有必要**（时间塔占 81–86% 运行时间，~200s/层线性）。
- `x110_m2_l2`（2 层）：own [1,2] 窗 0.9607"胜出"→ 统一窗 **0.7938，−9.0bps (t=−1.81)**。
  **P20 窗口伪影第二次现场复现**，减层方向关闭。
- E0：教师塔成本 ≈0；优化空间在深度/checkpoint/BF16，不在删辅助任务。
- M4 AttnRes：层 RMS 平滑增长（无爆炸）、cos(in,out)≤0.97（无塌缩）+ 深度单调
  → **前置条件不成立，关闭**。

**CPU 零训练**：
- P1 成本免交易区：A2（固定 20bps 门槛）val 全窗 +9.94 → **干净 2020 段 +6.56 (t=0.59)**、
  test **−6.96**、vintage-ext −2.43 —— 三窗符号不一致，A2≤A1 触发降级条款 → **机制被反驳，关闭**。
  P17 幅度迁移教训第三次复现。A0 与引擎逐位一致（test/val/vintage diff=0；
  val 冻结文件陈旧差异 2.79e-3 与 §26.9 §7.4 相符）。
- P2 逆波动修整（同 Top-20、同 gross）：三窗收益 CI 全跨零，σ 仅 −0.3~−1.0%
  （2/3 窗显著），安慰剂全零（机制真实但微小），**被 Top-40（σ −2.6~−4%）全面支配 → KILL**。
- **A1 PIT 名单修正**：克隆位校验 diff=0；PIT（上季快照）后 test 空头
  14.78%→**16.30%**（配对 +2.4bps t=0.99）——**季末名单前视未抬高历史收益**，
  修正按正确性采纳为研究口径（B1-pit：combo 26.41%/1.83）。
- **S1 负 EV 留现金**：可借 q4/q5 池最差档 μ̂ = **−10.3bps/周** < 券费 15.4+双边 20
  → **edge 全拒（0 只/周）→ 不开纯空腿**；空头价值=分散化（corr −0.63）非 alpha。
- A3：live 二分融合 vs 离线等权 = Spearman .995/Top-20 重叠 96.1%/−0.5bps → 3 成员下无害。
  A4：merge 丢 tradable 确认，过滤值 +0.019 Sharpe。A5：val 末 2 锚点标签跨边界（可忽略，建议选轮窗裁 2 周）。

**H1 IM 期货（诊断级，开盘对齐修复）**：h=0.5 σ −29.1%（dvar CI 认证）、MDD −29→−19.7%，
但收益提升 +3.2bps/周全部来自 IM −6.3bps/周下行漂移（方向红利）；**一手名义 121.6 万
vs 50 万默认资本 → 不可实施**，按计划停在可行性研究。资本 ≥~300 万时
"IM 静态对冲 vs 个股顺延空头"列为下一轮候选。

本轮登记配对检验约 35 格；最大 |t|=2.61（L2 own 窗单曲线，非配对），无读数接近
P23 门（val 3.826/test 3.579）。未做：M3 patch tokenizer、R5 空头监督臂
（券源数据前提不满足）、B2 口径复现（§26.9 §7.2 用户确认项仍开放）。

### 26.12.1 补充：长腿缓冲网格、Top-40、沪市融券余额收紧（2026-11-10 上午）

**长腿缓冲（3seed，零训练，`tmp_x110_long_buffer.py`，产物 `long_buffer_grid.json`）**
Top-20 缓冲 K∈{30..300}、Top-40 缓冲 K∈{50..400}，val 选 K 后读 test 一次：

| test | 年化 | Sharpe | MDD | 换手 | 超额bps |
|---|---:|---:|---:|---:|---:|
| B20 无缓冲 | 27.31% | **1.011** | −28.97% | 1.038 | 35.2 |
| H20:40（test 最优缓冲，诊断） | 26.59% | 0.995 | −31.19% | 0.647 | 34.0 |
| H20:100（现部署） | 25.83% | 0.978 | **−26.07%** | 0.381 | 32.7 |
| B40 无缓冲 | 27.72% | **1.055** | −29.92% | 0.920 | 35.2 |
| H40:100 | 24.95% | 0.974 | −31.54% | 0.459 | 31.0 |
| H40:400（test 最优，诊断） | 28.04% | 1.071 | −28.24% | 0.288 | 35.6 |

- **任何缓冲在 test 都不赚**：配对 H20:100 vs B20 = **−2.47bps (t=−0.43)**、
  H40:100 vs B40 = **−4.23bps (t=−1.44)**；连 test 最优缓冲 H20:40 也只有 0.995 < 1.011。
- **val 选 K 不迁移**：val 最优 H20:300 (1.093) → test **0.902**；H20:50 (1.089) → test 0.932。
  K→Sharpe 曲线非单调（K=40/80/100 ≈0.98，K=50/60 掉到 0.93/0.84），本身即噪声证据。
- 缓冲的真实作用只剩**成本/回撤**：K=100 换手 −63%、MDD −29.0%→−26.1%，代价 Sharpe −3%。
- **Top-40 无缓冲是长腿最优**：val 0.984 / test 1.055，均值与 B20 相同（+0.04bps t=0.01），
  σ −4.0%、换手 −11%；逐年按 Sharpe 4/6 年更好（2022/23/25/26），按复利 3/6。
  与 11-09 P14/P21 一致（Δσ 认证、Sharpe/MDD CI 跨零、单 seed 显著仅 1/3）。
- **combo 层（test，PIT 短腿+券费）**：B20=1.527/21.45%/−21.81% →
  **B40=1.593/21.55%/−19.77%**；缓冲两族都降 combo Sharpe（K=100 分别 1.484/1.502）。

**沪市融券名单收紧（`tmp_x110_sse_short_fetch.py` + `tmp_x110_short_tight.py`）**
akshare 1.18.94 只有深市/北交所 `stock_margin_underlying_info_*`（含「融券标的」Y/N 真标识），
**沪市无标的名单接口**。新增：用 `stock_margin_detail_sse` 的「融券余量>0 或 融券卖出量>0」
构造可融券**下界**（有人真实持有空头），27 个季度快照缓存于
`data/margin_eligibility_sse_short/`（未改旧文件）。PIT 后：

- 沪市池覆盖 84.5%→83.9%（几乎不变，2026Q3 有融券余额 1526/2000）；
- **test 空头腿 16.30%→12.52%（配对 −5.96bps/周，t=−1.85）**，加券费后 7.35%→3.86%；
- 即原「融资明细出现过」代理**高估约 1/4 可执行空头 alpha**；收紧后 S1「负 EV 不开腿」
  结论只会更强（tight+fee 空头 3.86%/0.28，combo 1.40）。
- 仍非券商库存/可借数量；转融券 2024-07 暂停后券源依赖券商自营与客户券池，
  `stock_margin_ratio_pa` 只是保证金比例（且仅部分市场），不能当库存。

**选轮窗裁 2 周（A5 跟进）**：裁掉末 2 个 val 锚点使 val Sharpe 0.8548→0.9259
（+0.071，约 1 个标准误，因 2020-12-25/2021-01-01 两周恰为负）。结论：作为**口径修正**
采纳（标签须在首个 test 决策前成熟），但不回溯重跑历史臂、不改既有判决；
跨批次比较须用同一约定。

### 26.13 基线 v2 落地：PIT 名单 + 选轮裁尾（2026-11-10）

`configs/abl2000_base.yaml` 新增 `selection_label_lag_weeks: 2`；引擎按裁尾窗选轮，
全窗 Sharpe 仍写入 `val_long_net_sharpe`、选轮值写入新列
`val_long_net_sharpe_selection`；`pick_epochs` 优先读新列。
`load_predictions_with_liquidity` 默认 `pit=True`（Q 用 Q-1 快照），
`pit=False` 复现旧口径。55 个单测通过；1-epoch 冒烟证实分支生效
（全窗 0.8296 vs 选轮 0.9102）。

**三 seed 重选轮结果**：best epoch 全部不变（42:3、43:2、44:6），长腿与冻结基线
**逐位一致**（配对 0.0bps / 283 周）→ 裁 2 周是纯口径修正，不影响既有结论。
PIT 后 test：纯空 14.78%→**16.30%**、combo 25.57%/**1.766**→**26.41%/1.826**
（券费情景 21.45%/1.527）。新基线 v2 产物 `outputs/baseline_v2_research/`，
定义见 `docs/baseline_monopen.md` §6；旧 `outputs/baseline_stack/` 保留不覆盖。

**Top-40 长腿叠加 v2（test，PIT+券费）**：combo **21.55%/1.593/−19.77%** vs
B20 的 21.45%/1.527/−21.81%；无券费 1.905 vs 1.826。换手 0.920 vs 1.038、
周成本 ~9bps vs ~10-11bps（缓冲 K=100 各臂换手 0.38-0.47、成本 4-5bps）。

### 26.13.1 空头成本分解与券费敏感性（修正 §26.12「负 EV」的表述）

`tmp_x110_short_cost.py`（PIT 名单、10bps 换手、expm1 会计），产物
`short_cost_decomposition.json` / `short_fee_sensitivity.json`：

| 项（bps/周） | val 154w | test 296w |
|---|---:|---:|
| 毛收益 | **+32.9**（12.6%/yr, Sharpe .53） | **+51.2**（23.6%/yr, .81） |
| 换手成本（turnover 1.32/1.36 ×10bps） | −13.2 | −13.6 |
| 借券费 8%/yr | −14.1 | −15.4 |
| 净 | **+5.6 → −2.25%/yr（.09）** | **+22.0 → +6.29%/yr（.35）** |
| 成本占毛收益 | **82.7%** | **56.7%** |

**券费是决定性变量**（其余成本固定）：val 净年化 0%→+5.18%、4%→+1.40%、
6%→−0.44%、8%→−2.25%、10%→−4.03% ⇒ **盈亏平衡券费 ≈5–6%/年**；test 在
8% 下仍 +6.29%（但 test 已读，不作确认）。8%/yr 是 `sizing.py` 假设，**不是券商报价**。

**门槛不是分箱伪影**：池内分数百分位 5/10/20 档校准的底档 μ̂ 分别为 −10.3/−22.1/−30.3bps，
均低于门槛（券费 15.4 + 双边 20 = 35.4bps）→ 0 只成交；40 档时底档 −40.4bps、
2.2% 名称过门 → 只持 2.5 只且该账本 **−4.84%**。即「过门的名额本身不赚钱」。

**逐年毛→净（8% 券费，test）**：2021 −7.7%→−20.5%、2022 **+98.8%→+69.7%**、
2023 +29.8%→+11.4%、2024 **+73.2%→+49.3%**、2025 −26.5%→−36.7%、2026 +20.0%→+3.5%。
→ 空头是**崩盘保险**（收益集中在 2022/2024），不是稳定 alpha；2021/2025 两年大亏。

**修正后的判词**（替换 §26.12 的「负 EV 不开纯空腿」）：
① 不扩名额/不加名义——边际 alpha 递减而成本不变；② 不为填满槽位向下补位（留现金）；
③ 不在模型层加空头专用监督（P9/P10）。组合层保留 10 只小规模空头**作为对冲腿**是
合理的（corr −0.63、combo Sharpe 1.83→1.53 随券费），但必须按券商实际券费与净成本评估：
券费 <5% 天空头腿转为薄正 EV，>6% 则纯多是更优选择（收益维度）。

## 27. 2026-11-11 下午：股票权重、多空择时与分层训练

### 实验口径与限制

股票 backbone 为 2018 截止的 `abl2000_base`，训练截至 2017 年，2018–2020 验证选模，2021-01-08 至 2026-10-09 为已反复查看的历史测试期。三种子 42/43/44 的原模型选中 epoch 3/2/6。模型用 40 周、30 个输入特征，经 128 维输入投影、4 层时序 attention 和打分头。股票模型每 epoch 763 个有效周、batch 16，约 48 次更新。

组合头的常用候选为共同评分 Top40 多、从底部排序顺延补满合资格 Bottom10 空；验证回放 133 周，测试 283 周。默认换手 10 bps，空头借券年化 8% 为假设。50/50 表示两腿资金各一半，80/20 表示 40 多、10 空各股等权；动态方案采用正分 70% 多、非正分 40% 多。不同候选、权重与交易规则的账本不能直接当作同口径比较。

2018 年前缺少历史融券资格，既有组合头训练曾假定这些空头均合资格。2018 年后名单使用上一季度快照，深市为融券标的标志，沪市为融资融券明细代理，均不代表券商实际库存。股票模型和预测头使用了重叠的训练年份，头的训练 embedding 为样本内输出，存在拟合偏差。股票池为回顾性股票池，真实成交与容量尚未验证。少量未来收益缺失按零处理。模型及规则反复使用同一验证、测试期，区间不反映全部搜索次数。

### MLP 和多空方向

用户要求的 MLP 以股票 embedding 和多空方向联合训练，目标为下一周持仓方向是否盈利；输出作为置信度，选全局 Top50 并 softmax 配权。三 seed 集成测试年化 16.34%、Sharpe 1.21、回撤 11.94%，seed 单独年化 19.24%、11.70%、16.56%。候选和权重与固定 40/10 策略不同，不能单凭这些数字归因于预测能力。原单次模型实验和三 seed 实验详见 [2018 截止结果](directional_2018_results.md)与[三种子结果](directional_three_seed_results.md)。

原方向模型为可学习 query 对候选 embedding 做 cross-attention，再经过网络输出一个方向 logit；大于零与小于等于零选择离散的多空权重。纯多或纯空的三 seed 集成测试年化 34.75%、Sharpe 1.19、回撤 30.01%，方向正确率 56.88%（完整标签周）。同候选固定 50/50 为 13.70%/1.07/17.36%；对照使用缓冲空头规则的原 Top40/Bottom10 组合为 21.57%/1.59/19.80%。历史 9.66% 的早期代理改变了候选与敞口，不代表原策略的正式 baseline。纯方向的收益集中于少数年份，风险和净敞口也显著变化。

基于验证集的策略网格显示，零阈值、正分 70% 多和非正分 40% 多在该次验证中 Sharpe 1.84，测试约 21.97%/1.47/13.33%。验证选的中性区间迁移性较弱，阈值验证与测试 Sharpe 排名相关 −0.05。不同置信度分箱的测试正确率不单调，不能把 logit 距零大小直接当成已校准概率。精确 70/40 权重的验证 bootstrap 选中率约 21.6%，邻近 60/40 约 44.1%，不支持把某一权重认定为稳定最优。详见 [多空选择复查](attention_followup_results.md)。

### 分腿池化、损失和冻结

分腿均值模型将每个候选的 128 维 embedding 与多空标记拼成 129 维，经共享 129→32 线性层后，多头、空头各自均值池化，再经共享 LayerNorm、残差 FFN、LayerNorm，拼接两腿向量输出 logit。BCE 以未来多腿相对空腿收益的方向为标签。它的验证 Sharpe 1.85，测试净年化 22.28%、Sharpe 1.54、回撤 12.97%，测试方向正确率 56.88%。每股 GELU、腿内标准差、Huber 和收益差 MSE 未在测试中超过该 BCE 对照；MSE 验证 Sharpe 2.10，测试年化 16.44%、Sharpe 1.07。MSE 的预测与测试实际收益差相关仅 0.021。验证高、测试低可能涉及标签噪声、敞口和样本变化，目前不足以确定原因。详见 [分腿消融](leg_pool_ablation_results.md)。

相同完整验证口径下，32 参数多空交互项验证 Sharpe 1.95、测试 1.48；BCE 加下分位辅助为 2.09/1.44；冻结投影层第 10 步后为 2.16/1.69，测试净年化 24.92%、回撤 12.16%。冻结投影相对联合 BCE 测试平均 +4.13 bps/周，区间 [−0.52, +8.23]，仅改变 283 周中的 14 周。第 10 步是完整验证中首选。降低投影层学习率到 0.1× 后验证/测试 Sharpe 为 2.09/1.46。详见 [完整验证](attention_full_validation_results.md)。

投影冻结时间 0、2、5、10、20、40、60 步的验证 Sharpe 分别为 1.88、1.81、2.03、2.16、2.09、1.85、1.85，测试 Sharpe 分别为 1.35、1.33、1.53、1.69、1.44、1.54、1.54。40 和 60 步方案的三个 checkpoint 均选在冻结前，与联合训练逐周一致。组合头一次更新使用全部 473 个训练周，因此该实验的一步也是一次完整训练集遍历；股票 backbone 的一步是一个 minibatch 更新。

### 股票 backbone 的两阶段与分层训练

单 seed、512 更新的两阶段表示首筛中，原监督 baseline 测试 Top40 纯多年化/Sharpe 为 22.96%/0.90；原监督 embedding 冻结后换 ridge 为 20.27%/0.84；随机冻结 encoder 为 18.24%/0.83；随机掩码重建为 18.01%/0.82；同股对比预训练为 14.12%/0.68。不同预训练和换头同时改变了多个环节，不能单独归因于冻结。原 baseline 本身已有 EMA 未来表示的联合 InfoNCE。详见 [两阶段实验](two_stage_embedding_results.md)和[架构论文研究](attention_architecture_research.md)。

完整 backbone 分层训练各跑 3 seed、8 epoch。冻结输入 Linear 的验证选择 epoch 为 3/2/4；输入投影及第一个 attention block 在第 1 epoch 后降至 0.1× 学习率的选择为 3/2/3。六次实验首轮与原模型同 seed 的 loss、验证 Sharpe、RankIC 完全一致。

| 股票模型 | 多/空资金 | 验证 Sharpe | 测试年化 | 测试 Sharpe | 测试回撤 |
|---|---:|---:|---:|---:|---:|
| 原模型 | 80/20 | 1.49 | 20.74% | 1.15 | 18.76% |
| 冻结输入 Linear | 80/20 | 1.41 | 22.01% | 1.21 | 18.42% |
| 输入及首 block 低学习率 | 80/20 | 1.44 | 22.60% | 1.24 | 19.11% |
| 原模型 | 50/50 | 1.47 | 13.70% | 1.07 | 17.36% |
| 冻结输入 Linear | 50/50 | 1.03 | 14.17% | 1.13 | 18.01% |
| 输入及首 block 低学习率 | 50/50 | 1.12 | 13.59% | 1.06 | 22.17% |

按验证 Sharpe 原模型领先。80/20 测试相对原模型，冻结输入层 +1.98 bps/周，区间 [−1.29, +5.76]；低学习率 +2.95 bps/周，区间 [−1.51, +7.37]。测试期各模型 5–7 个持仓周有缺失标签并按零处理。结果和逐周数据在 [汇总](../outputs/research_stock_freeze_comparison/report.json)与[回放](../outputs/research_stock_freeze_comparison/weekly.csv)。

### 待完成

各新 backbone 加多空预测头的对比尚未训练。用户确认没有 2018 年前历史资格文件，先继续股票 baseline 实验。要同时满足历史可融券筛选和严格时序训练，需要补充历史资格数据，并用滚动或交叉拟合生成头训练期的样本外候选及 embedding。2018–2020 整段仍作为验证期，测试期保持独立。


## 2026-11-13 补记：三年验证复用验收与会话经验归档

8个既有seed42模型按三年验证重新选轮并完成全部成熟历史测试，未重训；17个新增训练暂缓。ADN低费多空表现较好但成本敏感、相对SELF组合区间跨零，不能当稳定α或按测试晋级。详情与证据哈希见 [验收摘要](research_20261113_checkpoint_review.md)。

本条是该批次的带日期补记，不替代其它并行研究状态。新会话统一从 [导航](INDEX.md) 接手；[经验](research_lessons.md)维护普适教训，[归档规则](research_recording.md)规定方案、结果、证据与更正的保存位置。


## 2026-11-13 数学建模六方向研究（仅研究完成）

完成统计对象、损失、结构、解释、A股执行与反证设计六份独立报告及交叉审查。当前B0实际是时序Attention排序器、关系门冻结零，四项复合loss不等于收益概率模型。保留主干，先做既有CB精确分解与执行契约审计；只优先登记标签侧精确平均秩R1和完整40×30 ridge参照S1，候选增益均未验证。执行tape缺逐日ST/IPO规则，未据此量化订单/收益影响。无代码修改、训练、推理或市场回测，无队列变更；仅合成数值/参数与tape旗标只读检验。见[综合与六报告入口](research_20261113_math_synthesis_results.md)、[planned协议](research_20261113_math_protocol.md)。旧主协议与产物保留。


## 2026-11-13 晚间补记：P64三年复核与数据验收补齐

旧B0/CS/P64/CS×P64三种子96个存量checkpoint完成三年验证分腿选轮+win3和297周完整成熟历史复检，未重训。三种子10bp/8.35%多空CAGR：B0 18.75%、CS 16.86%、P64 18.07%、CS×P64 18.49%；P64−B0测试−0.68个百分点，CS×P64−CS+1.63个百分点，两者配对区间均跨零。旧四臂训练指纹与Q1 ADN不同；没有CS_SELF×P64不能把参数增量独立归因为跨股信息。详见[P64结果](research_20261113_p64_recheck_results.md)。

数据补录官方身份/退市/换码，追回000022旧码5,872条原价，发布总18,322,238条；103个已登记权益候选核实公告字段并接入统一查询。全量二源状态/原价采集仍后台运行，自动后处理，严格G_ARCHIVE/G_CAUSAL/G_LEDGER仍false。原17项训练保持暂缓。状态和剩余任务见[管道补齐结果](research_20261113_pipeline_completion_results.md)，后续须核验实时进程和finish_status。

旧验证选轮并非原则错误；部分历史架构用了固定窗，且2021+曾直接作选轮窗，不能再称独立测试。主协议保持三年验证加完整已读历史复检；嵌套时间前推与前向确认是另登记研究，不在本轮暗中增加训练。依据见[选模审计](research_20261113_model_selection_audit.md)。


## 2026-11-13 夜间：二源恢复、分页假成功修复与D4 CPU诊断

二源因网络错误暂停，冷却后实际续跑；发现SDK空分页仍报成功，新增前置完整分页校验启动器，失败进入既有重连重试，保留原始响应/旧源码与队列，切换时178只独立核验通过。自动收尾重试亦使用保护入口。D4训练期分布诊断实际完成：779周均匀与5年半衰期的周ESS为779/577.9，最近5年权重32.35%/56.36%；没有读取验证/测试收益，没有训练收益结论。严格数据门仍未满足，未激活正式训练。见[实际恢复和就绪记录](research_20261113_data_readiness_results.md)。


## 2026-11-13 金融建模驱动预测改进（设计完成、未实施）

用户明确以收益建模改善预测，替代前轮以解释审计/R1/S1为首的研究优先级。四agent完成收益分解、绝对状态、概率目标、工程闭合研究。推荐独立financial_return_v1：保留Attention主干，m/δ/α候选行业中心化，616参数M6均值状态交互，135参数独立风险头，完整decoder7088参数；固定两尺度Gaussian log混合及日期等权原始标签NLL，旧B0保持。修正log-Student-t不能给有限simple期望、概率不能z融合、未来valid_y不能参与forward投影等问题。仅文献/源码/CSV和合成公式检查，无代码/训练/真实forward/回测/队列变化，候选预测增益未验证。见[最终设计与四报告](research_20261113_finance_model_results.md)、[planned改造协议](research_20261113_finance_model_protocol.md)。五臂矩阵仅计划，旧报告和锁保留。
# 2026-11-13 D3/D4价量局部验收后启动（收益待验收）

用户明确按实际数据依赖开跑；券源/财务修订不阻断不读取它们的Q1价量控制实验。D4五年半衰权重、D3三个质量通道及同容量D3_ZERO已注册seed42×8轮；复用B0/CS/ADN，三年各腿选轮win3后完整测试。冻结源码34项检查通过，B0单轮checkpoint逐项复现（最大差0），D3冒烟通过，23:03正式D4开始训练。结果尚不存在，不判胜负；严格PIT/真实可借券收益仍不成立。见[协议](research_20261113_data_trials_protocol.md)、[执行与限制](research_20261113_data_trials_results.md)。



## 2026-11-13 金融收益模型v1实现（合成验收完成，未真实训练）

用户随后授权代码接入。新增financial_return_v1及P0—P3配置：收益三分解、616参数均值状态、135参数风险头、原始log收益日期等权NLL；保留旧模型默认路径。接入完整状态恢复、标准概率评分、逐腿窗口锁、原单位密度融合及概率诊断；旧live/历史旧入口明确拒绝新类型。主合成及兼容检查103项通过，包含真实CPU训练/评分CLI的生成数据调用、四变体恢复和CUDA小张量梯度。未启动本金融模型真实训练、未改变旧模型锁与队列，不声称预测提升。见[实现记录及命令](research_20261113_finance_implementation_results.md)。


## 金融收益模型 v1：真实试验已登记

真实尾标签 1,142 笔逐笔重算一致；15 笔较大复权变动全部核对到权益事件。779 训练锚、215,690 个监督样本与 B0 一致。P0–P3 各 8 轮、复用 B0；共享 GPU 锁释放后先执行全尺寸 CUDA 检查，再依序训练与三年验证选轮；四臂锁定后才评分历史。最终报告归档是队列末步。此条为启动快照，不代表已训练或已评估。见[审计与执行登记](research_20261113_finance_real_preflight.md)。
# 2026-11-14：P4 / P5 均值优先金融训练追加登记

用户授权分析后将有价值的方法加入训练队列。新增faithful_mean_nll：均值MSE与尺度NLL梯度隔离，并分别裁剪；P4对P2、P5对P3，P5对P4用于概率族比较。两个新臂seed42、各8轮，等待原P0–P3完成后串行执行。45项CPU测试及真实数组/旧默认路径一致性检查通过；真实CUDA门与训练尚待执行，不声称提升。保持153周三年验证、逐腿选轮和297周历史复检。见[协议](research_20261114_finance_faithful_protocol.md)、[实现与队列证据](research_20261114_finance_faithful_implementation_results.md)。DML和OOF残差修正暂缓，不扩大当前预算。



## 金融收益模型 v1：真实 P0–P3 对照完成

四臂各 8 轮，复用 B0；153 周逐腿验证选轮及 297 周历史复检。见[机器结果与提升分析](research_20261113_finance_real_results.md)。


## 金融均值优先训练：真实 P4 / P5 对照完成

P4/P5各8轮，复用B0/P2/P3；153 周逐腿验证选轮及 297 周历史复检。见[机器结果与提升分析](research_20261114_finance_faithful_results.md)。


## 2026-11-14 金融模型零训练归因与纯网络架构候选

P4历史多头对B0平均周净差−17.18bp：行业配置+1.56、组内选股−12.32、额外交易成本6.41；每周约换14.95只，退出仍在Top30仅1.44只。优先提出组内排序辅助目标，换手缓冲覆盖有限，暂不扩大状态网络或行业惩罚。论文路线单独以B0固定目标为底座，优先FoX、其次DIFF V2机制；不是已证实收益改进。见[完整归因与方案](research_20261114_finance_attribution_results.md)、[架构论文报告](research_20261114_architecture_papers_results.md)。未改训练代码、未开训。


## 2026-11-14：组内排序、FoX与缓冲回放

P6对P4、FOX对B0各登记seed42八轮，源码及数据已冻结，训练运行状态以队列为准；[执行协议](research_20261114_group_fox_protocol.md)。Top20/30已锁分数零训练回放逐周对账完成，P4历史换手150.75%降至135.75%，净差+1.84bp/周且8周块区间跨零；见[缓冲结果](research_20261114_buffer_2030_results.md)。历史已读，均为探索。


## 组内排序与FoX真实对照完成

两新臂各8轮，P6对P4、FOX对B0；详见[结果](research_20261114_group_fox_results.md)，既有历史已暴露。
# 2026-11-14 二源缺口补录与12轮复核

发布4,238条带供应商来源的混合原价、上港集箱独立1,448条历史价量与北交所两段官方停牌事件。上海医药换码前3,634个共同日四价一致、15日成交量不一致并在查询中标记；原1,655个无状态日仍有67个未解释，北交所292日中103日由公告证实停牌，余189日未解释。D3 12轮仅含触边种子42和43的配对续训，验证多头净年化相对零通道分别+0.86、+9.59个百分点，不能当作12轮三种子结论。详见[数据验收及模型结果](research_20261114_gap_resolution_results.md)。



## 2026-11-14：P6缓冲与FOX门零训练诊断完成

[协议](research_20261114_p6_fox_diagnostics_protocol.md) → [结果与后续改造](research_20261114_p6_fox_diagnostics_results.md)。原Q1、seed42、三年验证153周与297周已读历史、原逐腿选轮不变。P6 Top20/30验证CAGR 14.42%→11.21%，历史21.22%→22.68%，净差−5.67/+2.31bp每周，两主档区间均跨零，不晋级；验证节约成本却损失组内毛收益。P6−P4验证组内贡献+4.13bp被行业贡献−3.96bp抵消；历史分别+8.51/+1.97bp。FOX全部6锁定轮次、4层4头，以12验证/23历史周和32训练校准日期作CPU推理诊断；固定门对多头Top20重合99.58%/98.26%，空头更敏感，未做干预全周回测。210次原始分数复核及70次融合TopK一致性通过。下一候选为有成本门槛的换股（须合规校准）、降噪组内配对权重、独立FOX常数门对照；不混改，不改模型源码、不训练、不入新队列。所有原始证据仅本机。


## 2026-11-14 降噪组内排序与 FOX 常数衰减登记

P6GAP 对 P6，FOXCONST 对动态 FOX 和 B0。39 项合成及兼容测试通过。队列先检查真实尺寸 CUDA，再各训练8轮，并按原153周验证逐腿选轮及297周历史复检归档。[协议与换股校准审计](research_20261114_p6gap_foxconst_protocol.md)记录可用预测边界。


## 2026-11-15 行业投影与差分注意力追加首筛

P4GROUP对P4，BDIFF2对B0，各seed42/8轮。39项独立合成检查，新增参数0/68112。真实尺寸CUDA是训练前依赖，后排于P6GAP/FOXCONST整批。[研究与入队结果](research_20261115_model_extensions_implementation_results.md)记录证据和源码身份。收益待队列完成。


## 降噪排序与常数衰减真实对照完成

两新臂各8轮，P6GAP对P6、FOXCONST对FOX及B0；详见[结果](research_20261114_p6gap_foxconst_results.md)，既有历史已暴露。


## 行业投影与差分注意力真实对照完成

两新臂各8轮，P4GROUP对P4、BDIFF2对B0；详见[结果](research_20261115_model_extensions_results.md)，既有历史已暴露。

## 2026-11-15：P6/B0损失互借及研究会话归档

核对B0四项复合目标与P6的MSE、隔离NLL、组内配对。增加排序目标不会破坏候选集合上的收益分解，但可改变均值最优解；P6已存在此权衡。建议优先提案为P6残差决策头吸收尾部分类，零权重保留原P6；共享表征仍有均值干扰，严格保留需冻结原路径。全截面排序随后单独研究，不直接将行业η²施加总mu，不直接将MSE施加B0无单位分数。没有实现或入队。

归档同时收录最近四臂负结果及限制：P6GAP/P4GROUP未提升多头，FOXCONST无跨阶段一致优势；BDIFF2历史多头29.32%对B0 26.39%，但验证空头−10.53%对+2.42%，不能整体晋级。完整研究链、理论推导、配置/源码身份、证据链接见[会话结论与损失迁移](research_20261115_loss_transfer_session_results.md)。原始产物仅本机、未异地备份；本次未提交Git。

## 2026-11-16：P6残差排序头与尾部分类

P6TAIL对照P6、B0，seed42八轮，零权重等价和梯度/合成训练/评分检查通过；CUDA门与队列执行状态需核对。收益均值和决策分数分别融合，概率不使用排序分数。[协议](research_20261116_p6_tail_protocol.md)、[实现与入队](research_20261116_p6_tail_implementation_results.md)。

## 2026-11-16：KiT 外部模型审计

作者报告跨尺度波动 RankIC 0.6600、收益 RankIC 0.0571；论文与公开权重的训练截止不一致，回测不可直接当作本项目样本外证据。建议先比较持有期风险的朴素基线，再用同源日线对照蜡烛分解与日内顺序；保留 B0/P6 目标、切分和执行口径。仅[文献与源码审计](research_20261116_kit_results.md)，没有新增实验或队列项。

## 2026-11-16：B0 等预算持有风险回放

固定 B0 Top20 和原费用，25% 风险倾斜对比等权。路径法验证尾部约改善 5.38bp，扣费周均少 0.36bp。EWMA 在主档略为正，30bp 周均方向微负。验证的两种倾斜均未通过登记门槛，保持等权。参见[登记](research_20261116_kit_risk_replay_protocol.md)和[结果](research_20261116_kit_risk_replay_results.md)。

## 2026-11-15：缺口最终分类、修补快照配对与跨会话归档

此前[2026-11-14 二源缺口进度](research_20261114_gap_resolution_results.md)中未解释的沪深67条、北交所189条现均完成分类；证据层级不同，不等于补全行情或通过严格 PIT。修补快照 9 组八轮训练及 44 项新旧配对完成，逐周净收益和年化差均为零；该结论仅适用于进入本批 580 股池的两条补价。D3 相对零通道三种子融合验证多头扣费年化 18.69% 对 14.21%，周差区间跨零、效应集中于一个种子；验证空头 −0.62% 对 −0.36%，无稳定改进。历史测试已暴露，不作为选优依据。结果和局限见[最终报告](research_20261114_gap_followup_results.md)，多会话入口见[归档导航](research_20261115_session_archive_results.md)。


## P6残差排序头真实对照完成

P6TAIL八轮，对照P6及B0；验证L20 CAGR 19.95%对P6 14.42%，历史14.73%对21.22%。历史毛收益下降12.33bp/周、成本下降1.21bp/周，净差−11.12bp/周；历史LS50 12.35%对20.31%。概率多头历史NLL约相同、90%覆盖88.8%对90.1%。目前不替代P6；详见[结果](research_20261116_p6_tail_results.md)，既有历史已暴露。

## 2026-11-16：P6TAIL 零训练归因

同模型、同锁定轮次将score切回mu，验证/历史净差分别+9.31/+2.93bp每周，区间均跨零；未证明推理残差造成P6TAIL相对P6的历史退化。历史P6TAIL−P6毛差−12.33bp中行业基准贡献−9.85、组内选择−2.48；按验证条件作参考，状态占比变化解释+3.50bp、状态内变化−24.24bp。事后静态行业与状态均不具因果含义。下一步优先补训练期严格时序OOF及成本校准，不据已读历史调参。详见[归因及具体方案](research_20261116_p6_tail_attribution_results.md)，无新模型代码或训练。

## 2026-11-16：KiT 日线表示对照

蜡烛输入通过预登记方向闸门，可考虑配对补种子及顺序消融。单种子结果仍为探索性。 [结果](research_20261116_kit_transfer_results.md)。

## KiT 配对种子复核

KITCANDLE − KITDAILY：未通过预登记的方向复现标准。 KITCANDLE − KITWEEK：未通过预登记的方向复现标准。 KITCANDLE − B0：未通过预登记的方向复现标准。 [结果](research_20261116_kit_seed_results.md)。

## M6 市场表示第 1 阶段

M6GRU 相对 M6SUMMARY未通过预登记验证门槛。 M6GRU 相对 P6未通过预登记验证门槛。 M6SUMMARY 相对 P6未通过预登记验证门槛。 [结果](research_20261116_m6_history_stage1_results.md)。

## M6 市场表示第 2 阶段

M6ADALN 相对 M6FROZEN未通过预登记验证门槛。 [结果](research_20261116_m6_history_stage2_results.md)。

## M6 八周表示与 AdaLN 验收

两阶段完成，全部主比较未通过验证门槛，逐年结果及哈希验收见[验收结果](research_20261117_m6_acceptance_results.md)。
## KiT 与 M6 会话归档（2026-11-17）

KiT 蜡烛分解三种子未复现，固定 B0 风险回放不支持换权，M6 八周表示及 AdaLN 未通过验证门槛。[研究链及交接](research_20261117_kit_m6_session_archive_results.md)。

## 多空配比头滚动样本外训练与扰动（2026-11-17）
完成四折已存第 8 轮评分与共同 45 周的冻结 BCE 对照。增强验证两规则领先；锁后在 30 bp 净年化领先，10 bp 普通样本外更高，净周均差区间跨零。[协议](research_20261117_longshort_oof_bce_protocol.md) · [结果](research_20261117_longshort_oof_bce_results.md)。


## 多空配比滚动训练扩样（2026-11-18）
五折三种子重训扩到 374 周。增强验证居首，历史扣费年化在两档均落后；样本内名单宽档 21.81%/4.18%，历史比较为探索。[协议](research_20261118_longshort_oof_bce_extended_protocol.md) · [结果](research_20261118_longshort_oof_bce_extended_results.md)。


## TopK／BottomL 池内随机增强（2026-11-18）
四组增强均完成，验证在新增格中锁定 Top50/Bottom20 半数周方案，历史宽档 22.76%/5.39%，相对无增强周净均值区间跨零。[协议](research_20261118_longshort_oof_bce_pool_aug_protocol.md) · [结果](research_20261118_longshort_oof_bce_pool_aug_results.md)。


## 2026-11-18：冻结B0双侧候选池精排

[协议](research_20261118_tail_rerank_protocol.md) · [结果与逐年表](research_20261118_tail_rerank_results.md)。两折新版B0固定8轮生成408成熟训练周，线性/MLP双头12轮，完整2018–2020验证选轮后复检297历史周。10bp LS50 CAGR/回撤：B0 17.81%/14.42%，线性19.51%/12.82%，MLP16.75%/22.16%。线性周净差+2.91bp区间[-2.21,8.54]跨零；MLP验证改善未延续。不扩大MLP或部署，仅单种子探索，继承数据和执行代理限制。

## Top100／Bottom50 随机增强（2026-11-18）
四比例实训，半数周方案验证胜出；锁后测试宽档19.12%/1.98%，全切换6.15%/−12.39%，低于Top50。[协议](research_20261118_longshort_oof_bce_pool100_protocol.md) · [结果](research_20261118_longshort_oof_bce_pool100_results.md)。

## 标准B0训练期池内增强（2026-11-18）
直接主干样本内训练BCE，236训练周，验证all增强胜出；297周宽档日历年化20.82%/6.95%，固定55/45回撤更低。训练假设与已读历史限制见结果。[协议](research_20261118_standard_bce_pool_protocol.md) · [结果](research_20261118_standard_bce_pool_results.md)。


## 2026-11-18：同裁判赛制与全股票池向量比较

[同裁判结果](research_20261118_pair_tournament_results.md)：同408成熟训练周，全比较/瑞士6轮/淘汰赛共用12/10轮裁判。10bp LS50年化17.26%/17.34%/16.70%，均低于B0 17.81%和旧线性19.51%；瑞士比较调用少约92.77%，不证明收益等效。[全池结果](research_20261118_vector_pair_full_results.md)：固定2010编码器向量，直接pair损失、全可用股票比较，年化22.79%、回撤16.97%、Sharpe1.319、换手119.62%，相对B0均值增量区间跨零且最差10%周显著更弱（未多重修正）。同编码器原头年化13.35%。两批完成、未部署或追加种子，历史探索和执行代理限制继承。

## 旧新BCE控制变量审计（2026-11-18）
旧473复现40.27%/25.07%，旧抽236降24.39%/8.88%；固定216周只换标签收益完全一致。向量迁移需区分输入屏蔽。36头训练及固定283周回放完成。[协议](research_20261118_bce_factor_audit_protocol.md) · [结果](research_20261118_bce_factor_audit_results.md)。


## 2026-11-18：B0完整主干随机配对

[协议](research_20261118_backbone_pair_protocol.md) · [逐年结果](research_20261118_backbone_pair_results.md)。同数据8轮seed42，ADD原B0+.1pair、REPLACE关闭.5softIC改.5pair；10bp LS50年化/回撤为13.24%/21.79%、6.75%/13.25%，B0为17.81%/14.42%。ADD周净差区间跨零，REPLACE低于零，固定参数不支持改善。两臂8100周完整账本独立核验通过。用户后续追加P6/P4全池pair独立队列，不能将计划当作已完成结果。

## 原冻结BCE每步重抽（2026-11-18）
实训9个头，动态全切换34.11%/18.70%，固定39.41%/23.79%，原40.27%/25.07%；相对固定均值区间低于零，相对原跨零。[协议](research_20261118_bce_resample_steps_protocol.md) · [结果](research_20261118_bce_resample_steps_results.md)。


## 2026-11-18：夜间Muon与激活固定组合队列（等待依赖）

[证据](research_20261118_optimizer_activation_evidence.md) · [协议](research_20261118_optimizer_activation_protocol.md) · [自动结果](research_20261118_optimizer_activation_results.md)。用户授权研究后直接夜间排队；B0/P4各Muon、SiLU、SquaredReLU及两种Muon组合，共10新臂，原父AdamW+GELU复用，8轮seed42不加pair。CPU数值/恢复及真实父模型测试通过，独立隐藏监督PID见本批supervisor.pid，当前waiting P4global完成，不等于已训练；CUDA门禁锁内执行。不能据此声称Muon或激活提升收益。

## 旧冻结BCE动态重抽强度（2026-11-18）
四档完成，5%验证锁定，历史优于30%动态，未超原无增强。[协议](research_20261118_bce_resample_strength_protocol.md) · [结果](research_20261118_bce_resample_strength_results.md)。

## 旧冻结BCE小权重固定与重抽（2026-11-18）
十组实训完成，验证并列锁1%；固定1%与无增强完全一致，每步重抽只改一周方向，测试年化略低。[协议](research_20261118_bce_resample_low_grid_protocol.md) · [结果](research_20261118_bce_resample_low_grid_results.md)。

## 旧冻结BCE小权重全部历史回放（2026-11-18）
原30已锁检查点全部回放，固定5%因两周方向变化历史收益最高。[协议](research_20261118_bce_low_grid_full_protocol.md) · [结果](research_20261118_bce_low_grid_full_results.md)。


## 2026-11-18 夜间实验恢复与对照

[年度四项指标及结果](research_20261118_overnight_comparison_results.md)。两项金融全池 pair 历史组合退化。十个优化器与激活方案训练后登记失败，利用原检查点全部补评分和回放。Squared ReLU 单项在 B0/P4 的两档费用下历史年化均提高，P4 的 Muon＋SiLU 在主档年化更高。12 个新增臂主费用档组合周净差区间均跨零。

## 固定名单5%抽样种子（2026-11-18）
4个新抽样种子全部验证锁后回放，61121复现原两翻转，其余三组均低于无增强。[协议](research_20261118_bce_fixed5_seeds_protocol.md) · [结果](research_20261118_bce_fixed5_seeds_results.md)。

## 固定名单5%五种子集成（2026-11-18）
完成验证锁定和283周配对。两集成复现原61118方向及收益，只相对基准换两周。[协议](research_20261118_bce_fixed5_ensemble_protocol.md) · [结果](research_20261118_bce_fixed5_ensemble_results.md)。

## P6冻结BCE集成迁移（2026-11-18）
P6集成全切换40.86%/19.89%，同名单无增强38.41%/17.82%；B0集成42.33%/26.82%。[协议](research_20261118_bce_fixed5_ensemble_p6_protocol.md) · [结果](research_20261118_bce_fixed5_ensemble_p6_results.md)。

## P6专训多空BCE（2026-11-18）
335周专训配比，验证选19/5/7，统一P6 Top20/Bottom10及283周对照。[协议](research_20261118_p6_own_bce_protocol.md) · [结果](research_20261118_p6_own_bce_results.md)。


## 2026-11-18 pair主干与样本外向量精排

[协议](research_20261118_pair_backbone_rerank_protocol.md) · [逐年四指标](research_20261118_pair_backbone_rerank_results.md)。两新pair前缀截止2010、各8轮，408成熟OOF周训练裁判各12轮；全比较/Swiss共head。10bp LS50原B0 full/Swiss年化22.79%/22.90%，ADD16.65%/18.51%，REPLACE15.07%/15.44%，新pair均低于B0精排。REPLACE精排改善同2010原头，但直接排序基线本身弱；与此前2018截止主干的对比包含年代变化。32400周及648年度表验收，单seed/已读历史/代理执行限制继承。

## 2026-11-19 B0 与 P6 双向互补精排

B0/P6 各五组及 60 个 BCE 头完成。各父模型的精排组和 D 在验证及 295 周历史的硬名单逐周一致。10 bp 的双亏周数分别为 20、34。B0 固定 5% 未改变历史方向。P6 各组只换向 2–3 周，固定 5% 全切换年化 2.98%–4.17%，无扰动 10.09%。台账配置补齐后复用已提交的 P6 2010 前缀。共同完整训练仅 73 周，历史反复已读。[协议](research_20261118_complementary_books_protocol.md) · [结论与逐年两费档表](research_20261119_complementary_books_review.md)

## 2026-11-19 头尾 RankIC 执行复核及主干提案

冻结旧 2–4 轮打分。固定平滑 Score，只开 RankIC 头尾权重时，现代 Q1 无缓冲 20/10 的同一 295 周在 10 bp／8.35% 下，半仓年化 16.00%→12.81%，双亏 34→36 周。同一父模型亏损周内的两腿增量均为负，配对区间均跨零。新端到端方案尚待训练。[复算与提案](research_20261119_backbone_complementarity_proposal.md)

## 2026-11-19 B0 主干四组端到端互补试验

四组 seed42 各八轮、153 周验证锁、295 周历史和两费档共 9,528 行账本验收通过。对照第 8 轮的 175 个张量逐个复现。新组硬名单实际变化，历史 10 bp 的 B0／RANK／MEAN／JOINT 固定半仓年化分别为 17.50%／17.55%／11.02%／17.81%，双亏 30／21／35／27 周。JOINT−MEAN 在同一两边弱周验证增量区间跨零。历史锁窗的 JOINT 组合比 MEAN 每周多 11.53 bp，固定第 8 轮为 −0.76 bp。相同冻结 BCE 下 RANK 年化 52.39%，B0 为 42.64%，周净差 +13.09 bp 的 95% 区间 [−3.02,+29.81]。单种子、已读历史、成交和券源代理限制继承。[协议](research_20261119_backbone_complementarity_protocol.md) · [合并结果](research_20261119_backbone_complementarity_results.md)

## 2026-11-19 P4 Muon＋Squared ReLU配对五seed入队

用户指定复核原单点低回撤，两臂各seed42–46并做等权排名集成。复用两个发现seed42的已锁评分，新增43–46共八训、每训八轮；原P4的raw-mu三轮融合、153/297周及两费档不变。后台排在当前RankNet完整队列后，以实际state/日志判断进度，未据此宣称回撤复现。候选seed42权重恰被存储清理删除，原评分、锁、训练记录与清理SHA链保留，该成员不能重新forward，例外写入输入清单。报告将单列new4配对改善、跨seed分布及两个实际集成。[冻结协议](research_20261119_p4_muon_seeds_protocol.md)

## 2026-11-19 B0后层128维精排与旧特征组合入队

新增131维和161维线性精排各seed42–46及完整秩等权集成，与旧33维线性和直接排序配对；MLP和原候选池裁判按原seed42预算改131维，full/Swiss6/淘汰共裁判。其它全池向量/滚动锚点方法本来已用128维，不重复改造。推理按原B0多空已选三轮各自计算锚点关系再平均，OOF仍对应2010/2014 e8；24新头各12轮408周，不改候选/费用/切分。16:08后台PID46636等待P4完整批次，源码/输入、表示/缓存负例、排名/恢复及报告合成检查已过，尚无新增历史绩效结论。[协议](research_20261119_anchor_linear_seeds_protocol.md) · [方法盘点及交接](research_20261119_anchor_linear_seeds_results.md)


## 2026-11-20 P4五seed完成与128维队列恢复

P4/Muon＋SquaredReLU两臂各五seed、八个新八轮训练和两个排名集成完成。10bp LS50候选对父收益/Sharpe/MDD均5/5改善，新四均4/4；候选集成年化19.13%/回撤14.92%，父12.12%/24.23%。集成相对自身只3/5回撤更低，父只1/5，不能把配方改善称为普遍集成降回撤；B0直接集成12.75%回撤仍更低。30bp＋12%候选集成年化−1.36%，费用敏感。128维首个验证导出核验误比完整154周评分与登记153周，已只筛参考评分到原schedule并恢复等待GPU；零新精排头、无128维结果，不改切分/候选/预算。[汇总与逐年四指标](research_20261120_p4_anchor_queue_review.md)。


## 2026-11-20 P6优化器与P系列旧线性顺序队列

用户授权依次补齐：P6原/穆昂SquaredReLU五seed（原42复用，九个新八轮），完整结束后原P4/P6/新P4配方各五seed接旧33维线性及排名集成。后者30个八轮滚动前缀、30个12轮头，保持153/297周和两费档，不以最终2018主干回填OOF；金融先融合raw mu后一次截面zscore，须复现直接账本。默认P6原/冻结源CPU参数/输出/损失/梯度/更新一致，旧42 2700周/12指标复现，队列/恢复/报告自检通过，尚未开始新GPU训练。[P6协议](research_20261120_p6_muon_seeds_protocol.md) · [P系列线性协议](research_20261120_pseries_linear_seeds_protocol.md)。

2026-11-19 主干训练周×标签口径2×2完成：[协议](research_20261119_bce_backbone_factor_protocol.md) · [结果](research_20261119_bce_backbone_factor_results.md)。12个真实主干96轮，48头4800步，注册日期不删周，标签有效性变化显式留痕；固定第3轮与统一验证best分列，88指标/25960周及参考7080周验收。因果范围限定于固定输入/覆盖/实现的两因素，不将交互或CAGR差额当独立alpha。


## 2026-11-20 后层精排完成与P6/P系列进度复核

128线性/30＋128集成年化17.96%/18.43%、MDD14.44%/14.41%，比旧33维线性18.79%/16.70%回撤更低但收益较低，仍不及B0直接集成12.75%的绝对回撤。两集成低于自身4/5和5/5成员回撤；对应单seed均值收益16.71%/16.30%低于旧线性18.20%，不能称后层输入普遍更优。128全比较seed42为21.63%/13.65%/Sharpe1.521，仅单点。P6优化器4/9新八轮完成、继续训练，P系列线性等待；不填补其未完成历史结果。[完整对比及逐年表](research_20261120_anchor_p6_pseries_queue_review.md)。


## 2026-11-20 128维全比较裁判五seed入队

按用户要求复用原21.63%发现seed42裁判，补seed43–46多空八个12轮头并做五seed完整秩集成；对照B0直接、旧线性及30＋128线性。保留Top100/Bottom50候选全比较、滚动OOF、408成熟训练周、153/297验证历史及两费档，不重训主干/导出表示。等待当前P系列线性完整结束后CPU训练与回放，完成自动更新稳定实验树节点、INDEX、台账并render/check；尚无新五seed绩效。[协议](research_20261120_anchor_judge_seeds_protocol.md) · [交接与后续结果](research_20261120_anchor_judge_seeds_results.md)。


## 2026-11-20 P6优化器完成与后两批队列复核

P6 Muon＋SquaredReLU集成18.54%/MDD14.08%/Sharpe1.270，父12.31%/26.47%。同seed收益4/5、Sharpe5/5、MDD4/5改善，集成低于自身4/5成员MDD；相对旧线性/30＋128仍高换手，30bp＋12%年化−1.95%，不能称全面升级。P系列线性完成25/30前缀、继续运行，128全比较五seed等待；仅发布完成P6指标，不替未完成批次填数。[完整复核](research_20261120_p6_pseries_judge_queue_review.md)。


## 2026-11-20 同一冻结BCE与七种集成名单

用户指定固定原fixed_5信号换执行名单，七组/两配比/两费用/295周共8260账本完成；BCE不重训，50/50端点逐周复现。10bp新P6配方55.74%/25.90%点估计较好；压力旧线性33.15%/27.69%更稳，30＋12833.84%/32.71%收益略高风险也高。相对同信号B0周差区间均跨零，不当成确认性胜出。[结果](research_20261120_ensemble_frozen_bce_results.md)。

2026-11-20 P6＋Muon＋Squared ReLU叠加旧线性精排登记：[协议](research_20261120_p6_muon_linear_seeds_protocol.md) · [交接](research_20261120_p6_muon_linear_seeds_results.md)。新P6五seed同配方33维精排、10滚动OOF前缀/10头/实际排名集成，补旧批缺臂；等待bce_week_components完整完成，无新增绩效结论。

2026-11-20 P6组合旧线性五seed已启动监督PID45460，waiting_dependencies；CPU自检/实际前缀配置/487项输入清单核验通过，等待bce_week_components_v1完整结束。未训练，不提供叠加绩效。[交接](research_20261120_p6_muon_linear_seeds_results.md)。

## 2026-11-20 128维全比较裁判五seed完成

候选池全比较五seed集成年化18.41%/MDD15.31%/Sharpe1.353/周均换手122.05%，回撤低于自身4/5成员。对应单seed/all5/new4、三个对照实际集成、压力费用及逐年表均保留；同seed配对和8周区间见报告，未按历史删成员或调规则。[完整结果](research_20261120_anchor_judge_seeds_results.md)。

2026-11-21 P6组合线性队列故障复核：前序等待时state原子替换WinError5退出，P6随后依赖失败，尚无新增训练；原源码/预算重启前序28300并确认DROP seed42 batch loss，P6监督35280恢复原清单校验。原日志保留，确切文件占用者未确定。[交接](research_20261120_p6_muon_linear_seeds_results.md)。

2026-11-20 主干删30/加46及更新匹配完成：[结果](research_20261120_bce_week_components_results.md)。9轨迹3552更新、96头、152指标44840周；同原生批次流，常规8遍历与384更新各8候选best，固定3原生轮/144更新阶段分列，不线性归因CAGR。

2026-11-21 主干日期/更新匹配独立验收：[全64组及归因](research_20261121_bce_week_components_acceptance_results.md)。140输入/24源码/96头/152组44840周独立股票回放通过；仅删组固定3的退步随138→144更新基本消除，best与删加组仍有阶段/交互/选择路径，不能纯归因周数或总更新；原best固定5%仍51.41/31.97%年化。

2026-11-21 [会话累计结论](research_20261121_bce_session_conclusions_results.md)及[逐更新细扫](research_20261121_bce_local_updates_protocol.md)：四组共同132—156候选，三seed、600头，先验证锁定再295测试。CPU通过，等待P6线性五seed；未新增测试结果。

## 2026-11-20 P6组合旧线性五seed完成

新P6旧线性五seed集成年化20.88%/MDD20.30%/Sharpe1.350/周均换手165.07%，回撤低于自身1/5成员；相对直接集成年化差+2.34、MDD改善-6.21个百分点。单seed、all5/new4、两费档、实际集成/成员及旧B0系统参考均保留。[完整结果](research_20261120_p6_muon_linear_seeds_results.md)。

2026-11-23 [细扫故障恢复](research_20261123_bce_local_updates_recovery_results.md)：训练后核验读取未保存父端点导致StopIteration；修复交集、保留关键138/144/147/153复现。2/12轨迹，600头和新测试未出，已恢复，不能给稳定性结论。

2026-11-23 新P6线性完成复核：SHA全匹配/32400周重算通过；精排集成20.88%/MDD20.30%，直接18.54%/14.08%，B0旧线性18.79%/16.70%。增收益但未降回撤；[三方案五seed逐年四指标全表](research_20261123_p6_muon_linear_summary_results.md)。

2026-11-23 新P6线性接冻结BCE完成：4720周/16全期/96年度，旧对照复现；10bp60.01%/24.96%，30bp33.45%/31.96%。相对新P6直接BCE点估计改善，增量区间跨零；[结果](research_20261123_p6_linear_frozen_bce_results.md)。

2026-11-23 新P6线性原生BCE登记：用户选择新精排名单/新P6向量/对应标签；沿旧40/10、473/123/295、六头100步f10及两费档。旧法训练期样本内表示/名单限制明确，等待现有逐更新批，未有新绩效。[协议](research_20261123_p6_linear_native_bce_protocol.md)。

2026-11-23 新P6线性原生BCE监督4152已启动、waiting_dependency。560输入/381源码副本冻结，自检及418周实际名单覆盖通过；前序逐更新批encoding，尚无新GPU/六头训练。训练期样本内边界沿旧法保留。[交接](research_20261123_p6_linear_native_bce_results.md)。

2026-11-23 新P6原生BCE首次GPU导出失败：旧473中30周在新P6既定规则下无available股票，空max只是次级报错。未训练六头；不删周/改mask/补零，待用户选择匹配443或旧输入473桥接。[交接](research_20261123_p6_linear_native_bce_results.md)。

2026-11-23 [BCE逐更新验收](research_20261123_bce_local_updates_acceptance_results.md)：600头、八锁定选择、40指标11800周通过。原132/删153/加141/删加135；八信号未超旧BCE，未读未选候选测试，不确认旧best邻域稳定。

2026-11-23 用户批准新旧443周配对BCE：仅去除已核30空available训练周，保留原123/295，12头各100步；旧473冻结信号独立参考。原473失败批留存，不改mask/补零。[协议](research_20261123_p6_linear_native_bce443_protocol.md)。

2026-11-23 [旧best邻域](research_20261123_bce_best_neighborhood_status.md)入队：三seed各自144/96/288±12，150头；验证先锁，784指标231280周只诊断。CPU/计划检查通过，尚无绩效。

2026-11-23 443配对BCE监督12636已启动waiting_gpu（9496持锁）；473原训练器100步/选轮/权重精确回归、实际443训练/scaler、首保留周真实P6 CPU forward通过。12实验头未训练；原失败批保留，日期/预算按用户修订。[交接](research_20261123_p6_linear_native_bce443_results.md)。

2026-11-23 [旧best邻域验收](research_20261123_bce_best_neighborhood_acceptance_results.md)：784指标231280周通过；验证两增强锁+4后39.14/20.95%、42.28/23.53%，低于旧。同步固定5%±1较稳，扩至±12和seed44单动退步，非宽平台。

2026-11-23 [旧BCE架构损失口径澄清](research_20261123_bce_comparison_conditions.md)：核原报告/metrics/quality及执行代码，44.69bp/周和24.92%年化同曲线；补齐各方法准确率及283/295周/仓位/费用差别。不新增实验。

2026-11-23 [旧向量融合](research_20261123_bce_vector_fusion_results.md)完成：24头/80指标，原三头复现，原始均值/对齐均值/拼接单头未超原；学习曲线独立108头运行，未称规模律。

## 2026-11-23 新P6线性443周配对BCE完成

固定5%全切换：新443周BCE年化20.83%/MDD53.21%/Sharpe0.714，匹配旧443周为51.39%/24.96%，原473冻结参考为60.01%/24.96%。严格只排除既定available全空30周，不再删周；两家族各三编码器×0/5%、原100步f10。新旧配对不是纯编码器因素，旧443对旧473包含统计及采样变化。[完整结果](research_20261123_p6_linear_native_bce443_results.md)。

2026-11-24 [BCE头学习曲线](research_20261124_bce_learning_curve_results.md)完成：108头、36验证配置、16指标4720周；N128验证所选测试退步，原100预算路径复现，未建立scalinglaw，不称小样本普遍更好。

2026-11-24 原生/迁移BCE只读诊断：同新标签旧47357.29%/AUC.551，新44350.51%/.490，历史标签一致86.78%。新增输入通道代码审查及已有控制证据归档；未训练/调阈值，不声称唯一机制或未来优势。[报告](research_20261124_bce_native_transfer_diagnosis_results.md)。

2026-11-24 [固定数据仅扩宽](research_20261124_bce_width_only_results.md)完成：48全切换0/5%年化53.83/34.09、54.09/34.36%，高于32；64退步，验证却选64，48区间跨0，仅历史候选，不测试倒选升级。

## 2026-11-24 固定新P6标签的BCE状态通道消融登记

固定新P6标签的BCE状态通道消融（2026-11-24登记）：[协议](research_20261124_bce_state_channel_protocol.md)。旧z、新z、新z＋市场/预测状态，三组同新名单/标签443周，seed42–44各0/5%，18头100步f10；当前准备中。

## 2026-11-24 BCE状态通道消融完成

固定新P6标签的BCE状态通道消融（2026-11-24完成）：[协议](research_20261124_bce_state_channel_protocol.md) · [全部结果](research_20261124_bce_state_channel_results.md)。new_state_fixed5 10bp年化35.99%/MDD54.49%；new_state_fixed5 30bp年化10.21%/MDD60.32%；new_z_fixed5 10bp年化20.83%/MDD53.21%；new_z_fixed5 30bp年化-1.99%/MDD59.70%；old_z_fixed5 10bp年化11.77%/MDD49.34%；old_z_fixed5 30bp年化-9.45%/MDD69.35%。18头1800步、同名单/标签及父new_z六头复现通过。

## 2026-11-24 BCE状态通道独立验收与判决

同新名单/标签的三组18头完成，原生对照六头逐步/权重精确复现。补状态主费35.99%/MDD54.49%，压力10.21%/60.32%，较新z收益升、回撤略升；删三大贡献周后增量转负，AUC仍.505。旧z按新任务重训11.77/−9.45%，说明旧冻结优势不能单归因旧z。4720周与32指标独立复算通过，两次训练前实现修复原件保留。维持当前baseline。[结论](research_20261124_bce_state_channel_review.md)。


2026-12-01｜pretrained-old-bce128-v1｜planned：[冻结协议](research_20261201_pretrained_old_bce128_protocol.md)。按用户指定恢复原473周与40/10标签、旧LegPool/f10，只换Kronos/Chronos表示并学习投影128、不做PCA；24头2400步，旧六头复现+恒等适配器控制，旧/当前baseline双book回放。共享GPU排队，未读本批测试。


2026-12-01｜pretrained-old-bce128-v1｜waiting_gpu：旧473周BCE接外部embedding可学习128维投影：[冻结协议](research_20261201_pretrained_old_bce128_protocol.md) · [实际进度](research_20261201_pretrained_old_bce128_status.md) · [冻结源码恢复04](research_20261201_pretrained_old_bce128_recovery04.md)。保留旧40/10、LegPool/f10和473/123/295，无PCA；CPU12/24头及1200步完成，六测试、旧六头参数/曲线和1770参考周账通过。原等待PID39940消失后已归档死锁/日志；根financial_return被并行研究修改，恢复器逐项核原manifest且仅将该路径重定向到同SHA冻结副本，主PID36228重新等待DyT释放GPU。尚无新候选测试结论。


2026-12-01｜pretrained-old-bce128-v1｜complete：旧473周BCE外部表示128维投影（2026-12-01完成）：[协议](research_20261201_pretrained_old_bce128_protocol.md) · [双book对照与验收](research_20261201_pretrained_old_bce128_results.md)。24头2400步、10030周账及旧六头参数/曲线复现通过；原634冻结baseline另列；历史已读及外部预训练重叠限制仍在，未自动替换baseline。


2026-12-01｜pretrained-old-bce128-v1｜最终判决：旧473周BCE接外部可学习128维投影（2026-12-01完成）：[判决与验收](research_20261201_pretrained_old_bce128_review.md) · [完整机器表](research_20261201_pretrained_old_bce128_results.md) · [协议](research_20261201_pretrained_old_bce128_protocol.md)。24头2400步、10030周账及102指标通过，旧六头参数误差0。当前P6线性book固定5% Kronos净年化32.53/7.69%、Chronos20.15/−1.52%，登记baseline60.01/33.45%；两者回撤更大，旧book亦退步。原634冻结参考与708公共任务分列；历史已读与预训练重叠限制保留，按停止线不扩训、不改baseline。


2026-12-01｜pretrained-old-bce128-diagnosis｜complete，只读：旧BCE外部embedding差距诊断（2026-12-01只读完成）：[曲线、梯度、取层与冻结分析](research_20261201_pretrained_old_bce128_diagnosis.md)。Kronos两头best6早于冻结、训练拟合显著强于验证；六外部头所选点投影梯度与验证均冲突。实际D→128→32两层共同f10，Chronos取历史末patch而预测头用forecast-query，实例loc/scale未接头。不能分摊因果；建议先单独放开新adapter再比取法，未新增训练/测试预测或更改队列。


2026-12-01｜multiview-bridge-v1｜planned：多视图时序桥接（2026-12-01登记）：[冻结协议](research_20261201_multiview_bridge_protocol.md) · [运行交接](research_20261201_multiview_bridge_status.md)。借鉴视觉多模态的非线性128适配、分腿查询和零初始化残差；Kronos2状态、Chronos六通道各2状态、30维尺度旁路。固定473/123/295和708增强，8臂×三seed共24头2400步；集中系统worker执行，GPU排在原soft-pool链之后，不改baseline。


2026-12-01｜multiview-bridge-v1｜running：多视图时序桥接（2026-12-01运行）：[架构说明](research_20261201_multiview_bridge_architecture.md) · [冻结协议](research_20261201_multiview_bridge_protocol.md) · [实际状态](research_20261201_multiview_bridge_status.md)。a003经冻结动态依赖门恢复；12/24 CPU头已完成，前10步冻结对照误差≤2.4e-7，Kronos新token已完成、Chronos编码中。多token＋非线性128适配＋30维状态＋分腿查询及零初始化baseline残差；同473/123/295和708增强，24头2400步，尚无新候选测试结果。


2026-12-01 | multiview-bridge-v1 execution follow-up | One-shot same-thread completion callback registered; original 31 jobs unchanged. 22 tests and ephemeral CLI probe passed; first real terminal resume pending. [Protocol and evidence](research_20261201_research_chat_callback.md).


2026-12-01｜multiview-bridge-v1｜complete：多视图时序桥接（2026-12-01完成）：[协议](research_20261201_multiview_bridge_protocol.md) · [完整对照](research_20261201_multiview_bridge_results.md)。24头2400步、13570周账及138指标完成，FREE/尺度/查询/原baseline残差配对齐备；历史已读，不自动改baseline。


2026-12-01 | multiview-bridge-v1 final acceptance | 31 research jobs exit0; 24 heads/2400 updates/13570 weekly rows/138 metric rows/4130 references independently passed. FUSION all-short; BASE_FUSION direction changes0, so matching baseline is fallback. FREE_C 33.29/9.20% vs baseline60.01/33.45%; stop expansion. [Review](research_20261201_multiview_bridge_review.md). Callback failed with active-writer conflict, evidence preserved.

2026-12-03｜side-experts-v1｜已登记。[独立多空专家与情景收益协议](research_20261203_side_experts_protocol.md)。分腿、损失、固定仓位及事后选择均预先锁定。

2026-12-03｜side-experts-v1 完成。两费全验证四指标提高，2018–2019退步。[首批验收](research_20261203_side_experts_results.md)。breadth-payoffs-v1 已登记，按预测的上涨比例及正负幅度直接计算组合收益，[协议](research_20261203_breadth_payoffs_protocol.md)。

2026-12-03｜独立多空专家。日线均值回归过验证，历史主费5.17%/37.89%；海外波动未过回撤；三份经济预测等额分仓改善全验证但早期回报落后。公司特征纯腿另行登记。[日线](research_20261203_breadth_payoffs_results.md) · [海外](research_20261203_overseas_risk_results.md) · [分仓](research_20261203_expert_consensus_results.md) · [选股](research_20261203_characteristic_books_protocol.md)。

2026-12-04｜p6-head-refit-v1｜12:19进度：20/40个八轮前缀、20/40个精排头、3/12个方向头已按预算验收，30/62项退出0且无失败。M30在构造方向训练名单，BETA训练完成，RELATIVE/SECTOR前缀待调度；尚无最终收益与回撤，未更改协议或队列优先级。[实时状态](research_20261203_p6_head_refit_status.md)
