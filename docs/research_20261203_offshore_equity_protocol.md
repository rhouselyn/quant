# 境外中国股票相对强弱与独立两腿现金选择

2026-12-03，Asia/Shanghai，offshore-equity-v1/a001。宽度及日历在相同名单双向交叉后，主要历史损失发生在选择多空时。新批检验一种交易前可解释的信息，即香港上市中国大盘股相对于港股、美股的跨月强弱。固定用iShares发行人网页的1万美元投资增长月序列，FXI代表在港上市的中国大盘股，EWH代表香港股票，IVV代表美国大盘股。保留网页原件、日期、归一化序列及SHA。当前回溯快照缺少逐日历史版本，每月结束后固定再延迟32个自然日才容许使用，且拒绝间断月份。未来修订仍是限制。[FXI](https://www.ishares.com/us/products/239536/ishares-china-largecap-etf) · [EWH](https://www.ishares.com/us/products/239657/ishares-msci-hong-kong-etf) · [IVV](https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf)

固定9项境外特征。以1、3、12个月为间隔分别取FXI对数增长、FXI减EWH对数增长、FXI减IVV对数增长。在完整的匹配训练周上估计三个模型，OFF只用以上九项，LOCAL只用国证A指原30个日线因子，JOINT合并两组。使用截至2017年底已经成熟的BQ_F0_r2简单收益，在事前已观察股票中每周至少30只，预测下个持有期的等权市场简单回报。以训练期四分位距和中位数缩放各因子，截到±4。输入保持线性，以52倍斜率平方惩罚的岭回归拟合；每个市场变量对预期收益都有可直接导出的带符号贡献。三模型使用同一组训练周，决策时的缺观察以训练中位数替代。正式方向只在单独基线账户中使用。

三个头均用首批训练的股票条件残差加载各自实际名单，以训练上涨先验平均两情景剩余收益。原多选PAIR_REPLACE、原空选M6FROZEN；两侧按实际目标数量估值，空侧扣持有日数借券。OFF、LOCAL、JOINT各以满仓方向比较两侧预计净收益。CASH单独检验留现，用JOINT预测在多、空、现金三个动作中取最高，现金预期收益0。纯多和纯空各对照一直持有本侧，仅在JOINT预计本侧收益为正时持仓，另一侧始终为零。加入资金门槛等候选改动需另行登记。

两费档和同一153周验证、295周已读历史沿用既有登记。组合要求双费净年化、净周均、回撤、Sharpe与早期/2020分期门，历史增加截至2025年门。单腿分别要求双费四项严格超过同侧固定，只有通过验证的腿进入已读历史复检。完整列周均增量、8周分块区间、仓位记录。单腿复检通过仅表示相对于同侧对照有改善。冻结脚本、三份外部原件指纹、训练快照、比较参考、依赖均列在manifest。CPU系统worker依次完成时钟和闭式拟合恢复检查、确定性训练、验证、锁后历史，预计2–6分钟。入口 `python scripts/run_offshore_equity.py publish a001`。材料位于 `outputs/offshore_equity_inputs_v1` 及 `outputs/offshore_equity_v1/a001`。[择时归因](research_20261203_side_book_attribution_results.md) · [首批股票残差模型](research_20261203_side_experts_protocol.md)
