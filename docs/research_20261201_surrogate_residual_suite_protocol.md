# 2026-12-01 代理预测残差与 P6 结构适配协议

记录 ID：`surrogate_residual_suite_v1`。时区：Asia/Shanghai。状态：planned，执行后以集中 worker state、命令 receipt 和 `outputs/surrogate_residual_suite_v1/*/complete.json` 交叉核对。父实验为登记组合 baseline、多视图桥接和 P6-Muon 五 seed；不替换任何登记 baseline。

修订：a001 在 dry-run 后发现把连续收益差直接作为 BCE 标签；原多视图任务实际使用 `gap>0`。a001 冻结原件与 worker receipt 保留但不作研究结论，a002 显式二值化并完全重算方向层，主干层公式未变。a002 使用新 attempt/job ID，不改写 a001 manifest。

## 问题与实验集合

论文的可检验主张不是“把外部预测直接拼接”，而是先去掉它能被已有模型解释的部分，再检验创新项。首层固定旧 BCE 基准 logit `b_t`，对 Kronos/Chronos 周度代理 `s_t` 仅在 473 个训练周拟合

`u_t = s_t - G(1, b_t, tanh(b_t))`，

之后只在 123 个验证周从固定 `{-1,-.5,-.25,0,.25,.5,1}` 锁 `b_t + theta*u_t`。比较 `BASE / RAW-K / RAW-C / RESID-K / RESID-C / RESID-KC / SHUFFLE-KC`，295 个测试周只作已读历史复检；完整登记组合按原 P6-Muon 线性 20/10、全多/全空和 10/30bp 费用回放。验证门为最佳残差 BCE 至少比 BASE 低 .002 且同时优于两条 RAW 控制。

主干层不把仅覆盖每周 50 个篮子成员的外部 token 冒充全截面输入。固定 P6-Muon 五 seed 排名集成为 `b_it`，用原 P6 同 seed 锁定预测作结构代理 `s_it`，以 P6-Muon 的市场、行业、个股三项拟合 `G`，得到 `u_it=s_it-G(.)`，并作精确分解：

`u_it = u_t^M + u_gt^G + u_it^A`，其中行业项按当周股票数加权后市场均值为零，个股项在行业内均值为零。比较 `BASE / RAW / RESID / HIER(G,A) / SHUFFLE`。市场共同项不改变截面名次，只记录而不伪称选股增益。

2018–2019 拟合目标残差，2020 只从固定 ridge 网格 `.01/.1/1/10/100` 选惩罚；锁后用完整 2018–2020 重拟合，2021+ 复检。2020 门为 10bp LS50：HIER Sharpe 至少高 BASE .05、净均值至少高 1bp/周且高于 SHUFFLE。测试结果不释放后续训练。

## 边界、资源和停止线

- Kronos/Chronos 是时间序列基础模型代理，不是论文中的文本 LLM；预训练语料重叠未消除。原多视图头的训练期预测不是 OOF，故周度层仅作验证锁定的探索性迁移。
- 原 P6 是数学结构代理，不是外部模型。主干实验回答“正交残差和层级分解是否在当前全截面 seam 有边际信息”，不回答 LLM 是否能改善个股预测。
- 外部 token 缓存不覆盖全截面，当前不登记外部 token 末层解冻。只有两条验证门都通过且取得全截面、事前可得的外部表示，才新增独立训练 attempt；测试赢家不能触发扩训。
- 当前 DyT→行业残差→soft-pool 恢复链继续独占其 GPU 次序。本批四个任务全为 CPU，经 `QuantResearchWorker` 的冻结 attempt 执行，不打断、不迁移旧链。
- 主要输出为概率质量、L20/S10/LS50 的 CAGR/Sharpe/MDD/换手、8 周块配对区间、验证锁、正交系数和逐周账本。任一基准账本不能逐位复现、分解不闭合、输入哈希改变或依赖失败即停止。

## 入口与证据

实现：`scripts/run_surrogate_residual_suite.py`；测试：`tests/test_surrogate_residual_suite.py`；输出：`outputs/surrogate_residual_suite_v1`。登记命令使用既有外部模型 venv：

`outputs/pretrained_longshort_v1/venv/Scripts/python.exe -B -u scripts/run_surrogate_residual_suite.py register`

attempt 固定源码、协议、P6/P6-Muon 锁定分数、原订单面板、方向 logits/标签及评价原件的绝对路径 SHA256；失败修订使用新 attempt/ID，不覆盖 a001。
