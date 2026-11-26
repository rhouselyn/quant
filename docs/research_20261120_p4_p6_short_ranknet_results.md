# P4、P6 空侧跨界 RankNet 与多切空首周试验

状态完成。[协议](research_20261120_p4_p6_short_ranknet_protocol.md)。八个新训主干各八轮。共同冻结 BCE 与双费档。

## 结论

- **P4** 的首周规则全期累计净收益高于原版。去掉 2026 后，两档分别少 18.20、7.63 个百分点，最大回撤增加 0.84、2.01 个百分点，扣费周均差为 −1.29、−1.37 bp。去掉自身最强三周后，两档均为 0/4 个 seed 改善周均净收益。
- **P6** 的首周规则在 2021–2025 两档累计净收益均高于原版，分别多 33.34、12.92 个百分点。扣费周均差为 +2.81、+2.65 bp，均为 4/4 个 seed 为正，8 周移动块 95% 区间均跨零。去掉最强一周仍有收益增量，30 bp 档最大回撤仍下降 1.06 个百分点，10 bp 档回撤增加 0.29 个百分点。去掉三周后两档累计收益差转负，去掉五周后两档最大回撤也高于原版。
- 相对全程新空腿，P6 首周规则在去掉 2026 和最强五周后，两档仍分别多 8.25、2.89 个百分点累计净收益，最大回撤分别少 1.15、0.58 个百分点。P4 在 2021–2025 两组净收益接近。两家族首周对全程新空腿的各自删周配对区间均跨零。

下表为首周规则减原版，单元格依次为累计净收益差和最大回撤差，单位为百分点。正回撤差代表回撤增大。先逐 seed 计算，再对四个 seed 等权平均。先去掉 2026，随后按各家族 10 bp 档的四 seed 同周平均净增量选最强周，相同周同时从该家族三组、两档、四个 seed 剔除。保留剩余周原有换仓和借券费用，按保留周重算累计净值和回撤。

| 主干 | 单边费 | 2021–2025 | 再去最强 1 周 | 再去最强 3 周 | 再去最强 5 周 |
| --- | --- | --- | --- | --- | --- |
| P4 | 10 bp | −18.20 / +0.84 | −29.40 / +0.84 | −37.08 / +0.90 | −43.57 / +1.12 |
| P4 | 30 bp | −7.63 / +2.01 | −12.07 / +2.01 | −15.19 / +2.47 | −17.96 / +3.29 |
| P6 | 10 bp | +33.34 / −0.03 | +16.84 / +0.29 | −1.44 / +1.73 | −18.46 / +1.79 |
| P6 | 30 bp | +12.92 / −2.67 | +6.34 / −1.06 | −1.15 / +0.01 | −8.20 / +0.95 |

P4 前五周依次为 2024-03-15、2021-11-19、2024-11-08、2023-09-01、2023-05-19。P6 为 2023-12-15、2022-12-30、2025-02-07、2022-11-04、2024-03-15。日期按信号决策周登记。排名使用已读历史的实现收益，删周用于检验收益集中度。四个 seed 共用行情，前瞻验证另行登记。

## 自动接续与验收

北京时间 11 月 20 日 12:14:40，P6 Muon 前序批完成。23:27:19，P 系列线性前序批完整报告验收。原监督 PID 25040 随后于 23:27:46 自动取得 GPU 锁并启动 P4 seed43，约晚 28 秒，无人工重启。11 月 21 日 00:29:47 切到 P6 seed43，02:33:37 八份新验证锁全部齐备并启动历史评分，03:00:37 八份历史分数齐备并释放本批 GPU 锁，03:08:24 报告完成。错误日志为空，监督进程正常退出。

独立复核了输入 manifest、原版和新训共 16 份验证锁、八份实际 CUDA 梯度校准及冻结 BCE 首周动作。按 14,160 条周账复算毛收益扣交易与借券费、384 条累计净收益和回撤、96 条配对点估计，并核对 288 条逐年指标已落盘。10 bp 与 30 bp 档分别搭配 8.35% 与 12% 年借券费。三组均固定各家族同 seed 原多腿。共同路径 295 个信号周，截至 2026-10-09，2021–2025 有 255 周，BCE 触发多切空 25 次。

批次本机产物在 `outputs/p4_p6_short_ranknet_v1/`，保留 `input_manifest.json`、`validation_locks.json`、`weekly.parquet`、`performance.csv`、`paired.csv`、`yearly.csv` 和 `excluded_dates.csv`。验收产物 `complete.json` 的 SHA-256 为 `501cf83e58294a6c4e32e6ee312feedb5e323165e2ed557b860d64eb80b1c482`。原始产物仅本机，未另行备份。运行入口为 `python -u scripts/run_p4_p6_short_ranknet.py --run`，以当时冻结源码与 manifest 为准。

## 2021–2025 与全期

| family | fee | scope | arm | cagr_pct | net_pct | mdd_pct |
| --- | --- | --- | --- | --- | --- | --- |
| P4 | 10 | full | ALWAYS_NEW | 36.83 | 518.16 | 29.61 |
| P4 | 10 | full | FIRST_SHORT | 36.92 | 523.16 | 29.69 |
| P4 | 10 | full | ORIGINAL | 35.93 | 500.55 | 28.85 |
| P4 | 10 | through_2025 | ALWAYS_NEW | 33.38 | 322.39 | 29.61 |
| P4 | 10 | through_2025 | FIRST_SHORT | 33.22 | 322.19 | 29.69 |
| P4 | 10 | through_2025 | ORIGINAL | 34.19 | 340.39 | 28.85 |
| P4 | 30 | full | ALWAYS_NEW | 13.29 | 108.87 | 52.58 |
| P4 | 30 | full | FIRST_SHORT | 13.34 | 110.46 | 51.65 |
| P4 | 30 | full | ORIGINAL | 12.57 | 103.12 | 49.64 |
| P4 | 30 | through_2025 | ALWAYS_NEW | 10.39 | 64.92 | 52.58 |
| P4 | 30 | through_2025 | FIRST_SHORT | 10.24 | 64.78 | 51.65 |
| P4 | 30 | through_2025 | ORIGINAL | 11.1 | 72.41 | 49.64 |
| P6 | 10 | full | ALWAYS_NEW | 42.03 | 660.96 | 28.74 |
| P6 | 10 | full | FIRST_SHORT | 42.25 | 666.64 | 28.99 |
| P6 | 10 | full | ORIGINAL | 41.23 | 638.2 | 29.02 |
| P6 | 10 | through_2025 | ALWAYS_NEW | 37.72 | 395.15 | 28.74 |
| P6 | 10 | through_2025 | FIRST_SHORT | 38.31 | 406.49 | 28.99 |
| P6 | 10 | through_2025 | ORIGINAL | 36.38 | 373.15 | 29.02 |
| P6 | 30 | full | ALWAYS_NEW | 18.44 | 166.83 | 45.28 |
| P6 | 30 | full | FIRST_SHORT | 18.57 | 167.97 | 44.58 |
| P6 | 30 | full | ORIGINAL | 17.79 | 158.79 | 47.26 |
| P6 | 30 | through_2025 | ALWAYS_NEW | 14.9 | 100.65 | 45.28 |
| P6 | 30 | through_2025 | FIRST_SHORT | 15.33 | 104.72 | 44.58 |
| P6 | 30 | through_2025 | ORIGINAL | 13.81 | 91.8 | 47.26 |

## 删周后的累计净收益和最大回撤

| family | fee | scope | arm | net_pct | mdd_pct |
| --- | --- | --- | --- | --- | --- |
| P4 | 10 | own_top1 | ALWAYS_NEW | 314.88 | 29.61 |
| P4 | 10 | own_top1 | FIRST_SHORT | 314.48 | 29.69 |
| P4 | 10 | own_top1 | ORIGINAL | 343.87 | 28.85 |
| P4 | 10 | own_top3 | ALWAYS_NEW | 287.77 | 29.61 |
| P4 | 10 | own_top3 | FIRST_SHORT | 287.71 | 29.69 |
| P4 | 10 | own_top3 | ORIGINAL | 324.79 | 28.79 |
| P4 | 10 | own_top5 | ALWAYS_NEW | 269.0 | 32.11 |
| P4 | 10 | own_top5 | FIRST_SHORT | 268.58 | 30.51 |
| P4 | 10 | own_top5 | ORIGINAL | 312.15 | 29.39 |
| P4 | 10 | prior_b0_top1 | ALWAYS_NEW | 318.0 | 29.61 |
| P4 | 10 | prior_b0_top1 | FIRST_SHORT | 317.99 | 29.69 |
| P4 | 10 | prior_b0_top1 | ORIGINAL | 332.0 | 28.85 |
| P4 | 10 | prior_b0_top3 | ALWAYS_NEW | 279.65 | 29.61 |
| P4 | 10 | prior_b0_top3 | FIRST_SHORT | 280.18 | 29.69 |
| P4 | 10 | prior_b0_top3 | ORIGINAL | 286.25 | 28.79 |
| P4 | 10 | prior_b0_top5 | ALWAYS_NEW | 249.14 | 31.63 |
| P4 | 10 | prior_b0_top5 | FIRST_SHORT | 249.45 | 30.37 |
| P4 | 10 | prior_b0_top5 | ORIGINAL | 259.64 | 29.25 |
| P4 | 30 | own_top1 | ALWAYS_NEW | 62.76 | 52.58 |
| P4 | 30 | own_top1 | FIRST_SHORT | 62.53 | 51.65 |
| P4 | 30 | own_top1 | ORIGINAL | 74.61 | 49.64 |
| P4 | 30 | own_top3 | ALWAYS_NEW | 53.49 | 52.97 |
| P4 | 30 | own_top3 | FIRST_SHORT | 53.41 | 52.04 |
| P4 | 30 | own_top3 | ORIGINAL | 68.6 | 49.57 |
| P4 | 30 | own_top5 | ALWAYS_NEW | 47.4 | 54.83 |
| P4 | 30 | own_top5 | FIRST_SHORT | 47.18 | 53.96 |
| P4 | 30 | own_top5 | ORIGINAL | 65.13 | 50.67 |
| P4 | 30 | prior_b0_top1 | ALWAYS_NEW | 64.0 | 52.58 |
| P4 | 30 | prior_b0_top1 | FIRST_SHORT | 63.93 | 51.65 |
| P4 | 30 | prior_b0_top1 | ORIGINAL | 69.91 | 49.64 |
| P4 | 30 | prior_b0_top3 | ALWAYS_NEW | 50.3 | 52.86 |
| P4 | 30 | prior_b0_top3 | FIRST_SHORT | 50.45 | 51.94 |
| P4 | 30 | prior_b0_top3 | ORIGINAL | 53.28 | 49.89 |
| P4 | 30 | prior_b0_top5 | ALWAYS_NEW | 39.5 | 54.44 |
| P4 | 30 | prior_b0_top5 | FIRST_SHORT | 39.56 | 53.56 |
| P4 | 30 | prior_b0_top5 | ORIGINAL | 44.04 | 51.22 |
| P6 | 10 | own_top1 | ALWAYS_NEW | 360.71 | 31.2 |
| P6 | 10 | own_top1 | FIRST_SHORT | 369.84 | 30.28 |
| P6 | 10 | own_top1 | ORIGINAL | 353.0 | 29.99 |
| P6 | 10 | own_top3 | ALWAYS_NEW | 393.9 | 31.3 |
| P6 | 10 | own_top3 | FIRST_SHORT | 402.85 | 30.15 |
| P6 | 10 | own_top3 | ORIGINAL | 404.29 | 28.42 |
| P6 | 10 | own_top5 | ALWAYS_NEW | 378.07 | 31.36 |
| P6 | 10 | own_top5 | FIRST_SHORT | 386.31 | 30.21 |
| P6 | 10 | own_top5 | ORIGINAL | 404.78 | 28.42 |
| P6 | 10 | prior_b0_top1 | ALWAYS_NEW | 393.05 | 28.74 |
| P6 | 10 | prior_b0_top1 | FIRST_SHORT | 404.28 | 28.99 |
| P6 | 10 | prior_b0_top1 | ORIGINAL | 361.69 | 29.02 |
| P6 | 10 | prior_b0_top3 | ALWAYS_NEW | 343.83 | 28.67 |
| P6 | 10 | prior_b0_top3 | FIRST_SHORT | 353.92 | 28.92 |
| P6 | 10 | prior_b0_top3 | ORIGINAL | 319.24 | 28.8 |
| P6 | 10 | prior_b0_top5 | ALWAYS_NEW | 313.63 | 29.05 |
| P6 | 10 | prior_b0_top5 | FIRST_SHORT | 323.88 | 28.92 |
| P6 | 10 | prior_b0_top5 | ORIGINAL | 289.03 | 29.06 |
| P6 | 30 | own_top1 | ALWAYS_NEW | 87.54 | 48.87 |
| P6 | 30 | own_top1 | FIRST_SHORT | 90.77 | 48.28 |
| P6 | 30 | own_top1 | ORIGINAL | 84.43 | 49.34 |
| P6 | 30 | own_top3 | ALWAYS_NEW | 103.05 | 47.52 |
| P6 | 30 | own_top3 | FIRST_SHORT | 106.19 | 46.92 |
| P6 | 30 | own_top3 | ORIGINAL | 107.33 | 46.92 |
| P6 | 30 | own_top5 | ALWAYS_NEW | 98.38 | 48.01 |
| P6 | 30 | own_top5 | FIRST_SHORT | 101.27 | 47.43 |
| P6 | 30 | own_top5 | ORIGINAL | 109.48 | 46.48 |
| P6 | 30 | prior_b0_top1 | ALWAYS_NEW | 100.69 | 45.28 |
| P6 | 30 | prior_b0_top1 | FIRST_SHORT | 104.74 | 44.58 |
| P6 | 30 | prior_b0_top1 | ORIGINAL | 88.12 | 47.26 |
| P6 | 30 | prior_b0_top3 | ALWAYS_NEW | 82.28 | 45.58 |
| P6 | 30 | prior_b0_top3 | FIRST_SHORT | 85.95 | 44.88 |
| P6 | 30 | prior_b0_top3 | ORIGINAL | 72.42 | 46.92 |
| P6 | 30 | prior_b0_top5 | ALWAYS_NEW | 71.45 | 46.7 |
| P6 | 30 | prior_b0_top5 | FIRST_SHORT | 75.24 | 45.99 |
| P6 | 30 | prior_b0_top5 | ORIGINAL | 61.47 | 48.27 |

## 首周及全程相对对照的周差与回撤差

| family | fee | arm | reference | scope | weeks | seeds_positive | mdd_delta_pp | delta_bp | low_bp | high_bp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 10 | ALWAYS_NEW | ORIGINAL | full | 295 | 2 | 0.76 | 1.54 | -4.32 | 7.36 |
| P4 | 10 | ALWAYS_NEW | ORIGINAL | through_2025 | 255 | 1 | 0.76 | -0.93 | -6.87 | 4.37 |
| P4 | 10 | ALWAYS_NEW | ORIGINAL | prior_b0_top1 | 254 | 1 | 0.76 | -0.57 | -6.63 | 4.98 |
| P4 | 10 | ALWAYS_NEW | ORIGINAL | prior_b0_top3 | 252 | 1 | 0.82 | 0.06 | -6.25 | 5.86 |
| P4 | 10 | ALWAYS_NEW | ORIGINAL | prior_b0_top5 | 250 | 1 | 2.38 | -0.41 | -6.76 | 5.44 |
| P4 | 10 | ALWAYS_NEW | ORIGINAL | own_top1 | 254 | 1 | 0.76 | -2.01 | -7.88 | 3.17 |
| P4 | 10 | ALWAYS_NEW | ORIGINAL | own_top3 | 252 | 1 | 0.82 | -3.14 | -9.18 | 2.1 |
| P4 | 10 | ALWAYS_NEW | ORIGINAL | own_top5 | 250 | 1 | 2.72 | -3.88 | -9.97 | 1.41 |
| P4 | 10 | FIRST_SHORT | ORIGINAL | full | 295 | 2 | 0.84 | 1.59 | -3.84 | 6.72 |
| P4 | 10 | FIRST_SHORT | ORIGINAL | through_2025 | 255 | 1 | 0.84 | -1.29 | -6.22 | 3.22 |
| P4 | 10 | FIRST_SHORT | ORIGINAL | prior_b0_top1 | 254 | 1 | 0.84 | -0.93 | -5.87 | 3.5 |
| P4 | 10 | FIRST_SHORT | ORIGINAL | prior_b0_top3 | 252 | 2 | 0.9 | -0.3 | -5.13 | 4.04 |
| P4 | 10 | FIRST_SHORT | ORIGINAL | prior_b0_top5 | 250 | 2 | 1.12 | -0.78 | -5.66 | 3.59 |
| P4 | 10 | FIRST_SHORT | ORIGINAL | own_top1 | 254 | 1 | 0.84 | -2.37 | -6.92 | 1.3 |
| P4 | 10 | FIRST_SHORT | ORIGINAL | own_top3 | 252 | 0 | 0.9 | -3.5 | -8.55 | 0.21 |
| P4 | 10 | FIRST_SHORT | ORIGINAL | own_top5 | 250 | 0 | 1.12 | -4.25 | -9.13 | -0.88 |
| P4 | 10 | FIRST_SHORT | ALWAYS_NEW | full | 295 | 1 | 0.08 | 0.05 | -4.34 | 4.18 |
| P4 | 10 | FIRST_SHORT | ALWAYS_NEW | through_2025 | 255 | 1 | 0.08 | -0.36 | -5.12 | 4.61 |
| P4 | 10 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top1 | 254 | 1 | 0.08 | -0.36 | -5.13 | 4.62 |
| P4 | 10 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top3 | 252 | 1 | 0.08 | -0.36 | -5.19 | 4.64 |
| P4 | 10 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top5 | 250 | 1 | -1.26 | -0.36 | -5.23 | 4.67 |
| P4 | 10 | FIRST_SHORT | ALWAYS_NEW | own_top1 | 254 | 1 | 0.08 | -0.36 | -5.12 | 4.64 |
| P4 | 10 | FIRST_SHORT | ALWAYS_NEW | own_top3 | 252 | 1 | 0.08 | -0.36 | -5.16 | 4.67 |
| P4 | 10 | FIRST_SHORT | ALWAYS_NEW | own_top5 | 250 | 1 | -1.6 | -0.36 | -5.19 | 4.71 |
| P4 | 30 | ALWAYS_NEW | ORIGINAL | full | 295 | 2 | 2.94 | 1.49 | -4.36 | 7.31 |
| P4 | 30 | ALWAYS_NEW | ORIGINAL | through_2025 | 255 | 1 | 2.94 | -0.98 | -6.94 | 4.31 |
| P4 | 30 | ALWAYS_NEW | ORIGINAL | prior_b0_top1 | 254 | 1 | 2.94 | -0.63 | -6.67 | 4.94 |
| P4 | 30 | ALWAYS_NEW | ORIGINAL | prior_b0_top3 | 252 | 1 | 2.97 | 0.01 | -6.31 | 5.81 |
| P4 | 30 | ALWAYS_NEW | ORIGINAL | prior_b0_top5 | 250 | 1 | 3.22 | -0.47 | -6.78 | 5.39 |
| P4 | 30 | ALWAYS_NEW | ORIGINAL | own_top1 | 254 | 1 | 2.94 | -2.06 | -7.92 | 3.11 |
| P4 | 30 | ALWAYS_NEW | ORIGINAL | own_top3 | 252 | 1 | 3.4 | -3.19 | -9.22 | 2.03 |
| P4 | 30 | ALWAYS_NEW | ORIGINAL | own_top5 | 250 | 1 | 4.16 | -3.94 | -10.01 | 1.35 |
| P4 | 30 | FIRST_SHORT | ORIGINAL | full | 295 | 2 | 2.01 | 1.5 | -3.93 | 6.67 |
| P4 | 30 | FIRST_SHORT | ORIGINAL | through_2025 | 255 | 1 | 2.01 | -1.37 | -6.31 | 3.1 |
| P4 | 30 | FIRST_SHORT | ORIGINAL | prior_b0_top1 | 254 | 1 | 2.01 | -1.02 | -5.97 | 3.41 |
| P4 | 30 | FIRST_SHORT | ORIGINAL | prior_b0_top3 | 252 | 2 | 2.05 | -0.39 | -5.22 | 3.94 |
| P4 | 30 | FIRST_SHORT | ORIGINAL | prior_b0_top5 | 250 | 2 | 2.34 | -0.87 | -5.72 | 3.49 |
| P4 | 30 | FIRST_SHORT | ORIGINAL | own_top1 | 254 | 1 | 2.01 | -2.46 | -7.02 | 1.22 |
| P4 | 30 | FIRST_SHORT | ORIGINAL | own_top3 | 252 | 0 | 2.47 | -3.58 | -8.65 | 0.12 |
| P4 | 30 | FIRST_SHORT | ORIGINAL | own_top5 | 250 | 0 | 3.29 | -4.34 | -9.21 | -0.97 |
| P4 | 30 | FIRST_SHORT | ALWAYS_NEW | full | 295 | 1 | -0.93 | 0.02 | -4.38 | 4.12 |
| P4 | 30 | FIRST_SHORT | ALWAYS_NEW | through_2025 | 255 | 1 | -0.93 | -0.39 | -5.15 | 4.56 |
| P4 | 30 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top1 | 254 | 1 | -0.93 | -0.39 | -5.19 | 4.58 |
| P4 | 30 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top3 | 252 | 1 | -0.92 | -0.4 | -5.23 | 4.61 |
| P4 | 30 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top5 | 250 | 1 | -0.88 | -0.4 | -5.27 | 4.63 |
| P4 | 30 | FIRST_SHORT | ALWAYS_NEW | own_top1 | 254 | 1 | -0.93 | -0.39 | -5.17 | 4.6 |
| P4 | 30 | FIRST_SHORT | ALWAYS_NEW | own_top3 | 252 | 1 | -0.93 | -0.4 | -5.21 | 4.63 |
| P4 | 30 | FIRST_SHORT | ALWAYS_NEW | own_top5 | 250 | 1 | -0.87 | -0.4 | -5.23 | 4.67 |
| P6 | 10 | ALWAYS_NEW | ORIGINAL | full | 295 | 2 | -0.28 | 0.74 | -5.58 | 6.84 |
| P6 | 10 | ALWAYS_NEW | ORIGINAL | through_2025 | 255 | 2 | -0.28 | 1.63 | -5.54 | 8.38 |
| P6 | 10 | ALWAYS_NEW | ORIGINAL | prior_b0_top1 | 254 | 2 | -0.28 | 2.25 | -5.18 | 9.31 |
| P6 | 10 | ALWAYS_NEW | ORIGINAL | prior_b0_top3 | 252 | 1 | -0.13 | 1.86 | -5.22 | 8.64 |
| P6 | 10 | ALWAYS_NEW | ORIGINAL | prior_b0_top5 | 250 | 1 | -0.0 | 2.08 | -5.15 | 9.02 |
| P6 | 10 | ALWAYS_NEW | ORIGINAL | own_top1 | 254 | 2 | 1.21 | 0.44 | -6.98 | 7.42 |
| P6 | 10 | ALWAYS_NEW | ORIGINAL | own_top3 | 252 | 2 | 2.88 | -1.17 | -8.72 | 5.64 |
| P6 | 10 | ALWAYS_NEW | ORIGINAL | own_top5 | 250 | 2 | 2.94 | -2.48 | -10.41 | 4.71 |
| P6 | 10 | FIRST_SHORT | ORIGINAL | full | 295 | 2 | -0.03 | 1.36 | -2.68 | 5.97 |
| P6 | 10 | FIRST_SHORT | ORIGINAL | through_2025 | 255 | 4 | -0.03 | 2.81 | -2.06 | 7.6 |
| P6 | 10 | FIRST_SHORT | ORIGINAL | prior_b0_top1 | 254 | 4 | -0.03 | 3.43 | -1.3 | 7.94 |
| P6 | 10 | FIRST_SHORT | ORIGINAL | prior_b0_top3 | 252 | 4 | 0.12 | 3.05 | -1.54 | 7.39 |
| P6 | 10 | FIRST_SHORT | ORIGINAL | prior_b0_top5 | 250 | 4 | -0.14 | 3.28 | -1.44 | 7.8 |
| P6 | 10 | FIRST_SHORT | ORIGINAL | own_top1 | 254 | 2 | 0.29 | 1.62 | -3.44 | 6.45 |
| P6 | 10 | FIRST_SHORT | ORIGINAL | own_top3 | 252 | 2 | 1.73 | 0.02 | -4.79 | 4.36 |
| P6 | 10 | FIRST_SHORT | ORIGINAL | own_top5 | 250 | 1 | 1.79 | -1.28 | -5.87 | 2.75 |
| P6 | 10 | FIRST_SHORT | ALWAYS_NEW | full | 295 | 3 | 0.25 | 0.62 | -4.73 | 7.14 |
| P6 | 10 | FIRST_SHORT | ALWAYS_NEW | through_2025 | 255 | 3 | 0.25 | 1.18 | -5.22 | 8.36 |
| P6 | 10 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top1 | 254 | 3 | 0.25 | 1.18 | -5.24 | 8.38 |
| P6 | 10 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top3 | 252 | 3 | 0.25 | 1.19 | -5.27 | 8.45 |
| P6 | 10 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top5 | 250 | 3 | -0.14 | 1.2 | -5.32 | 8.52 |
| P6 | 10 | FIRST_SHORT | ALWAYS_NEW | own_top1 | 254 | 3 | -0.92 | 1.18 | -5.22 | 8.4 |
| P6 | 10 | FIRST_SHORT | ALWAYS_NEW | own_top3 | 252 | 3 | -1.15 | 1.19 | -5.26 | 8.45 |
| P6 | 10 | FIRST_SHORT | ALWAYS_NEW | own_top5 | 250 | 3 | -1.15 | 1.2 | -5.29 | 8.55 |
| P6 | 30 | ALWAYS_NEW | ORIGINAL | full | 295 | 2 | -1.98 | 0.7 | -5.63 | 6.82 |
| P6 | 30 | ALWAYS_NEW | ORIGINAL | through_2025 | 255 | 2 | -1.98 | 1.57 | -5.59 | 8.33 |
| P6 | 30 | ALWAYS_NEW | ORIGINAL | prior_b0_top1 | 254 | 2 | -1.98 | 2.19 | -5.19 | 9.25 |
| P6 | 30 | ALWAYS_NEW | ORIGINAL | prior_b0_top3 | 252 | 1 | -1.34 | 1.8 | -5.27 | 8.58 |
| P6 | 30 | ALWAYS_NEW | ORIGINAL | prior_b0_top5 | 250 | 1 | -1.57 | 2.02 | -5.19 | 8.97 |
| P6 | 30 | ALWAYS_NEW | ORIGINAL | own_top1 | 254 | 2 | -0.46 | 0.38 | -7.01 | 7.39 |
| P6 | 30 | ALWAYS_NEW | ORIGINAL | own_top3 | 252 | 2 | 0.6 | -1.22 | -8.73 | 5.59 |
| P6 | 30 | ALWAYS_NEW | ORIGINAL | own_top5 | 250 | 2 | 1.53 | -2.53 | -10.41 | 4.63 |
| P6 | 30 | FIRST_SHORT | ORIGINAL | full | 295 | 2 | -2.67 | 1.22 | -2.85 | 5.83 |
| P6 | 30 | FIRST_SHORT | ORIGINAL | through_2025 | 255 | 4 | -2.67 | 2.65 | -2.24 | 7.45 |
| P6 | 30 | FIRST_SHORT | ORIGINAL | prior_b0_top1 | 254 | 4 | -2.67 | 3.28 | -1.46 | 7.8 |
| P6 | 30 | FIRST_SHORT | ORIGINAL | prior_b0_top3 | 252 | 4 | -2.04 | 2.9 | -1.7 | 7.22 |
| P6 | 30 | FIRST_SHORT | ORIGINAL | prior_b0_top5 | 250 | 4 | -2.28 | 3.12 | -1.61 | 7.65 |
| P6 | 30 | FIRST_SHORT | ORIGINAL | own_top1 | 254 | 2 | -1.06 | 1.46 | -3.59 | 6.3 |
| P6 | 30 | FIRST_SHORT | ORIGINAL | own_top3 | 252 | 2 | 0.01 | -0.13 | -4.97 | 4.21 |
| P6 | 30 | FIRST_SHORT | ORIGINAL | own_top5 | 250 | 1 | 0.95 | -1.43 | -6.03 | 2.61 |
| P6 | 30 | FIRST_SHORT | ALWAYS_NEW | full | 295 | 3 | -0.69 | 0.52 | -4.81 | 7.08 |
| P6 | 30 | FIRST_SHORT | ALWAYS_NEW | through_2025 | 255 | 3 | -0.69 | 1.08 | -5.32 | 8.23 |
| P6 | 30 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top1 | 254 | 3 | -0.69 | 1.08 | -5.35 | 8.24 |
| P6 | 30 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top3 | 252 | 3 | -0.7 | 1.09 | -5.37 | 8.32 |
| P6 | 30 | FIRST_SHORT | ALWAYS_NEW | prior_b0_top5 | 250 | 3 | -0.71 | 1.1 | -5.42 | 8.37 |
| P6 | 30 | FIRST_SHORT | ALWAYS_NEW | own_top1 | 254 | 3 | -0.59 | 1.08 | -5.33 | 8.26 |
| P6 | 30 | FIRST_SHORT | ALWAYS_NEW | own_top3 | 252 | 3 | -0.6 | 1.09 | -5.36 | 8.33 |
| P6 | 30 | FIRST_SHORT | ALWAYS_NEW | own_top5 | 250 | 3 | -0.58 | 1.1 | -5.4 | 8.44 |

14,160 条共同周账本。逐 seed、逐年、删周日期和费用均保存在 `outputs/p4_p6_short_ranknet_v1/`。删周保留原仓位与费用。四个种子共用已读行情。
