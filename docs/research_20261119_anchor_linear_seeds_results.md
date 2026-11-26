# B0对齐128维精排五seed与排名集成：结果

2026-11-19 Asia/Shanghai。状态complete。[冻结协议](research_20261119_anchor_linear_seeds_protocol.md)。

## 结论

B0_anchor_linear 对 B0_direct，all5：年化较高4/5、Sharpe较高3/5、回撤较低3/5；平均年化差+1.08、MDD改善+0.21个百分点。

B0_anchor_linear 对 B0_direct，new4：年化较高3/4、Sharpe较高3/4、回撤较低3/4；平均年化差+1.28、MDD改善+0.69个百分点。

B0_anchor_linear 对 B0_linear，all5：年化较高2/5、Sharpe较高2/5、回撤较低3/5；平均年化差-1.49、MDD改善+0.04个百分点。

B0_anchor_linear 对 B0_linear，new4：年化较高2/4、Sharpe较高2/4、回撤较低3/4；平均年化差-1.51、MDD改善+0.88个百分点。

B0_raw_anchor_linear 对 B0_direct，all5：年化较高3/5、Sharpe较高2/5、回撤较低2/5；平均年化差+0.67、MDD改善-1.51个百分点。

B0_raw_anchor_linear 对 B0_direct，new4：年化较高2/4、Sharpe较高2/4、回撤较低2/4；平均年化差+0.62、MDD改善-1.75个百分点。

B0_raw_anchor_linear 对 B0_linear，all5：年化较高1/5、Sharpe较高2/5、回撤较低2/5；平均年化差-1.90、MDD改善-1.68个百分点。

B0_raw_anchor_linear 对 B0_linear，new4：年化较高1/4、Sharpe较高2/4、回撤较低2/4；平均年化差-2.17、MDD改善-1.56个百分点。

B0_anchor_linear集成 对 B0_direct集成：年化差+0.94、MDD改善-1.69个百分点，Sharpe差-0.029。

B0_anchor_linear集成 对 B0_linear集成：年化差-0.83、MDD改善+2.26个百分点，Sharpe差-0.033。

B0_raw_anchor_linear集成 对 B0_direct集成：年化差+1.41、MDD改善-1.66个百分点，Sharpe差-0.010。

B0_raw_anchor_linear集成 对 B0_linear集成：年化差-0.36、MDD改善+2.29个百分点，Sharpe差-0.014。

以上为已读历史的描述性配对结果，不按收益或回撤挑选新权重、删除seed或更换选轮。all5为42–46，new4为43–46。五seed共享市场路径，不是五份独立市场验证。

## 输入、预算与样本外边界

128维表示是同一组历史输入锚点的余弦相似度，不是把不同折原始向量直接拼接或假设任意几何漂移已消除。各seed自己的2010/2014截止e8编码器产生2010–2013/2014–2017滚动样本外输入；2018最终主干在验证及历史按原多空各自三轮锁，分别计算同锚点相似度再平均。相似度不变性消除共同正交旋转/置换，不能保证模型语义几何完全相同。

两组新线性分别为128锚点表示加3项分数/排名信息（131维），以及30原特征加上述输入（161维）。旧线性为33维。长Top100/短Bottom50候选池、候选优先及池外原顺序、边界/收益差加权pair损失、.25*tanh残差、.01残差罚、日期等权标准化、AdamW .001/.01、408成熟周和12轮预算保持一致。额外MLP及同裁判全比较/Swiss6/淘汰赛为seed42迁移核对，不包装成五seed稳定性。

全部24个新头的选择先于本批历史结果，分腿按153周验证10bp净Sharpe选轮，平局早优。两组线性各自五seed等权平均完整共同池秩；先取集成长20，再按共同多头排除名单重算各成员空侧排名。S10不排多头。单seed均值、周收益均值和实际重新选股排名集成分开报告。

训练截止2018-01-01；2018–2020验证153周，2021-01-08至2026-10-23历史297周，末次退出2026-11-02。L20/S10各满名义预算，LS50各50%；主费10bp＋8.35%年借券，压力30bp＋12%。年度收益为累计，MDD包含初始1，Sharpe按周sqrt52，周均双边换手跨年连续；2026为部分年。

## 主费用：LS50全期

| arm                   | seed         | ensemble   | cagr   | max_drawdown   |   sharpe | mean_turnover   |
|:----------------------|:-------------|:-----------|:-------|:---------------|---------:|:----------------|
| B0_anchor_elimination | 42           | False      | 12.89% | 15.28%         |    0.943 | 118.84%         |
| B0_anchor_full        | 42           | False      | 21.63% | 13.65%         |    1.521 | 108.17%         |
| B0_anchor_linear      | 42           | False      | 18.11% | 16.14%         |    1.237 | 108.44%         |
| B0_anchor_mlp         | 42           | False      | 13.17% | 13.23%         |    0.941 | 116.25%         |
| B0_anchor_swiss6      | 42           | False      | 20.65% | 17.73%         |    1.467 | 108.84%         |
| B0_direct             | 42           | False      | 17.81% | 14.42%         |    1.405 | 109.20%         |
| B0_linear             | 42           | False      | 19.51% | 12.82%         |    1.476 | 107.56%         |
| B0_raw_anchor_linear  | 42           | False      | 18.68% | 14.96%         |    1.294 | 111.74%         |
| B0_anchor_linear      | 43           | False      | 20.76% | 13.67%         |    1.568 | 112.12%         |
| B0_direct             | 43           | False      | 17.35% | 16.19%         |    1.35  | 114.41%         |
| B0_linear             | 43           | False      | 19.53% | 15.57%         |    1.454 | 113.85%         |
| B0_raw_anchor_linear  | 43           | False      | 20.56% | 19.00%         |    1.478 | 116.33%         |
| B0_anchor_linear      | 44           | False      | 18.94% | 15.08%         |    1.408 | 127.10%         |
| B0_direct             | 44           | False      | 13.33% | 19.73%         |    1.057 | 125.55%         |
| B0_linear             | 44           | False      | 16.83% | 18.97%         |    1.227 | 125.15%         |
| B0_raw_anchor_linear  | 44           | False      | 16.37% | 17.13%         |    1.238 | 126.62%         |
| B0_anchor_linear      | 45           | False      | 12.48% | 20.20%         |    1     | 123.14%         |
| B0_direct             | 45           | False      | 12.30% | 22.18%         |    0.998 | 120.96%         |
| B0_linear             | 45           | False      | 18.22% | 22.49%         |    1.308 | 121.20%         |
| B0_raw_anchor_linear  | 45           | False      | 12.21% | 22.15%         |    0.954 | 122.68%         |
| B0_anchor_linear      | 46           | False      | 13.25% | 23.12%         |    1.04  | 121.96%         |
| B0_direct             | 46           | False      | 17.35% | 16.73%         |    1.351 | 122.97%         |
| B0_linear             | 46           | False      | 16.91% | 18.57%         |    1.253 | 123.04%         |
| B0_raw_anchor_linear  | 46           | False      | 13.67% | 23.56%         |    1.017 | 122.60%         |
| B0_anchor_linear      | 等权排名集成 | True       | 17.96% | 14.44%         |    1.285 | 121.76%         |
| B0_direct             | 等权排名集成 | True       | 17.02% | 12.75%         |    1.313 | 122.06%         |
| B0_linear             | 等权排名集成 | True       | 18.79% | 16.70%         |    1.317 | 121.30%         |
| B0_raw_anchor_linear  | 等权排名集成 | True       | 18.43% | 14.41%         |    1.303 | 121.90%         |

## 跨seed稳定性

| cohort   | arm                  | CAGR均值±样本std   | CAGR范围         | MDD均值±样本std   | MDD范围          | Sharpe均值±样本std   | Sharpe范围     | 换手均值±样本std   | 换手范围           |
|:---------|:---------------------|:-------------------|:-----------------|:------------------|:-----------------|:---------------------|:---------------|:-------------------|:-------------------|
| all5     | B0_anchor_linear     | 16.710 ± 3.647     | [12.483, 20.764] | 17.641 ± 3.909    | [13.670, 23.117] | 1.251 ± 0.241        | [1.000, 1.568] | 118.554 ± 7.895    | [108.443, 127.104] |
| all5     | B0_direct            | 15.630 ± 2.600     | [12.300, 17.812] | 17.850 ± 3.086    | [14.417, 22.179] | 1.232 ± 0.189        | [0.998, 1.405] | 118.620 ± 6.685    | [109.204, 125.548] |
| all5     | B0_linear            | 18.199 ± 1.326     | [16.830, 19.528] | 17.683 ± 3.663    | [12.819, 22.487] | 1.344 ± 0.115        | [1.227, 1.476] | 118.161 ± 7.296    | [107.560, 125.152] |
| all5     | B0_raw_anchor_linear | 16.298 ± 3.444     | [12.207, 20.556] | 19.361 ± 3.531    | [14.964, 23.561] | 1.196 ± 0.213        | [0.954, 1.478] | 119.995 ± 5.905    | [111.739, 126.622] |
| new4     | B0_anchor_linear     | 16.359 ± 4.112     | [12.483, 20.764] | 18.017 ± 4.408    | [13.670, 23.117] | 1.254 ± 0.278        | [1.000, 1.568] | 121.082 ± 6.364    | [112.124, 127.104] |
| new4     | B0_direct            | 15.084 ± 2.651     | [12.300, 17.351] | 18.709 ± 2.790    | [16.187, 22.179] | 1.189 ± 0.188        | [0.998, 1.351] | 120.973 ± 4.759    | [114.414, 125.548] |
| new4     | B0_linear            | 17.872 ± 1.276     | [16.830, 19.528] | 18.899 ± 2.833    | [15.568, 22.487] | 1.311 ± 0.101        | [1.227, 1.454] | 120.811 ± 4.914    | [113.849, 125.152] |
| new4     | B0_raw_anchor_linear | 15.703 ± 3.667     | [12.207, 20.556] | 20.460 ± 2.927    | [17.126, 23.561] | 1.172 ± 0.238        | [0.954, 1.478] | 122.059 ± 4.254    | [116.334, 126.622] |

## 配对改善与集成对成员

| comparison              | candidate_arm         | control_arm           | cohort      |   seed_count |   cagr_delta_mean |   sharpe_delta_mean |   mdd_improvement_mean |   turnover_reduction_mean |   cagr_delta_positive_count |   sharpe_delta_positive_count |   mdd_improvement_positive_count |   turnover_reduction_positive_count |
|:------------------------|:----------------------|:----------------------|:------------|-------------:|------------------:|--------------------:|-----------------------:|--------------------------:|----------------------------:|------------------------------:|---------------------------------:|------------------------------------:|
| auxiliary_vs_control    | B0_anchor_elimination | B0_direct             | discovery42 |            1 |            -4.918 |              -0.462 |                 -0.867 |                    -9.638 |                           0 |                             0 |                                0 |                                   0 |
| auxiliary_vs_control    | B0_anchor_elimination | B0_linear             | discovery42 |            1 |            -6.616 |              -0.533 |                 -2.465 |                   -11.282 |                           0 |                             0 |                                0 |                                   0 |
| auxiliary_vs_control    | B0_anchor_full        | B0_direct             | discovery42 |            1 |             3.822 |               0.116 |                  0.764 |                     1.034 |                           1 |                             1 |                                1 |                                   1 |
| auxiliary_vs_control    | B0_anchor_full        | B0_linear             | discovery42 |            1 |             2.124 |               0.045 |                 -0.834 |                    -0.610 |                           1 |                             1 |                                0 |                                   0 |
| auxiliary_vs_control    | B0_anchor_mlp         | B0_direct             | discovery42 |            1 |            -4.641 |              -0.465 |                  1.190 |                    -7.050 |                           0 |                             0 |                                1 |                                   0 |
| auxiliary_vs_control    | B0_anchor_mlp         | B0_linear             | discovery42 |            1 |            -6.339 |              -0.536 |                 -0.409 |                    -8.694 |                           0 |                             0 |                                0 |                                   0 |
| auxiliary_vs_control    | B0_anchor_swiss6      | B0_direct             | discovery42 |            1 |             2.843 |               0.062 |                 -3.313 |                     0.363 |                           1 |                             1 |                                0 |                                   1 |
| auxiliary_vs_control    | B0_anchor_swiss6      | B0_linear             | discovery42 |            1 |             1.145 |              -0.009 |                 -4.912 |                    -1.280 |                           1 |                             0 |                                0 |                                   0 |
| ensemble_new_vs_control | B0_anchor_linear      | B0_direct             | ensemble    |            1 |             0.938 |              -0.029 |                 -1.687 |                     0.300 |                           1 |                             0 |                                0 |                                   1 |
| ensemble_new_vs_control | B0_anchor_linear      | B0_linear             | ensemble    |            1 |            -0.833 |              -0.033 |                  2.261 |                    -0.462 |                           0 |                             0 |                                1 |                                   0 |
| ensemble_new_vs_control | B0_raw_anchor_linear  | B0_direct             | ensemble    |            1 |             1.411 |              -0.010 |                 -1.659 |                     0.166 |                           1 |                             0 |                                0 |                                   1 |
| ensemble_new_vs_control | B0_raw_anchor_linear  | B0_linear             | ensemble    |            1 |            -0.360 |              -0.014 |                  2.289 |                    -0.597 |                           0 |                             0 |                                1 |                                   0 |
| ensemble_vs_members     | B0_anchor_linear      | B0_anchor_linear      | all5        |            5 |             1.250 |               0.034 |                  3.202 |                    -3.210 |                           2 |                             3 |                                4 |                                   3 |
| ensemble_vs_members     | B0_anchor_linear      | B0_anchor_linear      | new4        |            4 |             1.601 |               0.031 |                  3.578 |                    -0.682 |                           2 |                             2 |                                3 |                                   3 |
| ensemble_vs_members     | B0_direct             | B0_direct             | all5        |            5 |             1.392 |               0.081 |                  5.099 |                    -3.445 |                           2 |                             2 |                                5 |                                   2 |
| ensemble_vs_members     | B0_direct             | B0_direct             | new4        |            4 |             1.938 |               0.124 |                  5.957 |                    -1.091 |                           2 |                             2 |                                4 |                                   2 |
| ensemble_vs_members     | B0_linear             | B0_linear             | all5        |            5 |             0.594 |              -0.026 |                  0.984 |                    -3.141 |                           3 |                             3 |                                3 |                                   2 |
| ensemble_vs_members     | B0_linear             | B0_linear             | new4        |            4 |             0.922 |               0.007 |                  2.200 |                    -0.491 |                           3 |                             3 |                                3 |                                   2 |
| ensemble_vs_members     | B0_raw_anchor_linear  | B0_raw_anchor_linear  | all5        |            5 |             2.135 |               0.107 |                  4.950 |                    -1.904 |                           3 |                             4 |                                5 |                                   3 |
| ensemble_vs_members     | B0_raw_anchor_linear  | B0_raw_anchor_linear  | new4        |            4 |             2.730 |               0.131 |                  6.049 |                     0.160 |                           3 |                             3 |                                4 |                                   3 |
| migration_vs_legacy     | B0_anchor_elimination | B0_legacy_elimination | discovery42 |            1 |            -3.808 |              -0.256 |                  4.568 |                     5.749 |                           0 |                             0 |                                1 |                                   1 |
| migration_vs_legacy     | B0_anchor_full        | B0_legacy_full        | discovery42 |            1 |             4.371 |               0.285 |                  3.627 |                     2.195 |                           1 |                             1 |                                1 |                                   1 |
| migration_vs_legacy     | B0_anchor_mlp         | B0_legacy_mlp         | discovery42 |            1 |            -3.575 |              -0.191 |                  8.933 |                    -1.583 |                           0 |                             0 |                                1 |                                   0 |
| migration_vs_legacy     | B0_anchor_swiss6      | B0_legacy_swiss6      | discovery42 |            1 |             3.313 |               0.236 |                 -0.635 |                     3.838 |                           1 |                             1 |                                0 |                                   1 |
| new_vs_control          | B0_anchor_linear      | B0_direct             | all5        |            5 |             1.080 |               0.018 |                  0.210 |                     0.066 |                           4 |                             3 |                                3 |                                   3 |
| new_vs_control          | B0_anchor_linear      | B0_direct             | new4        |            4 |             1.275 |               0.065 |                  0.692 |                    -0.108 |                           3 |                             3 |                                3 |                                   2 |
| new_vs_control          | B0_anchor_linear      | B0_linear             | all5        |            5 |            -1.490 |              -0.093 |                  0.043 |                    -0.393 |                           2 |                             2 |                                3 |                                   2 |
| new_vs_control          | B0_anchor_linear      | B0_linear             | new4        |            4 |            -1.512 |              -0.057 |                  0.882 |                    -0.271 |                           2 |                             2 |                                3 |                                   2 |
| new_vs_control          | B0_raw_anchor_linear  | B0_direct             | all5        |            5 |             0.668 |              -0.036 |                 -1.510 |                    -1.376 |                           3 |                             2 |                                2 |                                   1 |
| new_vs_control          | B0_raw_anchor_linear  | B0_direct             | new4        |            4 |             0.618 |              -0.017 |                 -1.751 |                    -1.086 |                           2 |                             2 |                                2 |                                   1 |
| new_vs_control          | B0_raw_anchor_linear  | B0_linear             | all5        |            5 |            -1.901 |              -0.148 |                 -1.677 |                    -1.834 |                           1 |                             2 |                                2 |                                   1 |
| new_vs_control          | B0_raw_anchor_linear  | B0_linear             | new4        |            4 |            -2.169 |              -0.139 |                 -1.560 |                    -1.248 |                           1 |                             2 |                                2 |                                   1 |

## 主费用：逐年四指标

|   year | arm                   | seed         | ensemble   | cumulative   | max_drawdown   |   sharpe | mean_turnover   |
|-------:|:----------------------|:-------------|:-----------|:-------------|:---------------|---------:|:----------------|
|   2021 | B0_anchor_elimination | 42           | False      | -1.29%       | 14.63%         |   -0.03  | 114.84%         |
|   2021 | B0_anchor_full        | 42           | False      | 7.82%        | 12.63%         |    0.589 | 104.93%         |
|   2021 | B0_anchor_linear      | 42           | False      | 7.03%        | 16.14%         |    0.511 | 102.00%         |
|   2021 | B0_anchor_mlp         | 42           | False      | 1.98%        | 13.23%         |    0.206 | 112.97%         |
|   2021 | B0_anchor_swiss6      | 42           | False      | -1.46%       | 15.00%         |   -0.026 | 103.77%         |
|   2021 | B0_direct             | 42           | False      | -3.50%       | 14.42%         |   -0.223 | 106.13%         |
|   2021 | B0_linear             | 42           | False      | 3.90%        | 12.82%         |    0.35  | 104.19%         |
|   2021 | B0_raw_anchor_linear  | 42           | False      | 0.42%        | 14.96%         |    0.097 | 106.06%         |
|   2021 | B0_anchor_linear      | 43           | False      | 6.63%        | 13.67%         |    0.55  | 110.36%         |
|   2021 | B0_direct             | 43           | False      | 2.07%        | 14.20%         |    0.226 | 113.65%         |
|   2021 | B0_linear             | 43           | False      | 6.06%        | 15.57%         |    0.537 | 112.48%         |
|   2021 | B0_raw_anchor_linear  | 43           | False      | -0.14%       | 15.28%         |    0.052 | 114.46%         |
|   2021 | B0_anchor_linear      | 44           | False      | 14.25%       | 13.77%         |    1.069 | 121.66%         |
|   2021 | B0_direct             | 44           | False      | 2.25%        | 16.19%         |    0.243 | 120.99%         |
|   2021 | B0_linear             | 44           | False      | -1.02%       | 18.97%         |   -0     | 120.24%         |
|   2021 | B0_raw_anchor_linear  | 44           | False      | 3.90%        | 13.59%         |    0.351 | 121.63%         |
|   2021 | B0_anchor_linear      | 45           | False      | -5.39%       | 17.94%         |   -0.376 | 118.38%         |
|   2021 | B0_direct             | 45           | False      | -8.46%       | 17.39%         |   -0.613 | 116.43%         |
|   2021 | B0_linear             | 45           | False      | 1.00%        | 17.46%         |    0.14  | 117.55%         |
|   2021 | B0_raw_anchor_linear  | 45           | False      | -5.85%       | 18.31%         |   -0.405 | 118.31%         |
|   2021 | B0_anchor_linear      | 46           | False      | 6.92%        | 5.83%          |    0.659 | 120.23%         |
|   2021 | B0_direct             | 46           | False      | 11.75%       | 4.71%          |    1.022 | 118.64%         |
|   2021 | B0_linear             | 46           | False      | 10.27%       | 10.29%         |    0.838 | 117.63%         |
|   2021 | B0_raw_anchor_linear  | 46           | False      | 10.42%       | 5.48%          |    0.908 | 121.57%         |
|   2021 | B0_anchor_linear      | 等权排名集成 | True       | 4.37%        | 14.44%         |    0.369 | 118.00%         |
|   2021 | B0_direct             | 等权排名集成 | True       | 2.95%        | 12.20%         |    0.294 | 117.47%         |
|   2021 | B0_linear             | 等权排名集成 | True       | -0.88%       | 16.70%         |    0.01  | 116.69%         |
|   2021 | B0_raw_anchor_linear  | 等权排名集成 | True       | 2.40%        | 14.41%         |    0.242 | 118.32%         |
|   2022 | B0_anchor_elimination | 42           | False      | 25.98%       | 10.19%         |    1.968 | 114.60%         |
|   2022 | B0_anchor_full        | 42           | False      | 35.27%       | 8.27%          |    2.448 | 103.33%         |
|   2022 | B0_anchor_linear      | 42           | False      | 36.41%       | 9.65%          |    2.412 | 101.84%         |
|   2022 | B0_anchor_mlp         | 42           | False      | 35.66%       | 7.13%          |    2.614 | 108.72%         |
|   2022 | B0_anchor_swiss6      | 42           | False      | 31.48%       | 9.47%          |    2.241 | 103.36%         |
|   2022 | B0_direct             | 42           | False      | 36.94%       | 6.93%          |    2.858 | 103.59%         |
|   2022 | B0_linear             | 42           | False      | 33.35%       | 7.95%          |    2.491 | 103.22%         |
|   2022 | B0_raw_anchor_linear  | 42           | False      | 29.24%       | 8.32%          |    2.103 | 104.37%         |
|   2022 | B0_anchor_linear      | 43           | False      | 34.16%       | 7.75%          |    2.537 | 107.12%         |
|   2022 | B0_direct             | 43           | False      | 34.67%       | 7.79%          |    2.723 | 110.76%         |
|   2022 | B0_linear             | 43           | False      | 33.90%       | 6.10%          |    2.544 | 110.41%         |
|   2022 | B0_raw_anchor_linear  | 43           | False      | 31.05%       | 10.26%         |    2.255 | 110.50%         |
|   2022 | B0_anchor_linear      | 44           | False      | 28.22%       | 5.67%          |    2.212 | 123.53%         |
|   2022 | B0_direct             | 44           | False      | 24.57%       | 5.38%          |    1.968 | 121.05%         |
|   2022 | B0_linear             | 44           | False      | 25.61%       | 5.14%          |    2.034 | 121.17%         |
|   2022 | B0_raw_anchor_linear  | 44           | False      | 23.35%       | 5.55%          |    1.854 | 122.61%         |
|   2022 | B0_anchor_linear      | 45           | False      | 21.76%       | 5.28%          |    1.967 | 124.05%         |
|   2022 | B0_direct             | 45           | False      | 28.83%       | 4.68%          |    2.479 | 120.14%         |
|   2022 | B0_linear             | 45           | False      | 37.77%       | 4.80%          |    2.979 | 121.49%         |
|   2022 | B0_raw_anchor_linear  | 45           | False      | 24.64%       | 4.45%          |    2.111 | 123.81%         |
|   2022 | B0_anchor_linear      | 46           | False      | 35.63%       | 4.54%          |    2.817 | 115.69%         |
|   2022 | B0_direct             | 46           | False      | 41.35%       | 5.23%          |    3.349 | 116.23%         |
|   2022 | B0_linear             | 46           | False      | 47.67%       | 5.06%          |    3.515 | 116.12%         |
|   2022 | B0_raw_anchor_linear  | 46           | False      | 32.91%       | 5.50%          |    2.503 | 117.06%         |
|   2022 | B0_anchor_linear      | 等权排名集成 | True       | 36.59%       | 6.28%          |    2.723 | 116.06%         |
|   2022 | B0_direct             | 等权排名集成 | True       | 35.20%       | 6.07%          |    2.728 | 117.63%         |
|   2022 | B0_linear             | 等权排名集成 | True       | 43.79%       | 4.19%          |    2.995 | 115.71%         |
|   2022 | B0_raw_anchor_linear  | 等权排名集成 | True       | 37.03%       | 5.69%          |    2.702 | 116.69%         |
|   2023 | B0_anchor_elimination | 42           | False      | 16.18%       | 3.73%          |    1.367 | 121.16%         |
|   2023 | B0_anchor_full        | 42           | False      | 14.82%       | 7.36%          |    1.336 | 112.70%         |
|   2023 | B0_anchor_linear      | 42           | False      | 13.62%       | 7.13%          |    1.009 | 111.96%         |
|   2023 | B0_anchor_mlp         | 42           | False      | 8.60%        | 8.77%          |    0.651 | 119.45%         |
|   2023 | B0_anchor_swiss6      | 42           | False      | 12.81%       | 7.12%          |    1.078 | 113.03%         |
|   2023 | B0_direct             | 42           | False      | 7.77%        | 7.22%          |    0.778 | 114.07%         |
|   2023 | B0_linear             | 42           | False      | 13.51%       | 7.02%          |    1.291 | 111.06%         |
|   2023 | B0_raw_anchor_linear  | 42           | False      | 12.21%       | 8.70%          |    0.974 | 117.19%         |
|   2023 | B0_anchor_linear      | 43           | False      | 10.11%       | 7.01%          |    0.998 | 115.02%         |
|   2023 | B0_direct             | 43           | False      | 12.94%       | 3.95%          |    1.383 | 119.03%         |
|   2023 | B0_linear             | 43           | False      | 16.13%       | 4.28%          |    1.68  | 118.00%         |
|   2023 | B0_raw_anchor_linear  | 43           | False      | 13.15%       | 5.26%          |    1.214 | 119.39%         |
|   2023 | B0_anchor_linear      | 44           | False      | 10.16%       | 10.88%         |    0.913 | 132.57%         |
|   2023 | B0_direct             | 44           | False      | 4.33%        | 11.70%         |    0.415 | 130.77%         |
|   2023 | B0_linear             | 44           | False      | 12.83%       | 9.91%          |    1.017 | 130.42%         |
|   2023 | B0_raw_anchor_linear  | 44           | False      | 10.14%       | 10.02%         |    0.881 | 131.94%         |
|   2023 | B0_anchor_linear      | 45           | False      | 8.64%        | 7.92%          |    0.745 | 128.84%         |
|   2023 | B0_direct             | 45           | False      | 7.41%        | 8.16%          |    0.681 | 126.94%         |
|   2023 | B0_linear             | 45           | False      | 7.78%        | 10.05%         |    0.694 | 125.96%         |
|   2023 | B0_raw_anchor_linear  | 45           | False      | 6.46%        | 8.23%          |    0.576 | 128.20%         |
|   2023 | B0_anchor_linear      | 46           | False      | 3.06%        | 12.05%         |    0.31  | 127.22%         |
|   2023 | B0_direct             | 46           | False      | 4.71%        | 12.55%         |    0.439 | 126.97%         |
|   2023 | B0_linear             | 46           | False      | 1.92%        | 15.31%         |    0.211 | 128.08%         |
|   2023 | B0_raw_anchor_linear  | 46           | False      | 3.11%        | 13.17%         |    0.3   | 125.92%         |
|   2023 | B0_anchor_linear      | 等权排名集成 | True       | 5.69%        | 8.47%          |    0.508 | 127.97%         |
|   2023 | B0_direct             | 等权排名集成 | True       | 6.32%        | 8.67%          |    0.588 | 127.80%         |
|   2023 | B0_linear             | 等权排名集成 | True       | 2.39%        | 10.27%         |    0.246 | 127.42%         |
|   2023 | B0_raw_anchor_linear  | 等权排名集成 | True       | 3.81%        | 8.78%          |    0.358 | 128.67%         |
|   2024 | B0_anchor_elimination | 42           | False      | 19.60%       | 10.45%         |    1.303 | 121.70%         |
|   2024 | B0_anchor_full        | 42           | False      | 32.33%       | 7.68%          |    2.325 | 111.99%         |
|   2024 | B0_anchor_linear      | 42           | False      | 24.83%       | 5.84%          |    1.748 | 113.00%         |
|   2024 | B0_anchor_mlp         | 42           | False      | 19.30%       | 7.67%          |    1.259 | 123.25%         |
|   2024 | B0_anchor_swiss6      | 42           | False      | 35.67%       | 5.53%          |    2.621 | 112.47%         |
|   2024 | B0_direct             | 42           | False      | 31.71%       | 4.21%          |    2.401 | 112.85%         |
|   2024 | B0_linear             | 42           | False      | 32.46%       | 4.63%          |    2.468 | 112.27%         |
|   2024 | B0_raw_anchor_linear  | 42           | False      | 29.72%       | 8.48%          |    1.864 | 116.07%         |
|   2024 | B0_anchor_linear      | 43           | False      | 35.44%       | 8.23%          |    2.471 | 112.26%         |
|   2024 | B0_direct             | 43           | False      | 37.97%       | 10.19%         |    2.406 | 113.79%         |
|   2024 | B0_linear             | 43           | False      | 26.68%       | 10.56%         |    1.754 | 113.06%         |
|   2024 | B0_raw_anchor_linear  | 43           | False      | 41.77%       | 10.82%         |    2.364 | 118.55%         |
|   2024 | B0_anchor_linear      | 44           | False      | 48.71%       | 7.81%          |    2.911 | 133.45%         |
|   2024 | B0_direct             | 44           | False      | 43.74%       | 6.73%          |    2.687 | 131.80%         |
|   2024 | B0_linear             | 44           | False      | 47.34%       | 7.73%          |    2.991 | 130.87%         |
|   2024 | B0_raw_anchor_linear  | 44           | False      | 46.26%       | 7.94%          |    2.802 | 132.63%         |
|   2024 | B0_anchor_linear      | 45           | False      | 37.12%       | 7.88%          |    2.408 | 123.58%         |
|   2024 | B0_direct             | 45           | False      | 38.92%       | 7.54%          |    2.589 | 121.70%         |
|   2024 | B0_linear             | 45           | False      | 49.51%       | 7.04%          |    3.177 | 120.74%         |
|   2024 | B0_raw_anchor_linear  | 45           | False      | 36.50%       | 8.70%          |    2.36  | 122.79%         |
|   2024 | B0_anchor_linear      | 46           | False      | 31.65%       | 13.27%         |    1.963 | 125.26%         |
|   2024 | B0_direct             | 46           | False      | 36.30%       | 11.10%         |    2.229 | 126.34%         |
|   2024 | B0_linear             | 46           | False      | 36.03%       | 11.44%         |    2.216 | 126.45%         |
|   2024 | B0_raw_anchor_linear  | 46           | False      | 28.77%       | 15.17%         |    1.675 | 125.41%         |
|   2024 | B0_anchor_linear      | 等权排名集成 | True       | 44.18%       | 8.78%          |    2.759 | 124.83%         |
|   2024 | B0_direct             | 等权排名集成 | True       | 39.51%       | 8.39%          |    2.64  | 125.64%         |
|   2024 | B0_linear             | 等权排名集成 | True       | 46.94%       | 9.45%          |    2.942 | 124.48%         |
|   2024 | B0_raw_anchor_linear  | 等权排名集成 | True       | 46.91%       | 11.01%         |    2.692 | 125.30%         |
|   2025 | B0_anchor_elimination | 42           | False      | 10.53%       | 6.60%          |    0.82  | 123.86%         |
|   2025 | B0_anchor_full        | 42           | False      | 17.80%       | 7.77%          |    1.304 | 110.53%         |
|   2025 | B0_anchor_linear      | 42           | False      | 10.44%       | 7.11%          |    0.857 | 112.47%         |
|   2025 | B0_anchor_mlp         | 42           | False      | 6.19%        | 9.15%          |    0.521 | 118.51%         |
|   2025 | B0_anchor_swiss6      | 42           | False      | 21.20%       | 6.25%          |    1.501 | 113.52%         |
|   2025 | B0_direct             | 42           | False      | 15.07%       | 6.24%          |    1.264 | 113.52%         |
|   2025 | B0_linear             | 42           | False      | 16.58%       | 6.50%          |    1.318 | 110.93%         |
|   2025 | B0_raw_anchor_linear  | 42           | False      | 22.30%       | 4.95%          |    1.642 | 115.80%         |
|   2025 | B0_anchor_linear      | 43           | False      | 17.07%       | 8.30%          |    1.646 | 114.75%         |
|   2025 | B0_direct             | 43           | False      | 13.83%       | 6.91%          |    1.257 | 114.70%         |
|   2025 | B0_linear             | 43           | False      | 13.16%       | 9.95%          |    1.185 | 115.26%         |
|   2025 | B0_raw_anchor_linear  | 43           | False      | 21.99%       | 6.54%          |    2.017 | 119.77%         |
|   2025 | B0_anchor_linear      | 44           | False      | 7.94%        | 10.62%         |    0.696 | 126.12%         |
|   2025 | B0_direct             | 44           | False      | 6.27%        | 12.14%         |    0.56  | 125.67%         |
|   2025 | B0_linear             | 44           | False      | 8.32%        | 11.91%         |    0.652 | 124.33%         |
|   2025 | B0_raw_anchor_linear  | 44           | False      | 8.99%        | 11.05%         |    0.772 | 126.71%         |
|   2025 | B0_anchor_linear      | 45           | False      | 6.48%        | 14.23%         |    0.607 | 122.68%         |
|   2025 | B0_direct             | 45           | False      | 7.20%        | 12.56%         |    0.684 | 120.46%         |
|   2025 | B0_linear             | 45           | False      | 9.70%        | 15.18%         |    0.746 | 120.31%         |
|   2025 | B0_raw_anchor_linear  | 45           | False      | 4.64%        | 17.14%         |    0.429 | 121.59%         |
|   2025 | B0_anchor_linear      | 46           | False      | 9.89%        | 9.19%          |    0.922 | 121.37%         |
|   2025 | B0_direct             | 46           | False      | 14.35%       | 7.32%          |    1.273 | 125.24%         |
|   2025 | B0_linear             | 46           | False      | 11.83%       | 7.69%          |    1.066 | 125.25%         |
|   2025 | B0_raw_anchor_linear  | 46           | False      | 11.77%       | 11.01%         |    1.032 | 122.04%         |
|   2025 | B0_anchor_linear      | 等权排名集成 | True       | 13.94%       | 7.74%          |    1.199 | 121.50%         |
|   2025 | B0_direct             | 等权排名集成 | True       | 11.70%       | 6.59%          |    1.037 | 122.65%         |
|   2025 | B0_linear             | 等权排名集成 | True       | 16.41%       | 10.19%         |    1.316 | 122.59%         |
|   2025 | B0_raw_anchor_linear  | 等权排名集成 | True       | 16.11%       | 7.28%          |    1.308 | 121.86%         |
|   2026 | B0_anchor_elimination | 42           | False      | 5.90%        | 12.29%         |    0.467 | 116.40%         |
|   2026 | B0_anchor_full        | 42           | False      | 19.45%       | 7.10%          |    1.33  | 104.98%         |
|   2026 | B0_anchor_linear      | 42           | False      | 14.96%       | 7.67%          |    1.036 | 109.57%         |
|   2026 | B0_anchor_mlp         | 42           | False      | 7.77%        | 11.61%         |    0.62  | 114.20%         |
|   2026 | B0_anchor_swiss6      | 42           | False      | 23.80%       | 6.24%          |    1.704 | 106.46%         |
|   2026 | B0_direct             | 42           | False      | 20.02%       | 5.68%          |    1.507 | 104.13%         |
|   2026 | B0_linear             | 42           | False      | 15.91%       | 7.24%          |    1.182 | 102.84%         |
|   2026 | B0_raw_anchor_linear  | 42           | False      | 17.01%       | 8.66%          |    1.137 | 110.77%         |
|   2026 | B0_anchor_linear      | 43           | False      | 19.75%       | 7.56%          |    1.364 | 113.40%         |
|   2026 | B0_direct             | 43           | False      | 3.86%        | 10.22%         |    0.359 | 114.62%         |
|   2026 | B0_linear             | 43           | False      | 19.18%       | 11.08%         |    1.259 | 113.90%         |
|   2026 | B0_raw_anchor_linear  | 43           | False      | 15.64%       | 8.10%          |    1.094 | 115.02%         |
|   2026 | B0_anchor_linear      | 44           | False      | 5.70%        | 8.14%          |    0.518 | 125.11%         |
|   2026 | B0_direct             | 44           | False      | 1.91%        | 8.85%          |    0.237 | 122.59%         |
|   2026 | B0_linear             | 44           | False      | 10.22%       | 7.49%          |    0.874 | 123.78%         |
|   2026 | B0_raw_anchor_linear  | 44           | False      | 7.21%        | 8.08%          |    0.652 | 123.85%         |
|   2026 | B0_anchor_linear      | 45           | False      | 8.36%        | 12.85%         |    0.718 | 121.23%         |
|   2026 | B0_direct             | 45           | False      | 3.98%        | 15.93%         |    0.393 | 120.16%         |
|   2026 | B0_linear             | 45           | False      | 7.48%        | 14.58%         |    0.606 | 121.41%         |
|   2026 | B0_raw_anchor_linear  | 45           | False      | 9.39%        | 11.01%         |    0.763 | 121.44%         |
|   2026 | B0_anchor_linear      | 46           | False      | -4.73%       | 16.25%         |   -0.28  | 122.00%         |
|   2026 | B0_direct             | 46           | False      | -1.76%       | 13.24%         |   -0.079 | 124.69%         |
|   2026 | B0_linear             | 46           | False      | -1.89%       | 17.85%         |   -0.068 | 125.12%         |
|   2026 | B0_raw_anchor_linear  | 46           | False      | -3.35%       | 17.01%         |   -0.159 | 123.75%         |
|   2026 | B0_anchor_linear      | 等权排名集成 | True       | 5.41%        | 9.06%          |    0.451 | 122.43%         |
|   2026 | B0_direct             | 等权排名集成 | True       | 8.03%        | 9.27%          |    0.676 | 121.15%         |
|   2026 | B0_linear             | 等权排名集成 | True       | 8.90%        | 8.75%          |    0.701 | 120.93%         |
|   2026 | B0_raw_anchor_linear  | 等权排名集成 | True       | 7.48%        | 8.11%          |    0.6   | 120.39%         |

逐年各seed配对差、all5/new4改善数量和年度稳定性见yearly_comparisons.csv、yearly_comparison_summary.csv及yearly_stability.csv。

## 压力费用：LS50全期

| arm                   | seed         | ensemble   | cagr   | max_drawdown   |   sharpe | mean_turnover   |
|:----------------------|:-------------|:-----------|:-------|:---------------|---------:|:----------------|
| B0_anchor_elimination | 42           | False      | -1.84% | 25.56%         |   -0.063 | 119.00%         |
| B0_anchor_full        | 42           | False      | 6.94%  | 20.81%         |    0.566 | 108.30%         |
| B0_anchor_linear      | 42           | False      | 3.81%  | 22.28%         |    0.333 | 108.58%         |
| B0_anchor_mlp         | 42           | False      | -1.34% | 23.59%         |   -0.022 | 116.41%         |
| B0_anchor_swiss6      | 42           | False      | 6.01%  | 26.59%         |    0.502 | 108.97%         |
| B0_direct             | 42           | False      | 3.46%  | 24.48%         |    0.34  | 109.33%         |
| B0_linear             | 42           | False      | 5.14%  | 20.13%         |    0.46  | 107.69%         |
| B0_raw_anchor_linear  | 42           | False      | 3.96%  | 23.31%         |    0.348 | 111.88%         |
| B0_anchor_linear      | 43           | False      | 5.74%  | 20.39%         |    0.507 | 112.27%         |
| B0_direct             | 43           | False      | 2.51%  | 23.89%         |    0.262 | 114.57%         |
| B0_linear             | 43           | False      | 4.48%  | 23.03%         |    0.405 | 114.00%         |
| B0_raw_anchor_linear  | 43           | False      | 5.11%  | 27.02%         |    0.442 | 116.49%         |
| B0_anchor_linear      | 44           | False      | 2.56%  | 24.58%         |    0.261 | 127.29%         |
| B0_direct             | 44           | False      | -2.13% | 27.68%         |   -0.107 | 125.73%         |
| B0_linear             | 44           | False      | 0.93%  | 23.15%         |    0.137 | 125.34%         |
| B0_raw_anchor_linear  | 44           | False      | 0.39%  | 25.76%         |    0.095 | 126.81%         |
| B0_anchor_linear      | 45           | False      | -2.63% | 30.81%         |   -0.148 | 123.32%         |
| B0_direct             | 45           | False      | -2.57% | 29.96%         |   -0.147 | 121.13%         |
| B0_linear             | 45           | False      | 2.56%  | 29.98%         |    0.256 | 121.38%         |
| B0_raw_anchor_linear  | 45           | False      | -2.82% | 31.62%         |   -0.155 | 122.86%         |
| B0_anchor_linear      | 46           | False      | -1.85% | 31.23%         |   -0.081 | 122.13%         |
| B0_direct             | 46           | False      | 1.61%  | 24.63%         |    0.191 | 123.15%         |
| B0_linear             | 46           | False      | 1.22%  | 27.47%         |    0.159 | 123.22%         |
| B0_raw_anchor_linear  | 46           | False      | -1.54% | 31.76%         |   -0.046 | 122.77%         |
| B0_anchor_linear      | 等权排名集成 | True       | 2.27%  | 22.84%         |    0.234 | 121.94%         |
| B0_direct             | 等权排名集成 | True       | 1.42%  | 21.67%         |    0.176 | 122.24%         |
| B0_linear             | 等权排名集成 | True       | 3.04%  | 24.85%         |    0.287 | 121.47%         |
| B0_raw_anchor_linear  | 等权排名集成 | True       | 2.66%  | 23.72%         |    0.261 | 122.07%         |

## 配对区间

| phase   | book   |   trade_bps |   borrow_annual | comparison              | candidate_arm         |   candidate_seed | control_arm           |   control_seed |   member_seed |   mean_delta_bps |   mean_lo_bps |   mean_hi_bps |   tail10_delta_bps |   tail10_lo_bps |   tail10_hi_bps | cohort   |
|:--------|:-------|------------:|----------------:|:------------------------|:----------------------|-----------------:|:----------------------|---------------:|--------------:|-----------------:|--------------:|--------------:|-------------------:|----------------:|----------------:|:---------|
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_anchor_linear      |               42 | B0_direct             |             42 |            42 |            1.052 |       -11.686 |        11.109 |            -60.631 |        -111.976 |         -16.487 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_anchor_linear      |               43 | B0_direct             |             43 |            43 |            5.656 |        -2.246 |        12.835 |             -4.897 |         -25.212 |          15.234 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_anchor_linear      |               44 | B0_direct             |             44 |            44 |            9.546 |         1.987 |        16.326 |              1.245 |         -22.241 |          23.834 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_anchor_linear      |               45 | B0_direct             |             45 |            45 |            0.359 |        -7.079 |         4.463 |             -5.695 |         -36.599 |          17.524 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_anchor_linear      |               46 | B0_direct             |             46 |            46 |           -6.886 |       -13.257 |        -1.524 |            -13.483 |         -41.045 |           6.365 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_new_vs_control | B0_anchor_linear      |               -1 | B0_direct             |             -1 |            -1 |            1.825 |        -4.091 |         6.648 |            -23.640 |         -47.533 |          -3.204 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_anchor_linear      |               42 | B0_linear             |             42 |            42 |           -1.859 |       -13.308 |         6.392 |            -48.333 |         -97.548 |          -7.726 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_anchor_linear      |               43 | B0_linear             |             43 |            43 |            1.944 |        -5.709 |         9.574 |             -3.647 |         -29.354 |          20.161 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_anchor_linear      |               44 | B0_linear             |             44 |            44 |            3.378 |        -5.137 |        11.333 |             15.391 |         -20.913 |          53.706 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_anchor_linear      |               45 | B0_linear             |             45 |            45 |          -10.004 |       -19.574 |        -2.218 |             25.596 |         -12.003 |          57.486 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_anchor_linear      |               46 | B0_linear             |             46 |            46 |           -6.334 |       -14.490 |         1.003 |              9.373 |         -17.779 |          35.177 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_new_vs_control | B0_anchor_linear      |               -1 | B0_linear             |             -1 |            -1 |           -1.442 |        -8.227 |         5.340 |             11.816 |          -8.488 |          32.326 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_raw_anchor_linear  |               42 | B0_direct             |             42 |            42 |            1.914 |        -8.194 |        10.178 |            -50.272 |         -96.144 |          -5.844 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_raw_anchor_linear  |               43 | B0_direct             |             43 |            43 |            5.496 |        -2.001 |        12.359 |            -16.169 |         -37.819 |           7.208 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_raw_anchor_linear  |               44 | B0_direct             |             44 |            44 |            5.270 |        -0.844 |        10.666 |             -2.633 |         -21.146 |          17.782 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_raw_anchor_linear  |               45 | B0_direct             |             45 |            45 |           -0.019 |        -7.123 |         4.712 |            -23.678 |         -49.920 |          -0.513 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_raw_anchor_linear  |               46 | B0_direct             |             46 |            46 |           -5.953 |       -13.726 |         0.668 |            -35.547 |         -69.175 |          -7.852 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_new_vs_control | B0_raw_anchor_linear  |               -1 | B0_direct             |             -1 |            -1 |            2.646 |        -2.759 |         7.382 |            -30.379 |         -52.242 |         -12.327 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_raw_anchor_linear  |               42 | B0_linear             |             42 |            42 |           -0.998 |        -9.958 |         5.638 |            -37.974 |         -77.360 |          -2.977 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_raw_anchor_linear  |               43 | B0_linear             |             43 |            43 |            1.784 |        -8.472 |        11.645 |            -14.919 |         -42.627 |          11.955 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_raw_anchor_linear  |               44 | B0_linear             |             44 |            44 |           -0.897 |        -9.120 |         7.452 |             11.513 |         -18.315 |          47.157 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_raw_anchor_linear  |               45 | B0_linear             |             45 |            45 |          -10.383 |       -19.453 |        -2.959 |              7.613 |         -25.934 |          40.112 | nan      |
| test    | LS50   |          10 |           0.084 | new_vs_control          | B0_raw_anchor_linear  |               46 | B0_linear             |             46 |            46 |           -5.402 |       -13.745 |         2.813 |            -12.690 |         -42.172 |          15.142 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_new_vs_control | B0_raw_anchor_linear  |               -1 | B0_linear             |             -1 |            -1 |           -0.621 |        -6.726 |         5.319 |              5.077 |         -15.441 |          25.233 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_direct             |               -1 | B0_direct             |             42 |            42 |           -1.222 |       -12.372 |        11.625 |            -15.782 |         -51.372 |          24.987 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_direct             |               -1 | B0_direct             |             43 |            43 |           -0.511 |       -11.073 |         9.605 |             -5.963 |         -39.300 |          28.986 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_direct             |               -1 | B0_direct             |             44 |            44 |            6.275 |        -4.781 |        16.849 |             13.152 |         -11.460 |          40.573 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_direct             |               -1 | B0_direct             |             45 |            45 |            8.117 |        -3.302 |        17.868 |             16.407 |         -18.189 |          49.350 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_direct             |               -1 | B0_direct             |             46 |            46 |           -0.510 |       -12.424 |        12.691 |             -4.856 |         -45.120 |          38.318 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_linear             |               -1 | B0_linear             |             42 |            42 |           -0.866 |       -14.839 |        13.536 |            -38.939 |         -81.700 |           3.595 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_linear             |               -1 | B0_linear             |             43 |            43 |           -0.956 |       -15.067 |        12.345 |            -40.169 |         -84.472 |           2.770 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_linear             |               -1 | B0_linear             |             44 |            44 |            3.375 |        -7.555 |        12.529 |             -8.158 |         -45.076 |          37.014 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_linear             |               -1 | B0_linear             |             45 |            45 |            1.021 |       -10.649 |        11.234 |             12.242 |         -31.835 |          52.277 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_linear             |               -1 | B0_linear             |             46 |            46 |            3.308 |        -8.302 |        16.626 |            -17.455 |         -63.296 |          30.334 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_anchor_linear      |               -1 | B0_anchor_linear      |             42 |            42 |           -0.449 |       -15.999 |        19.350 |             21.210 |         -23.384 |          76.142 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_anchor_linear      |               -1 | B0_anchor_linear      |             43 |            43 |           -4.342 |       -15.480 |         5.871 |            -24.706 |         -52.801 |           8.592 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_anchor_linear      |               -1 | B0_anchor_linear      |             44 |            44 |           -1.446 |       -13.179 |         9.657 |            -11.733 |         -45.650 |          26.208 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_anchor_linear      |               -1 | B0_anchor_linear      |             45 |            45 |            9.583 |        -1.014 |        21.120 |             -1.538 |         -27.272 |          29.447 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_anchor_linear      |               -1 | B0_anchor_linear      |             46 |            46 |            8.201 |        -3.489 |        21.460 |            -15.013 |         -57.498 |          30.770 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_raw_anchor_linear  |               -1 | B0_raw_anchor_linear  |             42 |            42 |           -0.489 |       -13.861 |        15.519 |              4.111 |         -41.203 |          51.016 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_raw_anchor_linear  |               -1 | B0_raw_anchor_linear  |             43 |            43 |           -3.361 |       -13.629 |         6.827 |            -20.173 |         -50.991 |          12.493 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_raw_anchor_linear  |               -1 | B0_raw_anchor_linear  |             44 |            44 |            3.651 |        -8.493 |        14.747 |            -14.593 |         -50.248 |          19.107 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_raw_anchor_linear  |               -1 | B0_raw_anchor_linear  |             45 |            45 |           10.783 |         0.237 |        22.648 |              9.706 |         -23.227 |          44.837 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members     | B0_raw_anchor_linear  |               -1 | B0_raw_anchor_linear  |             46 |            46 |            8.089 |        -4.670 |        21.515 |              0.312 |         -49.088 |          51.240 | nan      |
| test    | LS50   |          10 |           0.084 | auxiliary_vs_control    | B0_anchor_mlp         |               42 | B0_direct             |             42 |            42 |           -7.338 |       -23.456 |         5.324 |            -72.957 |        -131.639 |         -21.831 | nan      |
| test    | LS50   |          10 |           0.084 | auxiliary_vs_control    | B0_anchor_mlp         |               42 | B0_linear             |             42 |            42 |          -10.249 |       -25.172 |         1.320 |            -60.659 |        -119.079 |         -11.525 | nan      |
| test    | LS50   |          10 |           0.084 | migration_vs_legacy     | B0_anchor_mlp         |               42 | B0_legacy_mlp         |             42 |            42 |           -6.202 |       -21.438 |         6.829 |             -6.432 |         -45.185 |          27.986 | nan      |
| test    | LS50   |          10 |           0.084 | auxiliary_vs_control    | B0_anchor_full        |               42 | B0_direct             |             42 |            42 |            6.592 |        -1.213 |        15.006 |            -31.803 |         -57.825 |          -3.205 | nan      |
| test    | LS50   |          10 |           0.084 | auxiliary_vs_control    | B0_anchor_full        |               42 | B0_linear             |             42 |            42 |            3.680 |        -2.063 |         9.547 |            -19.506 |         -41.710 |           1.301 | nan      |
| test    | LS50   |          10 |           0.084 | migration_vs_legacy     | B0_anchor_full        |               42 | B0_legacy_full        |             42 |            42 |            7.137 |         0.418 |        14.986 |             23.186 |          -5.079 |          52.231 | nan      |
| test    | LS50   |          10 |           0.084 | auxiliary_vs_control    | B0_anchor_swiss6      |               42 | B0_direct             |             42 |            42 |            4.989 |        -2.356 |        12.490 |            -35.451 |         -62.201 |          -6.855 | nan      |
| test    | LS50   |          10 |           0.084 | auxiliary_vs_control    | B0_anchor_swiss6      |               42 | B0_linear             |             42 |            42 |            2.077 |        -4.476 |         8.508 |            -23.153 |         -51.138 |           4.756 | nan      |
| test    | LS50   |          10 |           0.084 | migration_vs_legacy     | B0_anchor_swiss6      |               42 | B0_legacy_swiss6      |             42 |            42 |            5.371 |        -2.769 |        15.851 |             21.315 |          -4.425 |          49.173 | nan      |
| test    | LS50   |          10 |           0.084 | auxiliary_vs_control    | B0_anchor_elimination |               42 | B0_direct             |             42 |            42 |           -7.922 |       -20.341 |         1.880 |            -58.659 |        -101.274 |         -14.733 | nan      |
| test    | LS50   |          10 |           0.084 | auxiliary_vs_control    | B0_anchor_elimination |               42 | B0_linear             |             42 |            42 |          -10.833 |       -21.889 |        -2.503 |            -46.361 |         -86.793 |          -8.903 | nan      |
| test    | LS50   |          10 |           0.084 | migration_vs_legacy     | B0_anchor_elimination |               42 | B0_legacy_elimination |             42 |            42 |           -6.442 |       -17.664 |         4.612 |            -13.077 |         -41.518 |          11.328 | nan      |
| test    | LS50   |          10 |           0.084 | single_weekly_mean      | B0_anchor_linear      |               -2 | B0_direct             |             -2 |            -2 |            1.946 |        -2.317 |         4.544 |            -11.242 |         -25.957 |           2.713 | all5     |
| test    | LS50   |          10 |           0.084 | single_weekly_mean      | B0_anchor_linear      |               -2 | B0_direct             |             -2 |            -2 |            2.169 |        -1.727 |         4.717 |             -4.341 |         -19.177 |           8.168 | new4     |
| test    | LS50   |          10 |           0.084 | single_weekly_mean      | B0_anchor_linear      |               -2 | B0_linear             |             -2 |            -2 |           -2.575 |        -7.251 |         0.606 |              9.226 |          -8.153 |          23.597 | all5     |
| test    | LS50   |          10 |           0.084 | single_weekly_mean      | B0_anchor_linear      |               -2 | B0_linear             |             -2 |            -2 |           -2.754 |        -7.672 |         1.410 |             18.305 |          -1.211 |          36.183 | new4     |
| test    | LS50   |          10 |           0.084 | single_weekly_mean      | B0_raw_anchor_linear  |               -2 | B0_direct             |             -2 |            -2 |            1.342 |        -2.956 |         4.521 |            -25.506 |         -45.777 |          -8.133 | all5     |
| test    | LS50   |          10 |           0.084 | single_weekly_mean      | B0_raw_anchor_linear  |               -2 | B0_direct             |             -2 |            -2 |            1.199 |        -2.788 |         4.381 |            -18.382 |         -35.005 |          -2.849 | new4     |
| test    | LS50   |          10 |           0.084 | single_weekly_mean      | B0_raw_anchor_linear  |               -2 | B0_linear             |             -2 |            -2 |           -3.179 |        -8.679 |         1.401 |             -5.038 |         -26.989 |          13.250 | all5     |
| test    | LS50   |          10 |           0.084 | single_weekly_mean      | B0_raw_anchor_linear  |               -2 | B0_linear             |             -2 |            -2 |           -3.724 |        -9.506 |         1.763 |              4.263 |         -17.835 |          25.907 | new4     |

区间使用同周8周移动块5000次重抽样，单位bp/周；只对历史计算。single_weekly_mean为成员周收益均值差，不是实际可执行排名集成；未校正多重比较，区间跨零不能解释为严格等效。

## 旧方法迁移对照

原MLP/候选裁判的同赛制参考从独立legacy_weekly.parquet列入，见legacy_metrics.csv与migration_vs_legacy配对。除输入迁移还须结合协议核对表示来源和选轮，不直接当纯架构因果效应。

## 验收与复现

75600周账本、336全期和1512年度主指标覆盖全部预注册路径；日期、费用分解与独立指标公式交叉检查通过。原直接/旧线性两个控制的五seed及集成账本逐列精确匹配原归档；表示来源、训练预算、checkpoint、选轮锁及排名排除接线须结合主运行器审计，指标重算不能替代来源验收。

`python scripts/report_anchor_linear_seeds.py --out outputs/anchor_linear_seeds_v1`；`--self-check`仅核合成指标、样本配对、稳定性分组和区间方向。完整三组合两费档见report CSV。

## 证据与限制

- `C:\Users\14815\Projects\quant\outputs\anchor_linear_seeds_v1\all_validation_locked.json`：`6e8702efe90fd438fcae3b3104bd124408451f63eb3dd28f8c90c70bc2e57b20`

- `C:\Users\14815\Projects\quant\outputs\anchor_linear_seeds_v1\input_manifest.json`：`1fcb3b0ef19c5fe1b7ed56af2b552009295b319f5a2e47ba154620237f6e8e16`

- `C:\Users\14815\Projects\quant\outputs\anchor_linear_seeds_v1\report\weekly.parquet`：`4587256bcd8f7e71c8792c9ccb293ce7c8cc7d3af2223ad2ac1429a0418d2e10`

- `C:\Users\14815\Projects\quant\outputs\anchor_linear_seeds_v1\representation_manifest.json`：`9c041280a96d609f78bb861361f6d81178accb846de8eb60f1c881ea2f5c2139`

- `C:\Users\14815\Projects\quant\outputs\anchor_linear_seeds_v1\report\metrics.csv`：`62181aad950e7927acb57558c2a71216b52cb309540fdebfec732f3e453f63f6`

权重及原始产物仅本机，未异地归档。历史已经反复读取；固定幸存池、回溯行业/复权、缺失及受阻成交估值代理、资格不等于真实券源等限制继承。尚未验证未读市场期或真实成交，未部署或扩大超参搜索。
