# P6＋Muon＋Squared ReLU接旧线性：五seed及排名集成

2026-11-20 Asia/Shanghai。complete。[冻结协议](research_20261120_p6_muon_linear_seeds_protocol.md)。

## 结论

all5：旧线性对同seed直接排序，年化较高4/5、Sharpe较高3/5、回撤较低2/5；平均年化差+1.77、MDD改善-1.64个百分点。

new4：旧线性对同seed直接排序，年化较高4/4、Sharpe较高3/4、回撤较低2/4；平均年化差+2.50、MDD改善-1.15个百分点。

实际排名集成：年化差+2.34、MDD改善-6.21个百分点，Sharpe差+0.079。

all5为42–46，new4为43–46；五个初始化共享市场路径，并非五份独立市场证据。全部成员、费用和预注册路径保留，不按历史删seed或修改选轮。

## 方法与样本外边界

单一家族P6＋Muon＋Squared ReLU，复用最终2018五seed主干及原多空三轮选择锁。各seed独立训练截止2010/2014的八轮前缀，输出2010–2013/2014–2017滚动样本外分数，十个前缀共80轮。不使用最终2018模型回填元训练输入。原P6 faithful_mean_nll及.1组内pair、Muon路由和时间FFN激活全部保留。

精排输入为原30特征加方向统一主干分数、候选秩/N及与入选边界分差，共33维，不读取128隐藏向量。金融先按已锁三轮融合raw mu，再对完整事前可用截面做一次zscore；直接排序账本必须逐周复现父原单位结果。保留410输入周、408成熟监督周、Top100/Bottom50候选优先和池外原排序、.25*tanh修正、边界/收益差加权pair logistic、.01残差平方罚和日期等权标准化。十个头各12轮408周=4896更新，AdamW .001/.01，与原P系列预算一致。

每腿按完整2018–2020验证153周10bp净Sharpe选头，平局早优；全部十头锁后才生成新历史精排。历史2021-01-08至2026-10-23决策297周，末次退出11月2日。L20/S10满预算，LS50各半，10bp＋8.35%年借券、压力30bp＋12%。年度收益累计，MDD从1起，Sharpe按周sqrt52，双边换手跨年连续；2026非全年。

五seed平均完整共同池归一化秩，整数Borda/symbol平局；先集成长20，再共同排除重算各成员空侧，S10不排多头。实际重新选股的排名集成与单seed指标均值、成员周收益均值分开。

## 主费用LS50全期

| arm                   | seed         | ensemble   | cagr   | max_drawdown   |   sharpe | mean_turnover   |
|:----------------------|:-------------|:-----------|:-------|:---------------|---------:|:----------------|
| P6_MUON_SQRELU_direct | 42           | False      | 21.39% | 13.90%         |    1.567 | 168.97%         |
| P6_MUON_SQRELU_linear | 42           | False      | 20.24% | 17.49%         |    1.354 | 165.79%         |
| P6_MUON_SQRELU_direct | 43           | False      | 16.77% | 26.18%         |    1.183 | 162.41%         |
| P6_MUON_SQRELU_linear | 43           | False      | 16.95% | 28.85%         |    1.124 | 158.39%         |
| P6_MUON_SQRELU_direct | 44           | False      | 12.10% | 14.73%         |    0.975 | 167.53%         |
| P6_MUON_SQRELU_linear | 44           | False      | 13.11% | 17.61%         |    0.985 | 164.40%         |
| P6_MUON_SQRELU_direct | 45           | False      | 14.16% | 15.70%         |    1.066 | 172.55%         |
| P6_MUON_SQRELU_linear | 45           | False      | 16.56% | 14.94%         |    1.202 | 170.51%         |
| P6_MUON_SQRELU_direct | 46           | False      | 15.62% | 19.76%         |    1.098 | 166.60%         |
| P6_MUON_SQRELU_linear | 46           | False      | 22.01% | 19.59%         |    1.462 | 163.19%         |
| P6_MUON_SQRELU_direct | 等权排名集成 | True       | 18.54% | 14.08%         |    1.27  | 167.53%         |
| P6_MUON_SQRELU_linear | 等权排名集成 | True       | 20.88% | 20.30%         |    1.35  | 165.07%         |

## 跨seed稳定性

| cohort   | arm                   | CAGR均值±样本std   | CAGR范围         | MDD均值±样本std   | MDD范围          | Sharpe均值±样本std   | Sharpe范围     | 换手均值±样本std   | 换手范围           |
|:---------|:----------------------|:-------------------|:-----------------|:------------------|:-----------------|:---------------------|:---------------|:-------------------|:-------------------|
| all5     | P6_MUON_SQRELU_direct | 16.009 ± 3.480     | [12.099, 21.394] | 18.055 ± 5.069    | [13.902, 26.182] | 1.178 ± 0.230        | [0.975, 1.567] | 167.611 ± 3.688    | [162.406, 172.555] |
| all5     | P6_MUON_SQRELU_linear | 17.774 ± 3.460     | [13.110, 22.007] | 19.695 ± 5.377    | [14.938, 28.850] | 1.225 ± 0.188        | [0.985, 1.462] | 164.457 ± 4.384    | [158.389, 170.514] |
| new4     | P6_MUON_SQRELU_direct | 14.662 ± 2.015     | [12.099, 16.768] | 19.094 ± 5.203    | [14.733, 26.182] | 1.080 ± 0.086        | [0.975, 1.183] | 167.272 ± 4.168    | [162.406, 172.555] |
| new4     | P6_MUON_SQRELU_linear | 17.159 ± 3.665     | [13.110, 22.007] | 20.245 ± 6.044    | [14.938, 28.850] | 1.193 ± 0.200        | [0.985, 1.462] | 164.123 ± 4.989    | [158.389, 170.514] |

## 同seed和集成比较

| comparison                 | candidate_arm         | control_arm           | cohort   |   seed_count |   cagr_delta_mean |   sharpe_delta_mean |   mdd_improvement_mean |   turnover_reduction_mean |   cagr_delta_positive_count |   sharpe_delta_positive_count |   mdd_improvement_positive_count |   turnover_reduction_positive_count |
|:---------------------------|:----------------------|:----------------------|:---------|-------------:|------------------:|--------------------:|-----------------------:|--------------------------:|----------------------------:|------------------------------:|---------------------------------:|------------------------------------:|
| B0_ensemble_reference      | P6_MUON_SQRELU_direct | B0_direct             | ensemble |            1 |             1.522 |              -0.043 |                 -1.331 |                   -45.466 |                           1 |                             0 |                                0 |                                   0 |
| B0_ensemble_reference      | P6_MUON_SQRELU_linear | B0_linear             | ensemble |            1 |             2.089 |               0.032 |                 -3.597 |                   -43.765 |                           1 |                             1 |                                0 |                                   0 |
| B0_linear_system_reference | P6_MUON_SQRELU_linear | B0_linear             | all5     |            5 |            -0.425 |              -0.118 |                 -2.012 |                   -46.295 |                           2 |                             1 |                                2 |                                   0 |
| B0_linear_system_reference | P6_MUON_SQRELU_linear | B0_linear             | new4     |            4 |            -0.713 |              -0.117 |                 -1.346 |                   -43.312 |                           1 |                             1 |                                2 |                                   0 |
| ensemble_linear_vs_direct  | P6_MUON_SQRELU_linear | P6_MUON_SQRELU_direct | ensemble |            1 |             2.339 |               0.079 |                 -6.214 |                     2.464 |                           1 |                             1 |                                0 |                                   1 |
| ensemble_vs_members        | P6_MUON_SQRELU_direct | P6_MUON_SQRELU_direct | all5     |            5 |             2.535 |               0.093 |                  3.973 |                     0.080 |                           4 |                             4 |                                4 |                                   3 |
| ensemble_vs_members        | P6_MUON_SQRELU_direct | P6_MUON_SQRELU_direct | new4     |            4 |             3.882 |               0.190 |                  5.012 |                    -0.259 |                           4 |                             4 |                                4 |                                   2 |
| ensemble_vs_members        | P6_MUON_SQRELU_linear | P6_MUON_SQRELU_linear | all5     |            5 |             3.108 |               0.124 |                 -0.602 |                    -0.611 |                           4 |                             3 |                                1 |                                   2 |
| ensemble_vs_members        | P6_MUON_SQRELU_linear | P6_MUON_SQRELU_linear | new4     |            4 |             3.724 |               0.156 |                 -0.051 |                    -0.944 |                           3 |                             3 |                                1 |                                   1 |
| linear_vs_direct           | P6_MUON_SQRELU_linear | P6_MUON_SQRELU_direct | all5     |            5 |             1.766 |               0.048 |                 -1.640 |                     3.154 |                           4 |                             3 |                                2 |                                   5 |
| linear_vs_direct           | P6_MUON_SQRELU_linear | P6_MUON_SQRELU_direct | new4     |            4 |             2.497 |               0.113 |                 -1.152 |                     3.149 |                           4 |                             3 |                                2 |                                   4 |

B0_linear_system_reference和B0_ensemble_reference跨主干，属于完整系统参考；不能把差额解释为精排的单因素增量。

## 逐年四指标

|   year | arm                   | seed         | ensemble   | cumulative   | max_drawdown   |   sharpe | mean_turnover   |
|-------:|:----------------------|:-------------|:-----------|:-------------|:---------------|---------:|:----------------|
|   2021 | P6_MUON_SQRELU_direct | 42           | False      | 14.26%       | 7.42%          |    1.035 | 170.41%         |
|   2021 | P6_MUON_SQRELU_linear | 42           | False      | -1.42%       | 13.13%         |   -0.032 | 164.50%         |
|   2021 | P6_MUON_SQRELU_direct | 43           | False      | 13.44%       | 8.91%          |    0.959 | 166.39%         |
|   2021 | P6_MUON_SQRELU_linear | 43           | False      | 18.18%       | 12.85%         |    1.138 | 159.52%         |
|   2021 | P6_MUON_SQRELU_direct | 44           | False      | 8.27%        | 8.16%          |    0.677 | 170.35%         |
|   2021 | P6_MUON_SQRELU_linear | 44           | False      | 0.81%        | 14.53%         |    0.126 | 167.19%         |
|   2021 | P6_MUON_SQRELU_direct | 45           | False      | 10.07%       | 10.61%         |    0.71  | 175.39%         |
|   2021 | P6_MUON_SQRELU_linear | 45           | False      | 12.67%       | 8.92%          |    0.882 | 172.44%         |
|   2021 | P6_MUON_SQRELU_direct | 46           | False      | 0.09%        | 19.76%         |    0.083 | 167.22%         |
|   2021 | P6_MUON_SQRELU_linear | 46           | False      | 2.78%        | 19.59%         |    0.249 | 162.83%         |
|   2021 | P6_MUON_SQRELU_direct | 等权排名集成 | True       | 6.67%        | 11.38%         |    0.496 | 170.06%         |
|   2021 | P6_MUON_SQRELU_linear | 等权排名集成 | True       | 0.10%        | 15.41%         |    0.085 | 166.83%         |
|   2022 | P6_MUON_SQRELU_direct | 42           | False      | 29.53%       | 4.04%          |    2.292 | 166.50%         |
|   2022 | P6_MUON_SQRELU_linear | 42           | False      | 33.50%       | 4.77%          |    2.687 | 164.68%         |
|   2022 | P6_MUON_SQRELU_direct | 43           | False      | 12.53%       | 7.08%          |    1.138 | 161.18%         |
|   2022 | P6_MUON_SQRELU_linear | 43           | False      | 12.18%       | 7.34%          |    1.091 | 155.30%         |
|   2022 | P6_MUON_SQRELU_direct | 44           | False      | 28.76%       | 4.07%          |    2.54  | 169.15%         |
|   2022 | P6_MUON_SQRELU_linear | 44           | False      | 26.40%       | 6.56%          |    2.235 | 165.47%         |
|   2022 | P6_MUON_SQRELU_direct | 45           | False      | 21.18%       | 6.98%          |    1.797 | 170.78%         |
|   2022 | P6_MUON_SQRELU_linear | 45           | False      | 21.42%       | 6.15%          |    1.823 | 169.26%         |
|   2022 | P6_MUON_SQRELU_direct | 46           | False      | 31.25%       | 7.92%          |    2.422 | 166.97%         |
|   2022 | P6_MUON_SQRELU_linear | 46           | False      | 32.64%       | 6.50%          |    2.809 | 163.09%         |
|   2022 | P6_MUON_SQRELU_direct | 等权排名集成 | True       | 16.10%       | 7.65%          |    1.604 | 164.50%         |
|   2022 | P6_MUON_SQRELU_linear | 等权排名集成 | True       | 29.28%       | 6.46%          |    2.659 | 164.12%         |
|   2023 | P6_MUON_SQRELU_direct | 42           | False      | 15.76%       | 8.36%          |    1.364 | 170.58%         |
|   2023 | P6_MUON_SQRELU_linear | 42           | False      | 13.68%       | 10.65%         |    1.027 | 168.37%         |
|   2023 | P6_MUON_SQRELU_direct | 43           | False      | 24.15%       | 5.68%          |    2.194 | 163.80%         |
|   2023 | P6_MUON_SQRELU_linear | 43           | False      | 22.97%       | 6.68%          |    2.058 | 159.86%         |
|   2023 | P6_MUON_SQRELU_direct | 44           | False      | 9.15%        | 5.94%          |    1.035 | 166.79%         |
|   2023 | P6_MUON_SQRELU_linear | 44           | False      | 14.77%       | 5.29%          |    1.503 | 163.43%         |
|   2023 | P6_MUON_SQRELU_direct | 45           | False      | 14.71%       | 7.76%          |    1.366 | 173.28%         |
|   2023 | P6_MUON_SQRELU_linear | 45           | False      | 15.28%       | 8.25%          |    1.357 | 171.52%         |
|   2023 | P6_MUON_SQRELU_direct | 46           | False      | 11.27%       | 10.49%         |    0.881 | 166.84%         |
|   2023 | P6_MUON_SQRELU_linear | 46           | False      | 17.41%       | 7.20%          |    1.259 | 165.08%         |
|   2023 | P6_MUON_SQRELU_direct | 等权排名集成 | True       | 19.57%       | 11.02%         |    1.556 | 169.05%         |
|   2023 | P6_MUON_SQRELU_linear | 等权排名集成 | True       | 22.66%       | 10.85%         |    1.669 | 166.74%         |
|   2024 | P6_MUON_SQRELU_direct | 42           | False      | 27.93%       | 4.93%          |    1.871 | 162.47%         |
|   2024 | P6_MUON_SQRELU_linear | 42           | False      | 44.72%       | 4.14%          |    2.666 | 159.60%         |
|   2024 | P6_MUON_SQRELU_direct | 43           | False      | 34.58%       | 10.23%         |    1.961 | 159.64%         |
|   2024 | P6_MUON_SQRELU_linear | 43           | False      | 37.11%       | 11.84%         |    1.808 | 158.37%         |
|   2024 | P6_MUON_SQRELU_direct | 44           | False      | 7.36%        | 14.73%         |    0.52  | 163.34%         |
|   2024 | P6_MUON_SQRELU_linear | 44           | False      | 12.87%       | 13.62%         |    0.812 | 163.01%         |
|   2024 | P6_MUON_SQRELU_direct | 45           | False      | 15.18%       | 10.71%         |    0.986 | 167.88%         |
|   2024 | P6_MUON_SQRELU_linear | 45           | False      | 20.11%       | 10.44%         |    1.231 | 164.77%         |
|   2024 | P6_MUON_SQRELU_direct | 46           | False      | 36.71%       | 8.99%          |    2.031 | 160.60%         |
|   2024 | P6_MUON_SQRELU_linear | 46           | False      | 39.92%       | 8.04%          |    2.161 | 156.87%         |
|   2024 | P6_MUON_SQRELU_direct | 等权排名集成 | True       | 30.02%       | 8.06%          |    1.766 | 160.96%         |
|   2024 | P6_MUON_SQRELU_linear | 等权排名集成 | True       | 37.56%       | 5.40%          |    2.176 | 158.71%         |
|   2025 | P6_MUON_SQRELU_direct | 42           | False      | 7.86%        | 11.80%         |    0.652 | 172.18%         |
|   2025 | P6_MUON_SQRELU_linear | 42           | False      | 0.80%        | 16.65%         |    0.129 | 167.62%         |
|   2025 | P6_MUON_SQRELU_direct | 43           | False      | 0.51%        | 16.56%         |    0.107 | 163.33%         |
|   2025 | P6_MUON_SQRELU_linear | 43           | False      | -6.34%       | 21.31%         |   -0.386 | 158.89%         |
|   2025 | P6_MUON_SQRELU_direct | 44           | False      | -2.53%       | 12.11%         |   -0.15  | 166.06%         |
|   2025 | P6_MUON_SQRELU_linear | 44           | False      | -9.33%       | 17.61%         |   -0.689 | 160.85%         |
|   2025 | P6_MUON_SQRELU_direct | 45           | False      | 1.90%        | 12.60%         |    0.202 | 172.95%         |
|   2025 | P6_MUON_SQRELU_linear | 45           | False      | 1.79%        | 11.74%         |    0.194 | 172.84%         |
|   2025 | P6_MUON_SQRELU_direct | 46           | False      | 4.42%        | 9.94%          |    0.413 | 172.07%         |
|   2025 | P6_MUON_SQRELU_linear | 46           | False      | 10.03%       | 10.09%         |    0.804 | 167.07%         |
|   2025 | P6_MUON_SQRELU_direct | 等权排名集成 | True       | 10.61%       | 10.76%         |    0.738 | 170.42%         |
|   2025 | P6_MUON_SQRELU_linear | 等权排名集成 | True       | 1.71%        | 15.37%         |    0.185 | 167.41%         |
|   2026 | P6_MUON_SQRELU_direct | 42           | False      | 30.40%       | 6.18%          |    2.294 | 172.10%         |
|   2026 | P6_MUON_SQRELU_linear | 42           | False      | 33.62%       | 7.91%          |    2.139 | 170.88%         |
|   2026 | P6_MUON_SQRELU_direct | 43           | False      | 14.75%       | 15.15%         |    1.044 | 159.49%         |
|   2026 | P6_MUON_SQRELU_linear | 43           | False      | 18.60%       | 13.53%         |    1.216 | 158.32%         |
|   2026 | P6_MUON_SQRELU_direct | 44           | False      | 21.91%       | 7.12%          |    1.819 | 169.92%         |
|   2026 | P6_MUON_SQRELU_linear | 44           | False      | 36.64%       | 8.09%          |    2.475 | 166.93%         |
|   2026 | P6_MUON_SQRELU_direct | 45           | False      | 20.14%       | 5.16%          |    1.857 | 175.49%         |
|   2026 | P6_MUON_SQRELU_linear | 45           | False      | 26.29%       | 5.54%          |    2.178 | 172.51%         |
|   2026 | P6_MUON_SQRELU_direct | 46           | False      | 11.35%       | 6.65%          |    0.907 | 165.60%         |
|   2026 | P6_MUON_SQRELU_linear | 46           | False      | 28.81%       | 5.59%          |    1.96  | 164.37%         |
|   2026 | P6_MUON_SQRELU_direct | 等权排名集成 | True       | 26.10%       | 8.82%          |    1.731 | 170.60%         |
|   2026 | P6_MUON_SQRELU_linear | 等权排名集成 | True       | 35.45%       | 10.41%         |    2.13  | 166.84%         |

年度稳定性和配对改善数另见yearly_stability.csv、yearly_comparisons.csv与yearly_comparison_summary.csv。

## 费用压力

| arm                   | seed         | ensemble   | cagr   | max_drawdown   |   sharpe | mean_turnover   |
|:----------------------|:-------------|:-----------|:-------|:---------------|---------:|:----------------|
| P6_MUON_SQRELU_direct | 42           | False      | 0.27%  | 22.94%         |    0.087 | 169.30%         |
| P6_MUON_SQRELU_linear | 42           | False      | -0.36% | 27.08%         |    0.048 | 166.10%         |
| P6_MUON_SQRELU_direct | 43           | False      | -2.91% | 39.79%         |   -0.14  | 162.71%         |
| P6_MUON_SQRELU_linear | 43           | False      | -2.35% | 41.74%         |   -0.083 | 158.68%         |
| P6_MUON_SQRELU_direct | 44           | False      | -7.30% | 45.04%         |   -0.538 | 167.86%         |
| P6_MUON_SQRELU_linear | 44           | False      | -6.16% | 43.76%         |   -0.403 | 164.72%         |
| P6_MUON_SQRELU_direct | 45           | False      | -6.07% | 41.27%         |   -0.405 | 172.89%         |
| P6_MUON_SQRELU_linear | 45           | False      | -3.88% | 36.00%         |   -0.224 | 170.84%         |
| P6_MUON_SQRELU_direct | 46           | False      | -4.28% | 30.68%         |   -0.236 | 166.91%         |
| P6_MUON_SQRELU_linear | 46           | False      | 1.38%  | 27.57%         |    0.168 | 163.49%         |
| P6_MUON_SQRELU_direct | 等权排名集成 | True       | -1.95% | 29.50%         |   -0.066 | 167.85%         |
| P6_MUON_SQRELU_linear | 等权排名集成 | True       | 0.25%  | 32.14%         |    0.092 | 165.38%         |

## 旧B0直接/线性参考

| arm       | seed         | ensemble   | cagr   | max_drawdown   |   sharpe | mean_turnover   |
|:----------|:-------------|:-----------|:-------|:---------------|---------:|:----------------|
| B0_direct | 等权排名集成 | True       | 17.02% | 12.75%         |    1.313 | 122.06%         |
| B0_linear | 等权排名集成 | True       | 18.79% | 16.70%         |    1.317 | 121.30%         |

B0参考独立列出，不混入本批32400行主表或本家族seed标准差。

## 配对不确定性

| phase   | book   |   trade_bps |   borrow_annual | comparison                 | candidate_arm         |   candidate_seed | control_arm           |   control_seed |   member_seed |   mean_delta_bps |   mean_lo_bps |   mean_hi_bps |   tail10_delta_bps |   tail10_lo_bps |   tail10_hi_bps | cohort   |
|:--------|:-------|------------:|----------------:|:---------------------------|:----------------------|-----------------:|:----------------------|---------------:|--------------:|-----------------:|--------------:|--------------:|-------------------:|----------------:|----------------:|:---------|
| test    | LS50   |          10 |           0.084 | linear_vs_direct           | P6_MUON_SQRELU_linear |               42 | P6_MUON_SQRELU_direct |             42 |            42 |           -1.477 |       -11.374 |        10.537 |            -43.440 |         -82.145 |          -2.069 | nan      |
| test    | LS50   |          10 |           0.084 | linear_vs_direct           | P6_MUON_SQRELU_linear |               43 | P6_MUON_SQRELU_direct |             43 |            43 |            0.601 |        -6.287 |         6.304 |            -20.917 |         -40.084 |          -4.790 | nan      |
| test    | LS50   |          10 |           0.084 | linear_vs_direct           | P6_MUON_SQRELU_linear |               44 | P6_MUON_SQRELU_direct |             44 |            44 |            1.986 |        -9.815 |        12.326 |            -13.601 |         -52.128 |          21.436 | nan      |
| test    | LS50   |          10 |           0.084 | linear_vs_direct           | P6_MUON_SQRELU_linear |               45 | P6_MUON_SQRELU_direct |             45 |            45 |            4.161 |        -1.961 |        11.453 |             -8.004 |         -20.701 |           7.059 | nan      |
| test    | LS50   |          10 |           0.084 | linear_vs_direct           | P6_MUON_SQRELU_linear |               46 | P6_MUON_SQRELU_direct |             46 |            46 |           10.584 |         2.427 |        18.640 |              5.594 |         -16.387 |          28.482 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_linear_vs_direct  | P6_MUON_SQRELU_linear |               -1 | P6_MUON_SQRELU_direct |             -1 |            -1 |            4.041 |        -4.870 |        12.083 |            -34.396 |         -60.415 |          -7.857 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members        | P6_MUON_SQRELU_direct |               -1 | P6_MUON_SQRELU_direct |             42 |            42 |           -4.325 |       -15.177 |         6.897 |            -30.626 |         -57.270 |          -3.450 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members        | P6_MUON_SQRELU_direct |               -1 | P6_MUON_SQRELU_direct |             43 |            43 |            3.027 |        -8.791 |        16.125 |              1.279 |         -42.310 |          40.215 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members        | P6_MUON_SQRELU_direct |               -1 | P6_MUON_SQRELU_direct |             44 |            44 |           11.384 |        -2.260 |        25.446 |            -23.733 |         -84.476 |          46.052 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members        | P6_MUON_SQRELU_direct |               -1 | P6_MUON_SQRELU_direct |             45 |            45 |            7.646 |        -2.366 |        19.128 |            -10.770 |         -50.956 |          27.302 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members        | P6_MUON_SQRELU_direct |               -1 | P6_MUON_SQRELU_direct |             46 |            46 |            4.898 |        -9.140 |        20.311 |             13.789 |         -30.289 |          56.063 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members        | P6_MUON_SQRELU_linear |               -1 | P6_MUON_SQRELU_linear |             42 |            42 |            1.193 |       -12.724 |        11.625 |            -21.582 |         -67.219 |          20.384 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members        | P6_MUON_SQRELU_linear |               -1 | P6_MUON_SQRELU_linear |             43 |            43 |            6.467 |        -8.562 |        23.034 |            -12.200 |         -71.242 |          47.100 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members        | P6_MUON_SQRELU_linear |               -1 | P6_MUON_SQRELU_linear |             44 |            44 |           13.438 |        -3.125 |        30.710 |            -44.528 |        -107.505 |          26.335 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members        | P6_MUON_SQRELU_linear |               -1 | P6_MUON_SQRELU_linear |             45 |            45 |            7.525 |        -3.518 |        20.163 |            -37.162 |         -73.883 |           3.357 | nan      |
| test    | LS50   |          10 |           0.084 | ensemble_vs_members        | P6_MUON_SQRELU_linear |               -1 | P6_MUON_SQRELU_linear |             46 |            46 |           -1.645 |       -17.698 |        15.693 |            -26.201 |         -82.334 |          32.259 | nan      |
| test    | LS50   |          10 |           0.084 | B0_linear_system_reference | P6_MUON_SQRELU_linear |               42 | B0_linear             |             42 |            42 |            1.668 |       -14.915 |        20.483 |            -42.017 |        -114.462 |          29.895 | nan      |
| test    | LS50   |          10 |           0.084 | B0_linear_system_reference | P6_MUON_SQRELU_linear |               43 | B0_linear             |             43 |            43 |           -3.696 |       -28.761 |        16.040 |            -52.629 |        -100.483 |          -6.669 | nan      |
| test    | LS50   |          10 |           0.084 | B0_linear_system_reference | P6_MUON_SQRELU_linear |               44 | B0_linear             |             44 |            44 |           -6.337 |       -31.312 |        15.517 |             11.710 |         -64.622 |          81.374 | nan      |
| test    | LS50   |          10 |           0.084 | B0_linear_system_reference | P6_MUON_SQRELU_linear |               45 | B0_linear             |             45 |            45 |           -2.778 |       -26.056 |        17.012 |             24.744 |         -34.760 |          82.201 | nan      |
| test    | LS50   |          10 |           0.084 | B0_linear_system_reference | P6_MUON_SQRELU_linear |               46 | B0_linear             |             46 |            46 |            8.680 |       -15.262 |        30.478 |            -15.915 |         -82.738 |          53.689 | nan      |
| test    | LS50   |          10 |           0.084 | B0_ensemble_reference      | P6_MUON_SQRELU_direct |               -1 | B0_direct             |             -1 |            -1 |            2.953 |       -16.381 |        21.064 |            -25.720 |         -79.321 |          18.114 | nan      |
| test    | LS50   |          10 |           0.084 | B0_ensemble_reference      | P6_MUON_SQRELU_linear |               -1 | B0_linear             |             -1 |            -1 |            3.726 |       -15.022 |        21.731 |            -24.660 |         -85.988 |          29.389 | nan      |
| test    | LS50   |          10 |           0.084 | single_weekly_mean         | P6_MUON_SQRELU_linear |               -2 | P6_MUON_SQRELU_direct |             -2 |            -2 |            3.171 |        -2.364 |         8.682 |            -12.457 |         -28.486 |           3.129 | all5     |
| test    | LS50   |          10 |           0.084 | single_weekly_mean         | P6_MUON_SQRELU_linear |               -2 | P6_MUON_SQRELU_direct |             -2 |            -2 |            4.333 |        -1.380 |         9.553 |             -7.453 |         -19.520 |           4.005 | new4     |

只对历史使用同周8周移动块5000次，单位bp/周；single_weekly_mean不是实际排名集成。多次比较未校正，历史已读，区间跨零不代表严格等效。

## 验收与复现

32400周、144全期、648年度主指标覆盖单seed与实际集成，独立公式交叉核验。父五seed及集成的直接账本逐列精确复现；OOF前缀、模型/输入和选轮/预算接线结合运行器及各manifest核对，指标重算不替代来源审计。完成时同步稳定实验树、INDEX和台账，render/check后才写complete。

`python scripts/report_p6_muon_linear_seeds.py --out outputs/p6_muon_linear_seeds_v1`；完整两费档三组合见report CSV。

## 证据与限制

- `C:\Users\14815\Projects\quant\outputs\linear_seed_ensemble_v1\report\weekly.parquet`：`9fe4ce7b2d6ccb5e1eb38ebd1f8e997135ff3976fe72d9d7dde043b18392b628`

- `C:\Users\14815\Projects\quant\outputs\p6_muon_linear_seeds_v1\all_validation_locked.json`：`202df88dc0aea70e901a56fa105b3777d6102838ac63de9aa8333d6bb20e56d4`

- `C:\Users\14815\Projects\quant\outputs\p6_muon_linear_seeds_v1\input_manifest.json`：`3ba3ab04a42f64a61557fadf008b6d7c0533d087b3b289b0753c0c88df2ad9ec`

- `C:\Users\14815\Projects\quant\outputs\p6_muon_linear_seeds_v1\oof_manifest.json`：`59dd6d1fd4a1a72248b424393dcdc792752e6213982f405d67d0ca547ddc1d3b`

- `C:\Users\14815\Projects\quant\outputs\p6_muon_linear_seeds_v1\report\weekly.parquet`：`971c2630a777f82eda1ac5b78fb039e8d9d953487f7f85cd8b9cb7b10d27344c`

- `C:\Users\14815\Projects\quant\outputs\p6_muon_seeds_v1\report\weekly.parquet`：`4b177da3fa8742aa48db4a6c282e4a4ce8797e67cc7ceef6544f2e806ceb6dee`

- `C:\Users\14815\Projects\quant\outputs\p6_muon_linear_seeds_v1\report\metrics.csv`：`ad579ea1640a230ddc8b4daf849d8611f5bfa85309d7e51a6b3def5999fe8514`

仅已读历史探索复检，继承固定幸存池、回溯行业/复权、券源/成交及估值代理限制。尚未验证新市场或真实成交；权重和原始数据仅本机，未部署或增超参网格。
