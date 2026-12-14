# 旧473周BCE的Kronos/Chronos可学习128维投影对照

2026-12-01 Asia/Shanghai；complete，验收时间2026-12-01T13:10:18.566968+08:00。[冻结协议](research_20261201_pretrained_old_bce128_protocol.md)。

## 方法与边界

原40/10名单、标签、708固定变体及473/123/295周全部保留。外部股票表示各自按训练期标准化，只加可学习Linear(D,128)后接未修改的LegPool；无PCA/新池化/市场通道。新增adapter和原proj共同训练10步后冻结，Adam0.001、wd0.01、100步，按123周验证BCE每头独立选步，三原始logit均值阈值0。old为三个真实旧编码器，外部每种一个冻结编码器，三seed仅头初始化。CPU与CUDA设备差异已登记。

同一旧任务信号分别指导旧选股20/10和当前P6+线性baseline的L20/S10。它不重训当前选股主干，不改变名单。两费档10/30bp及年借券8.35/12%，资本为满仓全多或全空。

本批继承旧任务父批708统一记零增强，不是登记baseline早期634完整收益增强。两个已公布旧信号在295周中相差1周；原634冻结头以registered_baseline另列，同样473基础训练日期并不使两组增强权重相同。见[参考桥接附录](research_20261201_pretrained_old_bce128_baseline_bridge.md)。

## 同期结果

CAGR、MDD及平均周换手单位%；Sharpe按周收益样本标准差×sqrt(52)。

| book             | arm                 |   trade_bps |    cagr |   max_drawdown |   sharpe |   mean_turnover |
|:-----------------|:--------------------|------------:|--------:|---------------:|---------:|----------------:|
| current_baseline | chronos_fixed5      |          10 | 20.1461 |        44.7637 |   0.7420 |        174.3298 |
| current_baseline | chronos_fixed5      |          30 | -1.5246 |        60.5439 |   0.1154 |        174.6745 |
| current_baseline | chronos_plain       |          10 | 20.2047 |        44.6083 |   0.7435 |        174.3074 |
| current_baseline | chronos_plain       |          30 | -1.4625 |        60.4002 |   0.1174 |        174.6514 |
| current_baseline | kronos_fixed5       |          10 | 32.5334 |        38.7339 |   0.9968 |        177.6095 |
| current_baseline | kronos_fixed5       |          30 |  7.6894 |        46.3798 |   0.3895 |        177.9862 |
| current_baseline | kronos_plain        |          10 | 34.6789 |        38.7339 |   1.0459 |        178.1957 |
| current_baseline | kronos_plain        |          30 |  9.3749 |        46.3798 |   0.4351 |        178.5740 |
| current_baseline | old_adapter_fixed5  |          10 | 54.8959 |        24.9576 |   1.6571 |        169.4044 |
| current_baseline | old_adapter_fixed5  |          30 | 29.2643 |        32.9284 |   1.0304 |        169.6849 |
| current_baseline | old_adapter_plain   |          10 | 56.8219 |        24.9576 |   1.7079 |        169.2607 |
| current_baseline | old_adapter_plain   |          30 | 30.9149 |        28.6096 |   1.0788 |        169.5400 |
| current_baseline | old_fixed5          |          10 | 59.9436 |        24.9576 |   1.7600 |        170.0279 |
| current_baseline | old_fixed5          |          30 | 33.3347 |        32.3078 |   1.1328 |        170.3126 |
| current_baseline | old_plain           |          10 | 59.3774 |        24.9576 |   1.7423 |        169.6343 |
| current_baseline | old_plain           |          30 | 32.9329 |        31.9562 |   1.1195 |        169.9165 |
| current_baseline | registered_baseline |          10 | 60.0129 |        24.9576 |   1.7616 |        169.7017 |
| current_baseline | registered_baseline |          30 | 33.4545 |        31.9562 |   1.1360 |        169.9846 |
| old20_10         | chronos_fixed5      |          10 | 22.5109 |        40.9885 |   0.8057 |        146.0462 |
| old20_10         | chronos_fixed5      |          30 |  3.3702 |        48.9930 |   0.2690 |        146.3029 |
| old20_10         | chronos_plain       |          10 | 23.4529 |        40.9885 |   0.8308 |        145.9923 |
| old20_10         | chronos_plain       |          30 |  4.1842 |        46.6320 |   0.2937 |        146.2485 |
| old20_10         | kronos_fixed5       |          10 | 21.1753 |        36.1233 |   0.7635 |        161.8363 |
| old20_10         | kronos_fixed5       |          30 |  0.0200 |        44.6241 |   0.1651 |        162.1623 |
| old20_10         | kronos_plain        |          10 | 24.2302 |        36.1233 |   0.8411 |        162.8064 |
| old20_10         | kronos_plain        |          30 |  2.4486 |        42.8420 |   0.2399 |        163.1356 |
| old20_10         | old_adapter_fixed5  |          10 | 45.3331 |        27.9269 |   1.4623 |        124.3190 |
| old20_10         | old_adapter_fixed5  |          30 | 26.9938 |        29.1798 |   0.9864 |        124.4693 |
| old20_10         | old_adapter_plain   |          10 | 46.7438 |        27.9269 |   1.4984 |        123.7718 |
| old20_10         | old_adapter_plain   |          30 | 28.3191 |        29.1798 |   1.0244 |        123.9193 |
| old20_10         | old_fixed5          |          10 | 51.4118 |        27.9030 |   1.6132 |        126.3444 |
| old20_10         | old_fixed5          |          30 | 31.9731 |        28.7279 |   1.1258 |        126.5027 |
| old20_10         | old_plain           |          10 | 50.0090 |        27.9030 |   1.5749 |        125.2820 |
| old20_10         | old_plain           |          30 | 30.9099 |        28.7279 |   1.0942 |        125.4361 |

## 概率质量

| arm                |   seed | phase      |   weeks |      bce |      auc |   accuracy |   balanced_accuracy |   positive_rate |   label_positive_rate |
|:-------------------|-------:|:-----------|--------:|---------:|---------:|-----------:|--------------------:|----------------:|----------------------:|
| old_plain          |     -1 | train      |     473 | 0.676054 | 0.619731 |   0.602537 |            0.598832 |        0.403805 |              0.479915 |
| old_plain          |     -1 | validation |     123 | 0.685948 | 0.549602 |   0.593496 |            0.573607 |        0.853659 |              0.528455 |
| old_plain          |     -1 | test       |     295 | 0.685280 | 0.553610 |   0.589831 |            0.557789 |        0.762712 |              0.562712 |
| old_fixed5         |     -1 | train      |     473 | 0.675879 | 0.619731 |   0.596195 |            0.592395 |        0.401691 |              0.479915 |
| old_fixed5         |     -1 | validation |     123 | 0.686146 | 0.549072 |   0.593496 |            0.573607 |        0.853659 |              0.528455 |
| old_fixed5         |     -1 | test       |     295 | 0.685266 | 0.553283 |   0.586441 |            0.554777 |        0.759322 |              0.562712 |
| old_adapter_plain  |     -1 | train      |     473 | 0.677630 | 0.616812 |   0.583510 |            0.580710 |        0.427061 |              0.479915 |
| old_adapter_plain  |     -1 | validation |     123 | 0.686276 | 0.553050 |   0.585366 |            0.564987 |        0.861789 |              0.528455 |
| old_adapter_plain  |     -1 | test       |     295 | 0.685933 | 0.553516 |   0.583051 |            0.549173 |        0.776271 |              0.562712 |
| old_adapter_fixed5 |     -1 | train      |     473 | 0.677765 | 0.615630 |   0.591966 |            0.589350 |        0.431290 |              0.479915 |
| old_adapter_fixed5 |     -1 | validation |     123 | 0.686464 | 0.551724 |   0.585366 |            0.564987 |        0.861789 |              0.528455 |
| old_adapter_fixed5 |     -1 | test       |     295 | 0.686096 | 0.551695 |   0.579661 |            0.546161 |        0.772881 |              0.562712 |
| kronos_plain       |     -1 | train      |     473 | 0.614288 | 0.746392 |   0.670190 |            0.667786 |        0.433404 |              0.479915 |
| kronos_plain       |     -1 | validation |     123 | 0.720983 | 0.488064 |   0.447154 |            0.455570 |        0.349593 |              0.528455 |
| kronos_plain       |     -1 | test       |     295 | 0.697435 | 0.578360 |   0.505085 |            0.531732 |        0.291525 |              0.562712 |
| kronos_fixed5      |     -1 | train      |     473 | 0.614706 | 0.746087 |   0.670190 |            0.667786 |        0.433404 |              0.479915 |
| kronos_fixed5      |     -1 | validation |     123 | 0.721285 | 0.487268 |   0.447154 |            0.455570 |        0.349593 |              0.528455 |
| kronos_fixed5      |     -1 | test       |     295 | 0.697973 | 0.577239 |   0.501695 |            0.528720 |        0.288136 |              0.562712 |
| chronos_plain      |     -1 | train      |     473 | 0.648588 | 0.696769 |   0.632135 |            0.633922 |        0.539112 |              0.479915 |
| chronos_plain      |     -1 | validation |     123 | 0.723475 | 0.458090 |   0.430894 |            0.434615 |        0.430894 |              0.528455 |
| chronos_plain      |     -1 | test       |     295 | 0.705894 | 0.522555 |   0.511864 |            0.518749 |        0.447458 |              0.562712 |
| chronos_fixed5     |     -1 | train      |     473 | 0.648971 | 0.696196 |   0.634249 |            0.635955 |        0.536998 |              0.479915 |
| chronos_fixed5     |     -1 | validation |     123 | 0.722958 | 0.458090 |   0.439024 |            0.442308 |        0.439024 |              0.528455 |
| chronos_fixed5     |     -1 | test       |     295 | 0.705464 | 0.522228 |   0.508475 |            0.515737 |        0.444068 |              0.562712 |

## 验证选择

| family      | arm                |   seed |   step |   val_bce |   dimension | device   |
|:------------|:-------------------|-------:|-------:|----------:|------------:|:---------|
| old         | old_plain          |     42 |    100 |  0.688871 |         128 | cpu      |
| old         | old_fixed5         |     42 |    100 |  0.688958 |         128 | cpu      |
| old         | old_plain          |     43 |     14 |  0.688242 |         128 | cpu      |
| old         | old_fixed5         |     43 |     14 |  0.688386 |         128 | cpu      |
| old         | old_plain          |     44 |     67 |  0.682878 |         128 | cpu      |
| old         | old_fixed5         |     44 |     81 |  0.683094 |         128 | cpu      |
| old_adapter | old_adapter_plain  |     42 |    100 |  0.688597 |         128 | cpu      |
| old_adapter | old_adapter_fixed5 |     42 |    100 |  0.688695 |         128 | cpu      |
| old_adapter | old_adapter_plain  |     43 |      8 |  0.687767 |         128 | cpu      |
| old_adapter | old_adapter_fixed5 |     43 |      8 |  0.687903 |         128 | cpu      |
| old_adapter | old_adapter_plain  |     44 |    100 |  0.684023 |         128 | cpu      |
| old_adapter | old_adapter_fixed5 |     44 |    100 |  0.684282 |         128 | cpu      |
| kronos      | kronos_plain       |     42 |      6 |  0.719618 |         512 | cuda     |
| kronos      | kronos_fixed5      |     42 |      6 |  0.720125 |         512 | cuda     |
| kronos      | kronos_plain       |     43 |     24 |  0.724462 |         512 | cuda     |
| kronos      | kronos_fixed5      |     43 |     24 |  0.724480 |         512 | cuda     |
| kronos      | kronos_plain       |     44 |      6 |  0.728397 |         512 | cuda     |
| kronos      | kronos_fixed5      |     44 |      6 |  0.728824 |         512 | cuda     |
| chronos     | chronos_plain      |     42 |     27 |  0.736532 |        4608 | cuda     |
| chronos     | chronos_fixed5     |     42 |     27 |  0.735154 |        4608 | cuda     |
| chronos     | chronos_plain      |     43 |    100 |  0.732231 |        4608 | cuda     |
| chronos     | chronos_fixed5     |     43 |    100 |  0.731790 |        4608 | cuda     |
| chronos     | chronos_plain      |     44 |     13 |  0.712087 |        4608 | cuda     |
| chronos     | chronos_fixed5     |     44 |     13 |  0.712075 |        4608 | cuda     |

## 配对与集中度

完整同增强old/old_adapter配对8周块5000次区间见证据paired.csv；删最强1/3/5个增量周见cuts.csv，逐年见yearly.csv，截至2025及2024-07后分期见metrics.csv。分期/多seed不恢复历史测试独立性。

## 验收与判决边界

24头2400步、102指标和10030周账独立检查通过；旧六头最大参数误差0，旧book两增强及当前baseline固定5%共1770条周账复现。48,971股票周各两套表示，19,235复用、29,736补编码；复用和新增缓存逐行与原缓存/分块相等。训练标签、权重、选步和集成概率另行核对。

全部验证和测试已经被多次研究读取；Kronos预训练截至2024-06，Chronos语料时间界限不明。价量决策窗口因果不代表预训练无污染。本批没有以新接法重做外部随机/打乱负对照，前批负对照不能代替本批控制。历史收益即使较高也只构成探索性线索，尚不支持自动升级baseline。继承幸存池、回溯复权/行业、原股票向量及名单样本内和融券/开盘代理限制；不是可成交或未来收益承诺。

## 复现与证据

输入清单SHA `c8998eb068352ab4b27ebbaf66f343bb68e99dcfd7292c6185007ddcfa164ee7`；验证锁SHA `94b12b58080159542a9a8e57ec080411a5da57b186d04c2b7f4857a97d4af953`。[可随仓库分发的轻量证据](evidence/20261201_pretrained_old_bce128/README.md)。完整原始权重/股票窗口/embedding仅本机outputs/pretrained_old_bce128_v1及前批模型目录，未核异地备份。运行命令 `outputs\pretrained_longshort_v1\venv\Scripts\python.exe -u scripts\run_pretrained_old_bce128.py run`；验收报告命令同解释器执行 `scripts\report_pretrained_old_bce128.py`。
