# 冻结外部股票表示的周频全多空BCE对照结果

2026-11-30 Asia/Shanghai。complete。[协议](research_20261130_pretrained_longshort_protocol.md)。

48头4800步，8来源×0/5%×三初始化，同443/123/295、新P6线性40/10信号名单与标签、实际L20/S10。统一PCA16及两腿mean/std/q10/q90、共同尺度与6市场通道，158→32→1头。外部每种只有一个编码器，三seed仅头初始化；local为同seed42本地表示接相同新头。

所有历史已读；Kronos预训练截至2024-06，旧验证和早期历史有时间污染，Chronos覆盖未知。post202406也只是探索性分期，不能称新独立OOS。没有自动升级baseline或实盘部署。

## 同期收益与风险

CAGR/MDD/换手单位%，2026部分年度。

| arm                    |   trade_bps | period      |   weeks |     cagr |   max_drawdown |   sharpe |   mean_turnover |
|:-----------------------|------------:|:------------|--------:|---------:|---------------:|---------:|----------------:|
| chronos_fixed5         |          10 | full        |     295 |   5.8652 |        52.2189 |   0.3416 |        174.7384 |
| chronos_fixed5         |          10 | through2025 |     255 |   8.2387 |        52.2189 |   0.4137 |        174.8138 |
| chronos_fixed5         |          10 | post202406  |     118 |   6.6223 |        31.3026 |   0.3625 |        170.4028 |
| chronos_fixed5         |          30 | full        |     295 | -12.6983 |        62.7461 |  -0.2949 |        175.0621 |
| chronos_fixed5         |          30 | through2025 |     255 | -10.8216 |        62.7461 |  -0.2185 |        175.1400 |
| chronos_fixed5         |          30 | post202406  |     118 | -11.4104 |        37.2423 |  -0.2175 |        170.6967 |
| chronos_plain          |          10 | full        |     295 |   5.8652 |        52.2189 |   0.3416 |        174.7384 |
| chronos_plain          |          10 | through2025 |     255 |   8.2387 |        52.2189 |   0.4137 |        174.8138 |
| chronos_plain          |          10 | post202406  |     118 |   6.6223 |        31.3026 |   0.3625 |        170.4028 |
| chronos_plain          |          30 | full        |     295 | -12.6983 |        62.7461 |  -0.2949 |        175.0621 |
| chronos_plain          |          30 | through2025 |     255 | -10.8216 |        62.7461 |  -0.2185 |        175.1400 |
| chronos_plain          |          30 | post202406  |     118 | -11.4104 |        37.2423 |  -0.2175 |        170.6967 |
| chronos_random_fixed5  |          10 | full        |     295 |  27.8006 |        30.4905 |   1.0301 |        175.2595 |
| chronos_random_fixed5  |          10 | through2025 |     255 |  35.3756 |        27.3030 |   1.2628 |        175.9644 |
| chronos_random_fixed5  |          10 | post202406  |     118 |  35.4683 |        30.4905 |   1.1226 |        170.2352 |
| chronos_random_fixed5  |          30 | full        |     295 |   5.5434 |        45.5089 |   0.3349 |        175.5793 |
| chronos_random_fixed5  |          30 | through2025 |     255 |  11.6063 |        45.5089 |   0.5428 |        176.2885 |
| chronos_random_fixed5  |          30 | post202406  |     118 |  12.9659 |        34.4993 |   0.5418 |        170.5174 |
| chronos_random_plain   |          10 | full        |     295 |  27.8006 |        30.4905 |   1.0301 |        175.2595 |
| chronos_random_plain   |          10 | through2025 |     255 |  35.3756 |        27.3030 |   1.2628 |        175.9644 |
| chronos_random_plain   |          10 | post202406  |     118 |  35.4683 |        30.4905 |   1.1226 |        170.2352 |
| chronos_random_plain   |          30 | full        |     295 |   5.5434 |        45.5089 |   0.3349 |        175.5793 |
| chronos_random_plain   |          30 | through2025 |     255 |  11.6063 |        45.5089 |   0.5428 |        176.2885 |
| chronos_random_plain   |          30 | post202406  |     118 |  12.9659 |        34.4993 |   0.5418 |        170.5174 |
| chronos_shuffle_fixed5 |          10 | full        |     295 |  37.9493 |        29.0096 |   1.2477 |        171.8973 |
| chronos_shuffle_fixed5 |          10 | through2025 |     255 |  47.7562 |        26.8722 |   1.4626 |        172.1290 |
| chronos_shuffle_fixed5 |          10 | post202406  |     118 |  43.2238 |        29.0096 |   1.2779 |        171.8822 |
| chronos_shuffle_fixed5 |          30 | full        |     295 |  14.7629 |        35.0475 |   0.6157 |        172.1915 |
| chronos_shuffle_fixed5 |          30 | through2025 |     255 |  22.8011 |        29.3827 |   0.8373 |        172.4259 |
| chronos_shuffle_fixed5 |          30 | post202406  |     118 |  18.8932 |        35.0475 |   0.6943 |        172.1773 |
| chronos_shuffle_plain  |          10 | full        |     295 |  37.9493 |        29.0096 |   1.2477 |        171.8973 |
| chronos_shuffle_plain  |          10 | through2025 |     255 |  47.7562 |        26.8722 |   1.4626 |        172.1290 |
| chronos_shuffle_plain  |          10 | post202406  |     118 |  43.2238 |        29.0096 |   1.2779 |        171.8822 |
| chronos_shuffle_plain  |          30 | full        |     295 |  14.7629 |        35.0475 |   0.6157 |        172.1915 |
| chronos_shuffle_plain  |          30 | through2025 |     255 |  22.8011 |        29.3827 |   0.8373 |        172.4259 |
| chronos_shuffle_plain  |          30 | post202406  |     118 |  18.8932 |        35.0475 |   0.6943 |        172.1773 |
| fixed50                |          10 | full        |     295 |  20.4536 |        20.2968 |   1.3231 |        165.1397 |
| fixed50                |          10 | through2025 |     255 |  17.3663 |        15.4101 |   1.1933 |        164.7757 |
| fixed50                |          10 | post202406  |     118 |  26.2842 |        20.2968 |   1.4972 |        165.1412 |
| fixed50                |          30 | full        |     295 |  -0.1129 |        32.1418 |   0.0683 |        165.4498 |
| fixed50                |          30 | through2025 |     255 |  -2.6595 |        26.3255 |  -0.1155 |        165.0856 |
| fixed50                |          30 | post202406  |     118 |   4.5311 |        32.1418 |   0.3509 |        165.4560 |
| kronos_fixed5          |          10 | full        |     295 |  22.6002 |        26.9290 |   0.8557 |        174.5438 |
| kronos_fixed5          |          10 | through2025 |     255 |  23.7957 |        26.1468 |   0.8881 |        174.8325 |
| kronos_fixed5          |          10 | post202406  |     118 |  41.0726 |        26.9290 |   1.2206 |        171.6266 |
| kronos_fixed5          |          30 | full        |     295 |   1.2291 |        41.4915 |   0.1893 |        174.8604 |
| kronos_fixed5          |          30 | through2025 |     255 |   2.0817 |        41.4915 |   0.2186 |        175.1540 |
| kronos_fixed5          |          30 | post202406  |     118 |  17.1506 |        32.1541 |   0.6490 |        171.9188 |
| kronos_plain           |          10 | full        |     295 |  22.6002 |        26.9290 |   0.8557 |        174.5438 |
| kronos_plain           |          10 | through2025 |     255 |  23.7957 |        26.1468 |   0.8881 |        174.8325 |
| kronos_plain           |          10 | post202406  |     118 |  41.0726 |        26.9290 |   1.2206 |        171.6266 |
| kronos_plain           |          30 | full        |     295 |   1.2291 |        41.4915 |   0.1893 |        174.8604 |
| kronos_plain           |          30 | through2025 |     255 |   2.0817 |        41.4915 |   0.2186 |        175.1540 |
| kronos_plain           |          30 | post202406  |     118 |  17.1506 |        32.1541 |   0.6490 |        171.9188 |
| kronos_random_fixed5   |          10 | full        |     295 |   5.5920 |        41.9697 |   0.3311 |        174.7747 |
| kronos_random_fixed5   |          10 | through2025 |     255 |   5.9313 |        41.9697 |   0.3407 |        174.2903 |
| kronos_random_fixed5   |          10 | post202406  |     118 |   8.4833 |        41.9697 |   0.4077 |        175.3005 |
| kronos_random_fixed5   |          30 | full        |     295 | -13.4026 |        63.0352 |  -0.2907 |        175.1214 |
| kronos_random_fixed5   |          30 | through2025 |     255 | -13.2267 |        62.4194 |  -0.2728 |        174.6397 |
| kronos_random_fixed5   |          30 | post202406  |     118 | -10.5729 |        46.4848 |  -0.1587 |        175.6251 |
| kronos_random_plain    |          10 | full        |     295 |   7.3761 |        41.9697 |   0.3839 |        174.8210 |
| kronos_random_plain    |          10 | through2025 |     255 |   8.0062 |        41.9697 |   0.4006 |        174.3438 |
| kronos_random_plain    |          10 | post202406  |     118 |   8.4833 |        41.9697 |   0.4077 |        175.3005 |
| kronos_random_plain    |          30 | full        |     295 | -11.9411 |        59.2883 |  -0.2380 |        175.1675 |
| kronos_random_plain    |          30 | through2025 |     255 | -11.5290 |        58.6101 |  -0.2130 |        174.6930 |
| kronos_random_plain    |          30 | post202406  |     118 | -10.5729 |        46.4848 |  -0.1587 |        175.6251 |
| kronos_shuffle_fixed5  |          10 | full        |     295 |  16.6416 |        36.3077 |   0.6641 |        178.8889 |
| kronos_shuffle_fixed5  |          10 | through2025 |     255 |  11.8648 |        36.3077 |   0.5236 |        177.9192 |
| kronos_shuffle_fixed5  |          10 | post202406  |     118 |  33.4014 |        26.7323 |   1.0197 |        176.1876 |
| kronos_shuffle_fixed5  |          30 | full        |     295 |  -4.3905 |        52.5254 |   0.0117 |        179.2348 |
| kronos_shuffle_fixed5  |          30 | through2025 |     255 |  -8.2760 |        52.5254 |  -0.1166 |        178.2642 |
| kronos_shuffle_fixed5  |          30 | post202406  |     118 |   9.9156 |        36.6770 |   0.4522 |        176.5107 |
| kronos_shuffle_plain   |          10 | full        |     295 |  16.6416 |        36.3077 |   0.6641 |        178.8889 |
| kronos_shuffle_plain   |          10 | through2025 |     255 |  11.8648 |        36.3077 |   0.5236 |        177.9192 |
| kronos_shuffle_plain   |          10 | post202406  |     118 |  33.4014 |        26.7323 |   1.0197 |        176.1876 |
| kronos_shuffle_plain   |          30 | full        |     295 |  -4.3905 |        52.5254 |   0.0117 |        179.2348 |
| kronos_shuffle_plain   |          30 | through2025 |     255 |  -8.2760 |        52.5254 |  -0.1166 |        178.2642 |
| kronos_shuffle_plain   |          30 | post202406  |     118 |   9.9156 |        36.6770 |   0.4522 |        176.5107 |
| local_fixed5           |          10 | full        |     295 |  38.2925 |        33.5452 |   1.2048 |        177.8156 |
| local_fixed5           |          10 | through2025 |     255 |  32.2847 |        33.5452 |   1.0592 |        177.8910 |
| local_fixed5           |          10 | post202406  |     118 |  59.6082 |        20.3947 |   1.5862 |        174.6398 |
| local_fixed5           |          30 | full        |     295 |  13.2498 |        43.7443 |   0.5549 |        178.1638 |
| local_fixed5           |          30 | through2025 |     255 |   8.2013 |        43.7443 |   0.4065 |        178.2426 |
| local_fixed5           |          30 | post202406  |     118 |  31.5743 |        26.7003 |   0.9940 |        174.9589 |
| local_plain            |          10 | full        |     295 |  38.2925 |        33.5452 |   1.2048 |        177.8156 |
| local_plain            |          10 | through2025 |     255 |  32.2847 |        33.5452 |   1.0592 |        177.8910 |
| local_plain            |          10 | post202406  |     118 |  59.6082 |        20.3947 |   1.5862 |        174.6398 |
| local_plain            |          30 | full        |     295 |  13.2498 |        43.7443 |   0.5549 |        178.1638 |
| local_plain            |          30 | through2025 |     255 |   8.2013 |        43.7443 |   0.4065 |        178.2426 |
| local_plain            |          30 | post202406  |     118 |  31.5743 |        26.7003 |   0.9940 |        174.9589 |
| native_original_fixed5 |          10 | full        |     295 |  20.8287 |        53.2120 |   0.7144 |        176.6736 |
| native_original_fixed5 |          10 | through2025 |     255 |  12.2950 |        53.2120 |   0.5093 |        176.0027 |
| native_original_fixed5 |          10 | post202406  |     118 |   6.5756 |        53.2120 |   0.3605 |        175.9982 |
| native_original_fixed5 |          30 | full        |     295 |  -1.9863 |        59.6966 |   0.1228 |        177.0582 |
| native_original_fixed5 |          30 | through2025 |     255 |  -8.8518 |        59.6966 |  -0.0888 |        176.3849 |
| native_original_fixed5 |          30 | post202406  |     118 | -13.7922 |        59.6966 |  -0.1551 |        176.3904 |
| native_original_plain  |          10 | full        |     295 |  20.1588 |        53.2120 |   0.6986 |        176.7103 |
| native_original_plain  |          10 | through2025 |     255 |  11.5746 |        53.2120 |   0.4907 |        176.0451 |
| native_original_plain  |          10 | post202406  |     118 |   6.5756 |        53.2120 |   0.3605 |        175.9982 |
| native_original_plain  |          30 | full        |     295 |  -2.5476 |        59.6966 |   0.1066 |        177.0957 |
| native_original_plain  |          30 | through2025 |     255 |  -9.4558 |        59.6966 |  -0.1078 |        176.4282 |
| native_original_plain  |          30 | post202406  |     118 | -13.7922 |        59.6966 |  -0.1551 |        176.3904 |
| old473_frozen          |          10 | full        |     295 |  60.0129 |        24.9576 |   1.7616 |        169.7017 |
| old473_frozen          |          10 | through2025 |     255 |  55.6168 |        24.9576 |   1.6501 |        169.0627 |
| old473_frozen          |          10 | post202406  |     118 | 107.8464 |        17.9716 |   2.3872 |        171.0428 |
| old473_frozen          |          30 | full        |     295 |  33.4545 |        31.9562 |   1.1360 |        169.9846 |
| old473_frozen          |          30 | through2025 |     255 |  29.8080 |        31.9562 |   1.0316 |        169.3443 |
| old473_frozen          |          30 | post202406  |     118 |  72.5225 |        18.4526 |   1.8189 |        171.3365 |
| simple_fixed5          |          10 | full        |     295 |  11.3176 |        31.3526 |   0.5049 |        177.7980 |
| simple_fixed5          |          10 | through2025 |     255 |  10.3937 |        31.3526 |   0.4755 |        178.0249 |
| simple_fixed5          |          10 | post202406  |     118 |  22.6479 |        26.1742 |   0.7969 |        176.1179 |
| simple_fixed5          |          30 | full        |     295 |  -8.5779 |        58.0734 |  -0.1382 |        178.1360 |
| simple_fixed5          |          30 | through2025 |     255 |  -9.4740 |        58.0734 |  -0.1640 |        178.3675 |
| simple_fixed5          |          30 | post202406  |     118 |   1.2828 |        29.0993 |   0.1991 |        176.4312 |
| simple_plain           |          10 | full        |     295 |  11.5118 |        31.3526 |   0.5107 |        177.4563 |
| simple_plain           |          10 | through2025 |     255 |  10.7706 |        31.3526 |   0.4866 |        177.7971 |
| simple_plain           |          10 | post202406  |     118 |  22.2760 |        26.1742 |   0.7877 |        175.7561 |
| simple_plain           |          30 | full        |     295 |  -8.3635 |        57.2721 |  -0.1307 |        177.7924 |
| simple_plain           |          30 | through2025 |     255 |  -9.1294 |        57.2721 |  -0.1518 |        178.1384 |
| simple_plain           |          30 | post202406  |     118 |   1.0426 |        29.0993 |   0.1916 |        176.0673 |

## 概率质量

| arm                    |   seed | phase      |   weeks |     bce |     auc |   accuracy |   balanced_accuracy |   positive_rate |   label_positive_rate |
|:-----------------------|-------:|:-----------|--------:|--------:|--------:|-----------:|--------------------:|----------------:|----------------------:|
| local_plain            |     -1 | train      |     443 | 0.67853 | 0.64133 |    0.57562 |             0.57691 |         0.56208 |               0.48984 |
| local_plain            |     -1 | validation |     123 | 0.69325 | 0.49412 |    0.48780 |             0.48636 |         0.48780 |               0.44715 |
| local_plain            |     -1 | test       |     295 | 0.69313 | 0.50925 |    0.50169 |             0.50138 |         0.50847 |               0.51864 |
| local_fixed5           |     -1 | train      |     443 | 0.67854 | 0.64114 |    0.57562 |             0.57691 |         0.56208 |               0.48984 |
| local_fixed5           |     -1 | validation |     123 | 0.69326 | 0.49439 |    0.48780 |             0.48636 |         0.48780 |               0.44715 |
| local_fixed5           |     -1 | test       |     295 | 0.69311 | 0.50944 |    0.50169 |             0.50138 |         0.50847 |               0.51864 |
| simple_plain           |     -1 | train      |     443 | 0.67410 | 0.64469 |    0.60271 |             0.60236 |         0.48081 |               0.48984 |
| simple_plain           |     -1 | validation |     123 | 0.68734 | 0.56283 |    0.53659 |             0.53048 |         0.43902 |               0.44715 |
| simple_plain           |     -1 | test       |     295 | 0.69077 | 0.51892 |    0.47797 |             0.47344 |         0.62034 |               0.51864 |
| simple_fixed5          |     -1 | train      |     443 | 0.67414 | 0.64439 |    0.60497 |             0.60457 |         0.47856 |               0.48984 |
| simple_fixed5          |     -1 | validation |     123 | 0.68740 | 0.56043 |    0.53659 |             0.53048 |         0.43902 |               0.44715 |
| simple_fixed5          |     -1 | test       |     295 | 0.69077 | 0.51873 |    0.47797 |             0.47370 |         0.61356 |               0.51864 |
| kronos_plain           |     -1 | train      |     443 | 0.68705 | 0.57477 |    0.55530 |             0.55590 |         0.52822 |               0.48984 |
| kronos_plain           |     -1 | validation |     123 | 0.69161 | 0.53636 |    0.53659 |             0.53917 |         0.52033 |               0.44715 |
| kronos_plain           |     -1 | test       |     295 | 0.69472 | 0.50101 |    0.51525 |             0.50939 |         0.65763 |               0.51864 |
| kronos_fixed5          |     -1 | train      |     443 | 0.68705 | 0.57481 |    0.55530 |             0.55590 |         0.52822 |               0.48984 |
| kronos_fixed5          |     -1 | validation |     123 | 0.69166 | 0.53717 |    0.53659 |             0.53917 |         0.52033 |               0.44715 |
| kronos_fixed5          |     -1 | test       |     295 | 0.69472 | 0.50069 |    0.51525 |             0.50939 |         0.65763 |               0.51864 |
| kronos_random_plain    |     -1 | train      |     443 | 0.65314 | 0.70117 |    0.65914 |             0.65831 |         0.45598 |               0.48984 |
| kronos_random_plain    |     -1 | validation |     123 | 0.69344 | 0.51791 |    0.48780 |             0.49332 |         0.55285 |               0.44715 |
| kronos_random_plain    |     -1 | test       |     295 | 0.69665 | 0.47933 |    0.47797 |             0.47825 |         0.49153 |               0.51864 |
| kronos_random_fixed5   |     -1 | train      |     443 | 0.65276 | 0.70160 |    0.65688 |             0.65610 |         0.45824 |               0.48984 |
| kronos_random_fixed5   |     -1 | validation |     123 | 0.69312 | 0.52032 |    0.49593 |             0.50067 |         0.54472 |               0.44715 |
| kronos_random_fixed5   |     -1 | test       |     295 | 0.69702 | 0.47758 |    0.47119 |             0.47146 |         0.49153 |               0.51864 |
| kronos_shuffle_plain   |     -1 | train      |     443 | 0.68887 | 0.56802 |    0.54176 |             0.54253 |         0.53725 |               0.48984 |
| kronos_shuffle_plain   |     -1 | validation |     123 | 0.69263 | 0.51765 |    0.48780 |             0.49332 |         0.55285 |               0.44715 |
| kronos_shuffle_plain   |     -1 | test       |     295 | 0.69318 | 0.51786 |    0.53220 |             0.52902 |         0.58644 |               0.51864 |
| kronos_shuffle_fixed5  |     -1 | train      |     443 | 0.68888 | 0.56798 |    0.53950 |             0.54032 |         0.53950 |               0.48984 |
| kronos_shuffle_fixed5  |     -1 | validation |     123 | 0.69263 | 0.51738 |    0.48780 |             0.49332 |         0.55285 |               0.44715 |
| kronos_shuffle_fixed5  |     -1 | test       |     295 | 0.69315 | 0.51804 |    0.53220 |             0.52902 |         0.58644 |               0.51864 |
| chronos_plain          |     -1 | train      |     443 | 0.66250 | 0.67726 |    0.63657 |             0.63665 |         0.50113 |               0.48984 |
| chronos_plain          |     -1 | validation |     123 | 0.69593 | 0.54492 |    0.51220 |             0.51711 |         0.54472 |               0.44715 |
| chronos_plain          |     -1 | test       |     295 | 0.69635 | 0.47855 |    0.47797 |             0.47268 |         0.64068 |               0.51864 |
| chronos_fixed5         |     -1 | train      |     443 | 0.66252 | 0.67715 |    0.63883 |             0.63886 |         0.49887 |               0.48984 |
| chronos_fixed5         |     -1 | validation |     123 | 0.69615 | 0.54332 |    0.51220 |             0.51711 |         0.54472 |               0.44715 |
| chronos_fixed5         |     -1 | test       |     295 | 0.69629 | 0.47915 |    0.47797 |             0.47268 |         0.64068 |               0.51864 |
| chronos_random_plain   |     -1 | train      |     443 | 0.68169 | 0.62192 |    0.57562 |             0.57554 |         0.49436 |               0.48984 |
| chronos_random_plain   |     -1 | validation |     123 | 0.69723 | 0.47032 |    0.46341 |             0.47473 |         0.60976 |               0.44715 |
| chronos_random_plain   |     -1 | test       |     295 | 0.69099 | 0.54041 |    0.51525 |             0.50863 |         0.67797 |               0.51864 |
| chronos_random_fixed5  |     -1 | train      |     443 | 0.68170 | 0.62175 |    0.57336 |             0.57332 |         0.49661 |               0.48984 |
| chronos_random_fixed5  |     -1 | validation |     123 | 0.69723 | 0.47005 |    0.46341 |             0.47473 |         0.60976 |               0.44715 |
| chronos_random_fixed5  |     -1 | test       |     295 | 0.69098 | 0.54055 |    0.51525 |             0.50863 |         0.67797 |               0.51864 |
| chronos_shuffle_plain  |     -1 | train      |     443 | 0.68576 | 0.59351 |    0.54853 |             0.54917 |         0.53047 |               0.48984 |
| chronos_shuffle_plain  |     -1 | validation |     123 | 0.70163 | 0.45053 |    0.44715 |             0.47741 |         0.78862 |               0.44715 |
| chronos_shuffle_plain  |     -1 | test       |     295 | 0.69419 | 0.48536 |    0.51525 |             0.50509 |         0.77288 |               0.51864 |
| chronos_shuffle_fixed5 |     -1 | train      |     443 | 0.68577 | 0.59361 |    0.54853 |             0.54917 |         0.53047 |               0.48984 |
| chronos_shuffle_fixed5 |     -1 | validation |     123 | 0.70165 | 0.45080 |    0.44715 |             0.47741 |         0.78862 |               0.44715 |
| chronos_shuffle_fixed5 |     -1 | test       |     295 | 0.69419 | 0.48518 |    0.51525 |             0.50509 |         0.77288 |               0.51864 |

## 验证选择

| arm                    | family          |   seed |   step |   val_bce |
|:-----------------------|:----------------|-------:|-------:|----------:|
| local_plain            | local           |     42 |      2 |  0.700679 |
| local_plain            | local           |     43 |      2 |  0.692424 |
| local_plain            | local           |     44 |      1 |  0.69501  |
| local_fixed5           | local           |     42 |      2 |  0.700693 |
| local_fixed5           | local           |     43 |      2 |  0.692393 |
| local_fixed5           | local           |     44 |      1 |  0.695025 |
| simple_plain           | simple          |     42 |      1 |  0.69207  |
| simple_plain           | simple          |     43 |      4 |  0.689326 |
| simple_plain           | simple          |     44 |      3 |  0.685681 |
| simple_fixed5          | simple          |     42 |      1 |  0.692078 |
| simple_fixed5          | simple          |     43 |      4 |  0.68939  |
| simple_fixed5          | simple          |     44 |      3 |  0.68575  |
| kronos_plain           | kronos          |     42 |      1 |  0.701294 |
| kronos_plain           | kronos          |     43 |      1 |  0.69156  |
| kronos_plain           | kronos          |     44 |      1 |  0.687681 |
| kronos_fixed5          | kronos          |     42 |      1 |  0.701363 |
| kronos_fixed5          | kronos          |     43 |      1 |  0.691592 |
| kronos_fixed5          | kronos          |     44 |      1 |  0.687738 |
| kronos_random_plain    | kronos_random   |     42 |     25 |  0.691959 |
| kronos_random_plain    | kronos_random   |     43 |      7 |  0.693821 |
| kronos_random_plain    | kronos_random   |     44 |     38 |  0.699221 |
| kronos_random_fixed5   | kronos_random   |     42 |     27 |  0.691731 |
| kronos_random_fixed5   | kronos_random   |     43 |      7 |  0.693704 |
| kronos_random_fixed5   | kronos_random   |     44 |     42 |  0.698754 |
| kronos_shuffle_plain   | kronos_shuffle  |     42 |      1 |  0.695563 |
| kronos_shuffle_plain   | kronos_shuffle  |     43 |      1 |  0.698062 |
| kronos_shuffle_plain   | kronos_shuffle  |     44 |      1 |  0.689732 |
| kronos_shuffle_fixed5  | kronos_shuffle  |     42 |      1 |  0.695566 |
| kronos_shuffle_fixed5  | kronos_shuffle  |     43 |      1 |  0.698019 |
| kronos_shuffle_fixed5  | kronos_shuffle  |     44 |      1 |  0.689772 |
| chronos_plain          | chronos         |     42 |     12 |  0.696101 |
| chronos_plain          | chronos         |     43 |      6 |  0.701706 |
| chronos_plain          | chronos         |     44 |      3 |  0.696334 |
| chronos_fixed5         | chronos         |     42 |     12 |  0.696518 |
| chronos_fixed5         | chronos         |     43 |      6 |  0.701892 |
| chronos_fixed5         | chronos         |     44 |      3 |  0.696447 |
| chronos_random_plain   | chronos_random  |     42 |      1 |  0.706457 |
| chronos_random_plain   | chronos_random  |     43 |      1 |  0.700421 |
| chronos_random_plain   | chronos_random  |     44 |      1 |  0.690854 |
| chronos_random_fixed5  | chronos_random  |     42 |      1 |  0.706436 |
| chronos_random_fixed5  | chronos_random  |     43 |      1 |  0.700418 |
| chronos_random_fixed5  | chronos_random  |     44 |      1 |  0.690879 |
| chronos_shuffle_plain  | chronos_shuffle |     42 |      1 |  0.702397 |
| chronos_shuffle_plain  | chronos_shuffle |     43 |      1 |  0.708785 |
| chronos_shuffle_plain  | chronos_shuffle |     44 |      1 |  0.699427 |
| chronos_shuffle_fixed5 | chronos_shuffle |     42 |      1 |  0.702417 |
| chronos_shuffle_fixed5 | chronos_shuffle |     43 |      1 |  0.708791 |
| chronos_shuffle_fixed5 | chronos_shuffle |     44 |      1 |  0.699439 |

## 证据

输入清单SHA `033130189f161b3f34dd0f4dc47f940eb5707e84b2bdf76220c975becb3dda3c`，验证锁SHA `de2f4b986ec67a3919e23776dd2fe93b78533bee5f8579046bf06057de0179a6`。完整周账、逐年、配对区间、删周、覆盖审计、PCA与逐股缓存位于outputs/pretrained_longshort_v1；全部模型/预处理/源码固定，负对照完整保留。行情和权重仅本机，未核异地备份。继承幸存池、回溯复权/行业、样本内名单与本地表示、融券资格/开盘成交代理限制。
