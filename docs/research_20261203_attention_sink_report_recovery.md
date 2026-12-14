# 只重建单token试验的组合回放报告

2026-12-03 Asia/Shanghai。a004训练、三个验证锁和所有历史评分均完成；报告在组合回放的首个日期联结失败。评分日是ISO字符串，成交日是datetime64。原标准加载器会调用dated，新报告首次直接读parquet遗漏了这一步。a005只修复读分数时的类型转换。起点是已完成的a004_history，原报告保留为failed，不重新训练、评分、选轮或增列候选。仍按原attention-sink协议判断P6直接组合的技术门，不能将它当成当前用户要求的正式组合六项严格比较。

中央worker先以同批真实分数、锁、日历、成交表检查全部六规格的两个阶段在首个决策日的日期、分数覆盖及真实回放，再输出完整16,200行账本、配对表和原晋级门。源自a004的冻结清单、报告源码、全部锁与评分元数据绑定新attempt。命令 `python scripts/recover_attention_sink_report.py publish`，报告在 `outputs/attention_sink_v1/attempts/a005/report`。
