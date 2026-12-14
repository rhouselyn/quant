# 涨跌家数输入的数值类型修复

2026-12-03，Asia/Shanghai。a003接续a002。a002通过了日线截断与恢复预检，在首次真实训练构造张量时退出。pandas 对布尔上涨标签配上缺失掩码后返回 object 数组，PyTorch 拒绝转换。此次将上涨指示先转成0/1浮点，再作缺失屏蔽，并在设计矩阵入口显式转浮点。预检增加实际日线到实际设计张量的有限值检查。经济标签、日期、优化器、预算及评判均沿[冻结协议](research_20261203_breadth_payoffs_protocol.md)。a002未作生产优化器更新，旧产物保留，入口为 `python scripts/run_breadth_payoffs.py publish a003`。
