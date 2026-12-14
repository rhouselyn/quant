# 多视图桥接attempt a002：冻结路径绑定修复

2026-12-01 Asia/Shanghai。a001在首个CPU preflight启动即因冻结源码语法错误退出，24头实际训练0步；下游30作业按真实依赖全部BLOCKED，原attempt源码、manifest、jobs与日志保留。

原因：对源码做全文字符串ROOT替换，也改到了prepare函数自己用于替换的字符串字面量，产生嵌套引号。修复为AST识别实际的`Path(__file__).resolve().parents[1]`表达式并绑定数据仓库绝对路径；字符串/文档不替换。冻结副本逐文件compile，并先以冻结入口`--help`做真实导入门，再登记新作业。执行设置-B及PYTHONDONTWRITEBYTECODE，避免在冻结cwd写Python缓存。

新attempt a002保留同一8臂三seed、473/123/295、708增强、模型/数据/优化器/选轮/费用与24头2400步预算。a001终态不改；新31作业使用multiview_a002_*，jobs与manifest放attempts/a002，current_attempt.json仅作当前指针。不是放宽校验或扩大队列。集中系统worker保持原样，重新执行独立preflight和之后全部真实依赖。
