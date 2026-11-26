# ARIS 只读试审计证据

2026-11-21 Asia/Shanghai；范围和判决见 [结果](../../research_20261121_aris_readonly_audit_results.md) 和 [协议](../../research_20261121_aris_readonly_audit_protocol.md)。原批文件保持不变；本目录为新增证据。

- `target_before.json`：审计前11个目标文件指纹。
- `verification.json`、`verify.py`：执行者独立复算与可运行实现，含自检、完整数值指标/配对、输入输出指纹及来源差异。
- `reviewer_prompt.txt`、`reviewer_followups.txt`、`reviewer_raw.md`：原生新上下文审查提示、完整跟进和原始最终答复。
- `install_validation.json`：三个本地技能格式/策略/来源指纹验证。
- `audit.json`：结构化判定与未核项。
- `current_source/`：本次读取的当前9个源码文件副本，不冒充旧审计30cdf674版本。
- `manifest.json`：绑定本目录证据（不包含自身和此README，避免循环哈希）。

重算：在项目根运行 `python -B docs/evidence/20261121_aris_readonly_audit/verify.py`。只写本目录verification.json，不调用原管线main；原始输入若已变化将失败。需要本机原始数据及现有Python依赖；未做异地独立复现。

审查者未写文件，报告由主执行者原样归档；模型精确身份unknown，同家族provisional。后续核验和执行者复算不会升级为跨模型通过。

归档manifest SHA256：`2a2b91ead365318f4f965a137b324dde6407dbab4a1aaef549ec485d2f94e928`。
