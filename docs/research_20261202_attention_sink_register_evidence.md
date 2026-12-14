# 额外可学习 token、attention sink 与 register：原论文定位核验

日期/时区：2026-12-02，Asia/Shanghai  
状态：complete（仅一手文献与官方代码核验；未修改模型、配置、队列或实验树）  
范围：定位“最近 CV 论文：attention 时加一个额外可学习 token，能减少 perplexity／改善注意力”的最可能来源；核对日期、机制、token 数量、训练／推理用法和评价指标。

## 结论

这段描述**不是由一篇论文完整支持**，最可能是把两篇几乎同时出现、后来同为 ICLR 2024 的论文合并记忆了：

1. **“CV、register token、清理高范数 patch artifact、注意力图更平滑”**对应 Darcet 等人的 **[Vision Transformers Need Registers](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0b408293619f725fd30162af057e531a-Abstract-Conference.html)**。
2. **“只加一个全局可学习 token、稳定并略微改善有限 KV cache 下的 perplexity”**对应 Xiao 等人的 **[Efficient Streaming Language Models with Attention Sinks](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html)**，但它是 NLP／LLM 论文，不是 CV 论文。

关键巧合是两篇 arXiv v1 只差一天：[Vision Registers](https://arxiv.org/abs/2309.16588) 于 **2023-09-28** 提交，[StreamingLLM](https://arxiv.org/abs/2309.17453) 于 **2023-09-29** 提交。两篇正式版都列入 ICLR 2024；因此不能根据现行版本互相引用就把其中一篇说成另一篇的直接后继。

按线索逐项判断：

| 用户线索 | 最吻合来源 | 核验结果 |
| --- | --- | --- |
| 最近的 CV 论文 | Vision Transformers Need Registers | 是，cs.CV／ICLR 2024 |
| 改善注意力图 | Vision Transformers Need Registers | 是，去除高范数 patch artifact，attention／feature map 更平滑 |
| 一个额外可学习 token | StreamingLLM 的预训练消融；Vision Registers 的单-token 消融 | StreamingLLM 主张 1 个；Vision 论文主实验实际用 4 个，1 个已足以去除可见 artifact |
| perplexity 降低 | StreamingLLM | 是，但仅是流式有限缓存设置下由 18.05 到 18.01 的边际差异；Vision 论文不报告 perplexity |

所以，若“CV／改善注意力图”是最可靠记忆，目标论文就是 **Vision Transformers Need Registers**，其中“perplexity”是混入了 StreamingLLM；若“一个 token／PPL”最可靠，则目标论文是 **StreamingLLM**，其中“CV”记错了。

另已优先核对 2026 年新预印本 **[A Unifying View of Attention Sinks: From Mechanisms to Architectural Interventions](https://arxiv.org/abs/2606.08105)**。它确实以 pretrained ViT 和新训 ViT 为主要实证对象，因而可能是“近期 CV／attention sink”这一记忆的来源；但它不报告 perplexity、register 对照使用 4 个 token，而且论文的新干预是 gating 与 position-free global pathway，不是“新增一个可学习输入 token”。因此它不是全部线索的单一答案，详见 §4.1。

## 1. Vision Transformers Need Registers

### 1.1 日期与发表状态

- arXiv v1：2023-09-28；当前登记版本 v2：2024-04-12。[arXiv 记录](https://arxiv.org/abs/2309.16588)
- 正式发表：ICLR 2024。[ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0b408293619f725fd30162af057e531a-Abstract-Conference.html)

### 1.2 机制和 token 数量

论文发现，部分大型、训练充分的 ViT 会把低信息背景 patch 的 token 改作内部全局计算空间；这些 patch token 的范数约高一个数量级，并失去局部位置／像素信息。其修复是在 patch embedding 后加入与图像内容无关的 (N) 个可学习 register token，地位类似 `[CLS]`，让网络把这类内部计算迁移到显式寄存器中。[正式论文 §2.2／Fig. 6，PDF p.5](https://proceedings.iclr.cc/paper_files/paper/2024/file/0b408293619f725fd30162af057e531a-Paper-Conference.pdf#page=5)

token 数量不是“主方法固定一个”：

- DINOv2 ViT-L/14 消融了 **0、1、2、4、8、16** 个 register；
- **1 个**已经能让可见 attention artifact 消失，并带来大部分 dense-task 改善；
- 论文明确说**所有主实验保留 4 个** register。[正式论文 Fig. 8，PDF p.7](https://proceedings.iclr.cc/paper_files/paper/2024/file/0b408293619f725fd30162af057e531a-Paper-Conference.pdf#page=7)

官方 DINOv2 模型卡也写明，带 register 的模型在 patch embedding 后加入 **4 个训练中学习的 token**；224×224 输入形成 `1 CLS + 4 REG + 256 patch`。[官方模型卡](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/MODEL_CARD.md#L9-L23)

### 1.3 训练与推理时如何使用

register 不是“只在训练时出现、部署时从序列删除”：

- 训练时，它们和 CLS、patch 一起经过全部 Transformer block 并被反向传播学习；
- 推理时，同一组已学习 register **仍必须进入 forward 并参与 self-attention**；
- 论文所说的“discard”是指末端标准图像表示只取 CLS 和 patch，不拿 register 的最终输出做下游表示，不是推理前把 register 从模型输入中去掉。

官方实现与此一致：`register_tokens` 是 `nn.Parameter`，forward 中按 `CLS / REG / PATCH` 拼接；输出再分别切出 CLS、register 和 patch。当前 API 为检查用途单独暴露 `x_norm_regtokens`，但标准 patch／CLS 路径不会把它混进空间 patch 表示。[参数定义](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/models/vision_transformer.py#L112-L117) · [forward 拼接与输出切片](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/models/vision_transformer.py#L217-L250)

因此，不能把 4 个随机 token 临时加到普通 DINOv2 checkpoint 的推理序列中，就称为复现该论文；原方法需要带 register 的训练。

### 1.4 它实际报告了什么，是否有 perplexity

**没有 perplexity。** 对正式论文全文检索 `perplexity`／`PPL` 无匹配；主评价是视觉指标：

- Table 2：ImageNet Top-1、ADE20K mIoU、NYUv2 RMSE；例如 DINOv2 对 DINOv2+reg 为 `84.3→84.8` Top-1、`46.6→47.9` mIoU、`0.378→0.366` RMSE；
- Fig. 1／Fig. 7：attention map 更平滑，高范数离群 patch 消失；
- Table 3：LOST 无监督目标发现的 CorLoc；DINOv2 在 VOC 2007 为 `35.3→55.4`。[正式论文 Table 2／Fig. 8，PDF p.7](https://proceedings.iclr.cc/paper_files/paper/2024/file/0b408293619f725fd30162af057e531a-Paper-Conference.pdf#page=7) · [Table 3，PDF p.8](https://proceedings.iclr.cc/paper_files/paper/2024/file/0b408293619f725fd30162af057e531a-Paper-Conference.pdf#page=8)

准确表述应是“改善视觉特征／注意力图并在若干 dense 与 discovery 指标上提升”，不能写成“该 CV 论文降低了 perplexity”。

## 2. Efficient Streaming Language Models with Attention Sinks

### 2.1 日期与发表状态

- arXiv v1：2023-09-29；当前登记版本 v4：2024-04-07。[arXiv 记录](https://arxiv.org/abs/2309.17453)
- 正式发表：ICLR 2024。[ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html)

### 2.2 必须区分的两种方法

论文里有两个经常被混写的方案：

1. **对已训练普通 LLM 的 StreamingLLM 主方法**：不新增可学习 token，也不微调；流式推理时固定保留约 **4 个原始开头 token 的 KV**，同时滚动保留最近 token，淘汰中间 KV。官方代码 `StartRecentKVCache` 正是拼接开头与最近 KV，示例默认 `start_size=4`。[官方 KV-cache 实现](https://github.com/mit-han-lab/streaming-llm/blob/2e5042606d69933d88fbf909bd77907456b9b4dd/streaming_llm/kv_cache.py#L21-L59) · [官方示例默认值](https://github.com/mit-han-lab/streaming-llm/blob/2e5042606d69933d88fbf909bd77907456b9b4dd/examples/run_streaming_llama.py#L118-L119)
2. **§3.3 的专门预训练变体**：从零训练 160M 参数模型，在每个训练样本最前面 prepend **1 个全局可学习 placeholder Sink Token**；流式推理时要保留这个 sink 的 KV，再配最近 token。论文另试 2 个 sink，未得到进一步改善。[正式论文 §3.3／Table 3，PDF p.6](https://proceedings.iclr.cc/paper_files/paper/2024/file/5e5fd18f863cbe6d8ae392a93fd271c9-Paper-Conference.pdf#page=6) · [Appendix I，PDF p.21](https://proceedings.iclr.cc/paper_files/paper/2024/file/5e5fd18f863cbe6d8ae392a93fd271c9-Paper-Conference.pdf#page=21)

后者训练了两个 Pythia-160M 风格模型作主对照，使用 deduplicated Pile、143,000 steps；一个 vanilla，一个每个样本带 sink。它不是给现有大模型在推理时随手加一个随机 token。

### 2.3 perplexity 的准确口径

Table 3 在 PG19 test set 第一条样本上报告流式缓存 perplexity，`x+y` 表示保留 (x) 个开头 token 与 (y) 个最近 token：

| 模型／cache | 0+1024 | 1+1023 | 2+1022 | 4+1020 |
| --- | ---: | ---: | ---: | ---: |
| Vanilla | 27.87 | 18.49 | 18.05 | 18.05 |
| Zero Sink（SoftMax₁） | 29214 | 19.90 | 18.27 | 18.01 |
| Learnable Sink | 1235 | **18.01** | 18.01 | 18.02 |

[正式论文 Table 3，PDF p.6](https://proceedings.iclr.cc/paper_files/paper/2024/file/5e5fd18f863cbe6d8ae392a93fd271c9-Paper-Conference.pdf#page=6)

因此论文支持的是：

- 一个专用可学习 sink 被保留时，`1+1023` 已达到 PPL 18.01，比 vanilla 需要 4 个开头 token 才达到的 18.05 **边际更好**；
- 若 sink 本身也被逐出，Learnable Sink 的 `0+1024` PPL 变成 **1235**，说明它是负载关键状态，不是无条件改善；
- Fig. 7 显示带 sink 的模型把多层多头冗余注意力集中到 sink，其他普通初始 token 得到的注意力更少；
- 标准训练收敛曲线和 7 个零样本 NLP benchmark 只是“相近／没有负面影响”，论文没有证明通常全上下文语言建模 PPL 大幅降低。

准确说法是“单个 learnable sink 稳定／恢复有限缓存的 **streaming perplexity**，并有极小的数值改善”，不能泛化为“加一个 token 普遍降低 perplexity”。

## 3. 二者的共同点与不可互换之处

共同点是：softmax attention 被迫把概率质量分给某些位置时，模型可能把特定 token 用作内部计算或 attention sink；显式提供不承载普通语义／空间职责的槽位，可以避免污染内容 token。

但二者不是同一干预：

| 维度 | Vision Registers | StreamingLLM learned sink |
| --- | --- | --- |
| 领域 | ViT／图像表征 | 自回归 LLM／流式生成 |
| 默认数量 | 主实验 4；1 已去 artifact | 1；2 无额外收益 |
| 位置／可见性 | patch embedding 后，双向 self-attention | 每个因果训练样本最前，后续 token 均可见 |
| 目标角色 | 从 patch token 接走内部全局计算／高范数 artifact | 承接 softmax 中不必要注意力，稳定滚动 KV cache |
| 推理 | register 必须参与 forward，末端标准表示不用其输出 | sink KV 必须永久保留；普通 StreamingLLM 则保留 4 个原始开头 token |
| 指标 | Top-1、mIoU、RMSE、CorLoc、可视化 | PG19 perplexity、流式长度／效率、NLP benchmark |

## 4. 最接近的替代候选与排除理由

### 4.1 A Unifying View of Attention Sinks（2026 年最高优先级候选）

[Fesser 等，arXiv:2606.08105](https://arxiv.org/abs/2606.08105) 的 v1 提交于 **2026-06-06**，v2 更新于 **2026-10-05**；arXiv 主分类是 cs.LG，但核心大模型实证使用 DINOv2／OpenCLIP 等 pretrained ViT，架构实验使用 LeJEPA ViT-L，所以把它口头称为“近期视觉 attention-sink 论文”并非没有依据。

它的主要结论是同一种 attention sink 图样可能对应两种不同计算：低 value-norm 的 adaptive NOP，或近似低秩共享更新的 broadcast。论文比较 gating、register 和新的 position-free global pathway：register 只是把 sink 迁移到专用序列位置，并没有消除两种机制；gating 消除所检测到的 NOP-like sink，却可能增加 broadcast-like sink；global pathway 加共同分量惩罚为 broadcast 提供非序列位置的通道。

但它和用户描述有三处关键不符：

- register sweep 明确训练的是 **Registers (4 tokens)**、elementwise／headwise gating 及其组合，每个三 seed，不是“单个额外 token”；
- 论文新提出的 global pathway 从 token 池化全局状态再门控回写，是**位置无关分支**，不是一个可学习输入 token；
- 对 v2 全文检索 `perplexity`／`PPL` 无匹配，Table 1、8、9 报的是 ImageNet linear-probe Top-1、ADE20K／VOC12 mIoU 与 sink 诊断。其 Appendix F.2 只是回顾 StreamingLLM 的“单 learnable sink 稳定 streaming inference”，没有重新给出或产生 PPL 结果。

排除判决：如果用户明确记得的是 2026 年、NOP／broadcast、gating 与 register 组合，那么就是这篇；如果核心线索是“一个 token 让 PPL 下降”，数值证据仍来自 2023/ICLR 2024 的 StreamingLLM，不来自该 2026 论文。

### 4.2 Vision Transformers Don't Need Trained Registers（最近的 CV 后续）

[Jiang 等，NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/51bae6441380c4c4cab87f430be89ac2-Abstract-Conference.html) 确实给现有 ViT 增加 **1 个 test-time register**，清理 attention／feature map；但它是额外的**未训练 token**，通过把已识别 register neuron 的高范数激活搬到该位置来工作，且不报告 perplexity。它是 2025 年对 Darcet 等人的训练式 register 的后续，不能是 2023 年原始 register 论文。作者官方实现也明确称其为 test-time、training-free 方法。[官方代码](https://github.com/nickjiang2378/test-time-registers)

排除理由：匹配“最近 CV、一个 token、改善注意力”，但不匹配“可学习”与“perplexity”。

### 4.3 Memory Transformer（架构历史先例）

[Burtsev 等，2020](https://arxiv.org/abs/2006.11527) 已把可训练 memory token 加入 Transformer。Vision Registers §2.2 也明确承认它是该机制的早期先例。其 WikiText-103 实验给 Transformer-XL 加 **20 个** memory token，PPL 从 24.09 改到 24.02／23.95，并可视化 memory attention。

排除理由：它同时匹配“learnable token、PPL、attention”，但较旧、属于 NLP、使用 20 个而不是 1 个，也没有视觉高范数 patch artifact 问题。若问“这一架构思想最早来自哪里”，它比 2023 年两篇更早；若问用户描述的“最近 CV 论文”，它不是答案。

### 4.4 Massive Activations in Large Language Models

[Sun 等，COLM 2024／arXiv](https://arxiv.org/abs/2402.17762) 分析了 LLM 和 ViT 的 massive activation 与 register，并在每个 attention head 中拼接一组可学习 (k',v') 显式偏置。它还训练了 default GPT-2、带 sink token 的 GPT-2 和显式 attention-bias GPT-2；三者 50,000 次更新后的 OpenWebText2 验证 PPL **都为 3.04**。

排除理由：它的 (k',v') 是每头 KV 槽／参数，不是图像输入序列中的一个 register token；PPL 没降低；论文主问题也不是视觉注意力图修复。

### 4.5 Fine-Tuning Image Transformers Using Learnable Memory

[Sandler 等，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Sandler_Fine-Tuning_Image_Transformers_Using_Learnable_Memory_CVPR_2022_paper.html) 在视觉 Transformer 微调时加入 learnable memory token，并设计 attention mask 以保存原能力。

排除理由：确属 CV 且使用可学习 token，但研究目标是下游任务适配／防遗忘，不是 2023 年发现的高范数 register artifact，也没有语言模型 perplexity 结论。

### 4.6 TransNeXt

[Shi，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Shi_TransNeXt_Robust_Foveal_Visual_Perception_for_Vision_Transformers_CVPR_2024_paper.html) 的 Aggregated Attention 也引入每头 learnable query／token 与常规 query、key 交互；官方仓库称其为 CVPR 2024 实现。[官方代码](https://github.com/DaiShiResearch/TransNeXt)

排除理由：它使用的是一组逐头 query／positional attention 参数来改变 affinity，不是专用 sink／register；评价为 ImageNet、COCO、ADE20K 等视觉指标，不报告 perplexity。

## 5. 对复现或项目迁移的含义

- 若要测试 **Vision Registers**，最小忠实对照应是 0／1／4 个 register，从训练开始就存在；推理 forward 也保留，评价 patch-level 表示、attention artifact 与任务指标，不能只看分类头。
- 若要测试 **learnable attention sink**，必须区分“现有 checkpoint 保留 4 个原始开头 KV”的免训练 StreamingLLM，与“从预训练起在每个样本放 1 个 sink”的架构变体；二者预算和因果问题不同。
- 对非生成式时序／金融 Transformer，perplexity 不是自动适用指标。register 能否改善预测或交易必须由本任务损失、表示质量和决策指标另行验证，不能从视觉 map 或 PG19 PPL 外推。
- register／sink 提供额外计算槽会改变序列长度与 FLOPs；Vision 论文报告常用 4-register 设置 FLOPs 增幅低于 2%，但这不是零成本。[正式论文 Appendix B，PDF p.11](https://proceedings.iclr.cc/paper_files/paper/2024/file/0b408293619f725fd30162af057e531a-Paper-Conference.pdf#page=11)

## 6. 证据边界

本文只使用论文原文、会议正式页面、作者／实验室官方仓库与官方模型卡。没有把博客、聚合摘要、社区复现或搜索结果摘要作为事实来源。

“Vision Registers 全文没有 perplexity”依据正式 21 页 PDF 全文检索并与其全部主评价表交叉核对；这是对该论文报告范围的判断，不代表后续使用 register 的所有论文都没有语言建模指标。本文也不声称两篇 2023 论文之间存在先后启发关系：其 v1 日期只差一天，现行版本的相互讨论应视为并行工作后的交叉引用。

本文只新增这份研究记录；没有修改其它项目文件，也没有启动训练、评分、数据构建或队列任务。
