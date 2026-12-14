# 新P6主干配套精排与多空头执行交接

当前状态：2026-12-10已完成最终验收；62项全部done，40个前缀、40个精排头和12个方向头预算齐全。[完整结果与判决](research_20261210_p6_head_refit_results.md)。实际报告于12月4日23:24完成，以下为保留的带日期运行快照。

2026-12-03 14:15 Asia/Shanghai。状态partial，62个作业已登记，CPU/CUDA预检及BASE验证缓存、名单完成，BETA训练缓存正在GPU导出，后续前缀训练待调度。登记ID p6-head-refit-v1，冻结协议为[配套重训方案](research_20261203_p6_head_refit_protocol.md)。本页为不在活动manifest中的状态sidecar，后续按真实产物更新。

## 研究对象

复用[输入实验a004](research_20261203_p6_input_results.md)已完成的20个最终P6主干及原验证选轮。四组M30、SECTOR、RELATIVE、BETA均配套训练，保留原6＋真实市场30＋可用标志37列输入。每组比较OO旧精排＋旧多空头、NO新精排＋旧多空头、NN新精排＋新多空头，以NO−OO和NN−NO定位两级适配效果。原登记P6＋精排＋旧fixed5 BCE是主基线，复用原P6原生443周头为BASE_NATIVE匹配参考。

新增40个2010/2014截止的八轮OOF前缀、40个33维精排头、12个fixed5 BCE头。精排408个成熟监督周，153周验证净Sharpe选轮；方向头固定443个训练周、123周最低验证BCE选步。实际交易保持153周验证和295周历史，原13个验证现金周各臂共享。头全部锁定后才导出新历史表征，所有家族完整报告。

两费档沿原单边10/30bp与年借券8.35%/12%，比较净CAGR、周最大回撤、Sharpe、换手、逐年与块配对区间。原295周主费60.01%/回撤24.96%、压力33.45%/31.96%须复现。现阶段没有新头的收益、回撤或是否胜出结论。

## 执行与已验证条件

- 固定attempt `outputs/p6_head_refit_v1/attempts/a001`，1478项源码、数据、模型、旧头和参考证据SHA256；实际金融实现复制自a004。三个新增脚本在source内运行，root工作区后续修改不会传入该批。
- `jobs.json`登记62项，集中系统托管worker `QuantResearchWorker`负责CPU/GPU调度，真依赖只接受done，未启动第二个监督进程。CPU预检依赖已完成的p6_inputs_a004_report，CUDA预检再放行前缀和缓存。
- 新BCE与原Adam、权重、选步和第11步冻结算法一致。连续17步与第7/12步停走恢复，模型、优化器、RNG、最佳状态和轨迹逐项恒等。443周固定采样器221个启用周、663个变体、总权重443通过。
- 四组×两截止点的实际数据/配置预检通过，前缀成熟训练锚点分别369/573，市场37列。集中worker上冻结副本的CPU门和八配置CUDA前反向/有限梯度/优化器步均完成退出0，另存 `preflight_cpu.json`、`preflight_cuda.json`。
- `python -B -m pytest tests/test_durable_research_worker.py tests/test_followup_queue.py -q`，14 passed。覆盖失败依赖、完成不重跑、旧GPU锁忙时CPU放行、资源锁和重启接管等。
- 原P6原生头四个验证日期的40/10信号名单逐只复现。完整五seed整数Borda执行桥的四周L20/S10名单也精确复现，验收凭据 `outputs/p6_head_refit_v1/smoke_books/receipt.json` 已提交。
- BASE三个编码器在原123周的输入与旧缓存逐项复现，补齐到140个交易验证周后，旧123周logit最大误差5.8371e-8，方向改动0。版本化[执行凭据](evidence/20261203_p6_head_refit/execution.json)、[CPU门](evidence/20261203_p6_head_refit/preflight_cpu.json)、[CUDA门](evidence/20261203_p6_head_refit/preflight_cuda.json)和[基线方向复现](evidence/20261203_p6_head_refit/baseline_validation_reproduction.json)保存了当前通过项。

## 队列与恢复

截至14:15，系统worker PID20836已完成本批CPU/CUDA预检、三seed×153周的BASE验证缓存及BASE名单，四个作业均退出0。GPU从旧DyT持锁状态实际接续到本批，已验证资源释放与计算推进。BETA训练缓存正在导出，最新日志已推进到seed43。后续新家族缓存和前缀训练按集中队列调度。快照不能用于回答之后的实时进度，须检查下列实际路径。

`outputs/research_worker_v1/queue/state/p6_head_refit_a001_*.json`记录阶段、子进程和退出码，commands目录保存进程收据，logs目录保存日志。每个前缀每轮提交完整training_state，精排每轮提交4896更新预算内进度，BCE逐步提交状态，缓存和报告原子提交。任务成功后输出标记独立核验；任何冻结成员修订必须新attempt。

活跃计算预算估计12–20小时，评分和CPU精排另计，排队/休眠不计入该范围。尚未完成40个前缀、全下游训练和最终费用/指标验收。当前无新收益结论，正式基线保持。数据和权重仅本机，异地备份未核验。

复现入口 `python -B scripts/run_p6_head_refit.py publish`可幂等补发同一冻结作业；已完成阶段不会重训。状态和结果产物在attempt内，完成必须核对62项done/退出0、全部模型预算、独立audit、日志停止、子进程退出与锁释放。

## 16:05实时复核

2026-12-03 16:05 Asia/Shanghai，仍为partial。62项中6项done、1项running、55项尚待依赖或调度，无failed/BLOCKED。新输入BETA和M30的训练/验证缓存已完成，RELATIVE缓存正在seed45导出，SECTOR随后。OOF前缀目前0/40，精排锁0/20（对应40头），BCE锁0/4（对应12头），最终收益与回撤报告尚未生成。GPU利用率78%，运行子进程PID12148，16:03:56日志仍在推进；集中worker和GPU lease心跳新鲜。尚未进入下游拟合，不能把输入缓存导出计为重训完成。


## 23:03实时复核

2026-12-03T23:03:51+08:00，仍为partial。62项中11项done，无failed/BLOCKED。四组训练/验证缓存均已完成；BETA seed42/43的2010/2014前缀共4/40个均八轮完成，两项prefix作业退出0。seed42多空精排2/40头完成，各12轮、4896次更新并生成验证锁，精排作业退出0；方向头0/12，最终收益和回撤报告未生成。集中worker当前处理其它研究任务，本批等待调度；旧waiting_gpu记录的历史owner不代表当前GPU仍由该PID持有。

本批最近训练日志22:35:34完成BETA seed43第八轮，最近精排日志21:48:43完成seed42。实测一对前缀约47–60分钟，一个seed的双侧精排约78分钟。按单一worker串行推进、剩18对前缀和19组精排外推，剩余本批执行约40小时量级，另加方向头、评分回放及其它任务排队，不能继续把原12–20小时主要训练估计作为全流程完成承诺。没有依据据此判断新头是否提升收益或回撤。[本次状态凭据](evidence/20261203_p6_head_refit/progress_2305.json)。


## 12月4日10:30实时复核与耗时更正

2026-12-04 10:30 Asia/Shanghai，状态仍为partial。62项中27项done，已完成作业的退出码均0且必需产物齐全，无failed/BLOCKED。四组缓存完成，18/40个OOF前缀已核验training_state为八轮；16/40个精排头各12轮、4896次更新并锁定；3/12个方向头完成100步并锁定。精排导出与权重SHA通过。分家族为BETA 10个前缀＋10个精排＋3个方向头，M30 8个前缀＋6个精排，SECTOR/RELATIVE尚待前缀调度。

本批最近前缀日志10:20:59完成M30 seed45，最近精排日志09:41:59完成M30 seed44。核验时本批没有活跃训练子进程，集中worker PID20836正在处理pure_p6_regime_experts，lease与进程相符；本批等待集中调度。原waiting_gpu记录不是当前GPU持有者凭据。最终report目录无complete或收益/回撤表，尚不能判断新头是否提高扣费收益和降低回撤。

更正23:03一段的耗时估计：按实际作业child.create_time到finished_at，已完成双侧精排每seed为3.4–4.3分钟，先前78分钟取自日志间隔并混入排队时间，撤回据此给出的40小时剩余执行估计。前缀对约47分钟，剩余11对，加12组精排及名单、方向头和回放，估计本批还需约9–11小时实际执行，队列等待、休眠与资源竞争另计，不承诺固定完成时刻。

[本次逐作业状态、模型预算及更正凭据](evidence/20261203_p6_head_refit/progress_20261204_1033.json)。保持a001冻结实现、原费用及153/295周协议，未改优先级、未增实验臂、未读新头历史绩效。


## 12月4日12:19实时复核

2026-12-04 12:19 Asia/Shanghai，状态partial。已逐个检查20/40个前缀training_state均为八轮、20/40个精排头均为12轮及4896次更新、3/12个BCE头均为100步且已冻结投影。62作业中30项done、1项running、31项尚待依赖或资源，无failed/BLOCKED；done项退出码0且必需产物齐全。

BETA完成10个前缀、10个精排头和3个方向头；M30完成10个前缀、10个精排头，正在构造443周方向训练名单。RELATIVE/SECTOR各自的前缀和头尚待调度。集中worker PID20836及本批baskets_M30实际子进程PID34292均存活，子进程CPU时间在推进，当前是CPU名单阶段，GPU锁不存在属正常；旧waiting_gpu字段中的历史owner不代表当前持锁。

最后前缀日志12:12:54，最后精排日志12:16:49。report目录尚无收益表、complete或audit，总验证锁尚未生成，未读新头历史回放。原费用、153/295周及四组OO/NO/NN协议保持。共用队列等待继续影响完成时刻，未更改优先级或新增实验臂。[逐模型预算及队列凭据](evidence/20261203_p6_head_refit/progress_20261204_1219.json)。
