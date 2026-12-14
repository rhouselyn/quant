# AllocFlow 小规模迁移：执行与迭代记录

日期：2026-12-10，Asia/Shanghai。稳定 ID：`allocflow-transfer-small-v1`。当前状态：有效a002已通过预检/导出/真实账本桥并实际开训；a001未执行撤回，尚无验证收益结论。

原[预注册方案](research_20261210_allocflow_transfer_protocol.md)保留。用户先要求仅设计，随后“那你试试”授权执行，又明确“如果效果好的话可以继续推进，如果差的话找找原因修改后继续训练”。本页记录执行授权和后续修订，不改写原设计历史。

## 本轮范围与执行

有效执行 attempt 为 `outputs/allocflow_transfer_small_v1/a002`；a001在执行前因原名单尺寸假设错误撤回。冻结现有 B0 seed43 的 2010、2014 因果前缀和 2018 最终编码器，不重训编码器。三种小头 DET、GAUSS、FLOW 各 88,385 参数，多空两侧各 seed42/43，共十二头。每头模仿300步、奖励微调200步。满足原方案触发条件时，另训四个纯空总仓位头，冻结已训配权核。

原训练/验证/历史窗口、名单、费用、强对照和选轮规则保持。训练标签须在2018年前成熟；验证153周；通过验证才进入已暴露的295周历史复检。双费用分别为10bps/年借券8.35%、30bps/12%。这些是研究假设，未核验真实历史可借券源，不是可成交收益。

新增实现：`scripts/allocflow_policy.py`、`allocflow_ledger.py`、`allocflow_data.py`、`run_allocflow_transfer.py`。入口 `python -B scripts/run_allocflow_transfer.py publish` 只冻结并登记，由现有集中 worker 执行独立 preflight、表示导出、数据/原账本桥、十二次训练、验证、条件总仓位训练、选择、条件历史复检、报告。作业完整序列和依赖保存在 attempt 的 `jobs.json`，每项依赖仅接受 `done`。

本轮所有计算使用CPU、两线程；集中 worker 单任务串行，不另起 supervisor，不打断当前作业。发布时冻结绝对 cwd、四个脚本、测试、原协议、原账本实现、所有输入SHA及Python/依赖版本。表示按4周分块原子提交、训练每50步保存完整模型/优化器/阶段/随机状态/输入哈希；中断从最后完整提交恢复。正式作业发布后不再修改其 manifest 成员，修订进入新 attempt。

## 已完成的实现核验

- 三份原权重、配置和预处理哈希与原登记完全相同；128×128锚点有限；原快照内文件逐项核验。原向量目录只有metadata，因此须从同一权重导出数值表示。
- `python -B -m pytest -p no:cacheprovider tests/test_allocflow_policy.py tests/test_allocflow_ledger.py -q`：27项通过。覆盖有界权重梯度、随机核、账本、独立原实现合成对照、六周闭环、连续/恢复优化一致性。
- 修复未来结算存亡泄漏：旧仓尚未退出时，下次周五只依当时盯市净值判断存活；完整结算结果成熟后才能作为状态。合成用未来资产上涨200%触发空头结算破产，当前周五输入/存活状态完全不变。
- manifest补齐原日历receipt、历史周账和运行时实际导入的原账本源码，避免只冻结复制件而运行读取原件。
- 系统只读核验：集中worker PID15432、启动时刻2026-12-10 19:44:41+08:00，实际为 `pythonw.exe`，心跳与正在执行的既有B0作业一致。计划任务存在；其LastTaskResult不是本实验完成依据。未清锁或重复启动。
- 写前活动manifest成员检查通过，证据：[guard](evidence/20261210_allocflow_transfer_execution/manifest_guard.json)。该证据仅证明写入目标不属于活动冻结成员，不代替进程核验。

仍待真实数据门：表示覆盖（原名单缺失率不得超过5%）、成熟六周路径、实际成交/盯市时间、原强对照逐周账本误差不超过1e-10、真实首批进度和最终退出/产物/队列/进程/锁验收。数据门失败不等于模型收益差。

## 后续推进与修订规则

先完成首轮固定预算，不靠验证挑训练步数。若通过双费业务门，锁定候选再做条件历史复检；统计显著性和相对高斯核的机制证据分别报告。若验证失败，不读候选历史来选择修改。

失败后先分解：模仿是否学会教师、奖励微调是否改善训练效用、随机核是否比简单头有效、毛收益与交易/借券成本谁造成差额、年度和两seed方向是否一致、状态与表示覆盖是否正常。先排实现或数据问题，再登记一个可证伪的主要修改及配对对照，以新attempt重训。保留失败权重、日志、选择锁与指标，不覆盖a001，不悄悄换验证集或扩大全参数队列。验证已反复用于开发时明确披露，历史不能重新称为盲测。

当前资料仅本机，未额外备份归档。无实盘交易或部署。

## 发布凭据

2026-12-10T20:05:12+08:00：a001 共26个作业原子发布到集中 inbox；457个manifest成员逐项重算SHA通过，全部真实依赖为前序done。manifest SHA256：`0a9ced9b10c7501526ad3d76ab2939c24a2635640084202124124b482496b474`。队列按priority66接续，登记时worker在执行 `b0_leg_recombination_a001_stress`，另有priority58–60的既有预检；未打断这些任务。下一成功证据应为本批preflight的实际日志与done状态。

## a002结构修订与当前发布

2026-12-10T20:52:45+08:00：[a002修订协议](research_20261210_allocflow_transfer_a002_protocol.md)保留原合并名单。原事件表1894条均为正意向；140个活跃周11–17只，另13周空仓。与S_DIRECT90、S_STATIC90逐周股票集合完全一致。最初把多余记录推测成零目标退出不正确，已更正并保留a001两份撤回/更正记录。a001没有训练或候选评分，不是金融失败结果。

修订版29项模型/账本/原名单回归检查通过，之前14项队列检查通过。a002已发布26阶段，459个manifest成员逐项SHA复核通过，SHA256为`d0c293382e5897006300c768c140c54edb578ab5d1a10ce46ced3a3b043ed604`。前序B0压力复账已结束，当前等待p6dec审计/预检（priority58–60）；本批priority66。原预算、窗口、模型及规则不变，训练代理10股到验证合并11–17股的差异单列，不能截股来隐藏。

## 真实数据门与开训

2026-12-10T21:13:14+08:00：preflight、2010/2014/validation导出及panels均在队列done，第一只L_DET_seed42已有50步日志和原子checkpoint。三基准×双费共六套原账本桥通过，最大绝对误差`4.440892098500626e-16`（门槛1e-10）。训练8200/4100股周、验证3060/1894股周的表征缺失均为0。410个训练周中，符合完整六周监督的路径为多148、空187；多数排除因至少一只实际填单股缺有效成熟标签，完整统计在train_panel.json，不能因此删股补股。样本缩减与训练代理10只、验证空头合并11–17只的差异会影响泛化，均纳入后续归因。

## 验证前登记的条件后续

2026-12-10T23:38:40+08:00：[a003同源原生分数条件方案](research_20261210_allocflow_transfer_a003_protocol.md)已登记，尚未实现、入队或开训。只在a002最终失败侧触发，保留原预算与比较，仅修订scalar与教师家族/seed不一致的接入；假设来自训练诊断与原生缓存身份核对，登记时未读取任何a002候选验证收益。当前a002完成9/12个固定头，原队列继续运行。另见本批diagnostics/runtime_gap_20261210.json：工具连接曾长时间中断，同一训练进程保持并从200推进250步，没有重启或重复训练；原S_DET_42的elapsed含墙钟空窗，不能当纯计算耗时。

## 首轮验收与条件后续已执行

2026-12-11T00:31:39+08:00：a002完整26阶段done、退出码0，双侧FLOW未过验证，无候选历史评分，S-CASH未触发。主费L净年化17.08%对20.19%，S16.33%对27.92%。[完整中间结果](research_20261211_allocflow_transfer_results.md)保留全部简单头/IL/RL比较与费用归因。a003已冻结487成员、发布26个严格done依赖阶段；首项依赖a002_report，实际condition已触发双侧，原面板所有旧字段等值门通过并开训。40项新增/已有模型数据检查通过，中央worker没有重复启动。

## 2026-12-11 01:17 控制面恢复

见[a004恢复方案](research_20261211_allocflow_transfer_recovery_a004.md)和[原子IO修复验收](research_20261211_worker_atomic_io_recovery.md)。a003五头实际500步/exit0，独立生产者验收后done。保留原队列failed，不重复训练；a00426阶段/514冻结成员，manifest bfa888ddc916d25e4b3e506e8cae7ee87b4d34a5b92f432db6e97eecd4370718。新宿主PID34100，唯一隐藏Task原P6自然结束后安全切换。两次旧维护失败保留，由新宿主独立confirm完成状态放行。73项检查通过；本次只恢复a003第二轮金融尝试，科学配置不变。

## a005条件动作域登记（a004候选验证前）

[方案](research_20261211_allocflow_transfer_a005_protocol.md)先由基准事前持仓发现S_DIRECT90的140活跃周全超原盒，L基准153周全可表达；未读取a004候选收益。证据[a005_action_space_geometry.json](evidence/20261210_allocflow_transfer_execution/a005_action_space_geometry.json)明确记录候选validation输出尚不存在。新S近单纯形为[1e-6/n,1]，仍固定72%gross、原教师/模型/预算；只在父S失败时新训6头，不训L、不加现金分支。53项新域/账本/原生/接线测试通过；a004专属root恢复runner测试已随接口退役，原7项保存在其冻结source/tests和原发布生产者bundle，可按原源复验。

已冻结发布生产者allocflow_transfer_a005_publish，534成员、manifest a406b1b591daa3a5cee1b773828431ceba74b4d22f640637f279626f30ae0baf；仅依赖a004_report done。此时a004仍未生成fixed_validation.json。生产者完成后才冻结父真实shared与a005本身，并以双done依赖接续。没有修改a004任何活动成员。

## 第二轮验收、第三轮条件释放

a004全部26阶段done/exit0，12头500步，48本独立误差最大6.66e-16。FLOW主费L16.4788%、S17.1386%，仍未过双费强基准门，也未过GAUSS机制门；cash_trigger=false，history not_entered。最终报告wrapper24944/child38772/launcher12828系统CIM查无原PID，中央worker继续a005。验收见acceptance_a004.json。

a005发布生产者done，独立冻结494成员/26阶段，manifest 08ab56af680b0d6ebbf217d877a17bf52707c4b3eef2867d51109053abdb5704；condition=[S]，preflight和复用done，余下只有6个新S头。第三轮不更换数据/预算/教师，不扩现金分支，不回填第二轮失败。

### a005 inactive原因文案更正

6个L not_triggered回执继承了旧通用文案“parent side passed business gates”，与a004 L实际失败不符。真实跳过原因是本轮只检验S动作域，L不在预登记范围；trained=false、无L权重、condition=[S]均正确。原回执/源码不改写，数值与训练无影响；见[a005_inactive_scope_note.json](evidence/20261210_allocflow_transfer_execution/a005_inactive_scope_note.json)。定向审查未发现其它P0/P1，data/ledger逐字节同父，12份共同文件SHA相同。

## a005最终验收与本批收尾

a00526阶段done/exit0，六S头均500步，六L未训练、四现金未训练；24本独立误差最大8.88e-16。FLOW主费17.1627%、压力费3.8537%，均未达强基准；相对GAUSS机制门也失败。selected={S:null}，history not_entered。压力费三类集成均0/140活跃周超出旧盒，开放动作域没有被当前学习器实际利用。最终报告wrapper36948/child26848/launcher8536经CIM查询均退出。验收见[acceptance_a005.json](evidence/20261210_allocflow_transfer_execution/acceptance_a005.json)。

三次金融尝试共30个唯一头、120本独立账本/18360条候选周收益；未追加编码器训练，五个完成头不重训。第三轮停止条件已执行，本批所有训练/评分/报告终结，唯一隐藏worker继续其它研究。原inactive L原因的root文案已纠正，6项回归复验通过；原冻结源和回执保留，sidecar解释实际S-only范围。完整结论与局限见[三轮结果](research_20261211_allocflow_transfer_results.md)。
