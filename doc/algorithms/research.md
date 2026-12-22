# AI Agent 科研操作指南

研究问题是哪些周期状态表示和自监督信号能迁移到未来的业务任务。首先寻找能推翻假设的实验。模型选择和最终验收仍遵守 [00](../../contracts/README.md)、[公开基准](../research/benchmark.md)和[部署边界](../../DEPLOY.md)。

## 自主科研工作流

单个研究智能体（当前为 Codex）跨会话接续研究时按本节办。入口和硬规矩见 [AGENTS.md 第九节](../../AGENTS.md#九接到科研指令时rsi-自主科研)。

### 工作区

```text
runs/research/          固定位置，被 git 忽略
  workspace.json        可选。记忆或回传根目录在工作区外时登记一次
  memory/               研究轮次的追加记忆页
  progress/             交接记录页，只说明做到哪一步
  rounds/NNNN/          各轮输出 context.json、handoff.json 和 next/
  study.json            尚无记忆时的首题草案。与当前题目不一致时简报给出警告
```

站点部署的宿主按[站点指南](station.md)运行，使用它自己的研究索引。工作区的 `memory/` 是研究智能体的索引，两者不要共用。

有独立服务投递目录时，首次登记一次，之后不再传：

```bash
python3 -m rsi.workspace runs/research --archive "$inbox"
```

`runs/` 只在本机。换机器或使用会回收的容器时，须把工作区放在持久位置并把记忆登记进来（`--memory`），或整体搬运 `runs/research`。工作区丢失后，简报按仓库已采纳的研究重新开始，并提示核实是否已经提交。

### 标准流程

1. **定位与恢复**。`python3 -m rsi.workspace runs/research` 输出简报。`state` 为 `evidence_unverifiable` 时先修复投递目录或记忆链，不据此推断任何进度。
2. **检查**。读简报的 `study`、`decision`、`checkpoint`、`batches`、`in_flight`、`defects`、`warnings`。研究记忆把待采纳提案单独存放，简报的 `study` 在有提案时指提案，`proposed_from` 指它出自哪道题；收到匹配回传前，研究轮次分析的仍是原题。上一轮的 `rounds/NNNN/context.json` 中，`journal` 是线索、反例与缺陷，`unresolved`、`counterexamples` 是历史问题，`transfer_hints` 是因版本或缺陷不计票的旧回执，`candidates` 是待选项。
3. **提出假设**。写清机制、预期方向、什么结果推翻它、停止条件。解释性记录用 `--note`，格式见[读反馈、提出下一轮问题](#读反馈提出下一轮问题)。
4. **搜索与创新**。运行简报的 `command`（参数列表，逐项加引号执行）。`--strategy`、`--limit`、`--discover` 调整搜索；现有空间不够时按下文开发新算法。
5. **对照与执行**。候选的 `rejected`、`retained` 和预算先复核，再补匹配消融与随机初始化对照。新题用 `rsi.research --register` 登记编译，经采纳后由独立执行端按现有授权运行。
6. **分析**。逐任务、逐种子读 `findings`，先排查泄漏、版本、数据和计算量差异，再解释收益。发现缺陷用 `--journal` 追加处置，不改写旧记录。
7. **持久化与迭代**。研究轮次自动追加记忆页；另记一页交接，写明下一步。

### 简报状态

| `state` | 含义 | 下一步 |
| --- | --- | --- |
| `empty` | 没有记忆，也没有采纳的研究 | 从研究计划和公开结果提出首题 |
| `developing` | 有未完成的开发 | 按 `checkpoint` 与未提交改动续做 |
| `generated` | 候选已生成，未采纳、未提交 | 复核后决定是否采纳。没有实验可等 |
| `adopted` | 已写进代码树（当前冻结件或已安装配方，按完整研究摘要查找），没有提交记录 | 向执行端核实，确认未提交后才提交 |
| `submitted` | 本题有记为已提交或服务已签收、尚无结果的批次 | 核实在跑、失败还是未受理，期间做不依赖结果的分析或开发 |
| `unknown` | 有归属不明的未结批次，或中止与采纳记录的先后说不清 | 先向执行端查清 |
| `completed` | 回传件已到、未分析 | 运行 `command` |
| `indexed`（批次） | 已读取，尚无引用这份证据的处置 | 查看 `pending_review` |
| `analyzed` | 本题回执已分析 | 按 `decision` 继续 |
| `needs_hypothesis` | 搜索空间耗尽 | 分析停滞和反例，提新假设 |
| `stop`、`hold` | 预登记停止，或证据不全 | 换题，或补证 |
| `not_comparable` | 有本题回执，但版本、输入或对照组不可比 | 指定 `--reference`，或回到生成版本复核 |
| `failed`、`abandoned` | 本题无结果、被服务中止或已放弃 | 查明原因后重新登记，或选下一题 |
| `basis_defective` | 依据回执有缺陷或所在批次被中止，由它提出的候选随之撤下 | 放弃原候选，复验当前题 |

`completed` 只来自回传件。批次判定次序与站点账本一致：`research-stopped.json` 优先于回传件，被中止批次的回执保留原件可追溯，研究轮次恢复时一律排除：不匹配提案、不作对照、不计票，引用它的复验不算数。站点批次有回传而没有清账时仍列在 `batches` 中并标 `await_closing`。简报只读研究归属和判定次序，签收、清账与回传的内容对账仍由 `research_agent --series` 执行。其余流程里，仅有清账件而没有 `round-1.json` 时，已记为提交的批次判为 `failed`。研究侧看不到执行端进程，"在跑"只能向执行端核实。

`in_flight` 按批次列出记过提交或服务已签收、尚无结果的研究。历史回执、后来的采纳记录和新一轮提案都盖不住它，要等回传到达，或记 `failed`、`abandoned`。服务已签收的批次不因自报失败而移除。列表非空时，核实前不提交新训练。

`handoff.json` 的 `status` 中，`receipt_not_comparable` 表示回执存在但不计票，`basis_defective` 表示本题回执全部被排除（缺陷或批次中止）。

### 多批同时到达

记忆中的 receipts 只标记已经读到的原件。工作区从逐页 decision.evidence 恢复已处置集合，保留其余待办。pending_review 单列研究、证据、原版条件提示与诊断，不按目录名称推断最新批次。中止或已登记缺陷的回执不能满足换种子复验，也不能释放已经占用的种子。导出算法时提供中止批次会被拒绝。

同版待办可以按该项 command 切换到对应研究并指定证据。每次只处理一项，之后重新获取简报。异版待办按 source 找原安装核对。没有可比证据时不能把提示当作新版本的收益。工作区不向站点发请求，按账本次序自动续题仍使用[站点宿主](station.md)。

### 记忆加载顺序

1. 简报。只有这一步是每次必做的。
2. 当前题目最近一轮的 `handoff.json`，需要展开时读同目录 `context.json` 的相应字段。
3. 要改假设、提新机制或发现相似失败时，再按需检索：[研究记忆](../research/memory.md)的 `tools.research_memory`、[06 经验库](../../contracts/06_lessons.md)的相关条目、[研究先验](../../rsi/priors.py)。
4. 不整读 `memory/`、`rounds/` 和回传原件。回传原件只在复核具体数字时打开。

### 何时记交接

| 时机 | `--stage` | 附加 |
| --- | --- | --- |
| 开始实现或改动算法，以及会话中断风险高时 | `developing` | 在 `--next` 写未完成项 |
| 研究写进 `recipes/next_transfer.json` | `adopted` | 记录时回传目录应可读，用来区分它与服务中止的先后 |
| 交给执行端后立即记 | `submitted` | `--batch` 指向该批投递目录，必填 |
| 执行端确认失败；决定不再做 | `failed`、`abandoned` | `--batch` |
| 分析中途，选定工作对照或搜索参数 | `analyzing` | `--keep` 带给下一会话 |

```bash
python3 -m rsi.workspace runs/research --stage developing \
  --intent "检验按周期间隔衰减的注意力偏置" --next "补缺席期反例测试后登记 L2"
```

```bash
python3 -m rsi.workspace runs/research --stage analyzing \
  --keep=--reference --keep="$evidence" --intent "用指定输入版本作对照" --next "运行研究轮次"
```

交接参数取本题最近一次带 `--keep` 的记录。记住的 `--reference` 每次恢复都重新核验：回执仍在、未标缺陷、所在批次未被中止、交付代码未变、同数据范围、同算法，否则丢弃。`--keep=--reference=<摘要>` 与分开写法一样处理。没有记录而同范围有多组输入版本时，从记忆页最近一次计票的回执继承；继承不到就在 `command_notes` 里提示指定。

### 开放式算法创新

研究主线是基于 Transformer 的多周期用户行为时序预训练：下一行为与未来周期状态预测、时序表征、预训练目标、模型结构、训练策略和下游迁移。

- 持续优化已有的好算法和探索全新方向同时保留预算，不把全部轮次压在当前最优的邻域。
- 收益停滞、候选耗尽或出现重要反例时，先写出原因假设（信号、目标、结构、优化、数据或评测哪一环），再决定扩空间还是换方向。
- 可以跳出现有搜索空间设计新结构、新目标和新训练法。按[算法开发模板](#算法开发模板)实现，加进 [registry](../../model/catalog.py) 与研究计划的 `search`，有新搜索逻辑时传 `policies`。改动交付代码会改变源码摘要，旧回执随之只作线索，须重新登记，要沿用的结论须复验。
- 失败实验、局部收益和跨周期差异都是线索：`retain_for_retest`、`disputed` 分层和 `windows` 值得优先追。
- 重要发现依次做消融、多种子、跨周期和跨数据集复验，完成哪几步就只声称到哪一步。
- 收益异常大或机制全新时专项复核：篡改未来期不改变历史表示、目标与归一化只用训练人群拟合、标签在预测时点确已可用、同配置重放一致。复核通过前不归因。

时间因果不可让步：先定周期粒度、历史窗口和预测跨度，再定标签可用时间；任何特征、统计量和采样都不得越过预测时点。不同周期单位不直接合并，跨周期泛化单独验证。

## 从可复现实验开始

在仓库根目录、已安装开发依赖的环境执行。每轮使用新的规范绝对路径。下面的脚本只写临时目录，不读取业务数据，不申请执行凭据。

```bash
work=$(python3 -c 'import pathlib,tempfile; print(pathlib.Path(tempfile.mkdtemp()).resolve())')
study=doc/algorithms/multiscale-study.json
python3 -m tools.algorithms --task drop_50 --recipe doc/algorithms/recipes/multiscale.json
python3 -m tools.research_agent --study "$study" --levels doc/algorithms/levels.json \
  --strategy adaptive --out "$work/agent"
python3 -m rsi.research --code . --plan "$study" --out "$work/plan"
python3 -m tools.algorithm_export --study "$study" --out "$work/standalone"
python3 -m pytest tests/test_multiscale.py tests/test_multiscale_run.py \
  tests/test_algorithm_portable.py --basetemp "$work/test"
python3 -m pytest tests/test_research_protocol.py tests/test_research_agent.py tests/test_yambda_transfer.py
```

读取 `agent/context.json`。先核对 `working_reference.scope` 的数据、任务、契约和窗口。当前历史工作对照是 joint_J。已有对照只为同范围实验提供起点。没有独立双树报告时 `challenge.gap` 留空，不能用开发集填补。若有报告，逐锚点逐树返回门槛减去报告差值，等于零仍未超过门槛。

- `observations` 汇集历史问题、证据和正向局部对照。检查 `recall.reminders` 的范围差异、`counterexamples`、`unresolved` 和 `priors`。旧任务的支持和排除结论只在原条件下解释。
- `explored`、`unexplored` 描述本次提供的同范围反馈所覆盖的因素。未提供回执时为空历史，不能推断整个项目未试过。
- `candidates[].proposal` 是待改写的提议。先读 `diff` 和证据，再写新假设、预期方向、反例、终止条件和下一轮判据。自动生成的比较描述不能充当科学解释。保存为新的 JSON 并用 --register 重新登记和编译。代码和研究计划经采纳后才能由独立端按现有授权核验。

## 如何读一份计划

[完整样例](multiscale-study.json) 使用 `panel-research-v1`。顶层拒绝未知字段，计划中没有可执行表达式、任意模块名、设备路径、数据路径、密钥和跳过检查的开关。

| 登记字段 | 核验方式 |
| --- | --- |
| question、feedback | 写明可证伪假设、改善方向、反例、固定轮次后的停止条件和分歧处理。仅对训练内末轮 val_auc 或 val_ap 建议复验 |
| data | 粒度、物理周期单位、锚点、历史长度、预测跨度和最早标签可用时点。样例历史 W0–W11，目标 W12–W15，W15 结束才可用监督标签 |
| recipe、baseline、ablation | 显式列出完整生效字段。由候选派生随机初始化及单因素消融，核对配置实际差异。消融也保留预训练 |
| search、factor | 每个轴首项是当前值。消融值必须登记在相同轴。能力声明、单轴取值和组合分别预检 |
| stages、seeds | 预训练先于微调，推理依赖本路微调。种子不可重复。每个种子独立导出快照 |
| resources、level | 固定轮次、单次秒数、训练次数、并发卡数和整批最坏卡时预留。旧限额、站点时限及独占租约同时生效 |

`plan/matrix.json` 列出模板与依赖。每种子有候选、消融、随机三组，各含三个任务与对应推理。前两组分别以 drop_50 为源，drop_75 与 drop_days_50 只继承本组预训练主干，不继承监督头。每组的来源、目标任务、人群、拟合统计量、特征、时点和种子必须一致或满足既有迁移核验。实际来源摘要只在父任务成功验签后填入。按每次 7200 秒再加一秒预留，9 次训练和 9 次推理共需 36.005 卡时。样例上界为 37 卡时。超限、缺签、孤立预测、在途未结算或缺配对均不能产出完成记录。

`plan/next_transfer.json` 是供采纳的冻结件，绑定交付 Python 实现摘要和研究声明摘要。需要启用时，在同一代码版本的独立分支以此文件更新 `recipes/next_transfer.json`，走原 PR、发布、安装和独立执行流程。变更任何交付实现都须重新生成。研究宿主和受保护端须配套安装。本次保留已安装配方的旧格式和旧摘要计算，不修改在途任务。不能将示例改名后直接放入运行目录。

独立执行端当前只接受已登记 Yambda 5B 首窗、原 1% 训练投影及其 25% 训练内留出。标签只来自 train。推理视图只含对应留出用户特征和名单。预检能描述其他范围，但不会为它们生成执行权限。真实数据和当前站点能力不匹配时停止。

## v2 多路微调与预登记

v1 保持单卡。仅新登记 v2 时可指定 `--cards`，范围从 1 到实际训练次数，省略时沿用输入计划。每份训练或推理仍独占一张卡。执行器在授权范围内按空卡和就绪依赖派发，接收任务及推理均等待对应父任务成功结算。提高并发不会增加训练次数、降低预留、拆分单次训练或改变在途任务。调整并发会改变设计摘要，须使用新登记的计划。

沿用上面的 `work` 和 `study`。下面第一条生成新的实验草案，第二条按冻结摘要重检。v1 仍可复算。更改假设、窗口、资源或任意配方后需显式重新登记。研究端生成的预算是申请量，不会更改生效的授权或已结算账本。

```bash
python3 -m rsi.research --code . --plan "$study" --register \
  --cards 4 --variants doc/algorithms/recipients.json --match parameters --out "$work/v2"
python3 -m rsi.research --code . --plan "$work/v2/study.json" --out "$work/replay"
cmp "$work/v2/next_transfer.json" "$work/replay/next_transfer.json"
python3 -m tools.research_agent --study "$study" --levels doc/algorithms/levels.json \
  --discover --scale-by updates --limit 4 --out "$work/next"
```

[额外接收配置](recipients.json) 在 drop_75 上分别训练线性探针和小型适配头，在 drop_days_50 上改变学习率和监督比例。第三项同时改变两个因素，只能解释联合效果。每个接收配置均另配相同监督条件的随机对照，初始化来源由系统指定。禁止更换留出、注入历史辅助或重复登记同一训练。

| 主消融 | 每个任务的基础训练 | 共享范围 |
| --- | --- | --- |
| 预训练条件 | 候选、消融、随机 | 两种预训练各自导出一次，随机组共用同一结构和微调条件 |
| 模型结构 | 两种结构分别预训练及随机初始化 | 每种结构独立导出，消融组也有匹配随机对照 |
| 微调条件 | 两种微调各有匹配随机对照 | 两种微调使用同一份预训练快照，首任务也能再次接收 |
| 追加接收配置 | 指定任务增加微调与随机各一次 | 只引用候选组监督更新前的主干 |

每个物理窗口与种子独立展开。`matrix.json` 的 nodes 是逐窗模板，trials 是逐种子训练明细。首任务是导出任务。每个训练还有对应的无标签推理。示例每种子 15 次训练、15 次推理，单次 7200 秒时最坏预留约 60.0083 卡时，草案向上取整为 61 卡时。三个种子为 90 个节点，约 180.025 卡时。留出与标签必须在当前投影的合法范围内。执行端逐项对照冻结输入，当前可用范围仍为已核验的 W11 三个任务及其非空子集。跨窗计划只能在宿主展开，不能据此派发到首窗站点。

`registration` 同时绑定当前级的条件和完整设计。指定 `--levels` 时外部分级表的当前级须与该方案完全相符。示例表对应原始九次训练，增加接收方后不能再沿用。L2/L3 的完整开发回传按实际每路配方、更新、预算、有效目标和匹配要求形成 `tier` 建议。L0/L1 仍由原合成与资源验收提供证据，L4 需要跨范围复验，L5 必须独立评测。建议没有启动或晋级权限。

## 如何使用反馈

- 先检查 `provenance`、`missing`、`unmatched` 和 `tier`。每个种子保留各目标的有效总数。h=1 主动关闭长窗，无须该项信号。启用长窗但整段训练没有有效目标时保留原始差异，方向记为 insufficient。接收任务通过已核验的父链关联上游探针，不把同一预训练当成多次独立重复。
- `--match parameters`、`--match updates` 或 `--match card_hours` 把同口径配对写入新计划。`--tolerance` 为预登记相对容差，默认零，最大 0.1。匹配要求同任务、种子、时间、环境、实现、输入、训练与留出人群、设备型号。同一预训练作业的导出臂和复用臂按微调更新数比较，匹配结果的 measure 为 finetune_updates。其他步数、卡时须同阶段。新登记的少样本比例实验不能同时声明同人群规模匹配。首任务导出臂没有单独签名的微调卡时，新登记的微调因素实验不能选择等卡时。整批成本仍以签名结算为准。没有工作节点设备证据时不能声称等成本。部分配对缺失时不能报告全图达标。固定训练轮数，不得按已消耗预算提前停训。
- `--scale-by` 在下一批候选中登记匹配目标，并从历史试跑检索同尺度对照，输出到 pilots。匹配是待核验的研究条件，实际卡时取决于运行环境。预训练时间、微调时间、实测更新数、吞吐与每用户物理槽位分别记录，槽位含被屏蔽的物理期。
- `--discover` 从当前算法声明发现新的参数邻域，并尝试引入在已有消融中获得双指标支持的局部取值。每个候选重新检验组合兼容性、各任务、随机对照和依赖。候选中的问题仅是草案，须结合反例补充科学解释。不要直接执行。超出当前算法能力的创新按下文新增模块。
- 通过多个 `--feedback` 指定独立投递目录。研究端只把当前实现、范围、输入与环境相符的证据用于收益统计。有多个输入版本时用 `--reference` 指定参照回执摘要，否则不混合投票。缺少来源的旧档仅供阅读。主假设获得支持、主指标与当前问题一致，且同人群下各任务 AUC 和 AP 均稳定优于随机对照的候选，按最弱任务的种子平均表现、成本排序。没有唯一可比组时历史参照标为 historical_only。跨窗诊断 windows 按登记指标逐窗保留输入和证据摘要。要求相同实现、环境、数据定义、标签发布时延、种子、配方和比较条件。其他窗口不会进入当前窗口的候选计票。
- `journal.cases` 按任务和机制列出局部支持、反证、争议或证据不足。用 `--journal events.json` 回放开放研究处置。顶层 events 是数组，每项填写 case、previous、action、evidence、explanation。case 与 evidence 取自线索，首条 previous 为 null，此后填前一条 trace 的 sha256。可先记 defect、defer 或 retest。复核 reviewed 必须引用同实现、同设计、同机制且新增种子的另一份证据。研究记录的摘要链用于检查顺序，不能替代独立签名。回放时一旦标记 defect，原回执就列入 journal.excluded。retest 或 reviewed 不能恢复旧记录。未使用 `--memory` 时，每次传入完整处置记录和相关回执。任何处置都不能把开发结果写成正式定案。
- 先看 `primary.checks` 的逐任务判断和 `primary.action` 的下一步，再读初始化与局部组件的 `retain_for_retest`。分级检查只说明证据是否齐全。

## 连续研究与版本交接

真实部署请读[站点连续研究操作指南](station.md)。下文的离线命令用于复读原件与生成草案。站点入口额外核验发布、来源、时序、签收、工作量与同账本清账。跨版本仅按上批原件解释原题和复验方向，旧版改善不计入新版收益。

v2 可在 `feedback.rule` 登记 `paired-v1`。比较固定为候选减单因素消融，主指标沿用 `feedback.metric`。仅 `tasks` 中的任务参与主判断，其他任务分别报告。每个主任务按 `all_seeds` 要求每个种子严格改善，或按 `mean` 要求平均严格改善。若指定 `noninferior`，还要检查该任务另一指标的平均配对差不小于零。缺少必要证据一律暂停。无规则的旧计划沿用全部任务逐种子判断，唯有原先已明确登记的 NEXT 轮数问题按完整研究摘要识别原判据，原件保持不变。

| 动作 | 宿主处理 |
| --- | --- |
| advance | 只提出预登记的同因素 target，用本轮候选作下一轮消融 |
| pivot | 在原失败取值上停止沿该因素变更，组合搜索也遵守。优先在现有空间改题 |
| explore | 继续尝试其他可证伪的配对。新题不继承原题的数值目标 |
| stop、hold | 前者按预登记结束，后者等待补齐证据。都没有下一题交接 |

否定后，优先恢复同人群同种子下有主比较及初始化支持的唯一工作对照，见 `base_evidence`。在相同预训练父节点下，导出和接收方式的差异不计为额外算法因素。单字段诊断若双指标逐种子受益，用 `diagnostic_retests` 保留任务、实际变化和回执，可优先复验。多字段诊断不能拆成单因素证据。预登记的推进值在组合变异策略下仍须满足。

当学习率诊断被新主比较覆盖，`absorbed` 记录已合并的配置。重建后仍须包含独立随机对照。已有空间没有合适候选时，默认再从算法声明扩充一次邻域。查看 `rejected`、`retained` 和候选的实际预算。局部保留只说明哪些任务支持复核该取值，不表示整体获胜。反向替换的收益先逐任务反向，再取最弱任务及其波动。

独立服务每图发布一个完整的 `round-1.json`。将各图投递目录以只读方式放在同一专用根目录下，每图一个一级子目录。由部署端保证根目录、子目录及文件属于独立身份，宿主不可写。单独的 `feedback.json` 投影、复制的分析结论和自建摘要均不能代替原件。单个旧目录也可以使用 `--feedback`。以下示例中，`archive` 指向服务投递根目录，`study` 是本轮研究 JSON，`work` 是仓库外独立工作区，均使用规范路径。

```bash
python3 -m tools.research_agent --study "$study" --archive "$archive" \
  --memory "$work/memory" --out "$work/first"
# 等待独立服务完成本图后，在新进程恢复。每次使用新输出目录。
python3 -m tools.research_agent --memory "$work/memory" --out "$work/second"
```

阅读每次输出的 `handoff.json`。本题从未有回执时为 `await_feedback`，回执存在但不可比时为 `receipt_not_comparable`，本题回执全部标了缺陷时为 `basis_defective`。候选耗尽时为 `needs_hypothesis`，此时结合反例提出新机制或实现新算法。只有 `proposed` 产生 `next/`。默认选排序第一项，可显式传入当前题 `--study` 和 `--choose` 指定候选的 study_sha256。后续不传 `--study` 时继续上次研究，收到完整匹配回传才切换到提案。若 Agent 修改假设、预算或判据，重新登记并在下一次显式传入该新题。

```bash
# offer 指向状态为 proposed 的那次输出。复算通过后，checked 中的冻结件可走原采纳流程。
python3 -m rsi.research --code . --handoff "$offer" --out "$work/checked"
# 切换交付版本后，检查差异并单独重新登记。不能沿用旧版已核验标记。
python3 -m rsi.research --code . --plan "$offer/next/study.json" --register --out "$work/rebuilt"
```

`--memory` 每次追加一页，恢复时复读原件、重放处置和研究解释。更新 `--journal` 时提交完整前缀和新增记录。旧版、缺陷或异范围记录通过 `transfer_hints` 提示原因，不参与收益、排名或自动推进。索引仅用于恢复和查错，需妥善保留原始只读来件。索引没有签发能力，也无法独立证明末尾未被整体回滚。

用 `python3 -m pytest -s tests/test_research_cycle.py --require-full-suite` 重跑。连续三轮在隔离副本上训练、推理、验签、发布和恢复，中途切换工具版本。站点安装、身份、授权、租约和硬件计量使用夹具。另用受控回传验证否定、改题、保留局部收益、组合和停止。两组都不能证明真实收益。未部署新版本，未做真实三轮排队、昇腾验收或正式判定。

## 绑定 L4 跨范围复验

每个数据集和窗口独立准备一份单窗 L3 计划，用相同的任务顺序、种子、配方、消融、主指标和匹配条件。按本页示例分级表，两个数据集各两个窗口，每窗两个任务、三个种子、三个实验臂，共 72 次训练。数据集名和窗口是研究声明，实际可用范围由独立执行端核验。以下示例假设已经把四份计划存入 `$work`，后续复查按需附加多次 `--feedback` 和完整的 `--journal`。

```bash
python3 -m tools.research_agent --levels doc/algorithms/levels.json \
  --study "$work/yambda_5b-11.json" --replica "$work/yambda_5b-15.json" \
  --replica "$work/vk_lsvd-11.json" --replica "$work/vk_lsvd-15.json" \
  --out "$work/replication"
```

预登记时保存 `bound.design`，复查时与原摘要核对。子计划顺序不影响摘要，任何子计划变化都须重新登记。每个组合恰好出现一次。各子计划保留自己的停止条件和资源，单次时限不能超过 L4 上限。每份回执独立匹配其冻结研究和交付版本。缺失、排除或不满足分级的回执均使 `bound.complete` 为假。重复来源拒绝计票。覆盖完整只说明开发材料齐备，仍须逐域分析，不提供派发、权重跨域复用或正式迁移认定。可运行合成反例见 [复验测试](../../tests/test_research_replication.py)。

## 目标和时间边界

样例预测的是周期聚合状态。每列用训练人群拟合的分位坐标表达，零值可见，缺席或补位无效。数值接口没有独立的逐字段缺测位，不能给零值臆造缺失含义。事件顺序、事件间隔或新的缺失定义需要可观测输入与对应契约。不同周期单位禁止直接合并。

主干允许同期交互，跨期只看历史。物理缺席期不压缩。设起点 t、视野 h，长目标是 t+1 到 t+h 的分位坐标均值。t 至 t+h 任一期无效就弃用该目标。输入遮蔽在聚合前替换字段表示，目标坐标分离梯度。联合损失为一步预测加半权重长视野和半权重遮蔽重建。h=1 移除长视野项，保留相同参数及随机遮蔽。显式 context 只屏蔽前缀，同样用于拟合。不能用验证集或测试集估计分箱。

预训练结束后，训练内留出批次去标签、禁用梯度、固定遮蔽，以统一的秩回归误差记录一步、四期均值及重建的有效数和诊断值。若训练视野不同，四期项是迁移诊断。没有有效目标时留空。不同训练目标的原始损失不可跨算法排名。对照还要检查拟合坐标和可见历史，行为误差变化与下游指标配对只能提示关联。

## 分级与机制归因

[分级样例](levels.json) 分别登记数据、种子、轮次、预算和停止条件。`rsi.levels.register` 冻结每级摘要，`assess` 校验同摘要、实际轮次、试验数、时限、缺项及失败，只返回是否值得考虑下一级。布尔检查摘要不代替部署端的证据核验。任何阶段均不按验证结果提前结束训练。

| 级别 | 结束后核对 | 当前边界 |
| --- | --- | --- |
| L0 | 合成因果、遮蔽、有效数、有限梯度 | CPU 单元测试和独立算子复算 |
| L1 | 学习、同种子复现、资源峰值 | CPU 冒烟。目标机另跑昇腾验收 |
| L2 | 低成本配对、人群和核账 | 现有迁移路线，样例只在合成数据验证 |
| L3 | 完整预登记图、多种子、机制消融 | 可在原授权投影内重复，不会自动取得全量数据 |
| L4 | 分别做跨期、跨任务、跨数据集复验 | 预登记和证据分析。不同窗口或域不能直接复用本快照 |
| L5 | 独立双树评测、锁定确认 | 只沿用原有独立流程，本协议没有锁定查询权 |

同窗复用使用 [transfer_flow](../../rsi/transfer_flow.py) 和[快照说明](checkpoints.md)。`strategy=full` 通过 freeze_epochs 控制解冻，body_lr_scale 控制主干学习率。`linear` 和 `adapter` 要求全程冻结，分别只训练末状态线性头或小型两层头。后者没有改动主干。label_fraction 只减少实际监督更新用户，完整训练人群仍用于拟合与预训练。账本保留实际读取以及监督子集，不能宣称全程仅接触少量标签。

每个比较只解释它能识别的差异。固定微调策略、种子与监督子集后比较随机初始化。对照初始化与额外计算仍有混杂。固定初始化单独改变头、学习率或监督量，用重复导出的同一主干核验。额外监督需独立消融，本样例禁止 history_aux。研究规模时分别改变 layers、ffn_width、context、label_fraction、批大小和固定轮数。记录参数、用户数、每用户物理槽位、步数、吞吐、显存和实际卡时。`matched` 按任务、种子、数据及设备分别找等参数、等步数和等卡时配对。默认精确相等，允许在计划预先说明后用 `levels.scaling` 的相对容差，最大 10%。每个量单独匹配，卡时不能换算为 FLOPs。接收任务只记自己的增量，端到端预算须加上游且只计一次。空匹配不得报告等预算结论。

## 读反馈、提出下一轮问题

只读独立账号投递的目录，保留服务端签名原件。可以重复传入不同的 `--feedback`。没有来件时省略该参数。不要把自己生成的测试数据放到来件目录。

```bash
python3 -m tools.research_agent --study "$study" --feedback "$inbox" \
  --strategy mutation --limit 6 --out "$work/followup"
```

1. 核对 `feedback[].evidence`、配对种子、人群和费用。逐任务读 `findings` 的符号、均值、最差差值、离散度及 behavior_pairs。优先复核跨种子反向、跨窗波动及输入差异。没有独立重复时，离散度为零不能证明稳定。
2. 查看 `retain_for_retest`。即使整网不及随机对照，去掉某组件后两项指标均变差，也应保留该组件复验线索。排查额外监督、计算量、数据变化或实现缺陷。换基线后重新做匹配消融。
3. 用 `--note` 传入仅含 evidence、hypothesis、confounders、defects、next_test 五个非空字符串的 JSON。第一项须等于已核对的反馈摘要。归档 `context.json` 的 analysis 及摘要，状态只为 open。正式结论走原有独立复核和负责人验收，研究工具不自动定案。
4. 选择 grid、random、local、adaptive 或 mutation。grid 枚举登记组合，random 对组合确定性打乱，local 只选单因素，mutation 组合两项变化。adaptive 优先结构和目标，轮换因素，再依据覆盖次数、同取值配对改善、波动和费用加权探索。排序不使用测试标签或原始训练损失。组合提案保留另一个因素作匹配消融，不能把二者共同收益归到一项上。
5. 新搜索器实现 `policy(rows, rng)`，用 `strategies.propose(..., policies={"my_policy": policy}, strategy="my_policy")` 返回待选顺序。调用者仍须预检和冻结。组合超过 4096 时拆分问题。去重按完整配置，改变种子复验须另行登记。

## 算法开发模板

从[最小配方](recipes/multiscale.json)和 [multiscale](../../model/multiscale.py) 复制一个独立模块。以下形状适合复用同一输入、主干、输出头和三项汇总的目标。在新模块实现 step、describe 和 evaluate，再把返回的声明加入 [registry](../../model/catalog.py)。新签名或新拟合统计量需要新的共享族与迁移验收。

```python
from dataclasses import replace
from model.multiscale import multiscale

def register(nxt):
    base = multiscale(nxt)
    return replace(base, name="my_period_objective", version=1,
                   pretrain_step=step, pretrain_report=describe,
                   behavior_probe=evaluate, routes=())
```

- 参数使用 dataclass 和 rule，声明输入要求、阶段、初始化、兼容条件、可搜索字段、时间边界和状态传递。变更损失项时一起替换 totals。组件仅接收匿名张量和配置，不导入 RSI 或调度器，不自行打开数据。新假设可以引入新组件，不限于当前几个选项。
- 新增目标先写反例。篡改未来期不应改变已有隐藏状态，改动遮蔽真值不能改变输入表示，缺席导致跨缺口目标无效。验证零值、补位、梯度、有效分母、同种子重放和摘要漂移。再更换研究计划中的算法标识、完整配方及单因素反例。
- 能力声明不授予新的训练权限。使用相同数值周期输入、已核验的两阶段训练与单级快照协议时无需添加算法专属启动器分支。新数据、新授权、不同快照语义或新的执行阶段必须分别完成适用的独立验收。

## 独立迁移和实验记录

`standalone/manifest.json` 列出实现摘要、依赖版本、阶段、数据语义及证据。`recipe.json` 固定完整生效配置，`study.json` 保留假设和对照。要收录消融观测，导出时传入同一计划的 `--feedback`。空 observations 表示没有可引用回执。迁移目录没有 RSI、运行密钥、数据、正式环境锁和签发权限。使用上面临时生成的合成视图验证。

```bash
sample="$work/test/test_multiscale_experiment0"
(
  cd "$work/standalone" || exit 1
  python3 -EB -m train --panel "$sample/train" --recipe recipe.json \
    --task primary --seed 17 --out "$work/trained" --quiet
  python3 -EB -m predict --model "$work/trained" --panel "$sample/predict" \
    --task primary --out "$work/predicted" --quiet
  cmp "$work/predicted/result_0.csv" "$sample/primary-predict/result_0.csv"
)
```

另有 [portable.py](../../experiments/algorithms/portable.py) 的 `--multiscale` 模式，使用 factored、sqrt 和三期视野。测试只复制纯张量模块，隔离运行预训练更新、冻结、解冻、恢复和推理，逐项对照 Pipeline。原 NEXT 模式保持可用。

下表摘自 [CPU 合成实验](../../tests/test_multiscale_run.py) 的 train_report.json，面板种子 13，训练种子 17，训练内留出仅 13 人。数字只供检查复现实验，不用于模型选择或正式判定。

| 分支 | 监督用户 | 末轮留出 AUC | 末轮留出 AP |
| --- | ---: | ---: | ---: |
| 四期均值与单步联合 | 42 | 0.45238 | 0.55268 |
| 同一快照同配置重放 | 42 | 0.45238 | 0.55268 |
| 去掉四期目标 | 42 | 0.28571 | 0.41280 |
| 匹配随机初始化 | 42 | 0.66667 | 0.72517 |
| 冻结线性探针，半量抽样 | 24 | 0.80952 | 0.86174 |
| 冻结小型适配头 | 42 | 0.40476 | 0.50142 |

行为探针分别有 658 个一步目标、231 个连续四期均值目标、128 个遮蔽目标。联合目标在这个种子上优于单步消融，同时低于随机初始化。线性探针还改变了监督量和读出，不能据此认定少样本学习有效。下一步应在相同监督子集分别比较随机与预训练的冻结主干，并补等计算预算对照。

**验收边界**。合成面板的签名图测试模拟安装和设备环境，实际执行训练及推理。派发核账测试使用模拟工作节点。未部署新的执行包，未做真实 Yambda 训练、昇腾峰值与同种子验收、跨数据集复验、正式双树评测、锁定确认或生产迁移。

## NEXT 微调学习率复验

当前 `recipes/next_transfer.json` 是 v2 冻结声明。用首个 12 周观测窗和后 4 周构造的三项标签，在 Yambda 训练用户固定 1% 投影内再留出 25%。只比较末轮，不查测试集。全量单任务周窗、跨期双树和锁定结果另列。

当前问题来自上一轮的局部观察。同一份五轮预训练快照下，调高微调学习率对主任务的三个种子都有帮助，但仍未稳定优于同学习率的随机初始化。停止增加预训练轮数，固定五轮以复验这一局部现象。此处沿用旧题的快照配置，不宣称五轮最优。旧证据不计入本次统计。

- 对三个任务各自配对 3e-4 和 1e-4，主比较只改变微调学习率。种子改为 101、113、127。同一窗同一种子只做一次五轮预训练，四组各做十轮微调或随机初始化训练，首轮冻结核心，关闭历史辅助。每档学习率均设匹配的随机初始化对照。
- 三项任务都须每个种子末轮 AUC 上升，且各任务平均 AP 不降。若有反例，停止主张普遍改善，按任务保留局部结论。缺证暂停。同方向的随机初始化收益不能归因于预训练。
- 按微调更新数精确匹配，三种子共 36 次训练和 36 次独立推理。导出节点包含预训练，不宣称等卡时。并发上限 16，实际取决于执行端授权、可用卡和父任务结算。零测试查询，无正式判定。

### 前序研究与回归样例

[原题](../../tests/fixtures/next/duration.json) 保留了轮数研究的冻结条件，供独立复算。

|问题|处理组|对照组|决策|
|---|---|---|---|
|延长预训练是否有效|5 轮|2 轮|先看 drop_50 三个配对种子的末轮 ΔAUC，再看平均 ΔAP。另列 drop_75 和 drop_days_50|
|初始化是否有用|5 轮后微调|相同学习率、随机初始化|报告各任务增益，预训练计算单列|
|主任务是否对微调学习率敏感|3e-4|1e-4|复用 5 轮权重，另有对应随机初始化。只作诊断，不替换预登记主候选|

全组固定微调 10 轮，首轮冻结核心，关闭历史辅助。按参数量匹配，预训练步数与卡时不等。种子 17、29、43 各有两个导出预训练快照的训练节点，各自对接同一种子的接收任务。每种子合计 11 个训练节点和 11 个独立推理节点，预训练包含在导出节点内。卡时字段为最坏预留，实际消耗只读结算。缺父链、结算不完整或证据不匹配时不作收益判断。

仅当主任务三个种子 5 轮相对 2 轮的 AUC 都提高、平均 AP 不降且证据齐全时，才另行登记 7 轮对 5 轮。搜索空间中的 7 轮不会在本轮派发。否则停止延长，复盘学习率和随机对照。不同种子只平均指标，不平均预测。

### 复算当前研究

在仓库根目录复算交付摘要和节点，输出到仓库外的新目录。实现发生变化时须检查差异并重新冻结，不能把旧输出认作新版结果。

```bash
work=$(mktemp -d)
python3 -c 'import json,sys; json.dump(json.load(open("recipes/next_transfer.json"))["study"],sys.stdout)' > "$work/study.json"
python3 -m rsi.research --code . --plan "$work/study.json" --out "$work/compiled"
python3 -c 'import json,sys; assert json.load(open(sys.argv[1])) == json.load(open(sys.argv[2]))' recipes/next_transfer.json "$work/compiled/next_transfer.json"
python3 -m pytest -q tests/test_next_duration.py tests/test_yambda_transfer.py tests/test_research_protocol.py
```

编译和合成验收都不产生执行授权。旧的三任务单种子回归配方保存在 `tests/fixtures/legacy/recipes/`。

## 根据反馈改变研究

主比较失败时先按可比人群、种子和任务查找工作对照。没有合格工作对照且出现负向、方向不稳或辅助指标违反保护条件时，回到本次已跑过的消融配置。`basis=ablation` 只是下一题的临时起点，不能登记成优胜者。检查 `selection.ranked`、`base_evidence` 和候选实际配方。平局没有方向。局部保留与主假设结论分别记录。

在允许 explore 的 v2 题目中，处置要求 retest 或主效应通过但相对随机初始化的收益不稳定时，先检查同设计的另一份证据。没有时用未使用的种子组重编整图，保留配方、主消融及固定轮数。新题仍须采纳，结果回来后可用 reviewed 引用新证据。不得反复更换种子追逐正结果。强制推进、停止、缺证与证据撤销优先。

- NEXT 与多尺度模型在预训练结束后、任何监督更新之前，用无标签留出特征、固定列遮蔽和归一化秩误差做行为诊断。NEXT 的第二项是两期后状态，多尺度模型的第二项是连续四期均值，不能混排。`behavior_pairs` 按目标分别列出误差减少量、下游 AUC 和 AP 变化。只作关联诊断。
- `interactions` 对结构或微调的四臂设计分别记录预训练组因素差、随机组因素差和两者的逐种子差值。数值来源仍是独立回传中的原指标。不据此把额外预训练计算归为纯初始化效果。
- 只有同一上游作业可以消去共享更新。不同快照复用者按上游预训练更新加本路监督更新匹配。卡时按相关整作业合计，包含上游导出作业自身的微调，不当作独立预训练卡时。实际扣账只按原作业一次。改变训练轮数或批量的设计不接受零容差等步数承诺，已归档实验仍按原版本复算。

## 分级计划和规模矩阵

```bash
work=$(python3 -c 'import pathlib,tempfile; print(pathlib.Path(tempfile.mkdtemp()).resolve())')
study=doc/algorithms/multiscale-study.json
python3 -m tools.research_agent --study "$study" --levels doc/algorithms/levels.json \
  --program --out "$work/start"
python3 -m tools.research_agent --study "$study" --scaling doc/algorithms/scaling.json \
  --out "$work/grid"
```

1. 首次读取 `start/program.json` 的 design 和当前级别。复查时给第一条命令附加 `--checks "$checks"`、多次 `--feedback "$inbox"` 或专用 `--archive`、完整 `--journal`，每次使用新输出目录。L0、L1 只接受独立只读投递的 `L0.json`、`L1.json`，各含 design 和 receipt。receipt 按 [levels.assess](../../rsi/levels.py) 绑定该级计划摘要、全部检查项、实际训练次数、耗时、轮数、在途和失败数。无独立检查投递时停在 await_checks。
2. L2、L3、L4 只输出缺少的单窗冻结图。样例中 L4 是两个数据集各两个锚点、两个任务的四份独立 L3 图。保持物理周期、跨度与标签揭晓时延。每级满足登记条件及主判据才继续，负结果保留并暂停。L5 仅生成待独立评测材料，对照、锁定和最终采纳沿用原流程。
3. 规模样例生成四份完整配对图，共 36 次训练和 36 次推理。按层数、可见上下文和监督比例分组，也可指定声明过的前馈宽度等轴。各格在内部对主因素做等步数匹配，不将不同监督人群混合。`tokens_per_user` 是物理槽位数，`visible_slots_upper` 是屏蔽早期历史后的可见上限，不代表实际有效行为数。按相同命令追加独立回传可查实测量、收益和未覆盖项。卡时上限是最坏预留。
4. 上述命令只生成可交付问题和材料。当前迁移路线仍限 Yambda 首窗已核验的训练投影，未获支持的 VK、跨时间窗口需要相应独立执行能力，不能修改投影绕过限制。L3 在小投影上的结果也不能当成全量训练证据。

## 混合反馈与跨版本选题

先核对 primary、逐任务 findings 和匹配人群，再读 diagnosis、precedents 和 selection。相同来源的同范围结果仍按原规则计算改善、方差和成本。其他版本只有在算法身份、任务和时间范围、输入证据、环境、种子人群与主比较口径都匹配时，才保留条件提示。提示标为 voting=false，不增加本版胜率和尝试次数。一次主比较获胜不能证明初始化有益，平局也不否定原取值。

默认自适应搜索在出现稳定的初始化劣势、行为探针与下游方向冲突、四臂交互为负时，优先生成预训练目标的匹配消融。初始化跨种子争议会优先请求一次新种子复验。探针缺失不当作失败。主比较明确停止、缺证或要求推进时，不用诊断改写主判据。候选相近时优先保留有依据的条件，减少额外改动。未安装的第一名交给开发端，不依据安装情况换题。

### 只读回放

按时间传入每一批的分析件和原始结果投影。只读回放核对研究与结果摘要，重算配对、成本和决策，按每个历史前缀单独排序。它没有签收、真实账本与完整处置索引，不可用于派发、清账或正式判定。

```bash
python3 -m tools.research_replay \
  --batch "$analysis35" "$result35" --batch "$analysis36" "$result36" --out "$replay"
```

第 35 批学习率改善和相对随机初始化的收益需要分别解释。回放只到该批时，先选择独立种子复验。回放到实际第 36 批时，回退有争议的编码，保留微调学习率 0.0003，仅改变主干。两次选择各自以实际历史为准，不能把第二批数据描述成第一份新提案的训练结果。详见[事件驱动与开发交接](station.md#让完整回传触发下一题)。


### 复核选题是否稳定

已登记因素按规范键序枚举，新因素依照算法能力声明顺序。离散字段会继续搜索已有轴中缺少的合法取值，保留每轴 32 个取值和总组合数 4096 的上限。扩展出的值通过真实配方解析后才可参选。未选中的新增取值不改写既有冻结图。historical_axes 标出跨版可参考的历史因素。对同一反馈，改变 JSON 对象字段顺序不能改变排名和消融，数组中的基点和取值次序仍须保留。

候选上限按查重后可用的研究计数。检查同一输入、种子和实际工作量时，遇到已登记的图继续检查下一项。独立端仍核查最终请求。研究状态为 pivot 时保留失败因素的禁用条件。若随机初始化在同一主任务的每个种子上都超过候选和主消融，或下游改善而同一行为探针逐种子变差，则优先考察其他合法预训练因素。诊断列出对应任务和四臂交互，不改变主判据。逐项比较同坐标的单步、多步和重建信号。探针改善但下游退步时记为 no_transfer，先恢复主消融，缺失的信号不补值。

初始化复验单列在 initialization_review。除种子外登记条件相同、训练和留出人群相同、种子组等长且互不相交才可复核。同版本按任务比较候选与随机初始化，独立种子组的 AUC 和 AP 全部改善时保留线索，全部下降时记录反例，其余保留争议。主比较允许继续探索而初始化收益仍不稳定时，优先分任务复核预训练目标。完整结果只作研究线索，不代替正式判据。异版可用于避免重复耗费，禁止合票。

按时间补入第 37 批实际反馈时，默认策略会提出 sqrt 与 threshold 编码的单因素比较，保持微调学习率 0.0003。这里只记录拟议实验，未产生该候选的效果结论。
