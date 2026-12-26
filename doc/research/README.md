# 公开研究手记

**科研愿景**　探索具有通用行为表征能力和跨任务迁移能力的 Transformer 时序预训练模型，在跨期验证与独立锁定评测中稳定超越强 GBDT 基线。

[查看研究页](https://risogorrindo634-commits.github.io/panel-lab/) · [并行问题](https://risogorrindo634-commits.github.io/panel-lab/#process/lineage) · [决策回放](https://risogorrindo634-commits.github.io/panel-lab/#process/decisions/20) · [研究路线](https://risogorrindo634-commits.github.io/panel-lab/#routes) · [Yambda 跨期验证](https://risogorrindo634-commits.github.io/panel-lab/#round)

[用户状态演化模型](https://risogorrindo634-commits.github.io/panel-lab/#pwm) 沿用 PWM（Panel World Model）作为研究代号。契约 1.6 的[总量与单周变化](https://risogorrindo634-commits.github.io/panel-lab/#pwm/weekpair)、契约 1.5 的[近期水平与变化](https://risogorrindo634-commits.github.io/panel-lab/#pwm/windows)、[字段分组](https://risogorrindo634-commits.github.io/panel-lab/#pwm/grouping)与[组均值和跨周传递](https://risogorrindo634-commits.github.io/panel-lab/#pwm/bridge)、契约 1.4 的[首轮五窗训练](https://risogorrindo634-commits.github.io/panel-lab/#pwm/yambda)和契约 1.3 的[合成验证](https://risogorrindo634-commits.github.io/panel-lab/#pwm/bundle)分开展示。`pwm-summary.json` 只保留经复核的指标、成本和摘要引用。构建时核对固定摘要后将其嵌入入口页，不计入真实数据统计。事后诊断及 H8、H7 待检验解释见[研究记录](https://github.com/risogorrindo634-commits/panel-lab/blob/ab5a82e89c89d5084b00f30569aa099f60cd470f/doc/pwm/round-01.md)。

用公开数据上的 Yambda 5B 首批消融演示如何复核研究过程。主干保存静态页源文件和校验器。独立的 [Pages 分支](https://github.com/risogorrindo634-commits/panel-lab/tree/public-pages) 只放七个可公开的文件。它不参与研究安装、外网档签发、预算审批或版本切换。

## 入口与监控

主导航有五项：[现状](https://risogorrindo634-commits.github.io/panel-lab/#home)、[研究](https://risogorrindo634-commits.github.io/panel-lab/#routes)、[算法地图](https://risogorrindo634-commits.github.io/panel-lab/#algorithm-map)、[模型评测](https://risogorrindo634-commits.github.io/panel-lab/#benchmark)、[运行与效能](https://risogorrindo634-commits.github.io/panel-lab/#system-monitor)。

- 现状：最新决定、主数据集的目标走到哪一级、其他数据集、正在做和下一步、待处理事项。
- 研究：[研究路线](https://risogorrindo634-commits.github.io/panel-lab/#routes)写每条路走到哪、通没通、为什么停，也可以[按时间看](https://risogorrindo634-commits.github.io/panel-lab/#routes/time)。研究问题一个问题一页，从假设、反例、对照、执行到结论。登记之前的实验、手写路线和旧统计收在[早期档案](https://risogorrindo634-commits.github.io/panel-lab/#archive)，每页都写明截止时间，不代表现状。
- 算法地图：有哪些方向可以研究，哪些已有登记的问题。
- 模型评测：评的是模型。先看各数据集走到哪一步，再按数据集看训练内比较。正式判定在[跨期与锁定](https://risogorrindo634-commits.github.io/panel-lab/#benchmark/formal)，每种对照能说明什么见[对照说明](https://risogorrindo634-commits.github.io/panel-lab/#benchmark/controls)。
- 运行与效能：执行进度、中止、重跑原因、历史缺口和设备采样。[科研效能](https://risogorrindo634-commits.github.io/panel-lab/#research-health)评的是研究过程，口径见[下文](#科研效能)。

问题、结论、目标层级和待处理事项只取自[统一登记](../algorithms/registry.md)的公开投影，不在页面或本目录手工填写。线上快照还没有登记时，这些页面写明没有登记，不拿早期数据顶替。`rounds.json`、`window-studies.json`、`health-records.json` 和 `lineage.json` 覆盖的早期轮次没有导入登记，作为历史保留。

算法地图按调研报告列出算法与研究假设，节点颜色由已核验快照推导，没有配对读数的节点取登记里的结论，见[维护说明](algorithm-map.md)。早期基准报告单列各数据集的跨期、训练内和独立锁定结果，详见[指标与接入说明](benchmark.md)。早期档案包含概览、研究路线、[任务计划](https://risogorrindo634-commits.github.io/panel-lab/#process)、[实验时间线](https://risogorrindo634-commits.github.io/panel-lab/#process/timeline)、[决策回放](https://risogorrindo634-commits.github.io/panel-lab/#process/decisions)、[科研健康度](https://risogorrindo634-commits.github.io/panel-lab/#research-health/history)和[训练内基准](https://risogorrindo634-commits.github.io/panel-lab/#benchmark/yambda_5b/train_holdout)。任务计划展示当前批次、候选顺序和被阻塞的工程，见[交接与老化](#任务计划与交接)。时间线和决策回放共用研究记录选择器，切换视图保留批次。原有的 `#process`、`#timeline`、`#decisions`、`#routes/…` 和 `#research-health/…` 地址继续有效。

### 归档之前先写接替

页面过时分两种：内容过时，或者它回答的问题已经没人问。只有内容过时的，要换数据来源，不能整页归档。归档一页时在下表加一行，写不出接替页面的不归档。

| 早期档案里的页 | 原来回答什么 | 现在由哪里回答 |
| --- | --- | --- |
| 早期路线 | 哪条路通了，哪条因为什么停 | 研究路线。早期 5 条的结局和放弃的分支也列在那里 |
| 任务计划 | 在跑什么，接下来做什么 | 现状的“正在做和下一步” |
| 实验时间线 | 先后跑了什么 | 研究路线的“按时间看” |
| 决策回放 | 当时怎么取舍 | 研究问题页的结论与以前的决定 |
| 早期科研健康度 | 投入有没有换来进展 | 科研效能 |
| 训练内基准 | 各数据集训练内走到哪 | 模型评测的训练内比较 |
| NEXT 研究 | 预训练路线怎么做、结果如何 | 研究路线里的预训练路线 |
| 训练探索、配置索引、并行假设 | 早期五窗实验的明细 | 没有对应的新问题，只供查历史 |
| 研究记忆、策略快照 | 供以后评估自我改进 | 暂无新数据，恢复评估时再启用 |

### 研究路线

`#routes` 是实战记录，算法地图是总体指南，两边互相链接。

上半页画[演进路径](../algorithms/registry.md#演进路径)，由 `viewer.js` 的 `registryCore.paths` 从公开登记推导：

- 每个起点取走得最远的一步当终点，往回连成一条路，其余收成支路。先比从 G0 起连续稳定复验到哪一级，再比复验强弱，最后比离强树多远，不打总分。
- 每一步的自身结论和在路上的作用分开标。自己不成立的一步，只要引出了后面的结果就保留。
- 终点仍在沿用、又没有配对证据的改动列为“还没查清”。中途换掉的不列。
- 最多写“训练内领先”，有效与否由跨期和锁定判定。
- 名称取登记里的 `title`，没有时把配方翻成做法，不用编号或字母代替。

下半页按主题列路线结论。路线、问题归属和结局只取自[统一登记](../algorithms/registry.md#研究路线)。登记里还没有路线的旧快照，按 [registry-history.json](registry-history.json) 的 `routes` 临时归类，一律显示进行中。没有登记结局的路线也显示进行中，页面不根据问题结论推断。早期 5 条路线来自 [mainlines.json](mainlines.json) 的 `outcome`，标为早期记录。

### 数据集目录

[datasets.json](datasets.json) 写每个数据集的名称、任务定义和注意事项，不写成绩。新增数据集时加一条，再运行 `python3 doc/research/catalogs.py`。登记里出现而目录没有的数据集照样列出，标明还没有说明。`main` 是首页目标所看的数据集，其他数据集单独列出，不求平均也不排名。

### 早期路线的两个视图

早期路线页默认是**路线总览**（`#routes/early`），给科研负责人看：研究了什么、发现了什么、下一步投哪里。原有的完整演进图是**全部实验关系图**（`#routes/graph`），原来的 `#routes/evolution/…`、`#routes/node/…`、`#routes/path/…` 深链接都打开它。单条主线的地址是 `#routes/line/<主线 ID>`。

路线总览分三层。首屏是当前走到哪一步（训练内、跨期、独立锁定分开写）、最多三条重要发现和四条下一步。每条路线一张卡片：问题、结论、一到两项逐种子读数、可复用机制和一行关键转折。展开后是 3 至 7 个节点的局部演进图，原假设的结论和过程中的额外发现分开写。实验编号、完整配对、原文引句、实验记录、决策回放和算法地图链接再折叠一层。

科研逻辑和数字分开维护。[mainlines.json](mainlines.json) 由研究 Agent 读记录后归纳，不写任何指标；页面按登记引用的实验臂从已核验读数现算配对差。[mainline.py](mainline.py) 核对下面几项，测试会拒绝不满足的登记：

- 每条结论带一句能在研究记录、早期批次说明或研究问题里逐字找到的引句；“没有开启某项”要能在配方文件里查不到该字段。
- 读数声称的方向（全部提高、全部下降、方向不一等）与公开快照的逐种子读数一致。页面上对不上时显示“读数待核”，不给数字。
- 节点连线只能从靠上的节点引出，不穿过别的节点。
- 每个登记过的批次都进了某条主线，或在 `unfiled` 里写明原因。快照里出现登记之外的批次时，页面顶部提示“还没归纳进主线”。
- 下一步按优先级从 P0 起排列；新批次登记后须复核；P0 要突破的层级记录通过后须重排。

首屏的下一步带 P0 至 P2 的优先级，登记在 `mainlines.json` 的 `next` 和 `priorities`。页面不写死排序。

每轮科研结束后的更新步骤见[自主科研工作流](../algorithms/research.md#归纳科研主线)。改完登记运行：

```bash
python3 doc/research/mainline.py --public "$PUBLIC"
```

`PUBLIC` 是含 `latest.json` 和研究摘录的公开目录。不带 `--public` 时只核对引句和结构。

### 研究路径、演进图与三页互跳

全部实验关系图回答“每一轮之间是什么关系”。演进图的节点是研究轮次和早期批次（B01–B22）。节点颜色是实验自身主假设的结论，早期批次按归一过方向的配对读数归纳。连线另算：

| 关系 | 来源 | 进不进研究路径 |
| --- | --- | --- |
| 机制继承、改进演化、机制组合 | [lineage.json](lineage.json)，须带原文引句 | 进，前序回溯沿它走 |
| 消融验证、条件复验、独立复验 | 同上 | 进 |
| 失败转向、假设启发 | 同上 | 只取指向路径的那一步，标为关键转折 |
| 研究登记引用、对照复用、技术续跑 | 页面从研究登记自动识别 | 不进，画成虚点线 |

条件复验指在同一留出人群上改变监督排布后再看，独立复验指换结构、窗口或数据来源后再看。页面不按轮次编号、时间先后或名称相似推断关系。早期批次的引句在研究摘录里，页面读到快照后再核一遍，找不到原句的边不画。

成果沿用算法地图的节点状态（稳定有效、初步有效），成果实验是给出两项全部提高读数的批次。“值得继续”指仍停在初步有效，并且目录登记了后续动作或挂着 P0、P1 假设。金色和蓝色粗线只表示位于通向成果的传承链上，不代表沿途实验单独有效，也不改变任何节点状态。

点节点高亮它的前序、关键转折、后续复验和衍生研究；点路径卡片（`#routes/path/<节点 ID>`）另出摘要：核心问题、演进过程与依据、机制、读数与验证范围、失败分支、可复用实验臂与下一步。算法地图的节点详情有反向入口。

新一轮结束后，引用和对照复用会自动出现。要把它接进研究路径，在 `lineage.json` 追加一条带原文引句的关系，然后运行：

```bash
python3 doc/research/lineage.py --study <研究摘录 study-*.json>
```

不带 `--study` 时只核对仓库里手记和设计页的引句。脚本会列出还没有登记演进来路的轮次；原记录没写原因的，保持空缺。

节点和算法节点的对应关系由两页共用的同一份推导给出：有批次读数的按读数归属，没有读数的批次按候选设计归属并标明。由此可以从 `#routes/evolution/<批次>` 打开记录、决策和算法节点，从算法节点详情用 `#routes/node/<节点 ID>` 定位回相关轮次，实验时间线和决策回放顶部也列出关联节点。

[监控口径与低频采样](system.md)说明如何区分数据准备、训练进程、设备使用和结算成本。资源采样和耗时明细在 `public-pages/latest.json` 内滚动保留 7 天，主干不写采样，发布时重新核对摘要。没有新观测的维护发布也可用 [清理命令](system.md#公开摘要与更新) 更新。新窗口复验在 [窗口研究](https://risogorrindo634-commits.github.io/panel-lab/#pwm/window-study) 内查看，同一份进度也出现在任务计划。新窗口不加入原五窗曲线。

### 目标阶梯与当前焦点

现状页的阶梯、门槛和长期挑战口径不写在页面里：[mission.py](mission.py) 从 `rsi/goals.py`、契约 04 §3 和仓库 README 抄进 `viewer.js`。仓库里没有别处可读的项目愿景、阶段名称和预训练对照名单登记在 [mission.json](mission.json)。改了任一来源后运行下面这条命令，测试会拒绝过期的副本。

```bash
python3 doc/research/mission.py
```

`mission.json` 的 `reported` 已停用，不再新增。它只在线上快照没有登记时显示，有登记后读数和层级都以登记为准。

以下口径用于早期窗口实验和没有登记的快照。登记的层级按 [rsi/registry.py](../../rsi/registry.py) 推导，同一窗口多次执行取最低的一次。

每一级分开列开发（训练内）、独立验证和正式达成。页面只把已核验读数与门槛相比：停发、未核验、排除计分和缺种子的批次不计，复用同一训练只计一次；至少两批、两个评测时点全部够到才记“稳定复验”。“当前攻坚”取最低的、尚未稳定复验的一级。它与 `rsi/goals.py` 的 `FOCUS`（RSI 排实验优先级用）是两件事，页面同时写出两者。正式达成一栏只认评测判定，目前没有接入项，写“尚无”。首屏只写方向，数值差在对照记录和“查看实测结果”里。

算法地图顶部的焦点区、节点详情里的结论缺口和研究历程的因果链，都只整理登记过的问题、决策、核对结论和读数，没有记录的环节写明缺失。“有负向证据”不等于已证伪，页面不作证伪认定。

## 科研效能

[科研效能](https://risogorrindo634-commits.github.io/panel-lab/#research-health)只评研究过程，不打总分。模型差值只出现在“投入增加后，成绩有没有跟着提高”两张走势里，只看主数据集的主任务。计算在 `viewer.js` 的 `registryCore.efficiency`，反例在 [tests/registry_view.cjs](../../tests/registry_view.cjs)。

| 指标 | 分子 ÷ 分母 |
| --- | --- |
| 有结论的问题 | 当前决定有效的问题 ÷ 全部问题 |
| 结论等了多久 | 没有结论的问题，从最早一批回传算到现在 |
| 对照齐全的设计 | 必需对照都有可用比较的设计 ÷ 已有结果的网络设计 |
| 没有产出的批次 | 中止或失败的批次 ÷ 已结束的网络批次 |
| 重跑 | 首次之后的执行 ÷ 已结束的网络批次，另给卡时占比 |
| 事先登记的问题 | 首次执行原始票据能核对的问题 ÷ 全部问题。补登不计入分子，时点未知时只列已核实数和待核实数 |

通过登记命令写入的问题也可能是补登。首次签收件的只读投递时间早于立项时，问题页标为“签收后补登”。投递较晚本身不能证明立项在先，还要从首次回传核对票据中的问题、设计、研究摘要和当时的登记链。后续复验票据不能追认早期问题。公开摘录的可选字段 `registration` 只含问题编号和核对结果。旧快照和缺证据的登记显示待核实，历史回传补登沿用原标记。此项只描述研究过程，不参与派单、评测或晋级。在途批次按 `flying` 关联问题，未清账期间不重复列为待执行。

卡时和回传时间取自公开回传 `research`，按批次号对应，对不上的批次在页面列出。没有公开的卡时写未知，不按 0 计。分母小于 5 时只写分子和分母。逐日投入和产出按北京时间归日，百卡时结论数是有结论的问题 ÷ 已公开卡时 × 100。只有文字出处、后来被原始回执取代的旧登记不计数。

## 早期科研健康度

这一页在早期档案里，只统计登记启用之前的窗口实验。页面先给折叠的“最后状态”，再给“历史科研健康度”。历史部分写明数据集、任务、时间窗口、轮次、契约版本、统计截止和有效样本。页面分四节：科研健康度、科研探索能力、算法发现能力、科研自我改进能力，末尾是证据明细。新增读数只来自既有风险核对结果、结算记录和算法地图推导，不另算模型指标；口径见[指标与登记](health.md)。

[负责人速览](https://risogorrindo634-commits.github.io/panel-lab/#research-health/history)按同口径训练范围分开显示。打开[契约 1.5 最近五轮](https://risogorrindo634-commits.github.io/panel-lab/#research-health/1.5/5)，点开 A、B、C 查看投入、模型效果和可复核结论，再点回研究问题、实验或决策。管理建议和本地笔记不会改变研究任务。

[连续九窗的研究评测](https://risogorrindo634-commits.github.io/panel-lab/#research-health/1.6-y9/5)与三窗、四窗及旧五窗分开统计。容量核对单列成本。第一个结算到达前只显示进度。

[指标与登记](health.md)说明可计算项、历史缺口、反例和后续记录流程。页面读取原有公开摘录、配对结果、计划和结算。新增的[公开索引](health-records.json)由研究 Agent 在整理研究手记时更新，不要求负责人逐轮填表。构建器把脚本、样式和核过摘要的索引打进现有资源，保留七文件发布方式以及逐轮链接。

[研究记忆回放](https://risogorrindo634-commits.github.io/panel-lab/#research-health/memory)分别列出上轮交接、按当时设计找回的历史对照、原登记引用和后来观察。[多窗回放](https://risogorrindo634-commits.github.io/panel-lab/#research-health/memory/y9)区分检索、采用和复验进度，原有[五窗历史](https://risogorrindo634-commits.github.io/panel-lab/#research-health/memory/weekpair)保留。见[检索规则与交接命令](memory.md)。[NEXT 研究](https://risogorrindo634-commits.github.io/panel-lab/#routes/next)的入口在早期档案概览和研究路线的「Transformer 时序预训练与迁移」卡片里，内容写到第 61 批。先看真实训练内配对、反例和后续研究问题，再看早期快照和合成验证。

## 怎么读

- [研究路径图](https://risogorrindo634-commits.github.io/panel-lab/#routes/map/refine)把执行进度和研究取舍分开。实线表示已经复用的配置，虚线表示计划组合，红色 × 仅表示停止追加该项配方。技术中止、尚未核验或回传摘要不匹配时不得显示这份结论。选择节点可以查看理由、切换神经网络对照和逐种子差值，或打开整轮记录。按种子相减，强树差值只来自有配对依据的训练内留出。
- 图上保留每轮预登记的主候选和后续复用的消融。第 4 轮的 D4 与 D1、第 11 轮的 AK 与 AV 分开标注。同一轮可以有停止和继续两种决定。拟议的组合不计入执行轮次或训练次数。切换到[早期神经网络训练探索](https://risogorrindo634-commits.github.io/panel-lab/#routes/map/H07)可按原有证据状态查找 11 项问题。

- 早期档案概览和路线页并列展示两条真实研究的[进度](https://risogorrindo634-commits.github.io/panel-lab/#home)、证据时间和下一步。跨期验证分开计执行与比较，五窗训练只计成功结算的任务。两者都不等同于实时设备占用。概览首屏只给入口、摘要和最近一批实验，实测差值收在“查看实测结果”里，读者点开才显示。概览优先显示有执行快照的最新一轮。只有预登记时，保留上一轮数据。各轮不混合计算。
- 首轮三种子均值引用[研究回顾](../pwm/yambda-01.md)。只有配置、种子、回执摘要和训练内分数与原记录逐项匹配时才显示这段回顾。换一份已核验的报告也不能借用原结论。

- [任务可预测性](https://risogorrindo634-commits.github.io/panel-lab/#routes/predictability)单列为证据分析，没有训练队列。仅当已绑定轮次的训练内强树依据齐全，才用选参报告的三种子 AUC 均值 b 推算目标。严格领先 0.200 要求神经网络模型的均值超过 b + 0.200。若 b < 0.800，至少要取得从 b 到满分这段距离的 0.200 / (1 − b) 以上，等号不够。若 b ≥ 0.800，严格领先已不可能。两档假设数值和早期诊断均不参加研究判定。
- 顶部按阅读任务组织。研究路线页并列 Yambda 神经网络与强树、用户状态演化模型。真实训练探索和跨期验证分别立项，图中没有把二者串成自动晋级。保留 `#round` 和 `#pwm` 的详情链接。
- 时间线和决策回放的“研究记录”可以在训练探索、跨期验证、PWM 合成验证与五窗训练间切换。跨期验证的[执行顺序](https://risogorrindo634-commits.github.io/panel-lab/#process/timeline/round)只列实际结算，路由[决策规则](https://risogorrindo634-commits.github.io/panel-lab/#process/decisions/round)只在回传核验后展示逐期结论。PWM 的[分支先后](https://risogorrindo634-commits.github.io/panel-lab/#process/timeline/pwm)和[两步回放](https://risogorrindo634-commits.github.io/panel-lab/#process/decisions/pwm)分开标明并发、未触发和事后提案。
- 研究总览的数字只统计 Yambda 训练探索。按问题列出预期、观察、限制、决定和可能的反证。数值来自固定末轮报告，箭头使用原值方向。打开单次训练可反向查到所有引用。无成绩的失败尝试不能补零。
- Yambda 训练探索的时间线按批次画实际尝试，按问题画新增配置运行区间的并集。相同配置可回答多个问题。批次序号表示登记顺序，横轴表示真实时间。
- 训练探索的决策回放先显示计划中的科研原文摘录，以及立项时已有回执。后续结果默认折叠。明确引用需要原文和已完整结算的证据。此前缺少的记录无法从事后结果恢复。
- Yambda 跨期验证展示选参、训练、推理和逐期比较进度，只在整轮核对后显示原始结论。开发选择、真实的时间外比较和独立锁定确认分开。见[研究口径](../../contracts/04_research_contract.md)与[工程参考](../../contracts/07_engineering_reference.md)。

- 五窗训练按预登记矩阵排列，顺序不表示开工先后。已预留表示有派单、尚未确认启动。已启动包括分片解码和等待结算，无法据此推断实时 NPU 利用率。只计算已结算的卡时。首轮 21 项、第二轮 27 项、第三轮 15 项及[后续各轮](rounds.json)分别在整批核验后展示固定末轮的训练内指标。没有测试查询、跨期判定或自动晋级。

## 复建一个已公开版本

使用与该次发布匹配的主干源码和同一 Pages 提交里的公开文件。研究摘录名称包含其完整 SHA-256。用下列命令从仓库外已有的干净静态目录 `PUBLIC` 复建到新的 `OUTPUT`。这里的示例不访问网络。

```bash
python3 -c 'import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
snapshot = json.loads(pathlib.Path(sys.argv[2]).read_bytes())
for field, filename in (("formal", "progress.json"), ("pilot", "pilot.json"), ("bridge", "bridge.json"),
                        ("grouping", "grouping.json"), ("system", "system.json")):
    if field in snapshot:
        (p / filename).write_text(json.dumps(snapshot[field], ensure_ascii=False), encoding="utf-8")
for i, row in enumerate(snapshot.get("followups", [])):
    (p / f"next-{i:04d}.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")' "$SCRATCH" "$PUBLIC/latest.json"
set --
if test -f "$SCRATCH/pilot.json"; then
    set -- --pilot "$SCRATCH/pilot.json"
fi
if test -f "$SCRATCH/bridge.json"; then
    set -- "$@" --bridge "$SCRATCH/bridge.json"
fi
if test -f "$SCRATCH/grouping.json"; then
    set -- "$@" --grouping "$SCRATCH/grouping.json"
fi
if test -f "$SCRATCH/system.json"; then
    set -- "$@" --system "$SCRATCH/system.json"
fi
for packet in "$SCRATCH"/next-*.json; do
    if test -f "$packet"; then
        set -- "$@" --followup "$packet"
    fi
done

python3 -m tools.research_pages --source doc/research --study "$PUBLIC"/study-*.json \
  --progress "$SCRATCH/progress.json" "$@" --out "$OUTPUT"
python3 -m tools.research_pages --source doc/research --study "$PUBLIC"/study-*.json \
  --progress "$SCRATCH/progress.json" "$@" --out "$OUTPUT" --check
```

`SCRATCH` 是另外准备的空目录。用本地 HTTP 服务预览 `OUTPUT` 时只绑定本机回环地址。远程部署须使用 HTTPS，浏览器通过 Web Crypto 核对摘录后再展示。页面无第三方脚本、远程字体或分析服务。

## 页面该不该重新发布

日常不用手工判断。`pages` 工作流在主干更新后和每小时用主干源码重建，有变化才发布，并核对线上文件。新的执行数据由研究主机送出，命令见[科研会话接续](../../deployment/research-loop.md#研究页同步)。需要手工核对时，把上一节的 `--check` 指向已发布目录本身就能分辨，参数沿用上一节：

```bash
python3 -m tools.research_pages --source doc/research --study "$PUBLIC"/study-*.json \
  --progress "$SCRATCH/progress.json" "$@" --out "$PUBLIC" --check
```

通过表示线上那一份就是当前源码的产物，无须重新发布；报「静态快照已过期」表示要按上一节重建
再发布。`--check` 只读，不写 `$PUBLIC`。数据取自 `$PUBLIC/latest.json` 自己，所以这里只回答
「页面源码变了吗」；新一批结果有没有进公开数据、该不该公开，仍由发布端按 04 §4 核验。

## 页面行为测试

改页面脚本或样式后，先按上一节构建出 `OUTPUT`，再运行：

```bash
node --test tests/mission.cjs tests/registry_view.cjs
```

```bash
SITE="$OUTPUT" node --test tests/research_browser.cjs
```

它检查每个导航页和旧链接能打开、控制台无报错、数据更新后阅读位置和草稿保留、摘要不符时给出拒绝原因、手机宽度没有横向滚动。登记相关的页面用 `tests/fixtures/registry-public.json` 检查，格式由 Python 测试核对。断言只看页面上能看到的东西，页面内部如何拆分不影响它。

## 第二轮研究与执行

沿“研究路线 → 用户状态演化模型 → 第二轮”进入 [配对图](https://risogorrindo634-commits.github.io/panel-lab/#pwm/bridge)。五个问题分别展示一对状态模型和会削弱假设的观察。深链接保留选中的问题。配方、比较方向及双机人工张量检查对应[提案版本](https://github.com/risogorrindo634-commits/panel-lab/blob/f95fbb65559ea8869b545e4b4c1c3d203399a8bd/doc/pwm/bridge.md)。

配对设计和执行证据分别来自预登记方案和[本轮实际交付](https://github.com/risogorrindo634-commits/panel-lab/commit/e3b18806ca432ab84ab7e712a1b2531da20fc846)。第二轮用独立任务图，含同批重训的 E、J 与七组状态模型，每组 3 个配对种子。[执行表](https://risogorrindo634-commits.github.io/panel-lab/#process/timeline/bridge)按配方与种子排列，[决策回放](https://risogorrindo634-commits.github.io/panel-lab/#process/decisions/bridge)给出每个问题的可证伪条件。整批回传核验后才展示已有训练内指标的配对差及其均值。主比较 M − S 之外，同时报告扣除当周差异的 (M − S) − (Lm − Ls)。这些结果不作时间外判定。

## 第三轮 · 同样的网络如何分组

[字段分组](https://risogorrindo634-commits.github.io/panel-lab/#pwm/grouping)比较 10 个均衡组 G、10 个语义组 N 和单组 U。同批重新训练 E 和 J。[交付版本](https://github.com/risogorrindo634-commits/panel-lab/commit/8b944009ac758f540d0d45f251f20c51b3152a2a)按[第二轮回顾](../pwm/yambda-02.md)引出的假设固定 5 个模型和 3 个种子。每根色条按字段数占比绘制分组，仅说明压缩方式，不能解释字段贡献。[执行表](https://risogorrindo634-commits.github.io/panel-lab/#process/timeline/grouping)与[决策回放](https://risogorrindo634-commits.github.io/panel-lab/#process/decisions/grouping)保留同一轮次。配对差要等 15 项全部成功并验签。

[研究方向与停止条件](https://risogorrindo634-commits.github.io/panel-lab/#pwm/agenda)用同一条路线展示下一批问题。已经核验的任务进度来自执行快照，人工输入检查、研究提案和工程缺口不计入真实训练。每个问题列出反例与可追溯的调研来源。

## 主要对照与五窗证据

[基准说明](https://risogorrindo634-commits.github.io/panel-lab/#pwm/baseline-guide)把对照分成两类。研究目标是端到端神经网络模型（契约术语“纯单网”，[04 §2](../../contracts/04_research_contract.md#2-纯单网与任务)）对冻结强树和同输入强树逐期严格领先超过 0.200 AUC。E、J 只用来解释神经网络的差异。不要把对 E 的训练内差值加到 E 的跨期成绩上。

[初始选参方案](https://github.com/risogorrindo634-commits/panel-lab/blob/cd12bdfc2ca3cf931eb4b86916941d8c63e221cc/rsi/first_round.py#L47-L68)在 Yambda 5B 上用 4 个特征族、2 种叶子数和 3 个种子训练 LightGBM。每个模型训练 300 轮，不早停。根据第 19 周留出 AUC 的三种子均值选出 `qualified_statistics_63`。原问题的两种强树口径选中了同一配方，复用一次结果，不能当作两组独立证据。这份树参照来自选参运行，未与后续每个神经网络模型同批复训。

- 总览分开列出各轮预先指定的主候选、计入消融后的不同配置，以及三个配对种子均高于强树的配置。只统计核对过强树摘要的轮次。E、J 单列。按首次出现的名称与轮次计数，同名同种子的指标、参数量或步数不一致时暂停汇总。均值为正与三次都为正是两个条件，都不能代替正式挑战。
- 公开的 [tree-reference.json](tree-reference.json) 只含 3 个标量、种子、原运行和对齐所需的摘要。第 19 周五窗对照只在已复核的对应轮次展示。核对项包括原选参提名、24 项回执绑定、五个训练视图、监督与留出人群、训练和验证行数、配对种子及评测器指标实现。有效范围是 1,587,995 条监督训练记录和 110,258 名留出用户。输入或数据版本变化时须按 04 §3 另建对照。
- 每项 `coverage` 依次记录任务图摘要和该轮公开行摘要。从第二轮开始，按原始行序提取每行的 `[arm, seed, receipt, val_auc, val_ap]`。对所得数组用浏览器 `JSON.stringify` 紧凑序列化，按 UTF-8 计算 SHA-256。整批未核验、存在测试查询或推理、换回执、顺序变化及未补录轮次均不展示对树差值。摘要用于识别公开记录变化，不能代替执行服务验签。
- 只对已有的 AUC 做同种子相减，取三个差值的平均。面板中的目标距离为 0.200 减去训练内平均差，仅说明数量级。第 19 周反复用于开发，树也在该周选参。补录时不重写原轮次的主候选、取舍或停止条件。第 23、27 周和独立锁定仍须各自完成两项强树比较，并满足 02、04 的全部要求。

## 如何回看研究选择

[任务计划](https://risogorrindo634-commits.github.io/panel-lab/#process)在本批整体验签、全部结算后直接显示与决策回放一致的结论。只要仍有在途、失败、未派发或排除项，就不按部分成绩选优。完成或停发结清后的设备读数只代表末次采样，无法据此确认当前设备是否空闲。后续计划与已派发任务分开计数。

[早期档案概览](https://risogorrindo634-commits.github.io/panel-lab/#archive)有窗口快照时优先显示本批的问题、范围、进度和设备实测入口。按登记顺序倒排，最新六批直接显示，其余可展开。点击进行中的批次查看结算，点击已核验批次查看决策。只有设计说明、没有出现在窗口快照中的方法单列链接，不计入排队、训练或研究结论。容量检查不显示成绩。窗口取舍复用已核验的选窗决定，结构消融复用逐种子主候选比较，× 只针对该批范围内的具体方案。

五窗题库单独保留，问题按五窗范围内的最近一轮分类。待检验设想不能代表新批次的调度顺序。没有窗口记录的旧快照仍直接显示原问题列表。

[基准说明](https://risogorrindo634-commits.github.io/panel-lab/#pwm/baseline-guide)列出 E 和 J 的原配方、选定依据及对应版本的逐轮复训读数。可按轮次选择，种子 17、29、43 各自配对。差值为 E 减 J。切换到缺失、停止或未核验的轮次不展示分数。E 和 J 都是神经网络。与强树的正式判定使用另一条评测流程。

[方向与进度](https://risogorrindo634-commits.github.io/panel-lab/#pwm/agenda)将问题、反例和验证进度放在一起。取舍沿用每轮登记时排在首位的配对对照。该对照按相同种子相减，取三个差值的平均。每轮主候选与 E 的差距另列，避免从控制组里挑最高分来展示。下一轮启动后，页面引用下一轮提案中已冻结的选型理由。仪表只读，不在网页中改变候选。

五窗累计从契约 1.5 的第二轮开始，按各轮执行版本分别显示，保留原契约口径。结算成功、失败与核验轮数分列。卡时包含失败的开销，不含待派发和在途预留。契约 1.4 首轮和跨期实验各自保留原记录，不加进该合计。

## 第四轮及后续实验

[研究方向](https://risogorrindo634-commits.github.io/panel-lab/#pwm/agenda)把每次预登记的主候选与同轮主网 E 的距离排列在一起。各轮显示的候选由登记时确定，避免事后挑选最高分。点击实验可查全部分支、相同种子下的 AUC 和 AP 差、参数量、峰值显存和费用。首三轮仍沿用原始证据链接。

[第四轮](https://risogorrindo634-commits.github.io/panel-lab/#pwm/windows)检验历史水平与显式差分的区别。[实验清单](rounds.json)保存经核对的执行版本、登记摘要、展示说明、分组、配对和停止条件。新增一轮时，在整批配方与执行端任务图对账后追加该项，并核对生成器中的清单摘要。清单本身不会生成训练记录。没有对应执行快照时不显示该轮。

## 更新方式与边界

GitHub Pages 由仓库管理员选用 `Deploy from a branch`，来源为 `public-pages` 的 `/ (root)`。一次完整的静态快照作为一个提交。独立分支不合并回主干，也不发布整个代码目录。

研究侧先核对允许公开的聚合报告和运行结果。新研究摘录只纳入复核过的问题、方案差异、配方、种子、训练计时、训练内指标与摘要引用。逐列复核后更新构建器中的内容摘要。**不得把本地研究工作目录、整份回执或任意日志作为网页目录**。摘要防止误用其他文件，不替代来源审计或评测签名。

Yambda 跨期进度在独立的核对端从已知研究计划提取，不把别的执行版本套入这份表。构建器只接受可公开的固定枚举、数值和 UTC 时间，不读原始反馈或密钥，不签字。已结算步骤记录配置、种子、任务类型、退出码与耗费。仅在已结束、已核验、两期三项问题齐备时附上各期评测器的原始摘要。数据包不包含服务器标识、用户级数据、预测向量和私有路径。

五窗训练的首轮用 `--pilot` 传入，第二轮另用 `--bridge`，第三轮再用 `--grouping`。第四轮起按执行顺序逐份追加 `--followup`。各自只认本轮的任务图、预登记配方顺序和三枚种子。后续各轮必须有已核验的前序记录，拒绝借用旧回执、在核验前夹带分数或错用参数量不匹配的对照。进度只含核对时间、执行状态、退出码和费用。回传核验完成后增加末轮 AUC、AP、预期步数、参数量、显存峰值和回执摘要。构建器检查枚举、范围和组合关系，来源仍由独立执行端验证。不得用自填的 `verified` 代替回传。

重要阶段结算和长任务期间由研究主机送出新摘录，页面源码变化由 `pages` 工作流同步。两者都先经构建器核验。打开的页面每 90 秒或回到前台时检查最新版本。**数据时间是源端最后核对时间**，不等于浏览器刷新时间。遇到旧快照、网络中断或版本变化时提示用户。没有向训练服务器开放接口，也没有把访问令牌放进网页。回退时在静态分支用新提交恢复上一份已复核的完整文件集，保留历史。

### 按研究目的追踪假设

总览把用户状态演化问题分成[字段表示](https://risogorrindo634-commits.github.io/panel-lab/#routes/branches/field)、[行为轨迹](https://risogorrindo634-commits.github.io/panel-lab/#routes/branches/trajectory)、[跨周记忆](https://risogorrindo634-commits.github.io/panel-lab/#routes/branches/time)和[任务信号](https://risogorrindo634-commits.github.io/panel-lab/#routes/branches/target)。这是研究问题的分类。每项只按最新一轮计进度，保留该问题下每轮的假设、反例、实验与决策入口。前面三轮的结构验证仍可在研究路线页回看。

每轮对 GBDT 的差值固定取事先约定的主候选，对照沿用逐轮核对过的训练留出。没有对齐回执时保留空缺。首组消融反映单项设计影响，不能用它替代对强树的差值。两者都不能用作跨期判定。

## 换窗后的对照

从 [九窗配对结果](https://risogorrindo634-commits.github.io/panel-lab/#pwm/window-study/y9) 和 [第十六轮研究记录](../pwm/yambda-16.md) 进入。每个已核验的批次列出八个固定配置、配对对照与差中之差。不同窗口有各自的任务矩阵摘要，配方相同不等于训练行相同。强树对照未重新对齐前不展示对树差值。

研究评测页的“独立窗口实验”列出每批结算、历史对照采纳和决策链接。三窗复验采用的两组对照在本批结果产生前登记。没有采纳记录的批次保留“未登记”。在途批次不显示新成绩。窗口实验不混入五窗的风险、方向占比或复现统计。

[个人历史波动](https://risogorrindo634-commits.github.io/panel-lab/#process/decisions/window-study/y9r)沿用连续九窗的监督范围，主候选换成了 R。[第 19 轮实测](../pwm/yambda-19.md)列出 24 项训练的配对结果和停止该变体的依据。与 VD 的原九窗分开显示，按[预登记规则](../pwm/rhythm.md)分别核对总量、偏差、缩放、参照点和两个主力神经网络模型。相同准备记录只能证明使用了同一组窗口。不同版本或方案不能自动共用指标、树或复验结论。

新机制的臂顺序、名称与比较列在 `window-studies.json` 的 `designs` 中单独冻结，并用提案反例测试对账。登记时保存真实提案、任务图与实际采纳配对，整批回传前 `audit` 为空。只给完整核对后的回传绑定摘要。没有改动原五窗的历史长度，也不从单项成绩倒推主候选。公开页可追溯本次复用的总量假设，原样复验配对数为零。

### 全人群单窗容量核对

[执行规模核对](../operations/M9-WINDOWS.md)只回答固定训练步数能否在单项时限内完成。保留预登记的配置与配对种子，记录失败成本。单窗不会增加方向排名、研究结论或基准分数，不能代替同人群多窗验证。

用途由已冻结的 `preparations[prep]` 确定。只有 `capacity` 使用精简字段，研究批仍必须提供全套核验指标。容量批不登记记忆采纳或选窗决定。批次进行中只显示进度、结算和有采样的资源区间，读数同样按七天老化。

完整签回并通过 `rsi.window_capacity.review` 后，发布端只向 `tools.system_monitor.capacity_projection` 传入已经过白名单摘录的训练矩阵、任务图摘要与有序配置标识。它先核对原矩阵，再只保留配置、种子、执行状态、退出码、结算卡时、步数和回执摘要。用 `audit(rows, capacity=True)` 单独绑定容量摘要。静态构建和浏览器任一侧收到分数、多余字段、伪造步数或研究批摘要都拒绝更新。原始回执、测量文件和逐用户数据留在执行侧。

## 任务计划与交接

[NEXT 微调学习率配对](https://risogorrindo634-commits.github.io/panel-lab/#timeline/window-study/y11lr)沿用首窗 W11，单独登记 9 组配方、3 个种子。工作计划用 `next_rate`、`yfirst` 和 `paired` 关联该批。原批完成不能核销新实验，视图准备成本只计一次。仅在本批内比较完整方案和随机初始化方案各自的学习率干预，不计入跨期复现。见[事前方案](../pwm/next_rate.md)。

[任务计划](https://risogorrindo634-commits.github.io/panel-lab/#process)由[工作清单](work-plan.json)和已核验的公开执行快照生成。清单只登记未完成的研究问题、优先顺序、启动条件和工程依赖。同一末窗的 NEXT 监督对照和 [next_full](../pwm/next_transfer.md) 分别登记。两项研究可以共用一次只读视图准备，须有不同的提案、执行标识和审计摘要，先完成的研究不能替另一项核销。网页内的“排队、预留、已启动、已结算”只来自当批进度。采到计算的设备数单列，计时覆盖只统计已结算且五段齐全的成功项。实际执行仍以独立服务、凭据、占用和账本为准。

[任务计划](https://risogorrindo634-commits.github.io/panel-lab/#process)分开列出待接续的 RSI 研究与功能任务。前者按范围和登记版本核销，后者列出依赖、状态和开始时间。页面无权下发训练或更改研究决定。

时间稳定性复验用 `prior` 单独登记。当前 Yambda 训练范围的末窗为 W19，前窗为已知标签不晚于 W19 的最近完整锚点 W15。准备端先按[可见时间](../algorithms/windows.md)核对。公开页检查四周标签不重叠、原问题已核验、数据集与任务相同、提案及回执独立。两批分开展示，不能把前窗并入窗口密度选择、冒充独立跨期复现或核销原末窗。后续计划只代表优先顺序，真实任务图和回执始终由执行服务提供。

next_full 使用预训练、微调和推理。执行记录不全时只显示依赖。首批设计记录 6 套配方和 3 个种子。配对只读取已核验的末轮标量，NI 与 NR 衡量迁移权重，NX 与 NI 衡量解冻辅助。NX 与 NR、NJ、E、J 分别比较整套方案、原版骨干、主力和工作对照。四组机制对照中任一组没有在所有种子的两项指标上都严格提高就停止加深这一组合。方向混合不能下否定结论。机制通过后，NX 还须稳定胜过主力和工作对照才建议换窗复验。这些均为开发建议，不触发调度。步数列只比较监督更新，实际卡时覆盖完整作业。

研究评测和决策回放共用四组必要比较。NI 与 NR 都是对照，不能把前者替换为 NX。若独立比较缺失，研究评测不自动判定结论与反证响应。任一组持平或变差可以触发停止建议，只有整组的三种子、两项指标全部为负才支持排除该组合。没有预先登记响应时限时，显示待核实。

接手、断线恢复、按既有节奏看进度和批次交接时，先在当前主干核对清单。命令只读公开快照，不连接设备。

```bash
python3 -m orchestration.research_queue --source doc/research --latest "$PAGES/latest.json"
python3 -m orchestration.research_queue --source doc/research --compact
```

- 先看 `snapshot` 和 `action`。超过两个采样周期未更新就复查现场，不能把缺测解释为空闲。已启动的原任务先核实状态，失败对账，禁止凭此清单补发、重试或取消任务。
- `pending` 按优先级排列，不是设备队列。上一批核验前准备下一批允许独立开展的工作。区分单独立项的跨数据集问题和同范围复验。监督接入优先于新增消融，依赖不齐时使用已核实的备选。预训练只在入口支持且范围匹配后单列执行。
- `engineering` 由研究 Agent 随工程进展更新，首次登记时间 `since` 不随刷新重置。仍未完成且登记满一天的项进入 `review_due` 提醒复盘。一天是管理提醒，不能据此关停、放行、删除任务。
- 每批整理公开回传时，`--compact` 输出下一版清单。按契约版本、任务、机制、数据集和窗口精确匹配，仅移除已有核验摘要的批次。用输出同步工作清单和 `orchestration/research_queue.py` 的摘要，保持同一批提交。未核验、仅登记、失败待核账和受阻项保留。已核验的训练回看时间线和决策回放，已关闭的工程回看 Git，勿向清单追加历史日志或采样。七日滚动仅用于资源明细。
- 网页沿用已有的快照刷新，不另设轮询、定时服务、训练或人工审批。更新计划经静态构建和校验后随原七文件发布。


## 跨版本回放

历史窗口的公开索引保留登记时的版本（1.6、1.7 或 1.8），分组摘要包含版本号。版本、提案或范围变更不能共用趋势或沿用已有的查验结果。`tools.window_recall` 默认按代码当前契约检索。要回放先前的 1.6 研究，在原命令加 `--contract-version 1.6`。这是对公开证据的只读操作，不改变新研究的版本、训练视图或发布权限。

同一份待办可同时包含尚未结束的旧版研究与新版本计划。条目可用 `version` 覆盖文件中的缺省版本。核销要求数据、人群窗口、任务、契约版本和设计一致。旧版对照、合成张量探针和可执行的安装包都不能代替在本批结算的训练。

分阶段设计的研究评测与检索按完整六臂训练协议分组，检查主臂、顺序、对照定义与全部配方。即使 E 和 J 相同，普通监督和同窗历史学习也不会合并为一条可比曲线。NX 保留为唯一事前主候选，NI 对 NR 的差不用于事后换主臂。
