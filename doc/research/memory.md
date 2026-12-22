# RSI 研究记忆

[按轮回放](https://risogorrindo634-commits.github.io/panel-lab/#research-health/memory) · [第 15 轮案例](https://risogorrindo634-commits.github.io/panel-lab/#research-health/memory/weekpair) · [研究评测与登记](health.md)

要在拟定新实验时找回三件事。上轮做了什么、以往哪组对照能检验当前解释、哪些条件变化阻止直接沿用原结论。所有提示都不授予执行权，不自动停止、切换路线或晋级。

跨会话接续时先看研究工作区简报（`python3 -m rsi.workspace runs/research`），本页的历史检索按需使用。简报里的交接记录只说明做到哪一步，研究结论仍以记忆页复读的回传原件为准，见[自主科研工作流](../algorithms/research.md#自主科研工作流)。

## 记忆分别存在哪里

| 记录 | 数据来源与用途 | 边界 |
| --- | --- | --- |
| 长期经验 | 只读的 [06 经验库](../../contracts/06_lessons.md) 和 [研究先验](../../rsi/priors.py) | 只在提案因素有同名先验时直接引用，不能将一组实验写成普遍规律 |
| 过程事实 | [开发账本](../../rsi/dag_ledger.py)、[研究笔记](../../rsi/notes.py)、[持续研究](../../rsi/continuous.py)与部署时的执行端登记 | 不同执行流程保留各自账目。工作区记录不能替代已签发的实际回传 |
| 已复核对照 | [研究登记](health-records.json)、[五窗公开索引](memory-cases.json)和已核对的公开摘录 | 每轮引用原证据摘要、机制键和允许的对照，保留逐种子正、零、负方向。没有配对的只登记缺口 |
| 当前提案 | [检索逻辑](../../rsi/memory.py)和[提案工具](../../tools/research_memory.py) | 每次从已知资料重新生成短报告，无需依赖上一段会话、向量数据库、外部模型或在线服务 |
| 选窗交接 | [窗口选择](../../rsi/window_search.py)按需从执行侧已验签的整批回传另存结构化交接 | 与五窗历史分开。不会把换窗或换数据集的方向计为原范围内的重复结论 |

设计借鉴了 [Codex 的分阶段记忆整理](https://github.com/openai/codex/blob/main/codex-rs/memories/README.md)和[保留证据来源的整理原则](https://github.com/openai/codex/blob/main/codex-rs/memories/write/templates/memories/consolidation.md)。这里将证据摘录与提案检索分开，使用固定规则。上一轮交接的思路参考了 [Anthropic 对长任务恢复的实践](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)。固定经验与按需检索分开也与 [Deep Agents 对持续上下文和可复用能力的区分](https://docs.langchain.com/oss/deepagents/code/memory-and-skills)相近。

## 回放能证明什么

截至本次变更，五窗公开摘录覆盖 15 轮、121 组配对。每组用相同的种子顺序 17、29、43 保存 AUC 和 AP 方向。只比较已经发布的标量。按已登记的原命题，所有指定配对的两项指标在三个种子上全正才记支持，任一指定配对全部为负记排除，其余记证据不足。缺证或技术故障不计为正负结果。处置与命题分开，例如原命题获支持但收益仍不足以继续加深。

提案先核对完整配置摘要，去掉名称，保留训练配方。排序依次考虑相同主配置、主配置在历史中的其他角色、显式引用、共用组件、共同改变的模型因素、条件一致性和时间。默认最多四轮，显式引用不参加盲回放。单纯共用 E、J、N 不算复用实验组件。命中同范围、同主配置和同一直接对照的明确反例时，至少保留一个能定位该反例的提示。提醒研究 Agent 说明为何复验，不改执行决定。更换对照、种子、任务、人群输入、锚点、切分、契约或协议后不沿用同条件反证。

第 15 轮只使用此前公开证据。检索找到第 4 轮的单周差分及水平对照和第 11 轮的有效次数读出，两者都出现在原始研究引用中。两条历史证据属于契约 1.5，在 1.6 只能用作复验线索。对这 15 轮的 15 条实际历史引用，默认四条上限的检索找回 6 条，另 9 条都来自紧邻上一轮。上一轮按时间单列，不能据此声称检索找回了全部引用。原登记引用不是穷尽的相关性标签，回放只说明能够找回哪些证据，不能证明当时采用过这些提示或 RSI 已实现自主进化。

## 如何自动留痕

研究 Agent 在工作副本运行下列命令。所有路径由调用方传入，输出放在任务自己的工作目录。无需负责人逐轮填表。

```bash
python3 -m tools.research_memory --code . --key weekpair --text
python3 -m tools.research_memory --code . --replay --text
python3 -m tools.research_records --code . --next
```

1. 五窗分支新增预登记后，`--next` 在标准错误提供短交接，标准输出保留原有草稿。没有新计划时正常返回空值。研究 Agent 在既有档案中登记真正使用的历史引用、实验目的、可否证条件及处置，不将推荐列表自动认领为已采纳的证据。
2. 新窗口的提案使用现场的训练范围和已冻结的提案摘要核对。省略 `--text` 输出结构化记录。当前工具支持 `pwm-public-v1` 及其已实现的 `drop_50` 配方。范围不完整、存在多余键、训练端代码变化导致提案摘要不匹配时拒绝生成已绑定的简报。

   [个人水平与波动](../pwm/rhythm.md)首次提案仅参照已结算的历史，不能把新方案计入检索库。默认复算当前模型的冻结提案。回看总量与周变化的旧多窗登记时，才在 `--window-note` 上加 `--historical-weekpair`。仍须对上原范围和摘要。此选项不影响执行服务或历史决定。

```bash
python3 -m tools.research_memory --code . --scope "$SCOPE" \
  --proposal-sha256 "$PROPOSAL_SHA256" > "$WORK/recall.json"
```

3. 经独立执行端校验反馈后，在原来的选窗命令上加 `--memory-out`。只有获准的执行侧处理原整批反馈。交接只保留排布、配方摘要、配对方向、实际次数和卡时、原决策及证据摘要。调用者必须先核验签名，校验摘要不能替代签名。反馈为空时仍可保存初始选窗计划。对已完成所有排布的研究，去掉 `--next` 获取最终开发选择。文件按内容排他创建，相同字节可重放，不同内容需使用新的轮次文件名。

```bash
python3 -m rsi.window_search --source "$COVERAGE" --feedback "$VERIFIED" \
  --memory-out "$WORK/window-memory.json" --next
```

4. 公开整理仍经过[原有静态构建与校验](README.md)。运行下列命令复算五窗索引。新资料必须满足研究登记完整、整批已核验、无测试查询、来源与配方一致，且旧前缀逐项相同。中断批次不能越过。输出先落到新文件。研究 Agent 将可复核的新增行和 `CASES_SHA256` 随原研究记录一起提交，走同一普通 PR。可用 `--check` 核对追加是否完整。不同排布不能直接追加到五窗索引。

```bash
python3 -m tools.research_memory --code . --refresh "$PUBLIC/latest.json" > "$WORK/cases-new.json"
python3 -m tools.research_memory --code . --check "$PUBLIC/latest.json"
python3 -m pytest -q tests/test_research_memory.py tests/test_research_pages.py tests/test_research_health.py
node --test tests/research_health.cjs
```

前端仅加入旧实验键、匹配理由和允许比较的配对键，不传执行侧交接、原始日志、用户行、预测或额外分数。展示时仍从当前快照核对完整性和来源，旧快照找不到的记录不显示。直接访问不存在的轮次会说明缺口。研究记忆不改变累计统计、停止条件、训练调度、审批范围、评测和锁定规则。

## 多窗提案与采用记录

[九窗案例](https://risogorrindo634-commits.github.io/panel-lab/#research-health/memory/y9)在五窗独立回放之外记录新排布。检索只用提案当时可见的证据，在主配置、对照和具体配方上匹配。Yambda 和 VK 的历史可作复验线索，不能移植数值、工作对照收益、停止条件或强树结果。

1. 研究 Agent 在提案确定后、收到任何当批结果之前，按上述 `--scope` 和 `--proposal-sha256` 保存检索回放。提出下一批时明确列出采用的旧配对。例如，选用第 15 轮 VD 对 AV 复验单周差分，选用第 4 轮 D1 对 A1 检查变化量与近期水平的差异。选用理由和否定条件写在原实验卡中。
2. 用下面的命令把选择变成单独的登记。每条 `--use-pair` 给出来源轮次、候选、对照。工具检查配对曾在检索结果中出现，并在当前设计中以同样方向、同样配置重现。不在原结果中的字段、反向配对、重复来源、提案不符或索引失配都会拒绝。单窗可能改变联合训练开关，不能套用本多窗登记。
3. 有意一个都不用时给 `--no-pairs`。没有当时的选择证据时两种参数都省略，记录为未知。九窗的检索结果已与当时保存的记录逐项核对，未留下明确选择，故采用情况保持未知。不得从成绩反向填写。该记录是研究 Agent 的设计说明，不证明某条建议导致了设计变化。
4. 核对后将输出放入[窗口登记](window-studies.json)对应项的 `memory`，连同研究登记更新清单摘要。只保留可见历史长度、提案绑定的检索摘要和显式采用的配对。页面构建重新执行受限检索。只有本批在公开进度中出现才展示，整批结果通过摘要核验后才显示实际复验差值。旧记录不追加新的采用声明。检索、采用、完成复验和研究结论是四件独立的事。以上工作由研究 Agent 在原交接流程完成，无需负责人填表或逐项审核。

```bash
python3 -m tools.research_memory --code . --scope "$SCOPE" \
  --proposal-sha256 "$PROPOSAL_SHA256" --window-note \
  --use-pair weekpair pwm_volume_delta1 pwm_volume_total \
  --use-pair windows pwm_delta1 pwm_level1
```

### 从明确采用跟到实际复验

登记过采用的多窗批次会在研究记忆页显示所用配对。只要其前面已有数据集、末周、任务、契约、发布提交和研究设计相同的已核验排布，还会给出该排布中同一配对的逐种子方向。每一项都在该批次内按种子相减，来源链接指向实际的执行矩阵。不同批次的监督行、步数和输入可能变化，不跨批相减。没有明确采用记录时不补填，没有整批证据时本批只显示进度。页面按登记顺序向前查找，旧批次的记录不会引用随后完成的实验。

当两个窗口的方向不同时，应先核对原假设、对照、样本范围和训练成本。训练内换窗不计作跨期复现。要确定选窗结果，仍须由执行侧对齐来源、环境、留出人员和完整配方，并调用 [选窗程序](../../rsi/window_search.py)。页面不会用配对方向替代程序决策。

## 回看最近的同范围实验

五窗索引保留原有口径。新窗口提案可能与后续实验使用完全相同的输入，不能只依赖原索引。研究 Agent 起草下一批或回看已登记设计时，可另取已经发布的整批证据。

```bash
python3 -m tools.window_recall --code . --publication "$PUBLIC/latest.json" \
  --scope "$SCOPE" --design "$DESIGN" --proposal-sha256 "$PROPOSAL_SHA256" \
  > "$WORK/window-recall.json"
```

- 使用同一份已核对代码、当前训练范围和提案摘要。设计键来自研究登记，例如 `survival`。不要将内部范围文件或检索交接提交到 Pages。
- 先验证整份公开快照、五窗证据和后续批次的登记、配对及摘要。按登记顺序回看。目标提案已在快照出现时，从该项起的成绩全部排除。回看描述可以查到的历史，不证明当时用过这些证据。
- 限定同数据集、同任务、同契约和完全相同的训练锚点。用当前范围复算旧提案，核对输入、准备证据、训练设置和配方。跳过容量核对。缺少相符证据时只报告缺口，不迁移成绩。旧快照没有多窗批次时返回空表。
- `history` 保留每批主臂的登记比较及涉及复用分支的比较。共同常驻的 E、J 不构成复用证据。`shared_arms` 按去除名称的配置摘要匹配，`shared_fields` 仅表示相对原骨干改变了同名的配置项，取值可能不同。每条 `pairs` 依次为左臂、右臂、AUC 方向、AP 方向。按 `seeds` 排列，`+` 表示左臂更高，`-` 表示更低，`0` 表示相同。保留两项指标方向相反的情况。
- `unavailable` 分别列出整批未核验、旧提案无法按当前输入重建、协议不符。不能把空表、证据缺口或方向混合作为排除假设的理由。只在单批内比较，版本可能不同，不跨批相减或合并种子。不使用测试集、预测向量或训练日志，不改登记、授权、结论与停止条件。
