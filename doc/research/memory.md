# RSI 研究记忆

[按轮回放](https://risogorrindo634-commits.github.io/panel-lab/#research-health/memory) · [第 15 轮案例](https://risogorrindo634-commits.github.io/panel-lab/#research-health/memory/weekpair) · [研究评测与登记](health.md)

要在拟定新实验时找回三件事。上轮做了什么、以往哪组对照能检验当前解释、哪些条件变化阻止直接沿用原结论。所有提示都不授予执行权，不自动停止、切换路线或晋级。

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
